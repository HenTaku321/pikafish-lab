"""Offline match runner. One judge, one reference engine and one trial at most."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3

from . import fixtures as kit, uci
from .match import DEPTH, Policy, check_line, play, trace_pick
from .paths import NET, NET_SHA, ROOT, STATE, build, digest
from .state import atomic_json, atomic_text, fingerprint, freeze


def checked_model(model=None):
    if model is None:
        report = json.loads((STATE / 'training.json').read_text())
        model = STATE / 'models' / report['signature'] / 'policy.lab'
    model = Path(model).resolve()
    report = json.loads((model.parent / 'metrics.json').read_text())
    if (report['signature'] != model.parent.name or digest(model) != report['weights_sha256']
            or sum(report['counts'].values()) < 1000 or not report['test']['positions']):
        raise ValueError('Missing or mismatched frozen model')
    return model


class Cache:
    def __init__(self, path, replay=False):
        self.replay = replay
        self.db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) if replay else sqlite3.connect(path)
        if not replay:
            self.db.executescript('''
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA cache_size=-4096;
                CREATE TABLE IF NOT EXISTS moves(
                    key BLOB PRIMARY KEY, line TEXT NOT NULL
                ) WITHOUT ROWID;
            ''')

    def lookup(self, namespace, history, depth, width, compute):
        key = bytes.fromhex(fingerprint([namespace, history, depth, width]))
        row = self.db.execute('SELECT line FROM moves WHERE key=?', (key,)).fetchone()
        if row is not None:
            line = json.loads(row[0])
            check_line(line, depth, width)
            return line
        if self.replay:
            raise ValueError(f'Missing cached search at ply {len(history)}')
        line = compute()
        check_line(line, depth, width)
        with self.db:
            self.db.execute('INSERT INTO moves VALUES(?,?)', (key, json.dumps(line, separators=(',', ':'))))
        return line

    def close(self):
        self.db.close()


def provenance(binary, fixtures):
    modules = ('arena', 'fixtures', 'legacy', 'match', 'paths', 'state', 'uci')
    return dict(commit=binary.parent.name, binary=digest(binary), net=NET_SHA,
                run=(binary.parent / 'RUN').read_text().strip(), fixtures=fixtures,
                adapter={name: digest(ROOT / f'lab/{name}.py') for name in modules},
                depth=DEPTH, reference_depth=14, threads=1, hash_mib=16)


class Round:
    def __init__(self, policy, inputs, model, replay=False, base=STATE):
        self.policy = policy
        self.publish_progress = True
        self.base = base
        self.replay = replay
        config = dict(inputs, group=policy.group, options=policy.options(),
                      weights=digest(model) if policy.group == 'B' else None)
        self.version = fingerprint(config)
        self.root = base / 'arena' / policy.group / self.version
        if replay and not (self.root / 'version').is_file():
            raise ValueError('No such round to replay')
        self.root.mkdir(parents=True, exist_ok=True)
        freeze(self.root / 'config.json', config)
        marker = self.root / 'version'
        if not marker.exists():
            atomic_text(marker, self.version + '\n')
        if marker.read_text().strip() != self.version:
            raise ValueError('Foreign version')
        self.counts = {'main': Counter(), 'holdout': Counter()}
        self.stats = {'main': Counter(), 'holdout': Counter()}

    def account(self, pair):
        data = pair['trial']
        info = data['policy']
        active = self.policy.group == 'B'
        if (info.get('inferences', 0) != (data['turns'] if active else 0)
                or not data['quiet_alt'] <= info.get('picked', 0) <= info.get('eligible', 0)
                <= info.get('inferences', 0)
                or not 0 <= info.get('sparse_turns', 0) <= info.get('inferences', 0) - info.get('eligible', 0)
                or sum(v for k, v in info.items() if k.startswith('gap_')) != data['quiet_alt']):
            raise ValueError('Invalid policy accounting')
        split = pair['split']
        self.counts[split][data['result']] += 1
        self.stats[split].update(info)
        self.stats[split].update(turns=data['turns'], quiet_alt=data['quiet_alt'], ms=data['ms'])

    def update(self, goal):
        main_ok, passed, report = goal.report(self.root)
        stop = goal.stop_reason(self.counts['main'])
        if passed and self.policy.group != 'B':
            raise ValueError('A is never a delivery candidate')
        status = dict(group=self.policy.group, version=self.version, main_ok=main_ok,
                      passed=passed, stop=stop, counts=self.counts, policy=self.stats)
        if not self.replay:
            detail = report + 'policy: ' + json.dumps(self.stats, sort_keys=True) + '\n'
            atomic_text(self.root / 'progress.txt', detail)
            if self.publish_progress:
                atomic_text(self.base / 'progress.txt', self.policy.group + ' ' + self.version + '\n' + detail)
            atomic_json(self.root / 'status.json', status)
        return status


def scheduled(rounds, goal, split, rows, run_pair, limit=None, on_pair=None):
    """Play B first at each index. A stops on its own; a live B stop ends the round."""
    if split == 'holdout' and (len(rounds) != 1 or rounds[0].policy.group != 'B'
                               or not goal.report(rounds[0].root)[0]):
        raise ValueError('Holdout locked')
    rounds = sorted(rounds, key=lambda arm: arm.policy.group != 'B')
    stops = set()
    for arm in rounds:
        folder = arm.root / split
        if not arm.replay:
            folder.mkdir(exist_ok=True)
        # Fail before a new search if there is a hole, a foreign pair or a post-stop record.
        files = sorted(folder.glob('[0-9][0-9][0-9].json'))
        counts = Counter()
        for i, path in enumerate(files, 1):
            if (i > len(rows) or path.name != f'{i:03}.json' or
                    (split == 'main' and goal.stop_reason(counts))):
                raise ValueError('Non-contiguous round or pair after stop')
            pair = json.loads(path.read_text())
            if (pair['id'] != rows[i-1]['id'] or pair['version'] != arm.version or
                    pair['index'] != i or pair['split'] != split):
                raise ValueError('Pair identity changed')
            counts[pair['trial']['result']] += 1
            if not arm.replay:
                arm.account(pair)
        status = arm.update(goal)
        if split == 'main' and not arm.replay and status['stop']:
            stops.add(arm)
    if any(arm.policy.group == 'B' for arm in stops):
        return
    for i, row in enumerate(rows, 1):
        if limit and i > limit:
            break
        for arm in rounds:
            if arm in stops:
                continue
            path = arm.root / split / f'{i:03}.json'
            if path.exists() != arm.replay:
                continue
            pair = run_pair(arm, split, i, row)
            arm.account(pair)
            if arm.replay:
                if json.loads(path.read_text()) != pair:
                    raise ValueError(f'Replay mismatch at {path}')
            else:
                atomic_text(path, json.dumps(pair, separators=(',', ':')) + '\n')
            status = arm.update(goal)
            if on_pair:
                on_pair(status)
            if split == 'main' and status['stop']:
                print('STOP', arm.policy.group, status['stop'], flush=True)
                stops.add(arm)
                if arm.policy.group == 'B' and not arm.replay:
                    return
        if len(stops) == len(rounds):
            break


def open_holdout(arm):
    """Reserve the single blind set before loading it, under the serial arena service."""
    owner = {'version': arm.version}
    reservation = arm.base / 'holdout-lock.json'
    manifest = arm.root / 'blind.json'
    if not reservation.is_file():
        if arm.replay or any((arm.base / 'arena' / 'B').glob('*/blind.json')):
            raise ValueError('Missing holdout reservation')
        freeze(reservation, owner)
    if json.loads(reservation.read_text()) != owner:
        raise ValueError('Holdout reserved for a different frozen version')
    if arm.replay and not manifest.is_file():
        raise ValueError('No frozen holdout to replay')
    data = kit.BLIND.read_bytes()
    record = {'sha256': hashlib.sha256(data).hexdigest()}
    if not arm.replay:
        freeze(manifest, record)
    if json.loads(manifest.read_text()) != record:
        raise ValueError('Frozen blind manifest changed')
    return data


def matches(binary, policies, model=None, replay=False, limit=None, on_pair=None):
    # Release judge and SQLite handles before replaying all main pairs. No
    # blind reservation or manifest access until the live B report is verified.
    b = next((p for p in policies if p.group == 'B'), None)
    if b and not replay and limit is None:
        model = checked_model(model)
        reports = _matches(binary, policies, model, False, 100, on_pair)
        live = next(r for r in reports if r['group'] == 'B')
        if not live['main_ok']:
            return reports
        verified, = _matches(binary, [b], model, True, 100, None)
        if (not verified['main_ok'] or verified['version'] != live['version']
                or any(verified[k]['main'] != live[k]['main'] for k in ('counts', 'policy'))):
            raise ValueError('Main replay failed before blind reservation')
    return _matches(binary, policies, model, replay, limit, on_pair)


def _matches(binary, policies, model, replay, limit, on_pair):
    goal, fixtures = kit.verify_kit()
    if any(p.group == 'B' for p in policies):
        model = checked_model(model)
    else:
        model = None
    inputs = provenance(binary, fixtures)
    arms = [Round(p, inputs, model, replay) for p in policies]
    if not arms or len({a.policy.group for a in arms}) != len(arms):
        raise ValueError('Require distinct arms')
    for arm in arms:
        arm.publish_progress = len(arms) == 1 or arm.policy.group == 'B'
    ref_key = fingerprint([fixtures, NET_SHA, inputs['adapter']['legacy']])
    main = kit.records((kit.MAIN / 'manifest.json').read_bytes(), goal.SIZES['main'])
    expected = [s.split() for s in (kit.MAIN / 'games.rank0.iccs').read_text().splitlines()]
    with (kit.MAIN / 'precise-candidates.jsonl').open() as f:
        first = {r['g']: r for r in map(json.loads, f) if r['r'] == 7}
    if len(expected) != len(main) or set(first) != set(range(1, len(main)+1)):
        raise ValueError('Incomplete fixed openings')
    with ExitStack() as stack:
        ask = cache = reference = trial = None
        current = None

        def reference_search(hist, width):
            nonlocal reference
            if reference is None:
                reference = stack.enter_context(kit.opponent())
            return reference([hist, width])

        def configure(arm):
            nonlocal trial, current
            if trial is None:
                trial = stack.enter_context(uci.Engine(binary, NET))
                if model is not None:
                    response = trial.configure(LabPolicyFile=model)
                    if 'info string LabPolicy ready' not in response:
                        raise ValueError('No policy load acknowledgement')
            if current != arm.policy:
                trial.configure(**arm.policy.options())
                current = arm.policy
            return trial

        def run_pair(arm, split, index, row):
            nonlocal ask, cache
            if ask is None:
                ask = stack.enter_context(kit.referee())
                cache = Cache(STATE / 'search.sqlite3', replay)
                stack.callback(cache.close)
                if not replay and model is not None:
                    # Check real weights before the first new pair, even on a warm cache.
                    b = next(a for a in arms if a.policy.group == 'B')
                    trace_pick(uci.search(configure(b), [], 4), b.policy)
                    print('Native policy verified', digest(model), flush=True)
            primary = split == 'main'
            side, prefix, game = kit.opening(row, ask, expected[index-1] if primary else None)
            pair = dict(version=arm.version, split=split, index=index, id=row['id'], side=side, prefix=prefix)

            baseline = None

            def old_search(hist, width):
                nonlocal baseline
                if baseline is None:
                    baseline = kit.baseline_cache(index, prefix) if primary else {}
                line = baseline.get((tuple(hist), width))
                return line if line is not None else reference_search(hist, width)

            def fixed(hist, width):
                if primary and hist == prefix and width == 2:
                    opening = first[index]
                    if opening['p'] != len(prefix):
                        raise ValueError('Unexpected reference prefix')
                    check_line(opening, 14, 2)
                    return opening
                # Historical records are only used while reproducing the old player.
                if name == 'old':
                    return cache.lookup('baseline:' + ref_key, hist, 14, width, lambda: old_search(hist, width))
                return cache.lookup(ref_key, hist, 14, width, lambda: reference_search(hist, width))

            def candidate(hist, width):
                return cache.lookup(arm.version, hist, DEPTH, width,
                                    lambda: uci.search(configure(arm), hist, DEPTH, width))

            for name, policy in [('old', None), ('trial', arm.policy)]:
                def tick(ply):
                    if not replay:
                        atomic_json(STATE / 'playing.json', dict(group=arm.policy.group, version=arm.version,
                                    split=split, index=index, player=name, ply=ply))
                result = play(game, prefix, side, fixed, candidate, ask, goal, policy, tick)
                if primary and not policy:
                    kit.baseline_check(index, result)
                pair[name] = result
                print(arm.policy.group, split, index, name, side, result['result'], result['reason'],
                      len(result['hist']), result['policy'], flush=True)
            return pair

        scheduled(arms, goal, 'main', main, run_pair, limit, on_pair)
        for arm in arms:
            if arm.policy.group != 'B' or not goal.report(arm.root)[0]:
                continue
            if limit is not None:
                continue
            # Never open the blind manifest for a control, partial or failing run.
            data = open_holdout(arm)
            blind = kit.records(data, goal.SIZES['holdout'])
            if {r['id'] for r in main} & {r['id'] for r in blind}:
                raise ValueError('Overlapping match manifests')
            scheduled([arm], goal, 'holdout', blind, run_pair, on_pair=on_pair)
        reports = [a.update(goal) for a in arms]
        if not replay:
            atomic_json(STATE / 'playing.json', dict(playing=False))
        return reports


def arguments(parser):
    parser.add_argument('--practical', type=int, choices=range(4), default=0)
    parser.add_argument('--pressure', type=int, default=24)
    parser.add_argument('--weight', type=int, default=100)
    parser.add_argument('--tau', type=int, default=8)
    parser.add_argument('--initiative', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--full-root-depth', type=int, choices=(0, 1), default=0)
    parser.add_argument('--natural-clock', type=int, choices=(0, 1), default=0)
    parser.add_argument('--tension', type=int, choices=(0, 1), default=0)
    parser.add_argument('--root-recheck', type=int, choices=(0, 1), default=0,
                        help='verify close reduced root fail-lows in the final fixed-depth iteration')
    parser.add_argument('--quiet-checks', type=int, choices=(0, 1), default=0,
                        help='search non-capturing checks at the regular search horizon')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['A', 'B', 'AB'], default='B')
    parser.add_argument('--limit', type=int, choices=range(1, 101), metavar='PAIRS')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--model', type=Path)
    arguments(parser)
    args = parser.parse_args()
    policies = [Policy(group, args.pressure, args.weight, tau=args.tau, initiative=args.initiative,
                       full_root_depth=args.full_root_depth, natural_clock=args.natural_clock,
                       tension=args.tension, root_recheck=args.root_recheck, quiet_checks=args.quiet_checks,
                       practical=args.practical)
                for group in args.group]
    print(json.dumps(matches(build(), policies, args.model, args.replay, args.limit)))
