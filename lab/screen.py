"""Predeclared two-stage paired screen. No access to official games during screening."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import replace
import json
import sqlite3
import subprocess

from . import arena, audit, campaign, collect, fixtures, uci
from .continuation import NAME, checkpoints, persist
from .guard import verify
from .match import DEPTH, Policy, play, trace_pick
from .paths import NET, ROOT, STATE, build, digest
from .state import atomic_json, fingerprint, freeze

PREVIOUS = 'd6d95d5d16afc89707e252ec6a2db952602f5d35'
ORIGINAL = '92a92b3ca8b47746f31aab0a57c722182aeac6b0bc6c7504d5edca1d9424f72d'
BASE = Policy('B', pressure=48, initiative=2, full_root_depth=1, natural_clock=1,
              tension=1, root_recheck=1)
# Fill the scarce classes first. Quotas are per color, per batch.
BANDS = [('ending', 60, 149, 0, 40, 2), ('edge', 24, 63, 16, 80, 2),
         ('equal', 24, 63, -15, 15, 4)]
ARMS = {str(i): (replace(BASE, practical=i if i < 4 else 0), 1800 if i == 4 else 1000)
        for i in range(5)}


def read(path):
    return json.loads(path.read_text())


def pool():
    # Pin the append-only snapshot without selecting outcomes or player names.
    with closing(sqlite3.connect((STATE / 'corpus.sqlite3').resolve().as_uri() + '?mode=ro',
                                 uri=True)) as db:
        rows = db.execute('SELECT hash,moves,source FROM games ORDER BY rowid LIMIT 2100').fetchall()
    if len(rows) != 2100 or len({r[0] for r in rows}) != 2100:
        raise ValueError('Need a complete distinct 2100-game snapshot')
    seen, candidates = set(), []
    for i, (key, raw, source) in enumerate(rows):
        hist = raw.split()
        if (source != 'Xiangqi.com' or len(hist) < 20 or collect.game_hash(hist) != key
                or not all(uci.ICCS.fullmatch(m) for m in hist)):
            raise ValueError('Unexpected screen input')
        opening = collect.game_hash(hist[:12])
        if i < 1800:
            seen.add(opening)
        elif opening not in seen:
            candidates.append((key, opening, hist[:149]))
    return fingerprint([row[0] for row in rows]), sorted(candidates)


def material(hist):
    ranks = ('RNBAKABNR', '', ' C     C ', 'P P P P P', '', '',
             'p p p p p', ' c     c ', '', 'rnbakabnr')
    board = {f + str(i): p for i, row in enumerate(ranks)
             for f, p in zip('abcdefghi', row) if p != ' '}
    counts = [12]
    for move in hist:
        hit = board.get(move[2:], '')
        board[move[2:]] = board.pop(move[:2])
        counts.append(counts[-1] - int(bool(hit) and hit.lower() in 'rcn'))
    return counts


def starts(candidates, ask, fixed):
    batches, used = [[], []], set()
    for kind, lo, hi, low, high, quota in BANDS:
        count = Counter()
        for key, opening, hist in candidates:
            if opening in used:
                continue
            majors = material(hist)
            for ply in range(lo, min(hi, len(hist)) + 1):
                color = 'black' if ply % 2 else 'red'
                if count[color] >= 2 * quota or (majors[ply] <= 4) != (kind == 'ending'):
                    continue
                prefix = hist[:ply]
                state = ask(history=prefix)
                if state['terminal']:
                    break
                if state['warned']:
                    continue
                cp = fixed(prefix, 1)['pv'][0].get('cp')
                if cp is None or not low <= cp <= high:
                    continue
                # Reject play past a terminal position. Never pass the suffix to either engine.
                if any(ask(history=prefix[:i])['terminal'] for i in range(1, ply)):
                    break
                batches[count[color] % 2].append(dict(id=key, opening=opening, kind=kind,
                    history=prefix, side=color, cp=cp))
                count[color] += 1
                used.add(opening)
                break
            if sum(count.values()) == 4 * quota:
                break
        if sum(count.values()) != 4 * quota:
            raise ValueError(f'Insufficient {kind} starts: {dict(count)}; do not widen the bands')
    return batches


def score(baseline, trial):
    if len(baseline) != 16 or len(trial) != 16:
        raise ValueError('Incomplete screen batch')
    outcomes = Counter(g['result'] for g in trial)
    wins = outcomes['W'] - sum(g['result'] == 'W' for g in baseline)
    regress = sum(g['result'] in ('U', 'L') and g['result'] != ref['result']
                  for g, ref in zip(trial, baseline, strict=True))
    violations = sum(g['result'] == 'L' and g['reason'] in ('perpetualChase', 'perpetualCheck')
                     for g in trial)
    turns = sum(g['turns'] for g in trial)
    quiet = sum(g['quiet_alt'] for g in trial)
    coverage = all(g['turns'] > 0 and g['policy'].get('inferences') == g['turns'] for g in trial)
    ok = wins >= 1 and not regress and not violations and coverage and quiet * 100 >= 2 * turns
    return dict(counts={k: outcomes[k] for k in 'WDLU'}, extra_wins=wins, new_bad=regress,
                violations=violations, turns=turns, quiet_alt=quiet, coverage=coverage, passed=ok,
                ms=sum(g['ms'] for g in trial),
                **{k: sum(g['policy'].get(k, 0) for g in trial)
                   for k in ('nodes', 'biased', 'restored', 'inferences')})


def ranking(stages):
    def order(arm):
        return (-sum(s[arm]['extra_wins'] for s in stages),
                *(sum(s[arm]['counts'][k] for s in stages) for k in 'LU'), int(arm))
    return sorted((k for k in ARMS if k != '0' and len(stages) == 2
                   and all(s.get(k, {}).get('passed') for s in stages)), key=order)


def prepare(folder, binary, replay):
    path = folder / 'samples.json'
    if replay or path.is_file():
        samples = read(path)
    else:
        samples = {}
        for size in (1000, 1800):
            print('Audit/train', size, flush=True)
            data = audit.snapshot(binary, size)
            model = campaign.train(size)
            samples[str(size)] = dict(signature=model.parent.name, weights=digest(model), audit=data)
            if size == 1000 and digest(model) != ORIGINAL:
                raise ValueError('Original frozen model changed')
        freeze(path, samples)
    models = {}
    for size in (1000, 1800):
        record = samples[str(size)]
        file = arena.checked_model(STATE / 'models' / record['signature'] / 'policy.lab')
        if (digest(file) != record['weights'] or file.parent.name != record['signature']
                or record['audit']['binary'] != digest(binary)
                or sum(record['audit']['games'].values()) != size
                or read(file.parent / 'metrics.json')['counts'] != record['audit']['games']
                or (size == 1000 and digest(file) != ORIGINAL)):
            raise ValueError('Wrong model or training snapshot')
        models[size] = file
    if samples['1800']['weights'] == ORIGINAL:
        raise ValueError('Expanded training must use independent weights')
    return samples, models


def configure(engine, model, policy, old=False):
    opts = policy.options()
    if old:
        opts.pop('LabPractical')
    ack = engine.configure(LabPolicyFile=model, **opts)
    if 'info string LabPolicy ready' not in ack:
        raise ValueError('Missing policy load acknowledgement')


def compatible(binaries, model, cases, cache, version, replay):
    def key(line):
        return [line['best'], [[p['pv'][0], p.get('cp'), p.get('mate')] for p in line['pv']]]
    results = []
    for i, binary in enumerate(binaries):
        with ExitStack() as stack:
            engine = None
            if not replay:
                engine = stack.enter_context(uci.Engine(binary, NET))
                configure(engine, model, BASE, old=not i)
            checks = []
            for row in cases:
                hist = row['history']
                line = cache.lookup(f'{version}:compat:{i}', hist, DEPTH, 2,
                                    lambda: uci.search(engine, hist, DEPTH))
                if i:
                    trace_pick(line, BASE)
                if not line.get('trace') or line['trace']['policy'] != '1':
                    raise ValueError('Compatibility probe lost human policy')
                checks.append(key(line))
            results.append(checks)
    if results[0] != results[1]:
        raise ValueError('Disabled mode differs from prior B')
    return results[0]


def run(folder, binary, replay=False):
    goal, kit = fixtures.verify_kit()
    signature, candidates = pool()
    prior = build(PREVIOUS)
    plan = dict(inputs=arena.provenance(binary, kit), pool=signature, previous=digest(prior),
                bands=[list(b) for b in BANDS], arms={k: dict(options=p.options(), size=n)
                for k, (p, n) in ARMS.items()}, scripts={s: digest(ROOT / 'lab' / (s + '.py'))
                for s in ('screen', 'continuation', 'campaign', 'collect', 'audit', 'train', 'model',
                          'delivery', 'run_b')})
    persist(folder / 'plan.json', plan, replay)
    samples, models = prepare(folder, binary, replay)
    version = fingerprint([plan, samples])
    with ExitStack() as stack:
        cache = arena.Cache(folder / 'search.sqlite3', replay)
        stack.callback(cache.close)
        ask = stack.enter_context(fixtures.referee())
        ref = None

        def fixed(hist, width):
            def compute():
                nonlocal ref
                if ref is None:
                    ref = stack.enter_context(fixtures.opponent())
                return ref([hist, width])
            return cache.lookup(version + ':fixed', hist, 14, width, compute)

        print('Selecting and verifying both batches', flush=True)
        batches = starts(candidates, ask, fixed)
        persist(folder / 'starts.json', batches, replay)
        del candidates
        probes = [next(row for row in batches[0] if row['kind'] == kind and row['side'] == side)
                  for kind in ('ending', 'equal') for side in ('red', 'black')]
        comparison = compatible([prior, binary], models[1000], probes, cache, version, replay)
        persist(folder / 'compatibility.json', comparison, replay)
        engine = None
        if not replay:
            engine = stack.enter_context(uci.Engine(binary, NET))
        stages, active = [], list(ARMS)
        for stage, batch in enumerate(batches, 1):
            if len(active) == 1:
                break
            reports = {}
            for arm in active:
                policy, size = ARMS[arm]
                if engine is not None:
                    configure(engine, models[size], policy)

                def candidate(history, width):
                    return cache.lookup(version + ':B:' + arm, history, DEPTH, width,
                                        lambda: uci.search(engine, history, DEPTH, width))

                games = []
                for index, row in enumerate(batch, 1):
                    name = f'{stage}-{arm}-{index:02}'
                    path = folder / (name + '.json')
                    if not replay:
                        atomic_json(folder / 'running.json', dict(stage=stage, arm=arm, game=index))
                    hist = row['history']
                    identity = dict(version=version, case=row['id'], arm=arm, stage=stage, index=index)
                    if path.is_file() and not replay:
                        saved = read(path)
                        if any(saved.get(k) != v for k, v in identity.items()):
                            raise ValueError('Foreign screen result')
                        game = saved['game']
                        goal.validate(game, row['side'], hist)
                    else:
                        game = play([], hist, row['side'], fixed, candidate, ask, goal, policy)
                        saved = dict(identity, game=game, progress=checkpoints(goal, game, hist, fixed))
                        persist(path, saved, replay)
                    info = game['policy']
                    if (info.get('inferences') != game['turns'] or not game['quiet_alt']
                            <= info.get('picked', 0) <= info.get('eligible', 0) <= game['turns']
                            or game['quiet_alt'] != sum(v for k, v in info.items() if k.startswith('gap_'))):
                        raise ValueError('Invalid screen inference accounting')
                    games.append(game)
                    if not replay:
                        print('Screen', name, game['result'], game['reason'], flush=True)
                if arm == '0':
                    baseline = games
                reports[arm] = score(baseline, games)
                print('Batch', stage, 'arm', arm, reports[arm], flush=True)
            persist(folder / f'batch-{stage}.json', reports, replay)
            stages.append(reports)
            active = ['0'] + [k for k in active if reports[k]['passed']]
        summary = dict(version=version, batches=stages, ranking=ranking(stages))
        persist(folder / 'summary.json', summary, replay)
        if not replay:
            atomic_json(folder / 'running.json', dict(complete=True, ranking=summary['ranking']))
        return summary


def promote(folder, binary, ranked):
    if not ranked:
        return 'screen_failed'
    samples = read(folder / 'samples.json')
    goal, kit = fixtures.verify_kit()
    reservation = STATE / 'holdout-lock.json'
    for arm in ranked:
        p, n = ARMS[arm]
        sample = samples[str(n)]
        version = fingerprint(dict(arena.provenance(binary, kit), group='B', options=p.options(),
                                   weights=sample['weights']))
        marker = folder / f'formal-{arm}.json'
        if marker.exists():
            status = read(marker)
            if status['version'] != version:
                raise ValueError('Formal version changed')
            if not status['main_ok']:
                continue
        if reservation.exists() and read(reservation) != {'version': version}:
            raise ValueError('Blind set already reserved; no further tuning')
        print('Formal candidate', arm, version, flush=True)
        passed = campaign.campaign(
            binary, pressures=[p.pressure], weight=p.weight, tau=p.tau, size=n,
            expand=False, require_sample=True, initiatives=[p.initiative],
            full_root_depth=p.full_root_depth, natural_clock=p.natural_clock, tension=p.tension,
            root_recheck=p.root_recheck, quiet_checks=p.quiet_checks, practical=p.practical,
            frozen_sample=sample)
        root = STATE / 'arena' / 'B' / version
        main_ok, verified, report = goal.report(root)
        if verified != passed:
            raise ValueError('Candidate verdict mismatch')
        freeze(marker, dict(version=version, main_ok=main_ok, passed=passed, report=report))
        if main_ok:
            if passed:
                from .delivery import package
                package(binary, sample, p, root, report, folder)
            return 'qualified' if passed else 'blind_failed'
    return 'main_failed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--expect-commit', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--promote', action='store_true')
    args = parser.parse_args()
    verify()
    folder = STATE.resolve() / 'diagnostics' / args.name
    if not NAME.fullmatch(args.name) or folder != folder.resolve():
        parser.error('Invalid diagnostic path')
    binary = build()
    if binary.parent.name != args.expect_commit or subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise ValueError('Require clean, pinned checkout')
    locked = (STATE / 'holdout-lock.json').exists()
    if locked and not args.replay and not (args.promote and (folder / 'verified.json').is_file()):
        raise ValueError('No new experiments after blind reservation')
    if not args.replay and not locked:
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(STATE / 'screen.json', dict(name=args.name, commit=args.expect_commit))
        run(folder, binary)
    summary = run(folder, binary, replay=True)
    print('Verified ranking:', summary['ranking'], flush=True)
    if not args.replay:
        freeze(folder / 'verified.json', dict(summary=fingerprint(summary)))
    if args.promote:
        verdict = promote(folder, binary, summary['ranking'])
        freeze(folder / 'verdict.json', dict(verdict=verdict, ranking=summary['ranking']))
        print('Final:', verdict, flush=True)
        if verdict != 'qualified':
            raise SystemExit(1)


if __name__ == '__main__':
    main()
