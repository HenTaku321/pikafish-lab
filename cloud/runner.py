"""Run from the frozen engine checkout for screening, or the pilot checkout for pairing."""
from contextlib import ExitStack, closing
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path.cwd()))
from lab import arena, fixtures, guard, screen, uci
from lab.continuation import checkpoints, persist
from lab.paths import NET, ROOT, STATE, build, digest
from lab.screen import read
from lab.state import atomic_json, fingerprint, freeze

BASE = '34a81505a04cb4eaa33ebe0bf272b349bce67859'
PACKAGES = 'cdd62f29d7ade5175c6e7d1109a225178b8861ebb668b6c30d5c2eea1984d6a2'
PREFIXES = 'e3bf11adc9df90278a6ce25cad9b4b2864380e231fdd55e863f2fe611dab9f0a'
DRIVER = Path(__file__).resolve().parents[1]
SEED = STATE / 'seed'
OUT = STATE / 'diagnostics'
SCREEN = OUT / 'practical-v1'
PILOT = OUT / 'paired-pilot-v1'


def checkout(path):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=path, text=True).strip()
    if git('status', '--porcelain'):
        raise RuntimeError('Dirty checkout')
    return git('rev-parse', 'HEAD')


def inputs():
    # Use the original screen implementation and adapter. Only the package roots move.
    if checkout(ROOT) != BASE or digest(fixtures.PACKAGES) != PACKAGES:
        raise ValueError('Wrong screen runtime')
    plan = read(SEED / 'plan.json')
    model = fixtures.MOBILE / 'lib/src/model/xiangqi'
    paths = [fixtures.MAIN / 'inputs.sha256', fixtures.LIB, fixtures.KIT / 'goal.py',
             fixtures.KIT / 'rules.dart', fixtures.KIT / 'engine.py', model / 'xiangqi_move.dart',
             model / 'online/xiangqi_com_protocol.dart']
    pins = {p.name: digest(p) for p in paths}
    if pins != fixtures.PINNED:
        raise ValueError('Referee inputs changed')
    for line in paths[0].read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if name.startswith('../../lib/') and digest(fixtures.MAIN / name) != expected:
            raise ValueError('Changed rule implementation')
    spec = importlib.util.spec_from_file_location('precise_goal', fixtures.KIT / 'goal.py')
    goal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(goal)
    binary, previous = build(BASE), build(screen.PREVIOUS)
    actual = arena.provenance(binary, dict(pins, dart=digest(fixtures.DART), packages=PACKAGES))
    original = plan['inputs']
    if (actual != dict(original, fixtures=dict(original['fixtures'], packages=PACKAGES))
            or any(digest(ROOT / f'lab/{s}.py') != sha for s, sha in plan['scripts'].items())
            or digest(previous) != plan['previous'] or goal.PLY_LIMIT != 272):
        raise ValueError('Screen environment drift')
    samples, models = screen.prepare(SEED, binary, True)
    version = fingerprint([plan, samples])
    provenance = dict(driver=checkout(DRIVER), actual=actual, source_version=version,
                      starts=digest(SEED / 'starts.json'), source_packages=original['fixtures']['packages'])
    return goal, binary, previous, models, version, provenance


def stable(line):
    # Wall clock is the only non-deterministic field; compare even nodes, logits and full PVs.
    return dict(line, pv=[{k: v for k, v in pv.items() if k != 't'} for pv in line['pv']])


def preflight(config):
    goal, binary, previous, models, version, provenance = config
    batches = read(SEED / 'starts.json')
    cases = [next(r for r in batches[0] if r['kind'] == kind and r['side'] == side)
             for kind in ('ending', 'equal') for side in ('red', 'black')]
    expected = read(SEED / 'reference.json')
    if (list(map(len, batches)) != [16, 16] or len({r['opening'] for b in batches for r in b}) != 32
            or fingerprint(read(SEED / 'prefixes.json')) != PREFIXES):
        raise ValueError('Changed starting positions')
    with fixtures.referee() as ask:
        for row in batches[0] + batches[1]:
            state = ask(history=row['history'])
            if state['terminal'] or state['warned']:
                raise ValueError('Frozen position not live')
        for arm in ('fixed', 'compat:0', 'compat:1', 'B:1', 'B:2'):
            old = arm == 'compat:0'
            with ExitStack() as stack:
                if arm == 'fixed':
                    fixed = stack.enter_context(fixtures.opponent())
                else:
                    engine = stack.enter_context(uci.Engine(previous if old else binary, NET))
                    policy = screen.ARMS[arm[-1]][0] if arm.startswith('B:') else screen.BASE
                    screen.configure(engine, models[1000], policy, old=old)
                for i, row in enumerate(cases):
                    hist = row['history']
                    if arm == 'fixed':
                        line = fixed([hist, 1])
                        if line['pv'][0].get('cp') != row['cp']:
                            raise ValueError('Different fixed score')
                    else:
                        line = uci.search(engine, hist, 17, 2)
                        if not old:
                            screen.trace_pick(line, policy)
                        ask(history=hist, pv=line['pv'], depth=17, multiPv=2, avoidRepetition=True,
                            forcePv1=True, preferAdjudicatedDraw=True)
                    if stable(line) != stable(expected[arm][i]):
                        raise ValueError(f'Cross-runner mismatch: {arm} probe {i+1}')
                print('Verified', arm, len(cases))
    print('Preflight OK: 32 referee starts, 20 exact searches, original and expanded weights')


def verify_or_play(config, stage_limit, audit=False):
    goal, binary, _, models, version, provenance = config
    batches = read(SEED / 'starts.json')
    for name in ('plan.json', 'samples.json', 'starts.json', 'compatibility.json'):
        persist(SCREEN / name, read(SEED / name), audit)
    persist(OUT / 'transport.json', provenance, audit)
    # Verify every existing game by read-only cache replay, even after a partial batch.
    with ExitStack() as stack:
        ask = stack.enter_context(fixtures.referee())
        cache = stack.enter_context(closing(arena.Cache(SCREEN / 'search.sqlite3', audit)))
        engine = ref = None
        def fixed(history, width):
            def compute():
                nonlocal ref
                if ref is None:
                    ref = stack.enter_context(fixtures.opponent())
                return ref([history, width])
            return cache.lookup(version + ':fixed', history, 14, width, compute)

        def candidate(history, width):
            return cache.lookup(version + ':B:' + arm, history, 17, width,
                                lambda: uci.search(engine, history, 17, width))

        active, stages = list(screen.ARMS), []
        pending = set(SCREEN.glob('?-?-??.json'))
        for stage, batch in enumerate(batches, 1):
            if len(active) == 1:
                break
            if stage > stage_limit:
                return None
            reports = {}
            for arm in active:
                policy, size = screen.ARMS[arm]
                games, configured = [], False
                for index, row in enumerate(batch, 1):
                    path = SCREEN / f'{stage}-{arm}-{index:02}.json'
                    cache.replay = audit or path.is_file()
                    if not cache.replay:
                        if pending:
                            raise ValueError('Hole in submitted checkpoint')
                        if not configured:
                            if engine is None:
                                engine = stack.enter_context(uci.Engine(binary, NET))
                            screen.configure(engine, models[size], policy)
                            configured = True
                        atomic_json(SCREEN / 'running.json', dict(stage=stage, arm=arm, game=index))
                    hist = row['history']
                    game = screen.play([], hist, row['side'], fixed, candidate, ask, goal, policy)
                    record = dict(version=version, case=row['id'], arm=arm, stage=stage, index=index,
                                  game=game, progress=checkpoints(goal, game, hist, fixed))
                    persist(path, record, cache.replay)
                    pending.discard(path)
                    info = game['policy']
                    if (info.get('inferences') != game['turns'] or not game['quiet_alt']
                            <= info.get('picked', 0) <= info.get('eligible', 0) <= game['turns']
                            or game['quiet_alt'] != sum(v for k,v in info.items() if k.startswith('gap_'))):
                        raise ValueError('Invalid screen inference accounting')
                    games.append(game)
                    if not cache.replay:
                        print('Screen', path.stem, game['result'], game['reason'])
                if arm == '0':
                    baseline = games
                reports[arm] = screen.score(baseline, games)
                print('Batch', stage, arm, reports[arm]['counts'], 'passed', reports[arm]['passed'])
            persist(SCREEN / f'batch-{stage}.json', reports, audit)
            stages.append(reports)
            active = ['0'] + [k for k in active if reports[k]['passed']]
        if pending:
            raise ValueError('Unexpected screen results')
    summary = dict(version=version, batches=stages, ranking=screen.ranking(stages))
    persist(SCREEN / 'summary.json', summary, audit)
    return summary


def finish(config, stage):
    summary = verify_or_play(config, stage)
    if summary is None:
        print('First batch sealed, further screening required')
        return
    verify_or_play(config, 2, audit=True)
    freeze(SCREEN / 'verified.json', dict(summary=fingerprint(summary)))
    ranking = summary['ranking']
    atomic_json(SCREEN / 'running.json', dict(complete=True, ranking=ranking))
    if not ranking:
        freeze(SCREEN / 'verdict.json', dict(verdict='screen_failed', ranking=[]))
    print('Verified ranking:', ranking, 'local qualification required' if ranking else 'screen_failed')


def paired(cg):
    from lab import paired_pilot as pilot
    summary = read(SCREEN / 'summary.json')
    if read(SCREEN / 'verified.json') != dict(summary=fingerprint(summary)):
        raise ValueError('Unverified screening')
    if summary['ranking']:
        print('Await local qualification. No cloud promotion or blind play.')
        return
    pilot.ready(STATE)
    commit = checkout(DRIVER)
    if read(OUT / 'transport.json')['driver'] != commit:
        raise ValueError('Driver changed')
    rows = read(SEED / 'prefixes.json')
    if fingerprint(rows) != PREFIXES or digest(fixtures.PACKAGES) != PACKAGES:
        raise ValueError('Pilot inputs changed')
    config = pilot.inputs(commit, frozen_prefixes=rows)
    PILOT.mkdir(exist_ok=True)
    if not (PILOT / 'summary.json').exists():
        pilot.run(PILOT, config, False, cg)
    result, markdown = pilot.run(PILOT, config, True)
    report = PILOT / 'report.md'
    if not report.exists():
        pilot.atomic_text(report, markdown)
    if report.read_text() != markdown:
        raise ValueError('Pilot report drift')
    freeze(PILOT / 'verified.json', dict(summary=fingerprint(result), report=digest(report)))
    print(markdown)


def main(mode):
    cg = guard.verify()
    if (os.environ.get('GITHUB_ACTIONS') != 'true' or checkout(DRIVER) != os.environ['GITHUB_SHA']
            or (STATE / 'STOP').exists() or guard.available() < 3 * guard.GIB
            or shutil.disk_usage(STATE).free < 2 * guard.GIB):
        raise RuntimeError('Expected isolated, pinned Actions runner')
    if mode == 'paired':
        paired(cg)
    elif mode in ('preflight', 'batch1', 'batch2'):
        config = inputs()
        if mode != 'batch2':
            preflight(config)
        if mode != 'preflight':
            finish(config, int(mode[-1]))
    else:
        raise ValueError('Invalid operation')


if __name__ == '__main__':
    main(sys.argv[1])
