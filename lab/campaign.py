"""Bounded serial campaign: verify -> train -> paired play, with optional export slices."""
import argparse
from contextlib import closing
from itertools import product
import json
import sqlite3
import subprocess
import sys

from . import arena, audit, collect
from .match import Policy
from .paths import STATE, ROOT, build, digest
from .state import atomic_json, fingerprint, freeze


def corpus():
    path = STATE / 'corpus.sqlite3'
    if not path.exists():
        return 0, True
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        return db.execute('SELECT count(*) FROM games').fetchone()[0], collect.next_task(db) is not None


def worker(name, *args):
    # Do not keep numpy or any of the arena children around during another stage.
    subprocess.run([sys.executable, '-Bu', '-m', 'lab.' + name, *map(str, args)], check=True, cwd=ROOT)


def train(size):
    worker('train', '--size', size)
    model = arena.checked_model()
    report = json.loads((model.parent / 'metrics.json').read_text())
    if sum(report['counts'].values()) != size:
        raise ValueError('Unexpected model size')
    return model


def experiment(binary, model, policies, expand, progress):
    # Give the main set priority. Do not open the blind set during a partial run.
    target = 1 if expand else None
    while True:
        progress('matches', target=target, pressure=policies[0].pressure, initiative=policies[0].initiative,
                 full_root_depth=policies[0].full_root_depth, natural_clock=policies[0].natural_clock,
                 tension=policies[0].tension, root_recheck=policies[0].root_recheck,
                 quiet_checks=policies[0].quiet_checks, practical=policies[0].practical)
        reports = arena.matches(binary, policies, model, limit=target)
        b = next(r for r in reports if r['group'] == 'B')
        progress('results', reports=reports)
        if target is None or b['stop']:
            return b
        if b['main_ok']:
            # Frozen B goes directly into blind testing. Only run holdout once.
            target = None
            continue
        unfinished = [sum(r['counts']['main'].values()) for r in reports if not r['stop']]
        if not unfinished or min(unfinished) >= 100:
            return b
        target = min(100, min(unfinished) + 1)
        if corpus()[1]:
            progress('export_slice', next_pair=target)
            collect.collect(binary, limit=0, max_requests=10)
        else:
            target = None


def scan(pressures, initiatives, weight, tau, full_root_depth=0, natural_clock=0, tension=0,
         root_recheck=0, quiet_checks=0, practical=0):
    if (not initiatives or not pressures or len(set(initiatives)) != len(initiatives)
            or len(set(pressures)) != len(pressures) or min(len(pressures), len(initiatives)) != 1):
        raise ValueError('Require unique levels and vary only one of --pressures or --initiatives')
    return [[Policy(g, p, weight, tau=tau, initiative=i, full_root_depth=full_root_depth,
                    natural_clock=natural_clock, tension=tension, root_recheck=root_recheck,
                    quiet_checks=quiet_checks, practical=practical) for g in 'BA']
            for p, i in product(pressures, initiatives)]


def campaign(binary, pressures, weight, tau, size, expand, require_sample, initiatives=(0,),
             full_root_depth=0, natural_clock=0, tension=0, root_recheck=0, quiet_checks=0,
             practical=0, frozen_sample=None):
    rounds = scan(pressures, initiatives, weight, tau, full_root_depth, natural_clock, tension,
                  root_recheck, quiet_checks, practical)
    plan = dict(commit=binary.parent.name, binary=digest(binary), pressures=list(pressures),
                initiatives=list(initiatives), full_root_depth=full_root_depth, natural_clock=natural_clock,
                tension=tension, root_recheck=root_recheck, quiet_checks=quiet_checks,
                weight=weight, tau=tau, size=size, expand=expand, practical=practical)
    if frozen_sample is not None:
        plan['sample'] = fingerprint(frozen_sample)
    folder = STATE / 'campaigns' / fingerprint(plan)
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / 'plan.json', plan)
    state = dict(plan=plan, history=[])

    def progress(stage, **details):
        state.update(stage=stage, details=details)
        atomic_json(STATE / 'campaign.json', state)
        print('Campaign:', stage, details, flush=True)

    if corpus()[0] < size:
        if require_sample:
            raise SystemExit('Sample not complete; no second collector started')
        progress('collect')
        if collect.collect(binary, limit=size) < size:
            raise SystemExit('Catalogue exhausted before target')
    ready = folder / 'sample.json'
    if frozen_sample is not None:
        record = frozen_sample
        model = arena.checked_model(STATE / 'models' / record['signature'] / 'policy.lab')
        if (digest(model) != record['weights'] or record['audit']['binary'] != plan['binary']
                or sum(record['audit']['games'].values()) != size):
            raise ValueError('Frozen screen sample mismatch')
        freeze(ready, record)
    elif ready.exists():
        record = json.loads(ready.read_text())
        model = arena.checked_model(STATE / 'models' / record['signature'] / 'policy.lab')
        if digest(model) != record['weights']:
            raise ValueError('Frozen model changed')
    else:
        progress('audit')
        data = audit.snapshot(binary, size)
        progress('train')
        model = train(size)
        record = dict(signature=model.parent.name, weights=digest(model), audit=data)
        freeze(ready, record)
    state['sample'] = record
    for policies in rounds:
        # All settings are declared in advance; never use blind results to choose another one.
        b = policies[0]
        marker = folder / f'pressure-{b.pressure}-initiative-{b.initiative}.json'
        if marker.is_file():
            report = json.loads(marker.read_text())
        else:
            report = experiment(binary, model, policies, expand, progress)
            freeze(marker, report)
        state['history'].append(dict(report, pressure=b.pressure, initiative=b.initiative))
        if report['main_ok']:
            if report['passed']:
                progress('replay')
                replay = arena.matches(binary, [policies[0]], model, replay=True)[0]
                if replay != report or not replay['passed'] or replay['group'] != 'B':
                    raise ValueError('Frozen verification mismatch')
                freeze(folder / 'qualified.json', dict(sample=record, trial=report, plan=plan))
            break
    verdict = 'qualified' if report['passed'] else 'blind_failed' if report['main_ok'] else 'main_failed'
    state['verdict'] = verdict
    if expand and corpus()[1]:
        progress('export')
        collect.collect(binary, limit=0)
    progress('finished', verdict=verdict)
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--practical', type=int, choices=range(4), default=0)
    parser.add_argument('--pressures', type=int, nargs='+', default=[24, 48, 12])
    parser.add_argument('--initiatives', type=int, nargs='+', choices=(0, 1, 2), default=[0],
                        help='one level, or a predeclared scan with one fixed pressure')
    parser.add_argument('--full-root-depth', type=int, choices=(0, 1), default=0,
                        help='keep the requested root depth on all final-iteration aspiration retries')
    parser.add_argument('--natural-clock', type=int, choices=(0, 1), default=0,
                        help='predict the fixed referee natural-draw clock inside the trial search')
    parser.add_argument('--tension', type=int, choices=(0, 1), default=0,
                        help='prefer retaining attacking material in balanced positions')
    parser.add_argument('--root-recheck', type=int, choices=(0, 1), default=0,
                        help='verify close reduced root fail-lows; requires --full-root-depth 1')
    parser.add_argument('--quiet-checks', type=int, choices=(0, 1), default=0,
                        help='search non-capturing checks at the regular search horizon')
    parser.add_argument('--weight', type=int, default=100)
    parser.add_argument('--tau', type=int, default=8)
    parser.add_argument('--size', type=int, default=1000)
    parser.add_argument('--expand', action='store_true', help='also export the catalogue in serial stages')
    parser.add_argument('--require-sample', action='store_true', help='do not start a new sample collection')
    parser.add_argument('--expect-commit')
    args = parser.parse_args()
    if args.size < 1000:
        parser.error('Need >= 1000 games')
    try:
        scan(args.pressures, args.initiatives, args.weight, args.tau, args.full_root_depth,
             args.natural_clock, args.tension, args.root_recheck, args.quiet_checks, args.practical)
    except ValueError as error:
        parser.error(str(error))
    binary = build()
    if args.expect_commit and args.expect_commit != binary.parent.name:
        parser.error('Checkout changed after scheduling')
    if not campaign(binary, args.pressures, args.weight, args.tau, args.size, args.expand,
                    args.require_sample, args.initiatives, args.full_root_depth, args.natural_clock,
                    args.tension, args.root_recheck, args.quiet_checks, args.practical):
        raise SystemExit(1)
