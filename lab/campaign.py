"""Bounded serial campaign: verify -> train -> paired play, with optional export slices."""
import argparse
from contextlib import closing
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
        progress('matches', target=target, pressure=policies[0].pressure)
        reports = arena.matches(binary, policies, model, limit=target)
        b = next(r for r in reports if r['group'] == 'B')
        progress('results', reports=reports)
        if target is None:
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


def campaign(binary, pressures, weight, tau, size, expand, require_sample):
    plan = dict(commit=binary.parent.name, binary=digest(binary), pressures=pressures,
                weight=weight, tau=tau, size=size, expand=expand)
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
    if ready.exists():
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
    for pressure in pressures:
        # All settings are declared in advance; never use blind results to choose another one.
        policies = [Policy(g, pressure, weight, tau=tau) for g in 'BA']
        marker = folder / f'pressure-{pressure}.json'
        if marker.is_file():
            report = json.loads(marker.read_text())
        else:
            report = experiment(binary, model, policies, expand, progress)
            freeze(marker, report)
        state['history'].append(report)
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
    parser.add_argument('--pressures', type=int, nargs='+', default=[24, 48, 12])
    parser.add_argument('--weight', type=int, default=100)
    parser.add_argument('--tau', type=int, default=8)
    parser.add_argument('--size', type=int, default=1000)
    parser.add_argument('--expand', action='store_true', help='also export the catalogue in serial stages')
    parser.add_argument('--require-sample', action='store_true', help='do not start a new sample collection')
    parser.add_argument('--expect-commit')
    args = parser.parse_args()
    if args.size < 1000 or len(set(args.pressures)) != len(args.pressures):
        parser.error('Need >= 1000 games and unique pressures')
    for p in args.pressures:
        Policy('B', p, args.weight, tau=args.tau)
    binary = build()
    if args.expect_commit and args.expect_commit != binary.parent.name:
        parser.error('Checkout changed after scheduling')
    if not campaign(binary, args.pressures, args.weight, args.tau, args.size, args.expand, args.require_sample):
        raise SystemExit(1)
