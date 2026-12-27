"""Same-position continuations against the fixed opponent, outside official scoring."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import re

from . import arena, fixtures as kit, uci
from .guard import verify
from .match import DEPTH, Policy, play
from .paths import NET, ROOT, STATE, build, digest
from .state import fingerprint, freeze

REF_DEPTH = 14
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')


def cases_from(data, limit):
    if not isinstance(data, list) or not 1 <= len(data) <= 4:
        raise ValueError('Require 1–4 diagnostic cases')
    names = set()
    for row in data:
        if not isinstance(row, dict) or row.keys() != {'id', 'history', 'plies', 'cp'}:
            raise ValueError('Expected id, history, plies and cp')
        name, hist, plies, cp = (row[k] for k in ('id', 'history', 'plies', 'cp'))
        if (not isinstance(name, str) or not NAME.fullmatch(name) or name in names
                or not isinstance(hist, list) or len(hist) >= limit
                or not all(isinstance(move, str) and uci.ICCS.fullmatch(move) for move in hist)
                or not isinstance(plies, list) or not 1 <= len(plies) <= 12
                or any(type(ply) is not int or not 0 <= ply <= len(hist) for ply in plies)
                or plies != sorted(set(plies)) or plies[-1] != len(hist)
                or len({ply % 2 for ply in plies}) != 1
                or not isinstance(cp, list) or len(cp) != 2
                or any(type(value) is not int for value in cp) or cp[0] > cp[1]):
            raise ValueError(f'Invalid diagnostic case: {name}')
        names.add(name)
    return data


def choose_start(case, ask, fixed):
    low, high = case['cp']
    seen = {}
    for ply in case['plies']:
        prefix = case['history'][:ply]
        state = ask(history=prefix)
        if state['terminal'] or state['warned']:
            continue
        pv = fixed(prefix, 1)['pv'][0]
        seen[ply] = pv.get('cp')
        if 'cp' in pv and low <= pv['cp'] <= high:
            return dict(id=case['id'], history=prefix, side='black' if ply % 2 else 'red', cp=pv['cp'])
    raise ValueError(f'No live start in the declared score band: {case["id"]} {seen}')


def checkpoints(goal, game, prefix, fixed):
    hist = game['hist']
    board = {f + str(i): p for i, rank in enumerate(goal.BOARD)
             for f, p in zip('abcdefghi', rank) if p != ' '}
    result, last_capture = [], None
    for ply, move in enumerate(hist):
        # Checkpoints are measured after play and always from the candidate's side.
        if ply >= len(prefix) and (ply - len(prefix)) % 20 == 0:
            pv = fixed(hist[:ply], 1)['pv'][0]
            score = {k: pv[k] for k in ('cp', 'mate') if k in pv}
            result.append(dict(ply=ply, score=score, material=Counter(board.values())))
        if move[2:] in board:
            last_capture = ply + 1
        board[move[2:]] = board.pop(move[:2])
    return dict(samples=result, last_capture_ply=last_capture)


def arms(policy):
    if policy.group != 'B':
        raise ValueError('Diagnostics require a model-enabled baseline')
    return [('model', policy), ('policy_off', replace(policy, group='A')),
            ('tension_flip', replace(policy, tension=1 - policy.tension))]


def persist(path, value, replay):
    if not replay:
        freeze(path, value)
    elif not path.is_file() or json.loads(path.read_text()) != value:
        raise ValueError(f'Diagnostic replay mismatch: {path.name}')


def run(folder, binary, model, policy, replay=False):
    goal, fixtures = kit.verify_kit()
    cases = cases_from(json.loads((folder / 'cases.json').read_text()), goal.PLY_LIMIT)
    variants = arms(policy)
    plan = dict(inputs=arena.provenance(binary, fixtures), script=digest(ROOT / 'lab/continuation.py'),
                model=digest(model), cases=cases, variants={name: p.options() for name, p in variants})
    persist(folder / 'plan.json', plan, replay)
    version = fingerprint(plan)
    with ExitStack() as stack:
        cache = arena.Cache(folder / 'search.sqlite3', replay)
        stack.callback(cache.close)
        ask = stack.enter_context(kit.referee())
        ref = trial = None

        def fixed(history, width):
            def compute():
                nonlocal ref
                if ref is None:
                    ref = stack.enter_context(kit.opponent())
                return ref([history, width])
            return cache.lookup(version + ':reference', history, REF_DEPTH, width, compute)

        starts = [choose_start(case, ask, fixed) for case in cases]
        persist(folder / 'starts.json', starts, replay)
        report = []
        for row in starts:
            print('Start', row['id'], row['side'], len(row['history']), row['cp'], flush=True)
            for name, chosen in variants:
                path = folder / (row['id'] + '.' + name + '.json')
                if path.is_file() and not replay:
                    saved = json.loads(path.read_text())
                    goal.validate(saved['game'], row['side'], row['history'])
                    if (saved['version'], saved['id'], saved['arm']) != (version, row['id'], name):
                        raise ValueError('Foreign diagnostic result')
                else:
                    if not replay:
                        if trial is None:
                            trial = stack.enter_context(uci.Engine(binary, NET))
                            if 'info string LabPolicy ready' not in trial.configure(LabPolicyFile=model):
                                raise ValueError('No policy load acknowledgement')
                        trial.configure(**chosen.options())

                    def candidate(history, width):
                        return cache.lookup(version + ':' + name, history, DEPTH, width,
                                            lambda: uci.search(trial, history, DEPTH, width))

                    def tick(ply):
                        if not replay and (ply - len(row['history'])) % 40 == 0:
                            print('Playing', row['id'], name, 'at ply', ply, flush=True)

                    # Unlike the formal arena, no historical next move is available.
                    game = play([], row['history'], row['side'], fixed, candidate, ask, goal, chosen, tick)
                    saved = dict(id=row['id'], arm=name, version=version, game=game,
                                 progress=checkpoints(goal, game, row['history'], fixed))
                    persist(path, saved, replay)
                game = saved['game']
                inferences = game['policy'].get('inferences', 0)
                if inferences != (game['turns'] if chosen.group == 'B' else 0):
                    raise ValueError('Policy coverage mismatch')
                report.append(dict(case=row['id'], arm=name, result=game['result'], reason=game['reason'],
                                   end=len(game['hist']), turns=game['turns'], alt=game['quiet_alt'],
                                   inferences=inferences, search_ms=game['ms'], progress=saved['progress']))
                print(row['id'], name, game['result'], game['reason'], len(game['hist']),
                      'style', game['quiet_alt'], '/', game['turns'], flush=True)
        persist(folder / 'summary.json', report, replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='existing directory in the diagnostic state root, with cases.json')
    parser.add_argument('--commit', required=True, help='installed Actions build commit')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--replay', action='store_true', help='use the isolated cache read-only')
    arena.arguments(parser)
    args = parser.parse_args()
    verify()
    if not NAME.fullmatch(args.name) or not re.fullmatch(r'[0-9a-f]{40}', args.commit):
        parser.error('invalid name or full commit')
    folder = STATE.resolve() / 'diagnostics' / args.name
    if folder != folder.resolve() or not folder.is_dir():
        parser.error('require an existing non-linked diagnostic directory')
    opts = vars(args).copy()
    for key in ('name', 'model', 'commit', 'replay'):
        del opts[key]
    run(folder, build(args.commit), arena.checked_model(args.model), Policy('B', **opts), args.replay)


if __name__ == '__main__':
    main()
