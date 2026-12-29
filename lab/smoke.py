"""Run against the actual Actions artifact, without any private data."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import numpy as np
from .uci import (Engine, ICCS, check_natural_clock, check_quiet_checks, check_root_depth,
                  check_root_lmr, check_root_recheck, check_tension, parse_search, search)
from . import model


def check_clock(engine):
    def fen_search(board, halfmoves, moves=(), only=None, turn='w'):
        engine.send('ucinewgame')
        engine.send(f'position fen {board} {turn} - - {halfmoves} 55'
                    + (' moves ' + ' '.join(moves) if moves else ''))
        engine.send('go depth 1' + (' searchmoves ' + only if only else ''))
        return parse_search(engine.until('bestmove'), 1, 1)

    def score(line):
        pv, = line['pv']
        return ('mate', pv['mate']) if 'mate' in pv else ('cp', pv['cp'])

    engine.configure(LabPolicyWeight=0, MultiPV=1, LabNaturalClock=0)
    rook = '4k4/9/9/9/9/9/4P4/9/9/R3K4'
    off = fen_search(rook, 99, only='a0a1')
    assert check_natural_clock(off, 0) == dict(enabled=0, count=99, other=99)
    assert score(off)[1] > 1, off

    engine.configure(LabNaturalClock=1)
    below = fen_search(rook, 98, only='a0a1')
    assert score(below)[1] > 1, below
    boundary = fen_search(rook, 99, only='a0a1')
    assert check_natural_clock(boundary, 1) == dict(enabled=1, count=99, other=99)
    assert score(boundary)[0] == 'cp' and abs(score(boundary)[1]) <= 1, boundary

    capture = '4k4/9/9/9/9/9/4P4/9/p8/R3K4'
    captures_at_limit = fen_search(capture, 99, only='a0a1')
    assert score(captures_at_limit)[1] > 1, captures_at_limit
    reset = fen_search(capture, 99, moves=['a0a1'])
    assert check_natural_clock(reset, 1) == dict(enabled=1, count=0, other=0)

    for board, move in [('4k4/R1R6/9/9/9/9/4P4/9/9/4K4', 'a8a9'),  # Checkmate
                        ('3k5/9/4R4/9/9/9/9/9/9/4K4', 'e7e8')]:  # Stalemate
        terminal = fen_search(board, 99, only=move)
        assert score(terminal) == ('mate', 1), terminal

    # Synthetic history: verify the tenth check boundary independently on both sides.
    checks = '4k4/R8/9/9/9/9/4P4/9/9/4K4'
    cycle = ['a8a9', 'e9e8', 'a9a8', 'e8e9']
    for turn in ('w', 'b'):
        for tail, count, other in [(0, 20, 20), (1, 21, 20), (2, 21, 22), (4, 22, 24)]:
            checked = fen_search(checks, 0, moves=cycle * 5 + cycle[:tail], turn=turn)
            assert check_natural_clock(checked, 1) == dict(enabled=1, count=count, other=other)
        checks = '/'.join(reversed(checks.swapcase().split('/')))
        cycle = [''.join(str(9 - int(c)) if c.isdigit() else c for c in m) for m in cycle]
    engine.configure(LabNaturalClock=0)


def check_material_tension(engine):
    rich = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR'
    sparse = '3ak3r/4a4/9/9/9/9/9/9/4A4/R3KA3'
    engine.configure(LabPressure=0, LabPolicyWeight=0, LabNaturalClock=1, MultiPV=1)

    def score(board, side, move, tension, clock=0):
        engine.configure(LabTension=tension)
        engine.send('ucinewgame')
        engine.send(f'position fen {board} {side} - - {clock} 55')
        engine.send(f'go depth 1 searchmoves {move}')
        out = parse_search(engine.until('bestmove'), 1, 1)
        check_tension(out, tension)
        assert out['best'] == move
        return out['pv'][0]['cp']

    for side, develop, rook in [('w', 'b0c2', 'a0a1'), ('b', 'b9c7', 'i9i8')]:
        neutral = score(rich, side, develop, 0)
        active = score(rich, side, develop, 1)
        assert 0 < active - neutral <= 40, (side, neutral, active)
        # Disabled again must reproduce the original score.
        assert score(rich, side, develop, 0) == neutral
        assert score(sparse, side, rook, 0) == score(sparse, side, rook, 1)
        assert abs(score(rich, side, develop, 1, clock=99)) <= 1

    engine.configure(LabTension=0, LabNaturalClock=0, LabPressure=24)


def check_root_verification(engine):
    def at_depth(on, policy):
        engine.configure(LabRootRecheck=on, LabPolicyWeight=policy)
        line = search(engine, [], 17)
        check_root_depth(line, 1)
        check_root_recheck(line, on)
        return line

    def stable(line):
        return dict(line, pv=[{k: v for k, v in pv.items() if k != 't'} for pv in line['pv']])

    engine.configure(LabFullRootDepth=1, LabPressure=48, LabInitiative=2, LabNaturalClock=1, LabTension=1)
    off = at_depth(0, 0)
    assert off['root_lmr']['near'] > 0
    on = at_depth(1, 0)
    report = on['root_recheck']
    assert report['first'] + report['second'] > 0
    styled = at_depth(1, 100)
    assert styled['root_recheck'] == report and styled['trace']['policy'] == '1'
    assert stable(dict(on, best=styled['best'], trace=styled['trace'])) == stable(styled)
    assert stable(at_depth(0, 0)) == stable(off)


def check_horizon_checks(engine):
    # Advancing the flank pawn permits a non-capturing back-rank mate by
    # either rook. Capture-only qsearch misses it at depth 1, not at depth 2.
    board = '4k4/9/9/4p4/9/9/8P/9/r1r6/4K4'
    engine.configure(LabPolicyWeight=0, LabFullRootDepth=1, MultiPV=1)

    def probe(fen, move, enabled, depth, halfmoves=0):
        engine.configure(LabQuietChecks=enabled)
        engine.send('ucinewgame')
        engine.send(f'position fen {fen} - - {halfmoves} 55')
        engine.send(f'go depth {depth} searchmoves {move}')
        line = parse_search(engine.until('bestmove'), depth, 1)
        check_root_depth(line, 1)
        check_quiet_checks(line, enabled)
        return line['pv'][0], line['quiet_checks']

    for side, move, replies in [('w', 'i3i4', {'a1a0', 'c1c0'}),
                                ('b', 'i6i5', {'a8a9', 'c8c9'})]:
        fen = f'{board} {side}'
        off, _ = probe(fen, move, 0, 1)
        assert off['cp'] < 0, off
        deeper, _ = probe(fen, move, 0, 2)
        on, trace = probe(fen, move, 1, 1)
        assert trace['searched'] > 0 and on['mate'] == deeper['mate'] == -1, (on, deeper, trace)
        assert on['pv'][:1] == [move] and on['pv'][1] in replies, on
        again, _ = probe(fen, move, 0, 1)
        assert {k: v for k, v in off.items() if k != 't'} == {k: v for k, v in again.items() if k != 't'}

        engine.configure(LabNaturalClock=1)
        last, _ = probe(fen, move, 1, 1, halfmoves=98)
        assert last['mate'] == -1, last  # Mate retains precedence at the draw boundary.
        engine.configure(LabNaturalClock=0)
        board = '/'.join(reversed(board.swapcase().split('/')))

    engine.configure(LabQuietChecks=0, LabFullRootDepth=0)


def check_practical(engine):
    from .match import Policy, trace_pick
    from .screen import BASE
    from dataclasses import replace

    def probe(policy, hist):
        engine.configure(**policy.options())
        line = search(engine, hist, 8)
        trace_pick(line, policy)
        return [(v['pv'], v.get('cp'), v.get('mate')) for v in line['pv']]

    for hist in ([], ['b2e2']):
        normal = probe(BASE, hist)
        for mode in (1, 2, 3):
            assert probe(replace(BASE, practical=mode), hist) == normal
        assert probe(BASE, hist) == normal
    engine.configure(**replace(BASE, practical=3).options())
    engine.send('ucinewgame')
    engine.send('position fen r2ak4/4a4/9/9/9/9/9/9/4A4/R3KA3 w - - 0 55')
    engine.send('go depth 10')
    line = parse_search(engine.until('bestmove'), 10, 2)
    trace_pick(line, replace(BASE, practical=3))
    assert line['practical']['restored'] > 0, line
    engine.configure(**Policy('B').options())


def check_search_ablations(engine):
    from .uci import check_plan
    from .match import trace_pick
    from .screen import BASE

    check = 'fen rnbakabnr/9/7c1/p1p1p1p1p/9/4c4/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1'

    def probe(mask, depth=17, width=2, position='startpos', only='', *, contact=False):
        options = BASE.options()
        if width == 1:
            options['LabPolicyWeight'] = 0
        if 'LabOpenContact' in engine.options:
            options['LabOpenContact'] = 'true' if contact else 'false'
        engine.configure(LabFocus=mask, MultiPV=width, **options)
        engine.send('ucinewgame')
        engine.send('position ' + position)
        engine.send(f'go depth {depth}' + (' searchmoves ' + only if only else ''))
        result = parse_search(engine.until('bestmove'), depth, width)
        check_plan(result, 48, mask, open_contact=contact, in_check=position == check)
        if width == 1:
            assert not result['trace']
            check_root_depth(result, 1)
        else:
            trace_pick(result, BASE)
        return result

    def stable(line):
        return dict(line, pv=[{k: v for k, v in item.items() if k != 't'} for item in line['pv']])

    baseline = probe(0)
    active = probe(32)
    assert active['rival']['tested'] > 0, active
    assert stable(active) == stable(probe(32))
    assert baseline['pv'][0]['n'] != active['pv'][0]['n']
    # Even if only two legal moves survive a wider request it is not a
    # two-line search. With exactly two allowed moves no promotion is possible.
    restricted = 'b0c2 h0g2'
    sparse = 'fen r2ak4/4a4/9/9/9/9/9/9/4A4/R3KA3 w - - 0 55'
    for params in [(7,), (9, 1), (9, 4), (9, 2, check), (9, 2, sparse),
                   (10, 4, 'startpos', restricted), (10, 2, 'startpos', restricted)]:
        off, on = probe(0, *params), probe(32, *params)
        counts = on.pop('rival')
        assert not counts['tested']
        if len(params) == 4:
            assert {v['pv'][0] for v in on['pv']} == set(restricted.split())
        if len(params) != 4 or params[1] != 2:
            assert not counts['eligible']
        on['plan']['focus'] = 0
        assert stable(off) == stable(on), params
    assert stable(baseline) == stable(probe(0))

    # Two horses can move to e4, attacking both rooks on d6/f6. Exercise
    # both orientations and the full opening, without any real game input.
    board = '4k4/4a4/9/3r1r3/9/9/2N1P1N2/9/9/R2AK3R'
    flip = '/'.join(reversed(board.swapcase().split('/')))
    restored = changed = 0
    for pos in ('startpos', f'fen {board} w - - 0 15', f'fen {flip} b - - 0 15'):
        off = probe(0, 17, 2, pos)
        on = probe(128, 17, 2, pos)
        assert stable(on) == stable(probe(128, 17, 2, pos))
        assert stable(off) == stable(probe(0, 17, 2, pos))
        counts = on.pop('threat')
        restored += counts['restored']
        changed += on['pv'][0]['n'] != off['pv'][0]['n']
        on['plan']['focus'] = 0
        if not counts['restored']:
            assert stable(on) == stable(off)
    assert restored and changed, (restored, changed)
    for params in [(4,), (8, 1), (8, 4), (9, 2, check), (9, 2, sparse), (9, 2, 'startpos', 'b0c2')]:
        off, on = probe(0, *params), probe(128, *params)
        assert on.pop('threat') == dict(eligible=0, restored=0, forks=0)
        on['plan']['focus'] = 0
        assert stable(off) == stable(on), params

    if 'LabOpenContact' in engine.options:
        # a0 rook behind a2; b2 cannon is a screen for b0 cannon.
        board = '4k4/4a4/9/nr7/9/9/4P4/RC4N2/9/RC1AK4'
        flip = '/'.join(reversed(board.swapcase().split('/')))
        effects = 0
        for pos in ('startpos', f'fen {board} w - - 0 15', f'fen {flip} b - - 0 15'):
            off = probe(0, 17, 2, pos)
            on = probe(0, 17, 2, pos, contact=True)
            assert stable(on) == stable(probe(0, 17, 2, pos, contact=True))
            assert stable(off) == stable(probe(0, 17, 2, pos))
            counts = on.pop('contact')
            if not counts['restored']:
                assert stable(on) == stable(off), pos
            effects += bool(counts['restored'] and stable(on) != stable(off))
        assert effects, 'no visible open-contact search change'
        for mask, params in [(0, (4,)), (0, (8, 1)), (0, (8, 4)), (0, (9, 2, check)),
                             (0, (9, 2, sparse)), (0, (9, 2, 'startpos', 'b0c2')), (128, (9,))]:
            off = probe(mask, *params)
            on = probe(mask, *params, contact=True)
            assert on.pop('contact') == dict(eligible=0, restored=0), params
            assert stable(off) == stable(on), params

    # Test the late gate with synthetic FEN only. Identical geometry at
    # different move numbers, clocks, colors and requested widths.
    board = 'rn1ak4/4a4/9/p1p1p1p1p/9/9/P1P1P1P1P/9/4A4/4KA1NR'
    flip = '/'.join(reversed(board.swapcase().split('/')))
    hits = 0
    for side, layout, ply in [('w', board, 160), ('b', flip, 161)]:
        pos = f'fen {layout} {side} - - 24 81'
        off = probe(0, 12, 2, pos)
        on = probe(256, 12, 2, pos)
        counts = on['reserve']
        assert (counts['active'], counts['ply'], counts['majors']) == (1, ply, 4)
        hits += counts['hits']
        # No option or ucinewgame between the two calls.
        engine.send('position ' + pos)
        engine.send('go depth 12')
        assert stable(on) == stable(parse_search(engine.until('bestmove'), 12, 2))
        assert stable(off) == stable(probe(0, 12, 2, pos))
    assert hits > 0
    lone = probe(256, 8, 2, f'fen {board} w - - 24 81', 'g3g4')
    assert len(lone['pv']) == 1 and not lone['reserve']['active']
    rich = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR'
    for width, pos in [(2, f'fen {flip} b - - 24 80'), (2, f'fen {board} w - - 23 81'),
                       (2, f'fen {rich} w - - 24 81'), (1, f'fen {board} w - - 24 81'),
                       (4, f'fen {board} w - - 24 81')]:
        off, on = probe(0, 8, width, pos), probe(256, 8, width, pos)
        counts = on.pop('reserve')
        assert counts['active'] == counts['hits'] == counts['units'] == 0
        on['plan']['focus'] = 0
        assert stable(on) == stable(off)
    # Check both colors and repeated bare go at a saturated root. One-sided
    # material depletion, restricted lists and wider searches must be inert.
    for side in ('w', 'b'):
        pos = f'fen {rich} {side} - - 0 7'
        off, on = probe(0, 12, 2, pos), probe(512, 12, 2, pos)
        counts = on['trade']
        assert counts['red'] == counts['black'] == 5596
        assert counts['active'] and counts['saturated'] and counts['units'], counts
        assert off['pv'][0]['n'] != on['pv'][0]['n']
        engine.send('position ' + pos)
        engine.send('go depth 12')
        assert stable(on) == stable(parse_search(engine.until('bestmove'), 12, 2))
        assert stable(off) == stable(probe(0, 12, 2, pos))
    depleted = 'fen 1nbakabn1/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 7'
    for params in [(8, 1), (8, 4), (8, 2, 'startpos', 'b0c2'), (8, 2, depleted), (8, 2, sparse)]:
        off, on = probe(0, *params), probe(512, *params)
        counts = on.pop('trade')
        assert counts['active'] == counts['hits'] == counts['units'] == 0
        on['plan']['focus'] = 0
        assert stable(on) == stable(off), params

    # A palace breach is a change relative to an intact root. Verify both
    # colors, independent repeated searches and the exact inactive boundaries.
    hits = changed = 0
    for side in ('w', 'b'):
        pos = f'fen {rich} {side} - - 0 7'
        off, on = probe(0, 14, 2, pos), probe(1024, 14, 2, pos)
        counts = on['breach']
        assert (counts['red'], counts['black'], counts['attackers'], counts['majors']) == (4, 4, 6, 12)
        assert counts['active']
        hits += counts['hits']
        changed += off['pv'][0]['n'] != on['pv'][0]['n']
        engine.send('position ' + pos)
        engine.send('go depth 14')
        assert stable(on) == stable(parse_search(engine.until('bestmove'), 14, 2))
        assert stable(off) == stable(probe(0, 14, 2, pos))
    assert hits and changed, (hits, changed)
    damaged = 'fen rn1akabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 7'
    two = 'fen rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/9/9/R1BAKAB1R w - - 0 7'
    four = 'fen r1bakab2/9/9/p1p1p1p1p/9/9/P1P1P1P1P/9/9/RNBAKAB1R w - - 0 7'
    for params in [(8, 1), (8, 4), (8, 2, 'startpos', 'b0c2'), (8, 2, damaged), (8, 2, two), (8, 2, four)]:
        off, on = probe(0, *params), probe(1024, *params)
        counts = on.pop('breach')
        assert counts['active'] == counts['hits'] == counts['units'] == 0
        on['plan']['focus'] = 0
        assert stable(on) == stable(off), params

    for params in [(7,), (8, 1), (8, 4), (8, 2, sparse), (8, 2, 'startpos', 'b0c2'),
                   (8, 4, 'startpos', restricted)]:
        off, on = probe(0, *params), probe(2048, *params)
        data = on.pop('maneuver')
        assert data['first'] == data['second'] == -1 and not data['switched']
        on['plan']['focus'] = 0
        assert stable(off) == stable(on)

    # Synthetic pawn contact. Independently play both previous prefixes on a
    # copy, including captures on squares vacated or occupied by the first move.
    switched = False
    for file in 'cegai':
        contact = f'{file}3{file}4 {file}6{file}5'
        for extra in ['', ' b0c2', ' h2e2', ' h0g2 b9c7', ' b2e2 h9g7']:
            pos = 'startpos moves ' + contact + extra
            for depth in (8, 9, 10, 11, 12):
                on = probe(2048, depth, 2, pos)
                data = on['maneuver']
                if data['first'] != -1:
                    for field, prior in zip(('first', 'second'), data['prior'], strict=True):
                        b = model.initial()
                        for m in (contact + extra).split():
                            model.advance(b, m)
                        before = len(b)
                        for m in prior['pv']:
                            model.advance(b, m)
                        assert data[field] == int(len(b) < before)
                if data['switched']:
                    off = probe(0, depth, 2, pos)
                    assert stable(on) == stable(probe(2048, depth, 2, pos))
                    assert on['pv'][0]['n'] != off['pv'][0]['n']
                    switched = True
                    break
            if switched:
                break
        if switched:
            break
    assert switched, 'No synthetic maneuver swap'
    engine.configure(LabFocus=0)


def check_agreement(engine):
    from .uci import check_plan
    from .match import trace_pick
    from .screen import BASE

    def run(hist, depth, width, mask):
        engine.configure(LabFocus=mask, **BASE.options())
        result = search(engine, hist, depth, width)
        check_plan(result, 48, mask)
        trace_pick(result, BASE)
        for pv in result['pv']:
            pv.pop('t')
        return result

    seen = set()
    for hist in ([], ['b2e2'], ['h0g2', 'h9g7'], ['e3e4', 'e6e5']):
        for depth, width in [(i, 2) for i in range(4, 13)] + [(17, 2), (8, 4)]:
            old = run(hist, depth, width, 0)
            on = run(hist, depth, width, 64)
            data = on.pop('agreement')
            on.pop('previous')
            on['plan']['focus'] = 0
            assert data['base'] == int(old['trace']['eligible']) and data['limit'] == 6
            if data['base'] and width == 2:
                seen.add(data['blocked'])
            if data['blocked']:
                assert width == 2 and on['best'] == on['pv'][0]['pv'][0]
                # The old draw alone may differ, not nodes, scores or logits.
                old['best'] = old['pv'][0]['pv'][0]
                old['trace'].update(eligible='0', pick='0', p2=on['trace']['p2'])
            assert old == on, (depth, width, hist, old, on)
    assert seen == {0, 1}, seen
    engine.configure(LabFocus=0)


def check(binary, net, requirement=None):
    if requirement not in (None, '--require-open-contact'):
        raise ValueError('Unknown smoke requirement')
    with Engine(binary, net) as engine:
        if requirement:
            assert 'LabOpenContact' in engine.options, 'missing experimental UCI option'
        masks = engine.replay(['b2e2', 'b9c7'])
        assert len(masks[0]) == 44 * 4 and 'b2e2' in masks[0]
        try:
            engine.replay(['a0a9'])
        except ValueError as e:
            assert str(e) == 'illegal'
        else:
            raise AssertionError('Illegal move accepted')
        engine.send('position startpos')
        engine.send('go depth 4')
        move = list(engine.until('bestmove'))[-1].split()[1]
        assert ICCS.fullmatch(move) and move in masks[0]
        check_clock(engine)
        check_material_tension(engine)
        check_horizon_checks(engine)
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / 'synthetic.lab'
            weights = model.init(166)
            model.export(f, weights)
            info = engine.configure(LabPolicyFile=f, LabPolicyWeight=100, LabSeed=166, LabPressure=24)
            assert 'info string LabPolicy ready' in info
            board = model.initial()
            for hist in ([], ['b2e2']):
                black = bool(hist)
                if black:
                    model.advance(board, hist[0])
                x = np.zeros((1, 1260), 'f')
                x[0, model.features(board, black)] = 1
                logits = model.forward(weights, x)[-1][0]
                out = search(engine, hist, 5)
                check_root_depth(out, 0)
                trace = out['trace']
                assert trace['policy'] == '1' and trace['majors'] == '12'
                assert out['best'] == out['pv'][int(trace['pick'])]['pv'][0]
                for index, key, val in [(0, 'i', 'a'), (1, 'j', 'b')]:
                    action = model.label(out['pv'][index]['pv'][0], black)
                    assert int(trace[key]) == action, (trace, action)
                    assert math.isclose(float(trace[val]), float(logits[action]), abs_tol=2e-5, rel_tol=1e-5)
                other = search(engine, hist, 5)
                assert trace == other['trace'] and out['best'] == other['best']
            # A rook and two guards per side: still run inference, never sample.
            for side in ('w', 'b'):
                engine.send(f'position fen r2ak4/4a4/9/9/9/9/9/9/4A4/R3KA3 {side} - - 0 55')
                engine.send('go depth 5')
                out = parse_search(engine.until('bestmove'), 5, 2)
                trace = out['trace']
                assert trace['policy'] == '1' and trace['majors'] == '2'
                assert trace['eligible'] == trace['pick'] == '0' and float(trace['p2']) == 0
                assert out['best'] == out['pv'][0]['pv'][0]
            for initiative in (0, 1, 2):
                engine.configure(LabInitiative=initiative, LabPolicyWeight=100)
                styled = search(engine, [], 7)
                engine.configure(LabPolicyWeight=0)
                control = search(engine, [], 7)
                assert control['trace'] is None and styled['trace']['policy'] == '1'
                # Style may choose a different move, but must not alter scores.
                for x, y in zip(styled['pv'], control['pv'], strict=True):
                    assert x['pv'] == y['pv'] and x.get('cp') == y.get('cp')
            engine.configure(LabInitiative=0, LabFullRootDepth=1, LabPolicyWeight=100)
            styled = search(engine, [], 7)
            engine.configure(LabPolicyWeight=0)
            control = search(engine, [], 7)
            check_root_depth(styled, 1)
            check_root_depth(control, 1)
            assert check_root_lmr(styled) == check_root_lmr(control)
            assert styled['trace']['policy'] == '1' and control['trace'] is None
            assert styled['root_depth'] == control['root_depth']
            assert [(v['pv'], v.get('cp'), v.get('mate')) for v in styled['pv']] == [
                (v['pv'], v.get('cp'), v.get('mate')) for v in control['pv']]
            check_root_verification(engine)
            check_practical(engine)
            check_search_ablations(engine)
            check_agreement(engine)
            from .uci import check_plan
            for mask in (0, 1, 2, 4, 7, 8, 16, 31, 63, 0):
                pressure = 72 if mask else 48
                engine.configure(LabFocus=mask, LabPressure=pressure, LabPractical=0, MultiPV=2, LabTension=1)
                probe = search(engine, [], 9)
                check_plan(probe, pressure, mask)
                assert bool(probe['plan']['order_nodes']) == bool(mask & 2)
                if mask == 8:
                    assert probe['opportunity']['ring'] > 0, probe
            engine.configure(LabFocus=16, MultiPV=2)
            for turn in ('w', 'b'):
                board = '3akab2/9/4b4/3P5/9/3R5/9/9/4A4/r2AK4'
                if turn == 'b':
                    board = '/'.join(reversed(board.swapcase().split('/')))
                engine.send('ucinewgame')
                engine.send(f'position fen {board} {turn} - - 0 35')
                engine.send('go depth 7')
                probe = parse_search(engine.until('bestmove'), 7, 2)
                check_plan(probe, 48, 16)
                assert probe['opportunity']['escort'] > 0, probe
            engine.configure(LabFocus=0)
            f.write_bytes(b'invalid')
            try:
                engine.configure(LabPolicyFile=f)
            except RuntimeError as error:
                assert 'ERROR LabPolicyFile' in str(error)
            else:
                raise AssertionError('Bad weights accepted')
        print('UCI, legal masks, dual-side C++/NumPy logits, seeded search, root depth, draw clock, '
              'tension, root recheck, practical, rival ordering, quiet threats, late reserve, matched trades, '
              'PV agreement and horizon checks OK')


if __name__ == '__main__':
    check(*sys.argv[1:])
