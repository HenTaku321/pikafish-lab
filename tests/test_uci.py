import unittest
from lab.uci import (check_natural_clock, check_plan, check_quiet_checks, check_root_depth, check_root_lmr,
                     check_root_recheck, check_tension, parse_search)


class UciTests(unittest.TestCase):
    def test_maneuver_precedes_last_search_and_uses_completed_previous_pair(self):
        prior = ['info depth 16 multipv 1 score cp 39 nodes 84 pv b2b9 a9b9',
                 'info depth 16 multipv 2 score cp 33 nodes 84 pv b0c2 b9c7']
        msg = 'info string lab-maneuver majors=9 first=1 second=0 switched=1'
        lines = ['info depth 17 multipv 1 score cp 45 pv h0g2',
                 'info depth 16 multipv 2 score cp 0 pv h2e2 h9g7',
                 'info depth 17 multipv 2 score cp 40 pv b0c2',
                 'info string lab policy=1 majors=9',
                 'info string lab-plan pressure=48 focus=2048 defenses=0 order_nodes=0 progress=0',
                 'info string lab-root-depth target=17 min=17 lines=2 attempts=2 full=1',
                 'bestmove h0g2']
        on = parse_search([*prior, msg, *lines], 17, 2)
        check_plan(on, 48, 2048)
        data = on['maneuver']
        self.assertEqual(data['prior'][1], dict(cp=33, pv=['b0c2', 'b9c7']))
        for bad in [prior + [msg, msg], prior + [msg + ' first=1'], prior + [msg[:-1]+'x'],
                    prior + [lines[0], msg], prior + ['info depth 17 currmove b2b9', msg],
                    prior + [lines[0].replace(' pv ', ' lowerbound pv '), msg]]:
            with self.assertRaisesRegex(ValueError, 'maneuver'):
                parse_search([*bad, *lines], 17, 2)
        for bad in [parse_search([*prior, *lines], 17, 2), dict(on, multi=4), dict(on, dep=7),
                    dict(on, root_depth={'full': 0}), dict(on, trace={'majors':'8'}),
                    *(dict(on, maneuver=dict(data, **change)) for change in
                      [dict(switched=True), dict(switched=0), dict(first=0), dict(second=1),
                       dict(first=-1), dict(majors=8), dict(prior=[]), dict(prior=[data['prior'][0]] * 2)])]:
            with self.assertRaisesRegex(ValueError, 'maneuver'):
                check_plan(bad, 48, 2048)
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            check_plan(dict(on, plan=dict(on['plan'], focus=0)), 48, 0)
        for first, second, active in [(-15, -21, True), (-16, -20, False), (40, 39, False),
                                      (7, 0, False), (0, 0, True), (None, 30, False), (3, None, False)]:
            pair = [dict(r, cp=cp) for r, cp in zip(data['prior'], (first, second))]
            for x, y in ([(0,0), (0,1), (1,0), (1,1)] if active else [(-1, -1)]):
                record = dict(data, prior=pair, first=x, second=y, switched=int((x,y) == (1,0)))
                check_plan(dict(on, maneuver=record), 48, 2048)
        for seq in (prior[:1], [prior[0], prior[1].replace('pv ', 'upperbound pv ')],
                    [prior[0], prior[1].replace('b9c7', 'x9x7')]):
            with self.assertRaisesRegex(ValueError, 'maneuver'):
                check_plan(parse_search([*seq, msg, *lines], 17, 2), 48, 2048)

    def test_breach_requires_intact_palaces_and_sufficient_attackers(self):
        msg = 'info string lab-breach red=4 black=4 majors=5 attackers=3 active=1 hits=3 units=96'
        lines = ['info depth 17 multipv 1 score cp 10 nodes 99 pv b0c2',
                 'info depth 17 multipv 2 score cp 7 nodes 99 pv h0g2',
                 'info string lab policy=1 majors=5', 'info string lab-tension enabled=1',
                 'info string lab-plan pressure=48 focus=1024 defenses=0 order_nodes=0 progress=0',
                 'bestmove b0c2']
        on = parse_search([msg, *lines], 17, 2)
        check_plan(on, 48, 1024)
        for bad in ([msg, msg], [msg + ' red=4'], [msg[:-1] + 'x']):
            with self.assertRaisesRegex(ValueError, 'breach'):
                parse_search([*bad, *lines], 17, 2)
        idle = dict(on['breach'], hits=0, units=0)
        check_plan(dict(on, breach=idle), 48, 1024)
        off = dict(idle, active=0)
        for change in (dict(multi=4), dict(pv=on['pv'][:1]), dict(tension={'enabled':0})):
            check_plan(dict(on, breach=off, **change), 48, 1024)
        for change in (dict(red=3), dict(black=3), dict(attackers=2), dict(majors=4)):
            data = dict(off, **change)
            check_plan(dict(on, breach=data, trace={'majors':str(data['majors'])}), 48, 1024)
        for bad in (parse_search(lines, 17, 2), dict(on, multi=4), dict(on, trace={'majors':'6'}),
                    *(dict(on, breach=dict(on['breach'], **change)) for change in
                      [dict(majors=10), dict(attackers=7), dict(attackers=2), dict(black=5),
                       dict(red=3), dict(active=True), dict(hits=0), dict(units=97), dict(units=2)])):
            with self.assertRaisesRegex(ValueError, 'breach'):
                check_plan(bad, 48, 1024)
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            check_plan(dict(on, plan=dict(on['plan'], focus=0)), 48, 0)

    def test_trade_requires_saturated_roots_and_bounded_real_costs(self):
        msg = 'info string lab-trade red=5596 black=5596 active=1 hits=3 saturated=2 units=96'
        lines = ['info depth 17 multipv 1 score cp 10 nodes 99 pv b0c2',
                 'info depth 17 multipv 2 score cp 7 nodes 99 pv h0g2',
                 'info string lab policy=1 majors=12',
                 'info string lab-tension enabled=1',
                 'info string lab-plan pressure=48 focus=512 defenses=0 order_nodes=0 progress=0',
                 'bestmove b0c2']
        active = parse_search([msg, *lines], 17, 2)
        check_plan(active, 48, 512)
        for item in (msg + ' red=5596', msg[:-1] + 'x'):
            with self.assertRaisesRegex(ValueError, 'trade'):
                parse_search([item, *lines], 17, 2)
        with self.assertRaisesRegex(ValueError, 'trade'):
            parse_search([msg, msg, *lines], 17, 2)
        off = dict(active, trade=dict(active['trade'], active=0, hits=0, saturated=0, units=0))
        changes = [dict(tension=dict(enabled=0)),dict(multi=4),dict(pv=active['pv'][:1])]
        for patch in changes:
            check_plan(dict(off, **patch), 48, 512)
        check_plan(dict(off, trade=dict(off['trade'], red=2986), trace={'majors':'10'}), 48, 512)
        for bad in [off, parse_search(lines, 17, 2), *(dict(active, **v) for v in changes),
                    *(dict(active, trade=dict(active['trade'], **v)) for v in
                      [dict(red=5595),dict(black=4291),dict(active=True),dict(hits=0),
                       dict(units=97),dict(units=2),dict(saturated=4),dict(hits=-1)])]:
            with self.assertRaisesRegex(ValueError, 'trade'):
                check_plan(bad, 48, 512)
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            check_plan(dict(active, plan=dict(active['plan'], focus=0)), 48, 0)

    def test_reserve_recomputes_root_gate_and_bounded_cost(self):
        msg = 'info string lab-reserve ply=160 majors=4 active=1 hits=3 units=72'
        lines = ['info depth 17 multipv 1 score cp 10 nodes 99 pv b0c2',
                 'info depth 17 multipv 2 score cp 7 nodes 99 pv h0g2',
                 'info string lab policy=1 majors=4',
                 'info string lab-plan pressure=48 focus=256 defenses=0 order_nodes=0 progress=0',
                 'info string lab-natural-clock enabled=1 count=25 other=24',
                 'info string lab-tension enabled=1', 'bestmove b0c2']
        active = parse_search([msg, *lines], 17, 2)
        check_plan(active, 48, 256)
        for bad in ([msg, msg], [msg + ' hits=4'], [msg + 'x']):
            with self.assertRaisesRegex(ValueError, 'reserve'):
                parse_search([*bad, *lines], 17, 2)
        off = dict(active, reserve=dict(active['reserve'], active=0, hits=0, units=0))
        changes = [dict(multi=4), dict(pv=active['pv'][:1]), dict(tension={'enabled':0}),
                   *(dict(natural_clock=dict(active['natural_clock'], **v)) for v in
                     [dict(enabled=0),dict(count=23),dict(other=23)])]
        for change in changes:
            check_plan(dict(off, **change), 48, 256)
        for bad in [off, parse_search(lines, 17, 2), *(dict(active, **v) for v in changes),
                    *(dict(active, reserve=dict(active['reserve'], **v)) for v in
                      [dict(ply=159),dict(majors=5),dict(majors=3),dict(units=73),dict(hits=0),
                       dict(units=2),dict(active=True),dict(hits=-1)])]:
            with self.assertRaisesRegex(ValueError, 'reserve'):
                check_plan(bad, 48, 256)
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            check_plan(dict(active, plan=dict(active['plan'], focus=0)), 48, 0)

    def test_quiet_threat_requires_real_two_line_search_and_ordered_counts(self):
        msg = 'info string lab-threat eligible=7 restored=2 forks=1'
        lines = ['info depth 17 multipv 1 score cp 10 nodes 99 pv b0c2',
                 'info depth 17 multipv 2 score cp 7 nodes 99 pv h0g2',
                 'info string lab policy=1 majors=8',
                 'info string lab-plan pressure=48 focus=128 defenses=0 order_nodes=0 progress=0',
                 'bestmove b0c2']
        active = parse_search([msg, *lines], 17, 2)
        check_plan(active, 48, 128)
        for item in (msg + ' restored=1', msg[:-1] + 'x'):
            with self.assertRaisesRegex(ValueError, 'threat'):
                parse_search([item, *lines], 17, 2)
        with self.assertRaisesRegex(ValueError, 'threat'):
            parse_search([msg, msg, *lines], 17, 2)
        for bad in (parse_search(lines, 17, 2), dict(active, dep=4), dict(active, multi=4),
                    dict(active, pv=active['pv'][:1]), dict(active, trace={'majors':'4'}),
                    *(dict(active, threat=dict(active['threat'], **patch)) for patch in
                      [dict(eligible=100), dict(restored=8), dict(forks=3), dict(forks=-1), dict(forks=True)])):
            with self.assertRaisesRegex(ValueError, 'threat'):
                check_plan(bad, 48, 128)
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            check_plan(dict(active, plan=dict(active['plan'], focus=0)), 48, 0)

    def test_open_contact_is_independent_and_counts_actual_reductions(self):
        lines = ['info depth 17 multipv 1 score cp 10 nodes 99 pv b0c2',
                 'info depth 17 multipv 2 score cp 7 nodes 99 pv h0g2',
                 'info string lab policy=1 majors=8',
                 'info string lab-plan pressure=48 focus=0 defenses=0 order_nodes=0 progress=0',
                 'bestmove b0c2']
        msg = 'info string lab-open-contact eligible=7 restored=2'
        off = parse_search(lines, 17, 2)
        active = parse_search([msg, *lines], 17, 2)
        check_plan(off, 48, 0)
        check_plan(active, 48, 0, open_contact=True)
        check_plan(dict(active, contact=dict(eligible=7, restored=0)), 48, 0, open_contact=True)
        for malformed in ([msg, msg], [msg+' restored=3'], [msg[:-1]+'x'], [msg+' extra=1']):
            with self.assertRaisesRegex(ValueError, 'open contact'):
                parse_search([*malformed, *lines], 17, 2)
        for bad in (off, dict(active, dep=4), dict(active, multi=4), dict(active, pv=active['pv'][:1]),
                    dict(active, trace={'majors': '4'}),
                    *(dict(active, contact=dict(active['contact'], **v)) for v in
                      [dict(restored=8), dict(eligible=100), dict(restored=True), dict(restored=-1)])):
            with self.assertRaisesRegex(ValueError, 'open contact'):
                check_plan(bad, 48, 0, open_contact=True)
        with self.assertRaisesRegex(ValueError, 'Inactive open contact'):
            check_plan(active, 48, 0)
        with self.assertRaisesRegex(ValueError, 'open contact'):
            check_plan(active, 48, 0, open_contact=True, in_check=True)
        other = dict(active, plan=dict(active['plan'], focus=2))
        with self.assertRaisesRegex(ValueError, 'open contact'):
            check_plan(other, 48, 2, open_contact=True)
        check_plan(dict(other, contact=dict(eligible=0, restored=0)), 48, 2, open_contact=True)

    def test_agreement_matches_by_move_with_independent_previous_iteration(self):
        def parse(older, prior, veto, *, width=2, majors=8, base=1, limit=6, extra=()):
            pv = [f'info depth 16 multipv {i} score {value} nodes 84 pv {move}'
                  for i, (value, move) in enumerate(older, 1)]
            return parse_search([*pv, 'info depth 17 multipv 1 score cp 7 pv b0c2',
                                 'info depth 17 multipv 2 score cp 5 pv h0g2',
                                 f'info string lab-agreement base={base} limit={limit} prior={prior} blocked={veto}',
                                 *extra,
                                 f'info string lab policy=1 eligible={base-veto} majors={majors} pick=0 p2=0',
                                 'info string lab-plan pressure=48 focus=64 defenses=0 order_nodes=0 progress=0',
                                 'bestmove b0c2'], 17, width)
        old = [('cp 10', 'b0c2'), ('cp 4', 'h0g2')]
        new = [('cp 10', 'b0c2'), ('cp 4', 'b2e2')]
        mate = [('mate 4', 'h0g2'), ('cp 4', 'b0c2')]
        for line in (parse(old, 6, 0), parse(old, 6, 1, limit=2), parse(new, -1, 1),
                     parse(mate, -1, 1), parse(old, -1, 0, width=4), parse(new, -1, 0, majors=4),
                     parse(new, -1, 0, base=0), parse([('cp 20','h0g2'), ('cp 2','b0c2')], 0, 0)):
            check_plan(line, 48, 64)
        for bad in (parse(old, 6, 1), parse(old, 5, 0), parse(new, 6, 0), parse(mate, 0, 0),
                    parse(old[:1], -1, 1), parse([old[0]]*2, -1, 1), parse(new, -1, 1, majors=4),
                    parse(old, 6, 0, limit=1), parse(new, -1, 1, width=4)):
            with self.assertRaisesRegex(ValueError, 'agreement'):
                check_plan(bad, 48, 64)
        with self.assertRaisesRegex(ValueError, 'agreement'):
            parse(old, 6, 0, extra=['info string lab-agreement base=1 limit=6 prior=6 blocked=0'])
        line = parse(new, -1, 1)
        for field, value in [('eligible', '1'), ('pick', '1'), ('p2', '0.37')]:
            with self.assertRaisesRegex(ValueError, 'agreement'):
                check_plan(dict(line, trace=dict(line['trace'], **{field:value})), 48, 64)
        with self.assertRaisesRegex(ValueError, 'agreement'):
            check_plan(dict(line, plan=dict(line['plan'], focus=0)), 48, 0)

    def test_agreement_ignores_stale_pv2_inside_last_iteration(self):
        prior = ['info depth 16 multipv 1 score cp 10 nodes 9001000 pv b0c2',
                 'info depth 16 multipv 2 score cp 4 nodes 9001000 pv h0g2']
        late = 'info depth 16 multipv 2 score cp 10 nodes 10100000 pv b0c2'
        final = ['info depth 17 multipv 1 score cp 9 nodes 10300000 pv b0c2',
                 'info depth 17 multipv 2 score cp 8 nodes 10300000 pv h0g2',
                 'info string lab-agreement base=1 limit=6 prior=6 blocked=0',
                 'info string lab policy=1 eligible=1 majors=9 pick=0 p2=0',
                 'info string lab-plan pressure=48 focus=64 defenses=0 order_nodes=0 progress=0',
                 'bestmove b0c2']
        for start in ('info depth 17 multipv 1 score cp 8 nodes 10100000 pv h0g2',
                      'info depth 17 currmove h0g2 currmovenumber 1',
                      'info depth  17 currmove h0g2 currmovenumber 1',
                      'info depth 17 multipv 1 score cp 8 lowerbound nodes 10100000 pv h0g2'):
            with self.subTest(start=start):
                parsed = parse_search([*prior, start, late, *final], 17, 2)
                self.assertEqual(parsed['previous'], [['b0c2', 10], ['h0g2', 4]])
                check_plan(parsed, 48, 64)
                missing = parse_search([prior[0], start, prior[1], *final], 17, 2)
                with self.assertRaisesRegex(ValueError, 'agreement'):
                    check_plan(missing, 48, 64)

    def test_previous_iteration_is_one_ordered_exact_broadcast(self):
        first = 'info depth 16 multipv 1 score cp 9 nodes 100 pv b0c2 b9c7'
        second = 'info depth 16 multipv 2 score cp 4 nodes 100 pv h0g2 h9g7'
        pair = [first, second]
        def check(prior, focus, count=2):
            report = 'info string lab-maneuver majors=9 first=0 second=0 switched=0'
            if count == 1:
                report = report.replace('first=0 second=0', 'first=-1 second=-1')
            seq = prior + ([report] if focus == 2048 else [])
            seq += ['info depth 17 multipv 1 score cp 9 nodes 180 pv b0c2',
                    'info depth 17 multipv 2 score cp 6 nodes 180 pv h0g2'][:count]
            if focus == 64:
                seq.append('info string lab-agreement base=1 limit=6 prior=5 blocked=0')
            seq += [f'info string lab policy=1 majors=9 eligible={int(count == 2)} pick=0 p2=0',
                    f'info string lab-plan pressure=48 focus={focus} defenses=0 order_nodes=0 progress=0',
                    f'info string lab-root-depth target=17 min=17 lines={count} attempts={count} full=1',
                    'bestmove b0c2']
            check_plan(parse_search(iter(seq), 17, 2), 48, focus)
        check([first], 2048, 1)
        for focus, error in ((64, 'agreement'), (2048, 'maneuver')):
            check([first.replace('100', '88'), first, 'info depth 16 currmove h0g2', second], focus)
            for bad in (pair[::-1], pair + [first], pair + [second],
                        pair + [first, second.replace('nodes', 'lowerbound nodes')],
                        pair + [first, second.split(' pv')[0]],
                        [first, second.replace('100', '101')], [first, second.replace('nodes 100 ', '')],
                        [first, second.replace('nodes', 'nodes 100 nodes')]):
                with self.subTest(focus=focus, bad=bad), self.assertRaisesRegex(ValueError, error):
                    check(bad, focus)

    def test_previous_iteration_rival_trace(self):
        data = ['info depth 17 multipv 1 score cp 7 pv b0c2',
                'info depth 17 multipv 2 score cp 4 pv h0g2',
                'info string lab-plan pressure=48 focus=32 defenses=0 order_nodes=0 progress=0']
        record = 'info string lab-rival eligible=8 tested=7'
        def parse(*lines):
            return parse_search([*data, *lines, 'bestmove b0c2'], 17, 2)
        line = parse(record)
        check_plan(line, 48, 32)
        self.assertEqual(line['rival'], dict(eligible=8, tested=7))
        for change in ((), (record, record), (record + ' extra=1',), (record.replace('8', '11'),),
                       (record.replace('7', '9'),), (record.replace('7', '-1'),)):
            with self.assertRaises(ValueError):
                check_plan(parse(*change), 48, 32)
        for update in (dict(dep=7), dict(pv=line['pv'][:1]), dict(trace=dict(majors='4')), dict(multi=4)):
            with self.assertRaises(ValueError):
                check_plan(dict(line, **update), 48, 32)
        with self.assertRaises(ValueError):
            check_plan(dict(line, plan=dict(line['plan'], focus=0)), 48, 0)

    def test_real_pv_order_preserved(self):
        lines = ['info depth 16 multipv 2 score cp 0 pv h2e2',
                 'info depth 17 multipv 1 score cp 12 nodes 15 time 4 pv h0g2',
                 'info depth 17 multipv 2 score cp 9 nodes 24 time 6 pv b0c2',
                 'info string lab policy=1 pick=1', 'bestmove b0c2']
        out = parse_search(lines, 17, 2)
        self.assertEqual(out['pv'][0]['pv'], ['h0g2'])
        self.assertEqual(out['best'], 'b0c2')
        self.assertEqual(out['trace']['pick'], '1')
        with self.assertRaises(ValueError):
            parse_search(lines[:2] + lines[3:], 17, 2)

    def test_final_root_depth_trace_is_separate_and_checked(self):
        pv = ['info depth 17 multipv 1 score cp 12 pv h0g2',
              'info depth 17 multipv 2 score cp 9 pv b0c2']
        record = 'info string lab-root-depth target=17 min=17 lines=2 attempts=4 full=1'
        end = ['info string lab policy=1 pick=0', 'bestmove h0g2']
        out = parse_search([*pv, record, *end], 17, 2)
        self.assertEqual(out['trace'], {'policy': '1', 'pick': '0'})
        check_root_depth(out, 1)
        with self.assertRaisesRegex(ValueError, 'root depth trace'):
            check_root_depth(out, 0)
        for bad in [[], [record.replace('min=17', 'min=15')],
                    [record.replace('lines=2', 'lines=1')],
                    [record.replace('attempts=4', 'attempts=1')],
                    [record.replace('target=17', 'target=18')],
                    [record, record], [record + ' min=17']]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'root depth trace'):
                check_root_depth(parse_search([*pv, *bad, *end], 17, 2), 1)
        reduced = record.replace('min=17', 'min=15').replace('full=1', 'full=0')
        check_root_depth(parse_search([*pv, reduced, *end], 17, 2), 0)

    def test_natural_clock_trace(self):
        pv = 'info depth 17 multipv 1 score cp 0 pv h0g2'
        best = 'bestmove h0g2'
        record = 'info string lab-natural-clock enabled=1 count=98 other=97'
        line = parse_search([pv, record, best], 17, 1)
        self.assertEqual(check_natural_clock(line, 1), dict(enabled=1, count=98, other=97))
        with self.assertRaisesRegex(ValueError, 'natural clock trace'):
            check_natural_clock(line, 0)
        for bad in [[], [record, record], [record + ' count=0'],
                    [record.replace('other=97', 'other=-1')], [record.replace('count=98', 'count=x')]]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'natural clock trace'):
                check_natural_clock(parse_search([pv, *bad, best], 17, 1), 1)

    def test_root_lmr_trace(self):
        pv = 'info depth 17 multipv 1 score cp 0 nodes 800 pv h0g2'
        best = 'bestmove h0g2'
        record = 'info string lab-root-lmr reduced=24 low=21 near=4 maxcut=4 nodes=650'
        line = parse_search([pv, record, best], 17, 1)
        self.assertEqual(check_root_lmr(line), dict(reduced=24, low=21, near=4, maxcut=4, nodes=650))
        for bad in [[], [record, record], [record.replace('near=4', 'near=22')],
                    [record.replace('maxcut=4', 'maxcut=0')], [record.replace('nodes=650', 'nodes=801')]]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'root LMR trace'):
                check_root_lmr(parse_search([pv, *bad, best], 17, 1))

    def test_root_recheck_trace(self):
        pv = ['info depth 17 multipv 1 score cp 6 nodes 800 pv h0g2',
              'info depth 17 multipv 2 score cp 4 nodes 800 pv b0c2']
        lmr = 'info string lab-root-lmr reduced=10 low=7 near=4 maxcut=1 nodes=300'
        best = 'bestmove h0g2'
        record = 'info string lab-root-recheck enabled=1 first=2 second=2 raised=1 nodes=500'
        line = parse_search([*pv, lmr, record, best], 17, 2)
        self.assertEqual(check_root_recheck(line, 1), dict(enabled=1, first=2, second=2, raised=1, nodes=500))
        with self.assertRaisesRegex(ValueError, 'root recheck trace'):
            check_root_recheck(line, 0)
        for bad_pv, bad_lmr, bad, enabled in [
            (pv, lmr, [], 1), (pv, lmr, [record, record], 1),
            (pv, lmr, [record.replace('first=2', 'first=3')], 1),
            (pv, lmr.replace('near=4', 'near=3'), [record], 1),
            (pv, lmr, [record.replace('raised=1', 'raised=5')], 1),
            (pv, lmr, [record.replace('nodes=500', 'nodes=501')], 1),
            (pv[:1], lmr, [record], 1), (pv, lmr, [record.replace('enabled=1', 'enabled=0')], 0),
        ]:
            with self.subTest(pv=bad_pv, lmr=bad_lmr, trace=bad), self.assertRaisesRegex(ValueError, 'root recheck trace'):
                check_root_recheck(parse_search([*bad_pv, bad_lmr, *bad, best], 17, 2), enabled)

    def test_tension_trace(self):
        pv = 'info depth 17 multipv 1 score cp 0 pv h0g2'
        best = 'bestmove h0g2'
        record = 'info string lab-tension enabled=1'
        line = parse_search([pv, record, best], 17, 1)
        check_tension(line, 1)
        with self.assertRaisesRegex(ValueError, 'tension trace'):
            check_tension(line, 0)
        for bad in [[], [record, record], [record + ' enabled=0'],
                    [record.replace('1', '2')], [record.replace('1', 'x')]]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'tension trace'):
                check_tension(parse_search([pv, *bad, best], 17, 1), 1)

    def test_quiet_checks_trace(self):
        pv = 'info depth 17 multipv 1 score cp 0 nodes 800 pv h0g2'
        best = 'bestmove h0g2'
        record = 'info string lab-quiet-checks enabled=1 searched=801 cutoffs=12'
        good = record.replace('searched=801', 'searched=123')
        self.assertEqual(check_quiet_checks(parse_search([pv, good, best], 17, 1), 1),
                         dict(enabled=1, searched=123, cutoffs=12))
        for bad, enabled in [([], 1), ([record], 1), ([good, good], 1),
                             ([good.replace('cutoffs=12', 'cutoffs=-1')], 1),
                             ([good.replace('cutoffs=12', 'cutoffs=124')], 1),
                             ([good.replace('enabled=1', 'enabled=0')], 0)]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'quiet checks trace'):
                check_quiet_checks(parse_search([pv, *bad, best], 17, 1), enabled)
