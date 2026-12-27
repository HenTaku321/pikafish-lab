import json
from pathlib import Path
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lab import arena, campaign, screen, uci
from lab.match import Policy, check_bias, check_practical
from lab.state import fingerprint


def game(result='D', n=2):
    return dict(result=result, reason='normal', quiet_alt=n, turns=100, ms=1,
                policy=dict(inferences=100))


class ScreenTests(unittest.TestCase):
    def test_unique_axes(self):
        base, size = screen.ARMS['0']
        for mode in range(1, 4):
            p, n = screen.ARMS[str(mode)]
            self.assertEqual((replace(p, practical=0), n), (base, size))
            self.assertEqual(p.options()['LabPractical'], mode)
        self.assertEqual(screen.ARMS['4'], (base, 1800))
        self.assertEqual(size, 1000)
        for invalid in (True, 4, -1):
            with self.assertRaises(ValueError):
                Policy('B', practical=invalid)
        arms, = campaign.scan([48], [2], 100, 8, practical=3)
        self.assertEqual([p.practical for p in arms], [3, 3])

    def test_bias_feature_limits(self):
        for mode, x, y, u, v, expected in [(1, 8, 6, 6, 3, 1), (1, 6, 3, 8, 6, -1),
                (1, 8, 7, 7, 5, 0), (1, 1, 0, 8, 6, 0), (2, 3, 1, 3, 2, 1),
                (2, 3, 1, 2, 3, 0), (2, 4, 3, 2, 2, -1), (2, -1, -1, 4, 2, 0)]:
            trace = dict(x1=x, y1=y, x2=u, y2=v, bias=expected)
            self.assertEqual(check_bias(trace, mode, True), expected)
            with self.assertRaises(ValueError):
                check_bias(trace | dict(bias=expected + 1), mode, True)
            with self.assertRaises(ValueError):
                check_bias(trace, mode, False)
        with self.assertRaises(ValueError):
            check_bias(dict(bias=0, x1=3, y1=6, x2=1, y2=1), 1, True)

    def test_uci_practical(self):
        header = 'info string lab-practical mode=3 restored=2'
        raw = ['info depth 17 score cp 9 nodes 11 pv b0c2', 'bestmove b0c2']
        record = uci.parse_search([header] + raw, 17, 1)
        check_practical(record, 3)
        with self.assertRaises(ValueError):
            check_practical(record, 2)
        for lines in ([header] * 2, [header + ' foo=1'], [header.replace('2', 'x')],
                      ['info string lab policy=1 policy=0']):
            with self.assertRaises(ValueError):
                uci.parse_search(lines + raw, 17, 1)
        with self.assertRaises(ValueError):
            check_practical(uci.parse_search(raw, 17, 1), 0)

    def test_gate_is_paired_and_strict(self):
        base = [game('U')] + [game() for _ in range(15)]
        more = [game('W')] + base[1:]
        self.assertTrue(screen.score(base, more)['passed'])
        for trial in ([game()] + base[1:], [game('W'), game('U')] + base[2:],
                      [game('W'), game('L')] + base[2:], [game('W', 1)] + base[1:],
                      [game('W') | dict(policy={})] + base[1:]):
            self.assertFalse(screen.score(base, trial)['passed'])
        both = [game('L')] + base[1:]
        trial = [game('L') | dict(reason='perpetualChase'), game('W')] + both[2:]
        self.assertFalse(screen.score(both, trial)['passed'])
        with self.assertRaises(ValueError):
            screen.score(base[:-1], more)

    def test_ranking_and_ties(self):
        good = screen.score([game()] * 16, [game('W')] + [game()] * 15)
        bad = good | dict(passed=False)
        first = {'1': good, '2': good, '3': good, '4': bad}
        self.assertEqual(screen.ranking([first]), [])
        self.assertEqual(screen.ranking([first, {'1': good, '2': good, '3': bad}]), ['1', '2'])
        self.assertEqual(screen.ranking([first, {'1': good, '3': good | dict(extra_wins=2)}]), ['3', '1'])
        loss = good | dict(counts=dict(L=1, U=0))
        pending = good | dict(counts=dict(L=0, U=1))
        self.assertEqual(screen.ranking([first, {'1': loss, '2': pending, '3': good}]), ['3', '2', '1'])

    def test_starts_balance_and_no_future(self):
        inputs = [(str(i), str(i), ['a0a1'] * 160) for i in range(40)]

        def ask(history):
            return dict(terminal=False, warned=False)

        def fixed(history, width):
            return {'pv': [dict(cp=55 if len(history) in (24, 25) else 1)]}

        with patch.object(screen, 'material', return_value=[12] * 60 + [4] * 101):
            batches = screen.starts(inputs, ask, fixed)
            with self.assertRaisesRegex(ValueError, 'Insufficient'):
                screen.starts(inputs[:31], ask, fixed)
        self.assertEqual(len({r['opening'] for b in batches for r in b}), 32)
        for batch in batches:
            self.assertEqual(len(batch), 16)
            for kind, *_, quota in screen.BANDS:
                for side in ('red', 'black'):
                    self.assertEqual(sum(r['kind'] == kind and r['side'] == side for r in batch), quota)
            for r in batch:
                self.assertLess(len(r['history']), 160)
                self.assertNotIn('result', r)
                self.assertEqual(r['side'] == 'black', bool(len(r['history']) % 2))
        self.assertEqual(screen.material(['b2b9', 'a9b9']), [12, 11, 10])

    def test_preblind_replay_required(self):
        live = dict(group='B', main_ok=True, version='v', counts={'main': {}}, policy={'main': {}})
        with patch.object(arena, 'checked_model', return_value='m'), patch.object(
                arena, '_matches', side_effect=[[live], [live | dict(version='wrong')]]) as matches:
            with self.assertRaisesRegex(ValueError, 'Main replay'):
                arena.matches(None, [screen.BASE])
            self.assertEqual([c.args[3:5] for c in matches.call_args_list], [(False, 100), (True, 100)])
        with patch.object(arena, 'checked_model', return_value='m'), patch.object(
                arena, '_matches', return_value=[live]) as matches:
            self.assertEqual(arena.matches(None, [screen.BASE]), [live])
            self.assertEqual([c.args[3:5] for c in matches.call_args_list],
                             [(False, 100), (True, 100), (False, None)])

    def test_no_blind_after_screen_failure(self):
        with patch.object(screen.campaign, 'campaign') as run:
            self.assertEqual(screen.promote(None, None, []), 'screen_failed')
            run.assert_not_called()

    def test_promote_stops_on_first_main_pass_and_pins_model(self):
        from types import SimpleNamespace
        samples = {'1000': dict(weights='base'), '1800': dict(weights='expanded')}
        results = [(False, False, 'main failed'), (True, False, 'blind failed')]
        goal = SimpleNamespace(report=lambda root: results.pop(0))
        with (TemporaryDirectory() as d, patch.object(screen, 'STATE', Path(d)),
              patch.object(screen.fixtures, 'verify_kit', return_value=(goal, {})),
              patch.object(arena, 'provenance', return_value={}),
              patch.object(screen.campaign, 'campaign', return_value=False) as run):
            folder = Path(d)
            (folder / 'samples.json').write_text(json.dumps(samples))
            self.assertEqual(screen.promote(folder, None, ['2', '4', '3']), 'blind_failed')
            self.assertEqual(run.call_count, 2)
            self.assertEqual([c.kwargs['size'] for c in run.call_args_list], [1000, 1800])
            self.assertEqual(run.call_args.kwargs['frozen_sample'], samples['1800'])
            expected = fingerprint(dict(group='B', weights='expanded', options=screen.BASE.options()))
            self.assertEqual(screen.read(folder / 'formal-4.json')['version'], expected)
            (folder / 'holdout-lock.json').write_text('{"version":"different"}')
            with self.assertRaisesRegex(ValueError, 'reserved'):
                screen.promote(folder, None, ['2', '4', '3'])
            self.assertEqual(run.call_count, 2)

    def test_screen_resume_cannot_substitute_weights(self):
        with (TemporaryDirectory() as d, patch.object(screen, 'STATE', Path(d)),
              patch.object(arena, 'checked_model', return_value=Path(d) / 'wrong')):
            folder = Path(d)
            (folder / 'wrong').write_bytes(b'incorrect')
            (folder / 'samples.json').write_text('{"1000":{"weights":"expected","signature":"base"}}')
            with self.assertRaisesRegex(ValueError, 'Wrong model'):
                screen.prepare(folder, None, True)
