from contextlib import ExitStack
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lab import conversion_report as report, conversion_v5 as review, mid_review, paired_pilot, tension_v4
from lab.state import atomic_json
if __package__:
    from .test_mid_v3 import mock_line
    from .test_paired_pilot import opponent
else:
    from test_mid_v3 import mock_line
    from test_paired_pilot import opponent


def turn(ply, cp=0, mate=None, **changes):
    return dict(dict(ply=ply, cp=cp, mate=mate, move='a0a1', top='a0a1', captures=[None, None],
                     majors=5, mode='pv1', gap=0, clock=0, reply='a9a8', expected='a9a8', deviated=False), **changes)


def game(turns, result='U'):
    obs = mid_review.stages(turns, result)
    return dict(stage='v4', start='v4-01', part='01-B', arm='B', result=result, path='same', turns=turns,
                **review.metrics(turns, obs))


class MetricsTests(unittest.TestCase):
    def test_current_move_and_odd_remaining_length(self):
        for ply, n, left in ((257, 9, 8), (256, 8, 8), (270, 1, 1), (271, 1, 1)):
            m = review.mate_budget(turn(ply, None, n))
            self.assertEqual((m['left'], m['slack']), (left, left-n))
        for t in (turn(272, None, 1), turn(269, None, 0), turn(267, None, -3)):
            with self.assertRaises(ValueError):
                review.mate_budget(t)

    def test_first_positive_not_first_mate_or_later_fit(self):
        g = game([turn(261, 40), turn(263, 40), turn(265, None, -1), turn(267, None, 4),
                  turn(269, 20), turn(271, None, 1)])
        self.assertEqual((g['established'], g['lead_to_mate'], g['first_mate']['slack']), (263, 2, -1))
        self.assertTrue(g['ever_fits'])
        self.assertEqual(report.summary([g])['u_no_fit'], [])
        self.assertIsNone(game([turn(12, 40), turn(14, None, 2), turn(16, 40)])['lead_to_mate'])

    def test_level_is_two_sided_and_not_a_result(self):
        self.assertEqual(review.band([turn(268, 15), turn(270, -15)]), 'level')
        self.assertEqual(review.band([turn(268, -20), turn(270, -15)]), 'unstable')
        self.assertEqual(review.band([turn(270, -16)]), 'behind')
        self.assertEqual(review.band([turn(270, None, -3)]), 'mate-')
        self.assertEqual(review.band([turn(270, 16)]), 'ahead')
        self.assertEqual(game([turn(268), turn(270)])['result'], 'U')

    def test_natural_clock_cutoff_includes_opponent_and_final_ply(self):
        g = game([turn(170, captures=[None, 'R'])])
        self.assertEqual((g['last_capture'], g['late_capture']), (172, False))
        self.assertTrue(game([turn(172, captures=['c', None])])['late_capture'])
        self.assertEqual(game([turn(271, captures=['B'])])['last_capture'], 272)
        self.assertIsNone(game([turn(271)])['last_capture'])

    def test_reply_before_onset_not_confirmation(self):
        g = game([turn(12, 27, deviated=True, reply='b9c7'), turn(14, 40), turn(16, 40),
                  turn(18, 15), turn(20, 15), turn(22, None, 4)])
        self.assertEqual(report.before_ply(g, 'established'), 12)
        self.assertEqual(report.before_ply(g, 'dropped'), 16)
        self.assertEqual(report.before_ply(g, 'first_mate'), 20)
        self.assertEqual(report.replies([g], 'established')['off'], 1)
        self.assertEqual(report.replies([game([turn(12, 40), turn(14, 40)])], 'established')['compared'], 0)

    def test_shared_history_forecast_and_missing_comparisons(self):
        a = game([turn(12), turn(14, deviated=None, expected=None), turn(16, deviated=None, reply=None)])
        b = dict(a, arm='B3', part='01-B3')
        self.assertEqual(report.replies([a, b]), dict(total=6, compared=2, off=0, distinct=1, distinct_off=0))
        c = game([turn(12, expected='b9c7', deviated=True)])
        self.assertEqual(report.replies([a, b, c])['distinct_off'], 1)
        self.assertEqual(report.replies([a, b, c])['distinct'], 2)
        s = report.summary([a, b])
        self.assertEqual((s['paths'], s['starts'], s['no_lead_starts'], s['total']['n']), (1, 1, 1, 2))

    def test_window_uses_past_scores_and_current_material_only(self):
        history = [turn(12, 15), turn(14, -15)]
        self.assertIsNone(report.first_window(history))
        self.assertIsNone(report.first_window(history + [turn(16, majors=4)]))
        self.assertEqual(report.first_window(history + [dict(majors=5, ply=16)]), 16)
        self.assertIsNone(report.first_window([turn(12, 0), turn(14, None, 1), turn(16)]))
        self.assertIsNone(report.first_window([turn(12, 40), turn(14, 41), turn(16), turn(18), turn(20)]))


class OfflineTests(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.prefix = ['a0a1', 'a9a8', 'a1a0', 'a8a9'] * 3
        self.row = dict(history=self.prefix, side='red')

    def seed(self, *, v4=False, missing=False, wrong_reply=False):
        h = self.prefix
        name, arm, gap = ('trial-B4-2-t1', 'B4', 2) if v4 else ('trial-B-6', 'B', 6)
        line = mock_line(2, gap)
        line['pv'][0]['pv'].append('a9a8')
        line['pv'][1]['pv'].append('b9c7')
        game = dict(hist=h+['h0g2', 'b9c7'], decisions=[[12, 'near_equal', 'b0c2', 'h0g2']],
                    end_score_cp=None, turns=1, quiet_alt=1, result='U', reason='plyLimit')
        obs = mid_review.describe(game, mid_review.timeline(game, h, lambda _: line))
        lim = dict(tension_v4.roots(h), gap=gap, width=2, tension=1) if v4 else [12, 2, gap]
        with ExitStack() as stack:
            writer = paired_pilot.Searches(stack, self.folder, None, None, 'v', False, None)
            writer.lookup(name, h, 17, 2, lambda: line)
            if not missing:
                reply = opponent((game['hist'][:-1], 1))
                if wrong_reply:
                    reply['best'] = reply['pv'][0]['pv'][0] = 'a9a8'
                writer.lookup('opponent', game['hist'][:-1], 14, 1, lambda: reply)
        self.reader = tension_v4.Searches(self.stack, self.folder, None, None, 'v', True, None)
        return dict(game=game, limits=[lim], arm=arm, trace_sha=writer.trace.hexdigest(), observation=obs)

    def test_v3_actual_second_line_and_trace(self):
        rec = self.seed()
        t, = review.timeline(rec, self.row, self.reader, False)
        self.assertEqual((t['expected'], t['reply'], t['deviated']), ('b9c7', 'b9c7', False))
        with self.assertRaisesRegex(ValueError, 'trace mismatch'):
            review.timeline(dict(rec, trace_sha='bad'), self.row, self.reader, False)

    def test_v4_limits_and_stages_checked(self):
        rec = self.seed(v4=True)
        self.assertEqual(len(review.timeline(rec, self.row, self.reader, True)), 1)
        changed = deepcopy(rec)
        changed['limits'][0]['tension'] = 0
        with self.assertRaisesRegex(ValueError, 'root settings'):
            review.timeline(changed, self.row, self.reader, True)
        rec['observation']['dropped'] = 12
        with self.assertRaisesRegex(ValueError, 'Stage mismatch'):
            review.timeline(rec, self.row, self.reader, True)

    def test_miss_fails_closed(self):
        rec = self.seed(missing=True)
        with patch('subprocess.Popen', side_effect=AssertionError('live search')), self.assertRaisesRegex(ValueError, 'Missing cached'):
            review.timeline(rec, self.row, self.reader, False)

    def test_check_actual_opponent_move(self):
        rec = self.seed(wrong_reply=True)
        with self.assertRaisesRegex(ValueError, 'reply mismatch'):
            review.timeline(rec, self.row, self.reader, False)

    def test_reject_mixed_audits_and_bad_zip(self):
        line, marker = 'Verified 01-B D naturalLimit', 'Mid-v3 replay verified'
        ok = f'Running as unit: x\n{line}\n{marker}\nFinished with result: success\n'
        review.audit('Running as unit: x\npaused\n' + ok, marker, [line])
        for bad in (ok.replace(marker, ''), ok.replace('success', 'failure'), ok.replace(line, ''),
                    ok.replace(marker, 'Running as unit: x\n' + marker)):
            with self.assertRaises(ValueError):
                review.audit(bad, marker, [line])
        source = self.folder / review.SOURCES['v3']['run']
        source.mkdir()
        atomic_json(source / 'receipt.json', review.SOURCES['v3'])
        (source / 'result.zip').write_bytes(b'changed')
        with patch.object(review.archive3, 'OUT', self.folder), self.assertRaisesRegex(ValueError, 'digest'):
            review.load_source('v3', self.folder, [])

    def test_repeatable_freeze_and_drift_rejection(self):
        g = game([turn(267, 40), turn(269, 40), turn(271, None, 2)])
        with patch.object(review, 'collect', return_value=dict(games=[g], sources={})), patch('sys.stdout', StringIO()):
            review.review(self.folder)
            review.review(self.folder)
            path = self.folder / 'report.md'
            self.assertIn('v4-01-B', path.read_text())
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'drift'):
                review.review(self.folder)
            self.assertEqual(path.read_text(), 'changed')
