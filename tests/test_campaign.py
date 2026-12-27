from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lab import campaign as mod
from lab.match import Policy


def outcome(group, n, stop=None, ok=False, passed=False):
    return dict(group=group, version=group, counts={'main': {'W': n}},
                stop=stop, main_ok=ok, passed=passed)


class CampaignTests(unittest.TestCase):
    def test_export_is_between_pairs_and_never_restarts_stopped_arm(self):
        events = []

        def batch(binary, policies, model, limit):
            events.append(('pair', limit))
            return [outcome('B', limit, 'loss' if limit == 2 else None), outcome('A', 1, 'U')]

        def export(binary, limit, max_requests):
            events.append(('export', max_requests))

        with patch.object(mod.arena, 'matches', batch), patch.object(mod.collect, 'collect', export), \
                patch.object(mod, 'corpus', return_value=(1000, True)):
            report = mod.experiment(None, None, [Policy('B'), Policy('A')], True, lambda *a, **k: None)
        self.assertEqual(report['stop'], 'loss')
        self.assertEqual(events, [('pair', 1), ('export', 10), ('pair', 2)])

    def test_candidate_stop_does_not_schedule_more_control_matches_or_export(self):
        policies = [Policy('B'), Policy('A')]
        for reason, games in [('loss', 2), ('unresolved', 2), ('draw limit', 11)]:
            with self.subTest(reason=reason):
                b = outcome('B', games, stop=reason)
                a = outcome('A', games - 1)
                with (patch.object(mod.arena, 'matches', side_effect=[[b, a]]) as matches,
                      patch.object(mod.collect, 'collect') as export,
                      patch.object(mod, 'corpus', return_value=(1000, True)) as corpus):
                    self.assertIs(mod.experiment(None, None, policies, True, lambda *a, **k: None), b)
                matches.assert_called_once_with(None, policies, None, limit=1)
                corpus.assert_not_called()
                export.assert_not_called()

    def test_no_tuning_on_blind_and_no_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'weights'
            model.write_bytes(b'test')
            rejected = outcome('B', 100, ok=True)
            with patch.object(mod, 'STATE', root), patch.object(mod, 'corpus', return_value=(1000, False)), \
                    patch.object(mod.audit, 'snapshot', return_value={}), patch.object(mod, 'train', return_value=model), \
                    patch.object(mod, 'experiment', return_value=rejected) as run:
                self.assertFalse(mod.campaign(model, [24, 48], 100, 8, 1000, False, True))
                self.assertEqual(run.call_count, 1)
                self.assertFalse(list(root.glob('campaigns/*/qualified.json')))

    def test_predeclared_single_axis_scan_and_resume(self):
        for pressures, initiatives in [([], [0]), ([48], []), ([24, 48], [0, 1]),
                                        ([48], [0, 0]), ([48], [3])]:
            with self.assertRaises(ValueError):
                mod.scan(pressures, initiatives, 100, 8)
        pair, = mod.scan([48], [2], 100, 8, full_root_depth=1, natural_clock=1, tension=1,
                         root_recheck=1, quiet_checks=1)
        self.assertEqual([p.options()['LabFullRootDepth'] for p in pair], [1, 1])
        self.assertEqual([p.options()['LabNaturalClock'] for p in pair], [1, 1])
        self.assertEqual([p.options()['LabTension'] for p in pair], [1, 1])
        self.assertEqual([p.options()['LabRootRecheck'] for p in pair], [1, 1])
        self.assertEqual([p.options()['LabQuietChecks'] for p in pair], [1, 1])
        with self.assertRaises(ValueError):
            mod.scan([48], [2], 100, 8, root_recheck=1)
        self.assertNotEqual(pair[0].options()['LabPolicyWeight'], pair[1].options()['LabPolicyWeight'])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'weights'
            model.write_bytes(b'test')
            calls = []

            def run(binary, weights, policies, expand, progress):
                b, a = policies
                self.assertEqual((b.group, a.group), ('B', 'A'))
                self.assertEqual(b.options()['LabInitiative'], a.options()['LabInitiative'])
                calls.append((b.pressure, b.initiative))
                return outcome('B', 2, stop='U') if b.initiative == 0 else outcome('B', 100, ok=True)

            with (patch.object(mod, 'STATE', root), patch.object(mod, 'corpus', return_value=(1000, False)),
                  patch.object(mod.audit, 'snapshot', return_value={}), patch.object(mod, 'train', return_value=model),
                  patch.object(mod.arena, 'checked_model', return_value=model), patch.object(mod, 'experiment', run)):
                for _ in range(2):
                    self.assertFalse(mod.campaign(model, [48], 100, 8, 1000, False, True, [0, 1, 2]))
            self.assertEqual(calls, [(48, 0), (48, 1)])
            self.assertFalse(list(root.glob('campaigns/*/qualified.json')))

    def test_incomplete_handoff_does_not_collect(self):
        with TemporaryDirectory() as tmp, patch.object(mod, 'STATE', Path(tmp)), \
                patch.object(mod, 'corpus', return_value=(999, True)), patch.object(mod.collect, 'collect') as job:
            binary = Path(tmp) / 'test'
            binary.write_bytes(b'test')
            with self.assertRaises(SystemExit):
                mod.campaign(binary, [24], 100, 8, 1000, False, True)
            job.assert_not_called()
