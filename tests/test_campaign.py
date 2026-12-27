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

    def test_incomplete_handoff_does_not_collect(self):
        with TemporaryDirectory() as tmp, patch.object(mod, 'STATE', Path(tmp)), \
                patch.object(mod, 'corpus', return_value=(999, True)), patch.object(mod.collect, 'collect') as job:
            binary = Path(tmp) / 'test'
            binary.write_bytes(b'test')
            with self.assertRaises(SystemExit):
                mod.campaign(binary, [24], 100, 8, 1000, False, True)
            job.assert_not_called()
