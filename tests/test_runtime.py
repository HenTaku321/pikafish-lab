import io
import unittest
from types import SimpleNamespace
from lab.uci import Engine


class RuntimeTests(unittest.TestCase):
    def test_replay_rejects_untrusted_instructions(self):
        e = Engine.__new__(Engine)
        e.process = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('labreplay invalid\n'))
        for text in ['quit', 'b2e2\nquit', 'j1j2', 'a5a90']:
            with self.assertRaises(ValueError):
                e.replay([text])
        self.assertEqual(e.process.stdin.getvalue(), '')
        with self.assertRaisesRegex(ValueError, 'illegal'):
            e.replay(['a0a9'])

    def test_missing_or_truncated_masks_fail_closed(self):
        e = Engine.__new__(Engine)
        for msg in ('', 'labreplay b2e2\n', 'labreplay b2e2 a00\n'):
            e.process = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(msg))
            with self.assertRaises(RuntimeError):
                e.replay(['b2e2', 'a0a1'])
