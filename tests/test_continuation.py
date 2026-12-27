from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from lab.continuation import arms, cases_from, checkpoints, choose_start, persist
from lab.match import Policy


class ContinuationTests(unittest.TestCase):
    def test_each_control_changes_only_one_option(self):
        policies = dict(arms(Policy('B', pressure=48, tension=1)))
        base = policies['model'].options()
        self.assertEqual(policies['policy_off'].options(), base | {'LabPolicyWeight': 0})
        self.assertEqual(policies['tension_flip'].options(), base | {'LabTension': 0})
        with self.assertRaises(ValueError):
            arms(Policy('A'))

    def test_start_uses_first_eligible_prefix_and_side_to_move(self):
        row = dict(id='case-1', history=['b0c2', 'b9c7', 'h0g2', 'h9g7', 'a0a1'],
                   plies=[1, 3, 5], cp=[-5, 5])
        calls = []

        def ask(history):
            return dict(terminal=False, warned=len(history) == 1)

        def fixed(history, width):
            calls.append((history, width))
            return {'pv': [{'cp': 4}]}

        cases_from([row], 272)
        chosen = choose_start(row, ask, fixed)
        self.assertEqual(chosen, dict(id='case-1', history=row['history'][:3], side='black', cp=4))
        self.assertEqual(calls, [(row['history'][:3], 1)])

    def test_case_rejects_extra_history_or_bad_input(self):
        row = dict(id='safe', history=['b0c2', 'b9c7', 'h0g2'], plies=[1, 3], cp=[-5, 5])
        for change in (dict(id='../arena'), dict(history=['quit']), dict(plies=[1]),
                       dict(plies=[2, 3]), dict(plies=[True, 3]), dict(cp=[5, -5]),
                       dict(cp=[False, 5]), dict(future=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cases_from([row | change], 272)
        with self.assertRaises(ValueError):
            cases_from([row, row], 272)

    def test_progress_never_scores_terminal_board(self):
        hist = ['a0a1']
        goal = SimpleNamespace(BOARD=('R', 'r'))
        calls = []

        def fixed(history, width):
            calls.append((history, width))
            return {'pv': [{'mate': 1}]}

        self.assertEqual(checkpoints(goal, {'hist': hist}, [], fixed), dict(
            samples=[dict(ply=0, score={'mate': 1}, material={'R': 1, 'r': 1})], last_capture_ply=1))
        self.assertEqual(calls, [([], 1)])

    def test_replay_cannot_create_or_replace_records(self):
        with TemporaryDirectory() as dirname:
            path = Path(dirname) / 'test.json'
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                persist(path, {'value': 1}, replay=True)
            self.assertFalse(path.exists())
            persist(path, {'value': 1}, replay=False)
            persist(path, {'value': 1}, replay=True)
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                persist(path, {'value': 2}, replay=True)
            self.assertEqual(path.read_text(), '{\n  "value": 1\n}\n')
