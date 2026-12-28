from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import sqlite3
import sys
import unittest
from unittest.mock import patch

from lab import collect, guard, paired_pilot as pilot, uci
from lab.match import free_pair, play, trial_move
from lab.state import atomic_json, fingerprint


def line(pick=1, eligible=1):
    return uci.parse_search([
        'info depth 17 multipv 1 score cp 6 nodes 15 time 4 pv b0c2',
        'info depth 17 multipv 2 score cp 0 nodes 24 time 6 pv h0g2',
        'info string lab-root-depth target=17 min=17 lines=2 attempts=3 full=1',
        'info string lab-root-lmr reduced=0 low=0 near=0 maxcut=0 nodes=0',
        'info string lab-root-recheck enabled=1 first=0 second=0 raised=0 nodes=0',
        'info string lab-natural-clock enabled=1 count=0 other=0',
        'info string lab-quiet-checks enabled=0 searched=0 cutoffs=0',
        'info string lab-practical mode=0 restored=0',
        'info string lab-tension enabled=1',
        f'info string lab policy=1 eligible={eligible} pick={pick} i=0 j=1 a=0 b=0.75 '
        f'p2={0.5 if eligible else 0} majors=12 bias=0 x1=-1 y1=-1 x2=-1 y2=-1',
        'bestmove ' + ('h0g2' if pick else 'b0c2')], 17, 2)


def ask(history, **kw):
    state = dict(terminal=False, winner=None, warned=False, reason=None)
    if 'pv' in kw:
        state.update(move='b0c2', tiers=[0, 0], forced=False, legalCount=4, forbidden=[],
                     adjudicatedDraw=False, adjudicatedDrawMoves=[], forcePv1=False)
    return state


def opponent(request):
    hist, width = request
    assert width == 1 and len(hist) % 2 == 1
    return dict(best='b9c7', dep=14, multi=1, pv=[dict(d=14, i=1, n=2, t=3, pv=['b9c7'], cp=0)])


def validate(game, side, hist):
    assert game['hist'][:len(hist)] == hist and game['turns'] == 2 and game['ms'] == 12


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'diagnostics/paired-pilot-v1'
        self.folder.mkdir(parents=True)
        (self.root / 'cpu.stat').write_text('usage_usec 45\n')
        self.prefix = ['a0a1', 'a9a8', 'a1a0', 'a8a9'] * 3
        self.row = dict(history=self.prefix, side='red', id='one')
        self.goal = SimpleNamespace(PLY_LIMIT=16, weak_material_kind=lambda h, s: None, validate=validate)
        self.config = ({'driver': 'test'}, 'binary', 'model', self.goal, [self.row])

    def test_training_only_before_limit_and_identity(self):
        path = self.root / 'corpus.sqlite3'
        db = collect.connect(path)
        self.addCleanup(db.close)
        expected = []
        with db:
            for index in range(1001):
                # Use distinct canonical hashes and the real split function for training rows.
                part = 'train' if index < 804 or index == 1000 else ('valid' if index % 2 else 'test')
                seq = 1000 * index
                while True:
                    moves = [f'a{seq // (10**k) % 10}a1' for k in range(7)] + self.prefix + ['a0a1']
                    key = collect.game_hash(moves)
                    if collect.split(key) == part:
                        break
                    seq += 1
                raw = ' '.join(moves) if index < 804 else 'not a game'
                if index < 804:
                    expected.append([key, 'red_win', raw])
                db.execute('INSERT INTO games VALUES(?,?,?,?,?,?,?,?)',
                           (key, str(index), part, 'red_win', raw, b'', 'Xiangqi.com', 0))
        with patch.object(pilot, 'TRAIN_SHA', fingerprint(expected)):
            self.assertEqual(pilot.training_rows(path), expected)
            with db:
                db.execute("UPDATE games SET result='black_win' WHERE rowid=1")
            with self.assertRaisesRegex(ValueError, 'split changed'):
                pilot.training_rows(path)
            with db:
                db.execute("UPDATE games SET part='train' WHERE rowid=805")
            with self.assertRaisesRegex(ValueError, 'Invalid training'):
                pilot.training_rows(path)

    def test_loser_to_move_one_prefix_and_seed(self):
        games = [[str(i), 'red_win' if i % 2 else 'black_win',
                  ' '.join([f'a{i // 100}b{i // 10 % 10}', f'a{i % 10}a1'] + ['a0a1'] * (18 if i % 3 else 110))]
                 for i in range(175)]
        games.append(['draw', 'draw', ''])
        first = pilot.probes(games)
        self.assertEqual(first, pilot.probes(games[::-1]))
        self.assertEqual(len({r['id'] for r in first}), 128)
        for r in first:
            key = int(r['id'])
            original = games[key][2].split()
            ply = len(r['history'])
            self.assertTrue(12 <= ply < min(96, len(original)))
            self.assertEqual(ply % 2, key % 2)
            self.assertEqual(r, dict(id=str(key), history=original[:ply], side='black' if key % 2 else 'red'))
        self.assertEqual(len(pilot.probes([games[0], games[0]])), 1)

    def test_policy_and_referee_both_have_veto(self):
        for changed in [dict(warned=True), dict(forcePv1=True), dict(forced=True),
                        dict(forbidden=['b0c2']), dict(forbidden=['h0g2']), dict(tiers=[1, 0]),
                        dict(tiers=[0, 2]), dict(adjudicatedDraw=True),
                        dict(adjudicatedDrawMoves=['b0c2']), dict(adjudicatedDrawMoves=['h0g2'])]:
            with self.subTest(changed=changed):
                self.assertFalse(free_pair(line(), ask([], pv=[]) | changed))
                with self.assertRaisesRegex(ValueError, 'intervention'):
                    trial_move([], lambda *_: line(), lambda **kw: ask(**kw) | changed,
                               pilot.BASE, Counter(), force_pv=2)
        for invalid in (True, 0, 3):
            with self.assertRaises(ValueError):
                trial_move([], lambda *_: line(), ask, pilot.BASE, Counter(), force_pv=invalid)
        with self.assertRaisesRegex(ValueError, 'independent'):
            play(['a0a1'], [], 'red', None, None, None, self.goal, pilot.BASE, first_pv=2)
        with self.assertRaisesRegex(ValueError, 'near-equality'):
            bad = line()
            bad['pv'][1]['cp'] = -1
            pilot.select_starts([self.row], ask, lambda *_: bad)
        for ply in [8, 12, 13]:
            def terminal(history, **kw):
                return ask(history, **kw) | dict(terminal=len(history) == ply)
            self.assertFalse(pilot.select_starts([self.row], terminal, lambda *_: line())['starts'])

    def test_budgets_and_empty_selection(self):
        rows = [dict(self.row, id=str(i), history=['a0a1'] * (12 + i * 2)) for i in range(150)]
        for eligible, checked, count in [(1, 8, 8), (0, 128, 0)]:
            data = pilot.select_starts(rows, ask, lambda *_: line(0, eligible))
            self.assertEqual((data['checked'], len(data['starts'])), (checked, count))
        with (patch.object(pilot.fixtures, 'referee', return_value=nullcontext(ask)),
              patch.object(pilot.uci, 'Engine') as engine, patch.object(pilot.fixtures, 'opponent') as ref):
            config = (*self.config[:-1], [])
            result = pilot.run(self.folder, config, False, self.root)
            self.assertEqual(result, pilot.run(self.folder, config, True))
            self.assertEqual(result[0]['shortfall'], 8)
            engine.assert_not_called()
            ref.assert_not_called()

    def test_isolation_resume_audit_and_counterfactual(self):
        calls = []
        def search(engine, hist, depth, width):
            self.assertEqual((depth, width), (17, 2))
            calls.append(list(hist))
            return line()

        def fixed(request):
            self.assertTrue((self.folder / 'starts.json').exists())
            if request[0][-1] == 'h0g2' and not interrupted[0]:
                interrupted[0] = True
                raise InterruptedError
            return opponent(request)

        def referee(history, **kw):
            if len(history) == 15:
                won = history[12] == 'b0c2'
                return dict(terminal=True, winner='red' if won else None,
                            reason='checkmate' if won else 'repetition', warned=False)
            return ask(history, **kw)

        interrupted = [False]
        with (patch.object(pilot.fixtures, 'referee', return_value=nullcontext(referee)),
              patch.object(pilot.fixtures, 'opponent', return_value=nullcontext(fixed)),
              patch.object(pilot.uci, 'Engine') as engine, patch.object(pilot.uci, 'search', search)):
            engine.return_value.__enter__.return_value.configure.return_value = ['info string LabPolicy ready']
            with self.assertRaises(InterruptedError):
                pilot.run(self.folder, self.config, False, self.root)
            self.assertFalse((self.folder / 'summary.json').exists())
            self.assertTrue((self.folder / '01-pv1.json').exists())
            with patch.dict(os.environ, LAB_GUARD_WAIT_MS='4711'):
                result, md = pilot.run(self.folder, self.config, False, self.root)
        self.assertEqual(calls, [self.prefix, self.prefix + ['b0c2', 'b9c7'], self.prefix + ['h0g2', 'b9c7']])
        self.assertEqual(result['counts']['original']['D'], 1)
        self.assertEqual(result['counts']['other']['W'], 1)
        self.assertEqual((result['differences'], result['potential_wins'], result['reverse_risks']), (1, 1, 0))
        self.assertEqual(result['next_step'], 'discuss_sampling')
        self.assertEqual(result['cost']['pause_ms'], 4711)
        self.assertEqual(result['cost']['searches'], 5)
        self.assertEqual(result['cost']['trial_ms'], 18)
        self.assertEqual(result['cost']['opponent_ms'], 6)
        self.assertGreaterEqual(result['cost']['cache_hits'], 2)
        self.assertIn('PV2', md)
        for pv in (1, 2):
            g = pilot.read(self.folder / f'01-pv{pv}.json')['game']
            self.assertEqual((g['turns'], g['quiet_alt'], g['policy']['inferences']), (2, 1, 2))
            self.assertEqual(g['hist'][-2:], ['b9c7', 'h0g2'])
            self.assertEqual([d[1] for d in g['decisions']], [f'paired_pv{pv}', 'near_equal'])
        self.assertFalse((self.root / 'search.sqlite3').exists())

        def snapshot():
            return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in self.folder.iterdir()}

        with (patch.object(pilot.fixtures, 'referee', return_value=nullcontext(referee)),
              patch.object(pilot.fixtures, 'opponent', side_effect=AssertionError),
              patch.object(pilot.uci, 'Engine', side_effect=AssertionError)):
            before = snapshot()
            self.assertEqual(pilot.run(self.folder, self.config, True), (result, md))
            self.assertEqual(snapshot(), before)
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                pilot.run(self.folder, ({'driver': 'different'}, *self.config[1:]), True)
            path = self.folder / '01-pv2.json'
            data = pilot.read(path)
            atomic_json(path, data | dict(id='wrong'))
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                pilot.run(self.folder, self.config, True)
            atomic_json(path, data)
            db = sqlite3.connect(self.folder / 'search.sqlite3')
            with db:
                db.execute('DELETE FROM moves')
            db.close()
            with self.assertRaisesRegex(ValueError, 'Missing cached'):
                pilot.run(self.folder, self.config, True)

    def test_no_promotion_and_blind_lock(self):
        with self.assertRaisesRegex(ValueError, 'practical-v1'):
            pilot.ready(self.root)
        screen = self.root / 'diagnostics/practical-v1'
        screen.mkdir()
        atomic_json(screen / 'verified.json', {})
        with self.assertRaisesRegex(ValueError, 'practical-v1'):
            pilot.ready(self.root)
        for verdict in ('main_failed', 'screen_failed'):
            atomic_json(screen / 'verdict.json', dict(verdict=verdict))
            pilot.ready(self.root)
        (self.root / 'holdout-lock.json').touch()
        with self.assertRaisesRegex(ValueError, 'blind reservation'):
            pilot.ready(self.root)

    def test_unresolved_and_losses_not_draws(self):
        selection = dict(starts=[dict(original_pv=i) for i in (2, 1, 1)], version='a', checked=4,
                         skipped={}, cost={})
        def arm(result):
            return dict(game=dict(result=result), cost={}, violation=result == 'L')
        data = pilot.summarize(selection, [[arm(a), arm(b)] for a, b in ['UW', 'DW', 'LL']])
        self.assertEqual(data['counts']['other'], {'U': 1, 'W': 1, 'D': 0, 'L': 1})
        self.assertEqual((data['unresolved_pairs'], data['win_draw'], data['reverse_risks']), (1, 1, 1))
        self.assertEqual(data['violation_losses'], 2)
        self.assertEqual(data['next_step'], 'safety_review')

    def test_guard_records_one_wait_with_hysteresis(self):
        # Start, stop below 2 GiB, stay stopped at 2.5 GiB, resume at 3 GiB.
        high, low = 3 * guard.GIB, guard.GIB
        workers = [SimpleNamespace(poll=lambda: None), SimpleNamespace(poll=lambda: 0, returncode=0)]
        with (patch.dict(os.environ, LAB_STATE=str(self.root)), patch.object(guard, 'verify'),
              patch.object(guard.shutil, 'disk_usage', return_value=SimpleNamespace(free=40 * guard.GIB)),
              patch.object(guard, 'available', side_effect=[high, low, high - low // 2, high]),
              patch.object(guard.time, 'sleep'), patch.object(guard, 'stop'),
              patch.object(guard.time, 'monotonic_ns', side_effect=[100, 10_000_000_100]),
              patch.object(guard.subprocess, 'Popen', side_effect=workers) as launch):
            self.assertEqual(guard.main(['paired_pilot', 'v1']), 0)
        self.assertEqual([call.kwargs['env']['LAB_GUARD_WAIT_MS'] for call in launch.call_args_list],
                         ['0', '10000'])

    def test_cli_report_freeze_replay_and_missing_checkpoint(self):
        args = ['paired_pilot', 'v1', '--expect-commit', 'test']
        screen = self.root / 'diagnostics/practical-v1'
        screen.mkdir()
        atomic_json(screen / 'verified.json', {})
        atomic_json(screen / 'verdict.json', dict(verdict='screen_failed'))
        with (patch.object(sys, 'argv', args), patch.object(pilot, 'STATE', self.root),
              patch.object(guard, 'verify', return_value=self.root), patch.object(pilot.signal, 'signal'),
              patch.object(pilot, 'inputs', return_value=self.config),
              patch.object(pilot.fixtures, 'referee', return_value=nullcontext(ask)),
              patch.object(pilot.fixtures, 'opponent', return_value=nullcontext(opponent)) as ref,
              patch.object(uci, 'Engine') as engine, patch.object(uci, 'search', return_value=line()),
              patch('builtins.print')):
            engine.return_value.__enter__.return_value.configure.return_value = ['info string LabPolicy ready']
            pilot.main()
            report = self.folder / 'report.md'
            self.assertIn('涉及未决 1 对', report.read_text())
            self.assertIn('后续主动次选 1/1', report.read_text())
            self.assertEqual(pilot.read(self.folder / 'verified.json')['report'], pilot.digest(report))
            engine.side_effect = ref.side_effect = AssertionError
            pilot.main()
            (self.root / 'holdout-lock.json').touch()
            with self.assertRaisesRegex(ValueError, 'blind reservation'):
                pilot.main()
            args.append('--replay')
            before = {p.name: p.stat().st_mtime_ns for p in self.folder.iterdir()}
            pilot.main()
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in self.folder.iterdir()})
            report.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'report mismatch'):
                pilot.main()
            (self.folder / '01-pv1.json').unlink()
            with self.assertRaisesRegex(ValueError, 'non-contiguous'):
                pilot.main()
            self.assertFalse((self.folder / '01-pv1.json').exists())
