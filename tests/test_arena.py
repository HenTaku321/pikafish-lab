from collections import Counter
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lab import arena, fixtures
from lab.arena import Cache, Round, scheduled
from lab.match import Policy, play, select, trace_pick, trial_move


def line(pick=0, width=2, depth=17):
    moves = ['b0c2', 'h0g2', 'b2e2', 'h2e2'][:width]
    pv = [dict(i=i+1, pv=[m], cp=19-i*3, t=11+i, d=depth, n=5000) for i, m in enumerate(moves)]
    trace = dict(bias='0', x1='-1', y1='-1', x2='-1', y2='-1',
                 policy='1', majors='12', pick=str(pick), eligible='1', i='1', j='2', a='0', b='0.1', p2='.4')
    return dict(best=moves[pick], dep=depth, multi=width, pv=pv, trace=trace,
                root_depth=dict(target=depth, min=depth, lines=len(pv), attempts=len(pv), full=0),
                root_lmr=dict(reduced=0, low=0, near=0, maxcut=0, nodes=0),
                root_recheck=dict(enabled=0, first=0, second=0, raised=0, nodes=0),
                natural_clock=dict(enabled=0, count=0, other=0), tension=dict(enabled=0),
                practical=dict(mode=0, restored=0), quiet_checks=dict(enabled=0, searched=0, cutoffs=0))


def ruling(**updates):
    return dict(move='b0c2', tiers=[0, 0], forced=False, warned=False, legalCount=4,
                forbidden=[], adjudicatedDraw=False, adjudicatedDrawMoves=[], forcePv1=False) | updates


class Goal:
    PLY_LIMIT = 16

    @staticmethod
    def validate(data, side, prefix):
        assert data['hist'][:len(prefix)] == prefix

    @staticmethod
    def stop_reason(counts):
        return 'stopped' if counts['L'] or counts['U'] or counts['D'] > 10 else None

    @staticmethod
    def report(root):
        return False, False, 'test'

    @staticmethod
    def weak_material_kind(history, side):
        return None


class ArenaTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / 'test.lab'
        self.model.write_bytes(b'fake')

    def test_style_and_guards(self):
        self.assertEqual(select(line(1), ruling(), True), ('h0g2', 'near_equal'))
        for changes in [dict(warned=True), dict(forced=True), dict(forcePv1=True),
                        dict(forbidden=['h0g2']), dict(adjudicatedDrawMoves=['h0g2']),
                        dict(tiers=[0, 1]), dict(tiers=[2, 0])]:
            self.assertEqual(select(line(1), ruling(**changes), True)[0], 'b0c2')
        for changes in [dict(forbidden=['b0c2']), dict(move='h0g2', tiers=[2, 0])]:
            self.assertEqual(select(line(1), ruling(**changes), True), ('h0g2', 'vary'))
        self.assertEqual(select(line(1), ruling(adjudicatedDraw=True, move='h0g2'), True),
                         ('h0g2', 'adjudicated_draw'))

    def test_sparse_ending_is_inferred_but_not_sampled(self):
        for majors in ['0', '1', '2', '-1', '13']:
            candidate = line(1)
            candidate['trace']['majors'] = majors
            with self.assertRaisesRegex(ValueError, 'material gate'):
                trace_pick(candidate, Policy('B'))
        candidate = line(1)
        candidate['trace']['majors'] = '3'
        self.assertTrue(trace_pick(candidate, Policy('B')))
        candidate = line()
        candidate['trace'].update(majors='2', eligible='0', p2='0')
        stats = Counter()
        move, mode, _ = trial_move([], lambda h, w: candidate, lambda **kw: ruling(), Policy('B'), stats)
        self.assertEqual((move, mode), ('b0c2', 'pv1'))
        self.assertEqual((stats['inferences'], stats['sparse_turns'], stats['eligible'], stats['quiet_alt']),
                         (1, 1, 0, 0))

    def test_control_does_not_replace_the_candidate_scoreboard(self):
        b = Round(Policy('B'), {}, self.model, base=self.root)
        a = Round(Policy('A'), {}, self.model, base=self.root)
        a.publish_progress = False
        b.update(Goal)
        a.update(Goal)
        self.assertTrue((self.root / 'progress.txt').read_text().startswith('B '))
        self.assertTrue((a.root / 'status.json').is_file())

    def test_no_silent_fallback(self):
        self.assertTrue(trace_pick(line(1), Policy('B')))
        for group in ('A', 'B'):
            candidate = line()
            if group == 'A':
                candidate['trace'] = None
            with self.assertRaisesRegex(ValueError, 'root depth trace'):
                trace_pick(candidate, Policy(group, full_root_depth=1))
            candidate['root_depth']['full'] = 1
            self.assertFalse(trace_pick(candidate, Policy(group, full_root_depth=1)))
        for group in ('A', 'B'):
            candidate = line()
            if group == 'A':
                candidate['trace'] = None
            with self.assertRaisesRegex(ValueError, 'natural clock trace'):
                trace_pick(candidate, Policy(group, natural_clock=1))
            candidate['natural_clock'].update(enabled=1, count=99, other=100)
            self.assertFalse(trace_pick(candidate, Policy(group, natural_clock=1)))
            candidate['natural_clock']['count'] = 100
            with self.assertRaisesRegex(ValueError, 'live referee position'):
                trace_pick(candidate, Policy(group, natural_clock=1))
        for group in ('A', 'B'):
            candidate = line()
            if group == 'A':
                candidate['trace'] = None
            with self.assertRaisesRegex(ValueError, 'tension trace'):
                trace_pick(candidate, Policy(group, tension=1))
            candidate['tension']['enabled'] = 1
            self.assertFalse(trace_pick(candidate, Policy(group, tension=1)))
        for group in ('A', 'B'):
            candidate = line()
            if group == 'A':
                candidate['trace'] = None
            candidate['root_depth']['full'] = 1
            with self.assertRaisesRegex(ValueError, 'root recheck trace'):
                trace_pick(candidate, Policy(group, full_root_depth=1, root_recheck=1))
            candidate['root_recheck']['enabled'] = 1
            self.assertFalse(trace_pick(candidate, Policy(group, full_root_depth=1, root_recheck=1)))
        for group in ('A', 'B'):
            candidate = line()
            if group == 'A':
                candidate['trace'] = None
            with self.assertRaisesRegex(ValueError, 'quiet checks trace'):
                trace_pick(candidate, Policy(group, quiet_checks=1))
            candidate['quiet_checks'].update(enabled=1, searched=7, cutoffs=2)
            self.assertFalse(trace_pick(candidate, Policy(group, quiet_checks=1)))
        for value, policy in [(line(1), Policy('A')), (line() | {'trace': None}, Policy('B')),
                              (line(1), Policy('B', gap=2)), (line(1), Policy('B', top=18)),
                              (line(1) | {'best': 'b0c2'}, Policy('B'))]:
            with self.assertRaises(ValueError):
                trace_pick(value, policy)
        self.assertFalse(trace_pick(line() | {'trace': None}, Policy('A')))
        for args in [dict(weight=0), dict(pressure=97), dict(tau=0), dict(top=41), dict(gap=7),
                     dict(full_root_depth=2), dict(natural_clock=2), dict(tension=2),
                     dict(root_recheck=1), dict(full_root_depth=1, root_recheck=2), dict(quiet_checks=2)]:
            with self.assertRaises(ValueError):
                Policy('B', **args)

    def test_widen_counts_time_not_style(self):
        stats = Counter()
        move, mode, _ = trial_move([], lambda h, w: line(1, w),
                                   lambda **kw: ruling(forbidden=['b0c2', 'h0g2']), Policy('B'), stats)
        self.assertEqual((move, mode), ('b2e2', 'vary'))
        self.assertEqual((stats['ms'], stats['quiet_alt'], stats['inferences']), (26, 0, 1))

    def test_opening_color_and_opponent_switch(self):
        history = ['a0a1'] * 12 + ['b0c2', 'b9c7', 'b2e2', 'b7e7']
        for winner, side, plies in [('red', 'black', 13), ('black', 'red', 12)]:
            row = dict(winner_side=winner, uci_moves=[])
            self.assertEqual(fixtures.opening(row, lambda **kw: {'history': history}),
                             (side, history[:plies], history))
        called = []

        def fixed(h, w):
            called.append((len(h), w))
            return {'best': 'h9g7'}

        def ask(**kw):
            return ruling() if 'pv' in kw else {'terminal': False, 'winner': None}

        result = play(history, history[:12], 'red', fixed, lambda h, w: line(), ask, Goal, Policy('B'))
        self.assertEqual(result['hist'][12:], ['b0c2', 'b9c7', 'b0c2', 'h9g7'])
        self.assertEqual(called, [(15, 1)])
        self.assertEqual((result['result'], result['ms'], result['turns']), ('U', 24, 2))

    def test_cache_replay_and_isolation(self):
        path = self.root / 'test.sqlite3'
        cache = Cache(path)
        for ns, pick in [('reference', 0), ('model', 1)]:
            self.assertEqual(cache.lookup(ns, [], 17, 2, lambda: line(pick)), line(pick))
        cache.close()
        cache = Cache(path, replay=True)
        self.addCleanup(cache.close)
        self.assertEqual(cache.lookup('reference', [], 17, 2, None), line(0))
        for ns, hist, depth, width in [('new', [], 17, 2), ('model', [], 14, 2),
                                       ('model', ['b2e2'], 17, 2), ('model', [], 17, 1)]:
            with self.assertRaisesRegex(ValueError, 'Missing cached'):
                cache.lookup(ns, hist, depth, width, None)

    def test_sequential_stops_replay_and_resume(self):
        rows = [{'id': str(i)} for i in range(1, 14)]
        calls = []

        def arms(replay=False):
            return [Round(Policy(g), {}, self.model, replay, self.root) for g in 'AB']

        def pair(arm, split, i, row):
            g = arm.policy.group
            calls.append((g, i))
            t = dict(result='U' if g == 'A' else 'D', policy={'inferences': int(g == 'B')},
                     quiet_alt=0, turns=1, ms=11)
            return dict(trial=t, old=t, version=arm.version, index=i, split=split, id=row['id'])

        scheduled(arms(), Goal, 'main', rows, pair, 2)
        scheduled(arms(), Goal, 'main', rows, pair)
        expected = [('B', 1), ('A', 1)] + [('B', j) for j in range(2, 12)]
        self.assertEqual(calls, expected)
        calls.clear()
        scheduled(arms(), Goal, 'main', rows, pair)
        self.assertFalse(calls)
        scheduled(arms(True), Goal, 'main', rows, pair)
        self.assertEqual(calls, expected)
        with self.assertRaisesRegex(ValueError, 'Holdout locked'):
            scheduled(arms()[1:], Goal, 'holdout', rows, pair)
        root = arms()[1].root
        self.assertNotEqual(root, Round(Policy('B', tau=3), {}, self.model, base=self.root).root)
        self.assertNotEqual(root, Round(Policy('B', initiative=1), {}, self.model, base=self.root).root)
        self.assertNotEqual(root, Round(Policy('B', full_root_depth=1), {}, self.model, base=self.root).root)
        self.assertNotEqual(root, Round(Policy('B', quiet_checks=1), {}, self.model, base=self.root).root)
        self.assertNotEqual(
            Round(Policy('B', full_root_depth=1), {}, self.model, base=self.root).root,
            Round(Policy('B', full_root_depth=1, root_recheck=1), {}, self.model, base=self.root).root)
        self.model.write_bytes(b'new')
        self.assertNotEqual(root, arms()[1].root)
        (arms()[0].root / 'main/003.json').write_text(json.dumps({}))
        with self.assertRaisesRegex(ValueError, 'Non-contiguous'):
            scheduled(arms(), Goal, 'main', rows, pair)

    def test_candidate_stop_ends_paired_round_including_on_resume(self):
        rows = [{'id': str(i)} for i in range(1, 14)]
        for result, stop_at in [('L', 2), ('U', 2), ('D', 11)]:
            with self.subTest(result=result):
                calls = []

                def arms(groups='AB', replay=False):
                    return [Round(Policy(g), {'case': result}, self.model, replay, self.root)
                            for g in groups]

                def pair(arm, split, i, row):
                    g = arm.policy.group
                    calls.append((g, i))
                    trial = dict(result=result if g == 'B' and (result == 'D' or i == stop_at) else 'W',
                                 policy={'inferences': int(g == 'B')}, quiet_alt=0, turns=1, ms=11)
                    return dict(trial=trial, old=trial, version=arm.version, index=i, split=split, id=row['id'])

                scheduled(arms(), Goal, 'main', rows, pair, limit=stop_at - 1)
                scheduled(arms(), Goal, 'main', rows, pair)
                expected = [(g, i) for i in range(1, stop_at) for g in 'BA'] + [('B', stop_at)]
                self.assertEqual(calls, expected)
                a, b = arms()
                self.assertFalse((a.root / f'main/{stop_at:03}.json').exists())
                self.assertTrue((b.root / f'main/{stop_at:03}.json').is_file())

                # Simulate a stale status after the decisive pair has already been committed.
                (b.root / 'status.json').write_text('{"stop": null}')
                calls.clear()
                scheduled([a, b], Goal, 'main', rows, pair)
                self.assertFalse(calls)
                self.assertEqual(json.loads((b.root / 'status.json').read_text())['stop'], 'stopped')

                scheduled(arms('B', replay=True), Goal, 'main', rows, pair)
                self.assertEqual(calls, [item for item in expected if item[0] == 'B'])
                calls.clear()
                scheduled(arms(replay=True), Goal, 'main', rows, pair)
                self.assertEqual(calls, expected)

    def test_stopped_resume_does_not_start_match_workers(self):
        class KitGoal(Goal):
            SIZES = {'main': 1}

        inputs = {'adapter': {'legacy': 'test'}}
        b = Round(Policy('B'), inputs, self.model, base=self.root)
        (b.root / 'main').mkdir()
        trial = dict(result='U', policy={'inferences': 1}, quiet_alt=0, turns=1, ms=11)
        (b.root / 'main/001.json').write_text(json.dumps(dict(
            id='game', version=b.version, index=1, split='main', trial=trial)))
        (b.root / 'status.json').write_text('{"stop": null}')
        playing = self.root / 'playing.json'
        playing.write_text('{"group": "A", "index": 1}')
        (self.root / 'manifest.json').write_text('{"games": [{"id": "game", "winner_side": "red"}]}')
        (self.root / 'games.rank0.iccs').write_text('b0c2\n')
        (self.root / 'precise-candidates.jsonl').write_text('{"g": 1, "r": 7}\n')
        with (patch.object(arena, 'STATE', self.root),
              patch.object(arena, 'Round', partial(Round, base=self.root)),
              patch.object(arena, 'checked_model', return_value=self.model),
              patch.object(arena, 'provenance', return_value=inputs),
              patch.object(fixtures, 'verify_kit', return_value=(KitGoal, {})),
              patch.object(fixtures, 'MAIN', self.root),
              patch.object(fixtures, 'BLIND', self.root / 'blind-must-not-open.json'),
              patch.object(fixtures, 'referee', side_effect=AssertionError('Referee started')),
              patch.object(arena, 'Cache', side_effect=AssertionError('Search cache opened')),
              patch.object(arena.uci, 'Engine', side_effect=AssertionError('Engine started'))):
            control, candidate = arena.matches(None, [Policy('A'), b.policy])
        self.assertEqual(candidate['stop'], 'stopped')
        self.assertEqual(candidate['counts']['main'], {'U': 1})
        self.assertFalse(control['counts']['main'])
        self.assertEqual(json.loads(playing.read_text()), {'playing': False})

    def test_blind_reservation_pins_one_version_before_manifest_read(self):
        first = Round(Policy('B'), {}, self.model, base=self.root)
        replay = Round(first.policy, {}, self.model, replay=True, base=self.root)
        other = Round(Policy('B', seed=2), {}, self.model, base=self.root)
        lock = self.root / 'holdout-lock.json'
        source = self.root / 'synthetic-blind.json'
        with patch.object(fixtures, 'BLIND', source):
            with self.assertRaisesRegex(ValueError, 'Missing holdout reservation'):
                arena.open_holdout(replay)
            self.assertFalse(lock.exists())
            # A failed manifest read must not let a different version take over.
            with self.assertRaises(FileNotFoundError):
                arena.open_holdout(first)
            self.assertEqual(json.loads(lock.read_text()), {'version': first.version})
            with self.assertRaisesRegex(ValueError, 'different frozen version'):
                arena.open_holdout(other)
            with self.assertRaisesRegex(ValueError, 'No frozen holdout'):
                arena.open_holdout(replay)
            source.write_bytes(b'synthetic data')
            self.assertEqual(arena.open_holdout(first), b'synthetic data')
            self.assertEqual(arena.open_holdout(replay), b'synthetic data')
            source.write_bytes(b'changed data')
            with self.assertRaisesRegex(ValueError, 'Frozen blind manifest changed'):
                arena.open_holdout(replay)
            lock.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing holdout reservation'):
                arena.open_holdout(other)
