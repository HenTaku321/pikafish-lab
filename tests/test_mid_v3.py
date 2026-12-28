from contextlib import nullcontext
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cloud import mid_v3 as cloud
from lab import mid_v3 as m, mid_review as review
from lab.match import select
from lab.state import atomic_json, fingerprint
if __package__:
    from .test_paired_pilot import ask, line
else:
    from test_paired_pilot import ask, line


def roots():
    # Six independent pawn/knight advances per color; no capture at either candidate.
    result = []
    for n in range(32):
        h = []
        for i, f in enumerate('acegi'):
            h += [f+'3'+f+'4' if n & (1 << i) else f+'3'+f+'5', f+'6'+f+'5' if n & (1 << i) else f+'6'+f+'4']
        h += ['a0a1', 'a9a8']
        if n % 2:
            h += ['a1a2']
        result.append(dict(history=h, side='black' if n % 2 else 'red'))
    return result


def mock_line(gap, limit, majors=12):
    allowed = int(gap <= limit and majors > 2)
    a = line(allowed, allowed)
    a['pv'][1]['cp'] = 6 - gap
    a['trace']['majors'] = str(majors)
    a['limit_cp'] = limit
    return a


class MidTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'mid-v3'
        self.folder.mkdir()
        (self.root / 'cpu.stat').write_text('usage_usec 100\n')
        self.rows = roots()
        self.plan = dict(name='mid-v3', driver='b' * 40, payload=cloud.INPUT, probes=fingerprint(self.rows))
        self.params = (self.plan, 'binary', 'model', SimpleNamespace(PLY_LIMIT=272, validate=lambda *a: None), self.rows)

    def test_stage_streaks_and_mates(self):
        def trace(seq, result='U'):
            return review.stages([dict(cp=c, ply=i*2, mate=3 if c is None else None, mode='pv1', gap=0,
                                      move='a0a1', reply=None, expected=None, captures=[]) for i,c in enumerate(seq)], result)
        self.assertEqual(trace([40, None, 41])['category'], 'never')
        self.assertEqual(trace([40, 40, 15, 16])['category'], 'held')
        t = trace([40, 41, 16, 15, 15, None, 40])
        self.assertEqual((t['category'], t['established'], t['dropped'], t['mate_turns']), ('fell', 2, 8, 1))
        self.assertEqual([w['ply'] for w in t['before_drop']], [2, 4])
        self.assertEqual(trace([50, 50, 0, 0], 'W')['category'], 'won')

    def test_dynamic_boundary_same_root_and_sparse(self):
        for majors in (2, 3, 4, 5, 12):
            for gap in (0, 2, 3, 6):
                x, y = [m.effective(a, majors) for a in m.ARMS]
                self.assertEqual((x.gap, y.gap), (6, 2 if majors > 4 else 6))
                a, b = (mock_line(gap, p.gap, majors) for p in (x, y))
                m.same_root(a, b)
                m.validate_line(b, majors, y)
                self.assertNotEqual(m.key('B', majors), m.key('B3', majors))
        a, b = mock_line(3, 6), mock_line(3, 2)
        with self.assertRaises(ValueError):
            m.validate_line(a, 12, y)
        with self.assertRaises(ValueError):
            m.validate_line(dict(a, limit_cp=2), 12, y)
        b['pv'][0]['n'] += 1
        with self.assertRaisesRegex(ValueError, 'only difference'):
            m.same_root(a, b)
        with self.assertRaises(ValueError):
            m.validate_line(mock_line(2, 2, 4), 5, y)

    def test_no_style_credit_for_forced_or_forbidden(self):
        data = ask([], pv=[])
        for change in (dict(forced=True), dict(warned=True), dict(forbidden=['h0g2']),
                       dict(tiers=[0, 1]), dict(adjudicatedDrawMoves=['h0g2'])):
            self.assertNotEqual(select(mock_line(2, 2), dict(data, **change), True)[1], 'near_equal')

    def test_split_and_integrity(self):
        m.check_starts(self.rows)
        colors = {k:self.rows[i::2] for i,k in enumerate(('red','black'))}
        self.assertEqual(m.select(colors, ask), self.rows)
        with self.assertRaises(ValueError):
            m.select(colors, lambda **kw: dict(terminal=False, warned=True))
        with self.assertRaises(ValueError):
            m.check_starts([self.rows[2], *self.rows[1:]])
        with self.assertRaises(ValueError):
            m.check_starts([dict(self.rows[0], player='x'), *self.rows[1:]])
        with self.assertRaises(ValueError):
            m.check_starts(self.rows[::-1])
        with self.assertRaisesRegex(ValueError, 'payload'):
            cloud.config(dict(starts=self.rows))

    def test_exclusions_partition_and_mirrors(self):
        def rec(n, row, part='train', result='black_win'):
            return (str(n), ' '.join(row['history'] + ['a1a2'] * 8), result, part, 'Xiangqi.com')
        base = rec(0, self.rows[0])
        mirror = list(base)
        mirror[1] = base[1].translate(m.collect.FILES)
        swapped = list(base)
        moves = swapped[1].split()
        moves[0], moves[2] = moves[2], moves[0]
        swapped[1] = ' '.join(moves)
        got = m.candidates([base]*1000 + [mirror, swapped, rec(2, self.rows[2]),
            rec(3, self.rows[3], result='red_win'), rec(4, self.rows[4], 'test'),
            rec(6, self.rows[6], result='draw'), rec(8, self.rows[8], 'valid')])
        self.assertEqual(got, dict(red=[self.rows[2]], black=[self.rows[3]]))

    def test_only_first_1800(self):
        db = self.root / 'corpus.sqlite3'
        with m.closing(sqlite3.connect(db)) as conn:
            conn.execute('create table games(hash,moves,result,part,source)')
            rows = [(str(n),'a0a1 '*20,'draw','train','Xiangqi.com') for n in range(1801)]
            conn.executemany('insert into games values(?,?,?,?,?)', rows)
            conn.commit()
        with (patch.object(m, 'CORPUS', fingerprint(rows[:1800])), patch.object(m.collect, 'split', return_value='train'),
              patch.object(m.collect, 'game_hash', side_effect=[str(i) for i in range(1800)]),
              patch.object(m, 'candidates') as select_rows):
            m.sample(db)
            select_rows.assert_called_once_with(rows[:1800])

    def test_each_gate_is_independent(self):
        def arm(r):
            g = dict(result=r, reason='test', hist=[r], policy=dict(inferences=50), ms=1, turns=50, quiet_alt=1)
            return dict(game=g, violation=False, observation=dict(mid_paid=0))
        pairs = [dict(B=arm('D'), B3=arm('W' if n==0 else 'D')) for n in range(16)]
        pairs[1]['B'] = arm('U')
        self.assertTrue(m.score(pairs)['passed'])
        for change in [dict(result='U'), dict(result='L'), dict(quiet_alt=0), dict(policy=dict(inferences=49))]:
            copy = deepcopy(pairs)
            copy[2]['B3']['game'].update(change)
            self.assertFalse(m.score(copy)['passed'])
        pairs[3]['B3']['violation'] = True
        self.assertFalse(m.score(pairs)['passed'])
        self.assertEqual(m.score(pairs)['paired']['sign_p'], 0.5)
        with self.assertRaises(ValueError):
            m.score(pairs[:-1])

    def simulate(self, improve):
        class Engine:
            def __init__(self, *a):
                self.gap = None
            def configure(self, **kw):
                self.gap = kw.get('LabNearEqualCp')
                return ['info string LabPolicy ready']
        def search(engine, hist, depth, width):
            start = 13 if hist[12:13] == ['a1a2'] else 12
            first = len(hist) == start
            # First fork: B picks PV2, B3 must pick PV1. Second turn permits both.
            a = mock_line(3 if first else 2, engine.gap)
            if not first:
                a['pv'][0]['pv'] = ['a1a0' if start == 12 else 'a2a1']
                a['pv'][1]['pv'] = ['i0i1']
                a['best'] = 'i0i1'
            a.pop('limit_cp')
            return a
        def fixed(req):
            return dict(best='b9c7', dep=14, multi=1, pv=[dict(d=14,i=1,n=1,t=1,pv=['b9c7'],cp=0)])
        def referee(history, **kw):
            if history[-1:] == ['i0i1']:
                win = improve and history[-3] == 'b0c2'
                return dict(terminal=True, winner=('red' if len(history)%2 else 'black') if win else None,
                            reason='checkmate' if win else 'repetition', warned=False)
            state = ask(history, **kw)
            if 'pv' in kw:
                state['move'] = kw['pv'][0]['pv'][0]
            return state
        with (patch.object(m.fixtures, 'referee', side_effect=lambda: nullcontext(referee)),
              patch.object(m.fixtures, 'opponent', side_effect=lambda: nullcontext(fixed)) as opp,
              patch.object(m.uci, 'Engine', side_effect=lambda *a: nullcontext(Engine())) as construct,
              patch.object(m.uci, 'search', side_effect=search) as lookup, patch('sys.stdout', new_callable=StringIO)):
            def run(k):
                return m.run(self.folder, self.params, k, cgroup=self.root)
            with self.assertRaisesRegex(ValueError, 'Freeze'):
                run(4)
            run(0)
            lookup.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Missing mid'):
                run(8)
            # Stop between the first and second search of arm B3. Restore the
            # half-pair from its actual archive without repeating a live search.
            def interrupted(*args):
                if lookup.call_count == 4:
                    raise RuntimeError('simulated interruption')
                return search(*args)
            lookup.side_effect = interrupted
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                run(4)
            self.assertEqual(m.progress(self.folder), 1)
            lookup.side_effect = search
            with (patch.object(cloud, 'STATE', self.root), patch.object(cloud, 'FOLDER', self.folder),
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.root / 'summary'))):
                cloud.seal('interrupted')
            with m.closing(sqlite3.connect(self.folder / 'search.sqlite3')) as db:
                db.execute('DELETE FROM moves WHERE key=?', (bytes.fromhex(fingerprint([
                    fingerprint(self.plan) + ':' + m.key('B3', 12), self.rows[0]['history'], 17, 2])),))
                db.commit()
            with self.assertRaisesRegex(ValueError, 'Incomplete mid-v3 search cache'):
                m.check_resume(self.folder, self.params)
            self.folder = self.root / 'resume'
            cloud.unpack(self.root / 'interrupted.tar.gz', self.folder, self.plan['driver'])
            m.check_resume(self.folder, self.params)
            for n in (0, 4, 8, 12, 16):
                result = run(n)
            self.assertEqual(lookup.call_count, 64 + 1)  # +1 failed attempt
            with (patch.object(cloud, 'STATE', self.root), patch.object(cloud, 'FOLDER', self.folder),
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.root / 'summary'),
                             GITHUB_OUTPUT=str(self.root / 'outputs'))):
                cloud.seal('pair16')
                self.assertEqual((self.root / 'outputs').read_text(), f'advance={str(improve).lower()}\n')
                with self.assertRaisesRegex(ValueError, 'verified'):
                    cloud.seal('result')
            m.check_resume(self.folder, self.params)
            if improve:
                self.assertIsNone(result)
                for n in (20, 24, 28, 32):
                    result = run(n)
            else:
                with self.assertRaisesRegex(ValueError, 'locked'):
                    run(20)
            self.assertEqual(result['candidate'], improve)
            self.assertEqual(len(result['pairs']), 32 if improve else 16)
            self.assertEqual(result['totals']['B3']['mid_paid'], 0)
            self.assertEqual(result['pairs'][0]['fork']['gap'], 3)
            construct.side_effect = opp.side_effect = lookup.side_effect = AssertionError
            m.verify(self.folder, self.params, publish=True)
            snap = {p.name:m.digest(p) for p in self.folder.iterdir()}
            m.verify(self.folder, self.params)
            self.assertEqual(snap, {p.name:m.digest(p) for p in self.folder.iterdir()})
            m.check_resume(self.folder, self.params)
            record = self.folder / '01-B3.json'
            original = m.read(record)
            old = deepcopy(original)
            old['limits'][0][2] = 6
            atomic_json(record, old)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                m.verify(self.folder, self.params)
            atomic_json(record, original)
            with m.closing(sqlite3.connect(self.folder / 'search.sqlite3')) as db:
                db.execute('DELETE FROM moves')
                db.commit()
            with self.assertRaisesRegex(ValueError, 'Missing cached search'):
                m.check_resume(self.folder, self.params)
            record.unlink()
            with self.assertRaisesRegex(ValueError, 'out-of-order'):
                m.progress(self.folder)

    def test_first_batch_fails_and_stops(self):
        self.simulate(False)

    def test_two_batches_verified(self):
        self.simulate(True)

    def test_archive_and_run_guards(self):
        for s in ('00-B.json', '33-B3.json', '01-B2.json', '01-BB.json', '../plan.json', 'corpus.sqlite3'):
            self.assertIsNone(cloud.ALLOWED.fullmatch(s))
        for s in ('01-B.json','32-B3.json','plan.json','starts.json','search.sqlite3'):
            self.assertIsNotNone(cloud.ALLOWED.fullmatch(s))
        file = self.root / 'result.zip'
        with ZipFile(file, 'w') as z:
            z.writestr('wrong', 'data')
        with self.assertRaisesRegex(ValueError, 'digest'):
            cloud.extract(file, self.root, dict(sha256='00'))
        with self.assertRaisesRegex(ValueError, 'archive'):
            cloud.extract(file, self.root, dict(sha256=m.digest(file)))
        valid = dict(event='push', run_attempt=1, head_sha='b'*40, path='.github/workflows/mid-v3.yml',
                     status='completed', head_branch=cloud.TAG, conclusion='success')
        with patch.object(cloud.runner,'checkout',return_value='b'*40), patch.object(cloud.transfer,'gh') as gh:
            for change in (dict(head_branch='mid-v3'),dict(run_attempt=2),dict(head_sha='x'),dict(conclusion='failure')):
                gh.return_value = json.dumps(dict(valid, **change))
                with self.assertRaises(ValueError):
                    cloud.run_info('123')
            gh.return_value = json.dumps(valid)
            self.assertEqual(cloud.run_info('123')[1], valid)
