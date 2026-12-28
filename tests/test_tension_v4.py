from contextlib import closing, nullcontext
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

from cloud import tension_v4 as cloud
from lab import tension_v4 as m
from lab.state import atomic_json, fingerprint
if __package__:
    from .test_mid_v3 import ask, roots, mock_line
else:
    from test_mid_v3 import ask, roots, mock_line


class TensionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'tension-v4'
        self.folder.mkdir()
        (self.root / 'cpu.stat').write_text('usage_usec 100\n')
        self.rows = roots()
        self.plan = dict(name='tension-v4', driver='b' * 40, payload=cloud.INPUT, probes=fingerprint(self.rows))
        self.params = (self.plan, 'binary', 'model', SimpleNamespace(PLY_LIMIT=272, validate=lambda *a: None), self.rows)

    def test_exact_boundaries(self):
        self.assertTrue(m.qualifies(96, 24, 1306, 1306))
        for args in [(95, 24, 2000, 2000), (96, 23, 2000, 2000), (96, 24, 1305, 2000), (126, 30, 2000, 1305)]:
            self.assertFalse(m.qualifies(*args))
        self.assertEqual(m.VALUES, dict(r=1305, n=720, c=773))
        for majors in (2, 4, 5):
            for arm in m.ARMS:
                policy = m.policy_for(arm, dict(majors=majors, trigger=96))
                self.assertEqual(policy.gap, 2 if majors > 4 and arm != 'B' else 6)
                self.assertEqual(policy.tension, int(arm != 'B4'))
                line = mock_line(2, policy.gap, majors)
                line['tension']['enabled'] = policy.tension
                m.mid.validate_line(line, majors, policy)
                self.assertEqual(line['trace']['eligible'], str(int(majors > 2)))
                line['tension']['enabled'] ^= 1
                with self.assertRaisesRegex(ValueError, 'tension'):
                    m.mid.validate_line(line, majors, policy)

    def test_true_capture_history_and_latch(self):
        loop = ['a0a1', 'a9a8', 'a1a0', 'a8a9']
        h = loop * 24
        self.assertIsNone(m.roots(h[:-1])['trigger'])
        self.assertEqual(m.roots(h)['trigger'], 96)
        self.assertEqual(m.roots(h + ['a0a1'])['trigger'], 97)
        captured = m.roots(h + ['b2b9', 'a9b9'])
        self.assertEqual((captured['majors'], captured['quiet'], captured['last_capture']), (10, 0, 98))
        self.assertEqual((captured['red'], captured['black']), (5596 - 773, 5596 - 720))
        self.assertEqual(m.policy_for('B4', captured).tension, 0)
        self.assertEqual(m.policy_for('B4', m.roots(h[:12])).tension, 1)
        # A capture on red's 97th ply means black never had its own qualifying root.
        self.assertIsNone(m.roots(h + ['b2b9'])['trigger'])
        recent = m.roots(loop * 18 + ['b2b9', 'a9b9'] + ['a0a1', 'i9i8', 'a1a0', 'i8i9'] * 5 + ['a0a1', 'i9i8'])
        self.assertEqual((recent['ply'], recent['quiet'], recent['trigger']), (96, 22, None))

    def test_prior_unplayed_mirror_and_transposition(self):
        def source(row, part='train', result='black_win'):
            return ('key', ' '.join(row['history']), result, part, 'Xiangqi.com')
        old = self.rows[-1]
        mirror = dict(old, history=[x.translate(m.collect.FILES) for x in old['history']])
        transposed = deepcopy(old)
        h = transposed['history']
        h[0], h[2] = h[2], h[0]
        got = m.candidates([source(self.rows[0])]*1000 + [source(old), source(mirror), source(transposed),
            source(self.rows[2]), source(self.rows[3], result='red_win'), source(self.rows[4], 'valid'),
            source(self.rows[6], 'test'), source(self.rows[8], result='draw')], [old])
        self.assertEqual(got, dict(red=[self.rows[2]], black=[self.rows[3]]))
        for prior in [old, mirror, transposed]:
            with self.assertRaisesRegex(ValueError, 'transposed'):
                m.check_starts(self.rows, [prior])

    def test_independent_gate_and_per_game_unresolved(self):
        def record(r, n):
            game = dict(result=r, reason='test', hist=[r], policy=dict(inferences=50), ms=1, turns=50, quiet_alt=1)
            return dict(part=f'{n:02}-B4', game=game, violation=False, observation=dict(mid_paid=0))
        groups = [{k: record('D', n) for k in m.ARMS} for n in range(1, 17)]
        groups[0]['B4'] = record('W', 1)
        self.assertTrue(m.score(groups)['passed'])
        self.assertEqual(m.score(groups)['paired']['B3']['sign_p'], 0.5)
        groups[0]['B3'] = record('W', 1)
        self.assertFalse(m.score(groups)['passed'])
        groups[1]['B3'] = record('U', 2)
        self.assertTrue(m.score(groups)['passed'])
        groups[2]['B3'] = record('U', 3)
        groups[2]['B4'] = record('U', 3)
        decision = m.score(groups)
        self.assertFalse(decision['passed'])
        self.assertEqual(decision['paired']['B']['new_u'], ['03'])
        self.assertEqual(decision['paired']['B3']['new_u'], [])
        groups[2]['B'] = record('U', 3)
        self.assertTrue(m.score(groups)['passed'])
        for change in [dict(result='U'), dict(result='L'), dict(quiet_alt=0), dict(policy=dict(inferences=49))]:
            copy = deepcopy(groups)
            copy[4]['B4']['game'].update(change)
            self.assertFalse(m.score(copy)['passed'])
        groups[0]['B'] = record('W', 1)
        self.assertFalse(m.score(groups)['passed'])
        groups[0]['B'] = record('D', 1)
        groups[4]['B4']['violation'] = True
        self.assertFalse(m.score(groups)['passed'])
        with self.assertRaises(ValueError):
            m.score(groups[:-1])

    def test_pretrigger_drift_rejected(self):
        row = self.rows[0]
        g = dict(hist=row['history'] + ['b0c2'], result='W', reason='checkmate')
        q = dict(ply=12, majors=12, width=2, trigger=None)
        group = {k: dict(game=deepcopy(g), version='v', limits=[q], observation=dict(trigger=None)) for k in m.ARMS}
        a, b = mock_line(2, 2), mock_line(2, 2)
        b['pv'][0]['n'] += 1
        with patch.object(m.mid, 'compare_pair', return_value=dict(fork=None)):
            cache = SimpleNamespace(lookup=lambda k,*args: a if 'B3' in k else b)
            with self.assertRaisesRegex(ValueError, 'only difference'):
                m.compare(1, row, group, cache)
            group['B4']['game']['hist'][-1] = 'h0g2'
            with self.assertRaisesRegex(ValueError, 'Premature'):
                m.compare(1, row, group, cache)

    def simulate(self, improve, interrupted_arm):
        class Engine:
            def configure(self, **opts):
                self.gap = opts['LabNearEqualCp']
                self.tension = opts['LabTension']
                return ['info string LabPolicy ready']

        def search(engine, hist, depth, width):
            self.assertEqual((depth, width), (17, 2))
            first = 'h0g2' not in hist
            self.assertIn(engine.gap, (2, 6))
            if first:
                self.assertEqual(engine.tension, 1)
            a = mock_line(2, engine.gap)
            if not first:
                a['best'] = 'b0c2' if engine.tension else 'i0i1'
                a['pv'][0]['pv'] = ['i0i1' if engine.tension else 'b0c2']
                a['pv'][1]['pv'] = [a['best']]
            a['tension']['enabled'] = engine.tension
            a.pop('limit_cp')
            return a

        def fixed(req):
            return dict(best='b9c7', dep=14, multi=1, pv=[dict(d=14, i=1, n=1, t=1, pv=['b9c7'], cp=0)])

        def referee(history, **kw):
            if history[-1] in ('b0c2', 'i0i1'):
                win = improve and history[-1] == 'i0i1'
                return dict(terminal=True, winner=('red' if len(history)%2 else 'black') if win else None,
                            reason='checkmate' if win else 'repetition', warned=False)
            state = ask(history, **kw)
            if 'pv' in kw:
                state['move'] = kw['pv'][0]['pv'][0]
            return state

        with (patch.object(m, 'START', 14), patch.object(m, 'QUIET', 14),
              patch.object(m.fixtures, 'referee', side_effect=lambda: nullcontext(referee)),
              patch.object(m.fixtures, 'opponent', side_effect=lambda: nullcontext(fixed)) as opp,
              patch.object(m.uci, 'Engine', side_effect=lambda *a: nullcontext(Engine())) as construct,
              patch.object(m.uci, 'search', side_effect=search) as lookup, patch('sys.stdout', new_callable=StringIO)):
            def run(k):
                return m.run(self.folder, self.params, k, cgroup=self.root)
            with self.assertRaisesRegex(ValueError, 'Freeze'):
                run(4)
            run(0)
            lookup.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Missing tension'):
                run(8)

            def interrupted(*args):
                if lookup.call_count == 2 * (1 + interrupted_arm):
                    raise RuntimeError('simulated interruption')
                return search(*args)

            lookup.side_effect = interrupted
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                run(4)
            self.assertEqual(m.progress(self.folder), interrupted_arm)
            lookup.side_effect = search
            with (patch.object(cloud, 'STATE', self.root), patch.object(cloud, 'FOLDER', self.folder),
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.root / 'summary'))):
                cloud.seal('interrupted')
            with closing(sqlite3.connect(self.folder / 'search.sqlite3')) as db:
                name = m.key(m.ARMS[interrupted_arm], m.mid.effective('B3', 12))
                key = bytes.fromhex(fingerprint([fingerprint(self.plan) + ':' + name, self.rows[0]['history'], 17, 2]))
                db.execute('UPDATE moves SET key=? WHERE key=?', (bytes(32), key))
                db.commit()
                with self.assertRaisesRegex(ValueError, 'Unreachable'):
                    m.check_resume(self.folder, self.params)
                db.execute('DELETE FROM moves WHERE key=?', (bytes(32),))
                db.commit()
            with self.assertRaisesRegex(ValueError, 'Incomplete tension-v4 search cache'):
                m.check_resume(self.folder, self.params)
            self.folder = self.root / 'resume'
            cloud.unpack(self.root / 'interrupted.tar.gz', self.folder, self.plan['driver'])
            m.check_resume(self.folder, self.params)
            for n in (0, 4, 8, 12, 16):
                result = run(n)
            self.assertEqual(lookup.call_count, 96 + 1)  # 48 games x 2 roots plus one interrupted attempt
            with (patch.object(cloud, 'STATE', self.root), patch.object(cloud, 'FOLDER', self.folder),
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.root / 'summary'),
                             GITHUB_OUTPUT=str(self.root / 'outputs'))):
                cloud.seal('trio16')
                self.assertEqual((self.root / 'outputs').read_text(), f'advance={str(improve).lower()}\n')
                with self.assertRaisesRegex(ValueError, 'verified'):
                    cloud.seal('result')
            m.check_resume(self.folder, self.params)
            if improve:
                self.assertIsNone(result)
                for n in (20, 24, 28, 32):
                    result = run(n)
                self.assertEqual(lookup.call_count, 192 + 1)
            else:
                with self.assertRaisesRegex(ValueError, 'locked'):
                    run(20)
            self.assertEqual(result['candidate'], improve)
            self.assertEqual(len(result['groups']), 32 if improve else 16)
            self.assertEqual(result['totals']['B4']['mid_paid'], 0)
            self.assertEqual(result['triggers'], len(result['groups']))
            self.assertEqual(result['groups'][0]['fork']['ply'], 14)
            construct.side_effect = opp.side_effect = lookup.side_effect = AssertionError
            m.verify(self.folder, self.params, publish=True)
            snap = {p.name:m.digest(p) for p in self.folder.iterdir()}
            m.verify(self.folder, self.params)
            self.assertEqual(snap, {p.name:m.digest(p) for p in self.folder.iterdir()})
            m.check_resume(self.folder, self.params)
            record = self.folder / '01-B4.json'
            original = m.read(record)
            old = deepcopy(original)
            old['limits'][1]['tension'] = 1
            atomic_json(record, old)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                m.verify(self.folder, self.params)
            atomic_json(record, original)
            with closing(sqlite3.connect(self.folder / 'search.sqlite3')) as db:
                db.execute('DELETE FROM moves')
                db.commit()
            with self.assertRaisesRegex(ValueError, 'Missing cached search'):
                m.check_resume(self.folder, self.params)
            record.unlink()
            with self.assertRaisesRegex(ValueError, 'out-of-order'):
                m.progress(self.folder)

    def test_only_b_sealed_then_first_batch_stops(self):
        self.simulate(False, 1)

    def test_b_and_b3_sealed_then_two_batches(self):
        self.simulate(True, 2)

    def test_archive_and_run_guards(self):
        for s in ('00-B.json', '33-B3.json', '01-B2.json', '01-BB.json', '../plan.json', 'corpus.sqlite3'):
            self.assertIsNone(cloud.ALLOWED.fullmatch(s))
        for s in ('01-B.json','32-B3.json', '01-B4.json','plan.json','starts.json','search.sqlite3'):
            self.assertIsNotNone(cloud.ALLOWED.fullmatch(s))
        file = self.root / 'result.zip'
        with ZipFile(file, 'w') as z:
            z.writestr('wrong', 'data')
        with self.assertRaisesRegex(ValueError, 'digest'):
            cloud.extract(file, self.root, dict(sha256='00'))
        with self.assertRaisesRegex(ValueError, 'archive'):
            cloud.extract(file, self.root, dict(sha256=m.digest(file)))
        valid = dict(event='push', run_attempt=1, head_sha='b'*40, path='.github/workflows/tension-v4.yml',
                     status='completed', head_branch=cloud.TAG, conclusion='success')
        with patch.object(cloud.runner,'checkout',return_value='b'*40), patch.object(cloud.transfer,'gh') as gh:
            for change in (dict(head_branch='tension-v4'),dict(run_attempt=2),dict(head_sha='x'),dict(conclusion='failure')):
                gh.return_value = json.dumps(dict(valid, **change))
                with self.assertRaises(ValueError):
                    cloud.run_info('123')
            gh.return_value = json.dumps(valid)
            self.assertEqual(cloud.run_info('123')[1], valid)
