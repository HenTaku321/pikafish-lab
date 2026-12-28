from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import json
import os
import unittest

from cloud import paired_v2 as cloud
from lab import paired_pilot as pilot, paired_v2 as v2
from lab.paths import digest
from lab.state import atomic_json, fingerprint
if __package__:
    from .test_paired_pilot import ask, line, opponent, validate
else:
    from test_paired_pilot import ask, line, opponent, validate


class PairedV2Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'pilot'
        self.folder.mkdir()
        (self.root / 'cpu.stat').write_text('usage_usec 17\n')
        self.rows = []
        for n in range(32):
            history = []
            for i in range(3):
                f = 'aceg'[n // 4**i % 4]
                history += [f + '3' + f + '4', 'a9a8', f + '4' + f + '3', 'a8a9']
            self.rows.append(dict(history=history, side='red', id=str(n)))
        self.goal = SimpleNamespace(PLY_LIMIT=16, weak_material_kind=lambda h, s: None, validate=validate)
        self.plan = dict(name='paired-pilot-v2', driver='a' * 40, payload=cloud.INPUT)
        self.params = self.plan, 'binary', 'model', self.goal, self.rows
        self.prior = dict(counts={k: dict(W=2, D=3, L=0, U=3) for k in ('original', 'other')})

    def test_no_duplicate_openings_or_shortfall(self):
        rows = [self.rows[0], dict(self.rows[0], id='new'), *self.rows[1:]]
        result = v2.select(rows, ask, lambda *_: line())
        self.assertEqual((result['checked'], result['skipped']), (33, {'opening_already_selected': 1}))
        starts = result['starts']
        self.assertEqual(len({r['opening'] for r in starts}), 32)
        self.assertEqual([r['fold'] for r in starts], [1, 2] * 16)
        self.assertTrue(all(r['prediction']['pv'] == 2 for r in starts))
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            v2.select(rows[:-1], ask, lambda *_: line())

    def test_probes_seed_exclusion_and_mirror(self):
        games = []
        for row in self.rows:
            history = row['history'] + ['a3a4', 'a6a5', 'c3c4', 'c6c5', 'e3e4', 'e6e5', 'g3g4', 'g6g5']
            games.append([row['id'], 'black_win', ' '.join(history)])
        games += [['draw', 'draw', '']]
        old = pilot.probes(games)[:1]
        with patch.object(v2, 'CHECKED', 1), patch.object(v2, 'PRIOR_PROBES', fingerprint(old)):
            rows = v2.probes(games)
            self.assertTrue(rows)
            self.assertEqual(rows, v2.probes(games[::-1]))
            self.assertNotIn(v2.opening(old[0]), {v2.opening(r) for r in rows})
            self.assertEqual(len(rows), len({v2.root_key(r['history']) for r in rows}))
            for row in rows:
                self.assertEqual(row['side'], 'red')
                self.assertIn(len(row['history']), (12, 14, 16, 18))
                self.assertEqual(row['history'], games[int(row['id'])][2].split()[:len(row['history'])])
        self.assertEqual(v2.root_key(['a3a4']), v2.root_key(['i3i4']))
        with self.assertRaisesRegex(ValueError, 'sampling drift'):
            v2.probes(games)

    def test_root_only_rule_and_fallback(self):
        defensive = dict(pv=['a3a4', 'a6a5', 'c3c4', 'c6c5', 'g3g4', 'g6g5'])
        attack = dict(pv=['e3e4', 'a6a5', 'e4e5', 'c6c5', 'e5e6', 'g6g5'])
        row = dict(history=[], side='red', original_pv=1, pv=[defensive, attack])
        self.assertEqual(v2.predict(row)['pv'], 2)
        self.assertEqual(v2.predict(row), v2.predict(dict(row, result='L', reply='a9a8', end_score_cp=-100)))
        self.assertEqual(v2.predict(dict(row, pv=[defensive, dict(pv=attack['pv'][:5])]))['pv'], 1)
        self.assertEqual(v2.features(row, attack)['pressure'], [0, 1, 1])
        self.assertEqual(v2.features(row, dict(pv=['a0a1', 'a9a8', 'a1a0', 'a8a9']))['repeats'], 1)
        self.assertEqual(v2.features(dict(row, side='black'),
                         dict(pv=['e6e5', 'a3a4', 'e5e4', 'c3c4', 'e4e3', 'g3g4']))['pressure'], [0, 1, 1])

    def test_paired_test_does_not_cancel_new_bad(self):
        gain = dict(original='D', predicted='W', switch=True)
        loss = dict(original='W', predicted='U', switch=True)
        self.assertEqual(v2.compare([gain] * 5)['sign_p'], 1/32)
        self.assertEqual(v2.compare([gain, loss]), dict(switches=2, pairs=2, net=0, gains=1, risks=1,
                                                       sign_p=0.75, new_bad=1))
        self.assertEqual(v2.compare([dict(original='U', predicted='U', switch=False)])['sign_p'], 1)

    def test_stages_resume_and_audit_no_live_search(self):
        def candidate(engine, hist, depth, width):
            value = line()
            if len(hist) == 14:
                value['pv'][0]['pv'] = ['a3a4']
                value['pv'][1]['pv'] = ['c3c4']
                value['best'] = 'c3c4'
            return value

        def referee(history, **kw):
            if len(history) == 15:
                won = history[12] == 'b0c2'
                return dict(terminal=True, winner='red' if won else None,
                            reason='checkmate' if won else 'repetition', warned=False)
            return ask(history, **kw)

        with (patch.object(v2.fixtures, 'referee', side_effect=lambda: nullcontext(referee)),
              patch.object(v2.fixtures, 'opponent', side_effect=lambda: nullcontext(opponent)) as fixed,
              patch.object(pilot.uci, 'Engine') as engine,
              patch.object(pilot.uci, 'search', side_effect=candidate) as search,
              patch('builtins.print')):
            engine.return_value.__enter__.return_value.configure.return_value = ['info string LabPolicy ready']
            def play(n):
                return v2.run(self.folder, self.params, self.prior, n, cgroup=self.root)
            with self.assertRaisesRegex(ValueError, 'Freeze'):
                play(8)
            play(0)
            self.assertEqual(len(pilot.read(self.folder / 'starts.json')['starts']), 32)
            self.assertEqual(search.call_count, 32)
            fixed.assert_not_called()
            play(8)
            self.assertEqual(len(list(self.folder.glob('*-pv*.json'))), 16)
            with (patch.object(cloud, 'STATE', self.root), patch.object(cloud, 'FOLDER', self.folder),
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.root / 'summary'))):
                cloud.seal('interrupted')
            self.folder = self.root / 'resumed'
            cloud.unpack(self.root / 'interrupted.tar.gz', self.folder, self.plan['driver'])
            for n in (0, 8, 16, 24):
                play(n)
            result, md = play(32)
            self.assertEqual(search.call_count, 32 * 3)
            self.assertEqual(result['counts']['predicted'], dict(W=0, D=32, L=0, U=0))
            self.assertEqual(result['combined']['original']['D'], 35)
            self.assertFalse(result['signal'])
            self.assertEqual(result['test']['style_turns'], 32)
            self.assertEqual(result['test']['quiet_alt'], 32)
            engine.side_effect = fixed.side_effect = search.side_effect = AssertionError
            v2.verify(self.folder, self.params, self.prior, publish=True)
            self.assertEqual(md, (self.folder / 'report.md').read_text())
            snapshot = {p.name: digest(p) for p in self.folder.iterdir()}
            v2.verify(self.folder, self.params, self.prior)
            self.assertEqual(snapshot, {p.name: digest(p) for p in self.folder.iterdir()})
            starts = pilot.read(self.folder / 'starts.json')
            starts['starts'][0]['prediction']['pv'] = 1
            atomic_json(self.folder / 'starts.json', starts)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                play(32)
            (self.folder / '23-pv2.json').unlink()
            with self.assertRaisesRegex(ValueError, 'out-of-order'):
                play(32)

    def test_allowlist_and_lock(self):
        for name in ('00-pv1.json', '33-pv2.json', '01-pv3.json', '../plan.json', 'blind.json', 'corpus.sqlite3'):
            self.assertIsNone(cloud.ALLOWED.fullmatch(name))
        for name in ('32-pv2.json', '10-pv1.json', '01-pv1.json', 'search.sqlite3'):
            self.assertIsNotNone(cloud.ALLOWED.fullmatch(name))
        with patch.object(cloud, 'STATE', self.root), patch.object(cloud.subprocess, 'check_output', return_value='inactive'):
            with self.assertRaises(ValueError):
                cloud.stopped()
            (self.root / 'STOP').touch()
            cloud.stopped()
            (self.root / 'holdout-lock.json').touch()
            with self.assertRaises(ValueError):
                cloud.stopped()
        with self.assertRaisesRegex(ValueError, 'payload'):
            cloud.config(dict(prefixes=self.rows, prior=self.prior))

    def test_bound_artifact(self):
        tgz = self.root / 'result.tar.gz'
        cloud.pack.archive(tgz, {'plan.json': json.dumps(self.plan).encode(), 'search.sqlite3': b'db'})
        packed = self.root / 'result.zip'
        with ZipFile(packed, 'w') as fp:
            fp.write(tgz, tgz.name)
        info = dict(driver=self.plan['driver'], sha256=digest(packed))
        with self.assertRaisesRegex(ValueError, 'digest'):
            cloud.extract(packed, self.folder, dict(info, sha256='0' * 64))
        cloud.extract(packed, self.folder, info)
        self.assertEqual(pilot.read(self.folder / 'paired-pilot-v2/plan.json'), self.plan)
        with self.assertRaisesRegex(ValueError, 'driver'):
            cloud.unpack(tgz, self.root / 'wrong', 'f' * 40)

    def test_reject_reruns_and_wrong_tag(self):
        with (patch.dict(os.environ, GITHUB_RUN_ATTEMPT='2', GITHUB_REF_NAME=cloud.TAG, GITHUB_SHA='a'*40),
              patch.object(cloud.runner, 'checkout', return_value='a'*40)):
            with self.assertRaisesRegex(ValueError, 'rerun'):
                cloud.restore()
            item = dict(event='push', run_attempt=1, conclusion='success', path='.github/workflows/paired-v2.yml',
                        head_sha='a'*40, head_branch='paired-pilot-v2')
            with patch.object(cloud.transfer, 'gh', return_value=json.dumps(item)):
                with self.assertRaises(ValueError):
                    cloud.run_info('123')
