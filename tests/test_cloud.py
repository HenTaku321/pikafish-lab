import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cloud import fetch, runner, transfer
from lab.paths import digest


class CloudTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tag = 'lab-screen-v1-123-' + 'a' * 64
        self.sha = 'a' * 40
        self.run = dict(head_sha=self.sha, event='push', run_attempt=1,
                        path='.github/workflows/diagnostic.yml', head_branch=self.tag, conclusion='success')

    def test_preflight_only_ignores_time(self):
        line = dict(best='a0a1', trace={'a': 1}, pv=[dict(n=1, t=2)])
        self.assertEqual(runner.stable(line), runner.stable(dict(line, pv=[dict(n=1, t=300)])))
        self.assertNotEqual(runner.stable(line), runner.stable(dict(line, trace={'a': 2})))
        self.assertNotEqual(runner.stable(line), runner.stable(dict(line, pv=[dict(n=2, t=2)])))

    def test_wal_snapshot(self):
        db = self.root / 'db'
        with sqlite3.connect(db) as src:
            self.addCleanup(src.close)
            src.executescript('PRAGMA journal_mode=WAL; CREATE TABLE moves(key BLOB PRIMARY KEY, line TEXT);')
            line = json.dumps(dict(dep=14, multi=1, best='a0a1', pv=[dict(d=14, i=1, pv=['a0a1'])]))
            src.execute('INSERT INTO moves VALUES(?,?)', (bytes(32), line))
            src.commit()
            self.assertGreater(Path(str(db) + '-wal').stat().st_size, 0)
            copy = self.root / 'copy'
            copy.write_bytes(transfer.clean_cache(db))
            dst = sqlite3.connect(copy)
            self.addCleanup(dst.close)
            self.assertEqual(dst.execute('SELECT line FROM moves').fetchone(), (line,))
            src.execute('CREATE TABLE unexpected(data TEXT)')
            src.commit()
            with self.assertRaises(ValueError):
                transfer.clean_cache(db)

    def test_name_limits(self):
        for name in ('paired-pilot-v1/09-pv1.json', 'practical-v1/1-2-17.json', '../plan.json',
                     'practical-v1/holdout.json', 'transport.json/../bad', 'corpus.sqlite3'):
            self.assertIsNone(transfer.ALLOWED.fullmatch(name))
        for name in ('practical-v1/2-4-16.json', 'paired-pilot-v1/08-pv2.json', 'transport.json'):
            self.assertIsNotNone(transfer.ALLOWED.fullmatch(name))
        self.assertTrue(transfer.TAG.fullmatch(self.tag))
        self.assertFalse(transfer.TAG.fullmatch(self.tag[:-1]))

    def test_handoff_excludes_pilot(self):
        path = self.root / 'out.gz'
        transfer.archive(path, {'paired-pilot-v1/plan.json': b'{}'})
        with self.assertRaisesRegex(ValueError, 'Not a local'):
            transfer.unpack(path, self.root / 'out', self.sha, '123')
        self.assertFalse((self.root / 'out').exists())

    def test_download_rejects_wrong_run(self):
        for update in (dict(event='pull_request'), dict(conclusion='failure'), dict(run_attempt=2),
                       dict(head_branch='paired-pilot-v1'), dict(path='another.yml')):
            with patch.object(fetch, 'gh', return_value=json.dumps(dict(self.run, **update))):
                with self.assertRaises(ValueError):
                    fetch.metadata('1234')

    def test_zip_bound_to_commit_and_digest(self):
        path = self.root / 'data.tar.gz'
        transfer.archive(path, {'practical-v1/search.sqlite3': b'test',
                          'transport.json': json.dumps(dict(driver=self.sha)).encode()})
        packed = self.root / 'result.zip'
        with ZipFile(packed, 'w') as archive:
            archive.write(path, 'result.tar.gz')
        info = dict(sha256=digest(packed), driver=self.sha)
        for update in (dict(driver='e' * 40), dict(sha256='e' * 64)):
            with self.assertRaises(ValueError):
                fetch.extract(self.root, dict(info, **update))
        fetch.extract(self.root, info)
        self.assertEqual((self.root / 'diagnostics/practical-v1/search.sqlite3').read_bytes(), b'test')
        with self.assertRaises(FileExistsError):
            fetch.extract(self.root, info)

    def test_no_cloud_qualification_or_pilot_when_ranked(self):
        from lab.state import atomic_json, fingerprint
        from lab import paired_pilot
        summary = {'ranking': ['2']}
        atomic_json(self.root / 'summary.json', summary)
        atomic_json(self.root / 'verified.json', dict(summary=fingerprint(summary)))
        with (patch.object(runner, 'SCREEN', self.root), patch.object(paired_pilot, 'run') as run,
              patch.object(runner.screen, 'promote') as promote):
            runner.paired(None)
            run.assert_not_called()
            promote.assert_not_called()
            atomic_json(self.root / 'summary.json', {'ranking': []})
            with self.assertRaisesRegex(ValueError, 'Unverified'):
                runner.paired(None)
            run.assert_not_called()

    def test_driver_must_match_preflight(self):
        info = dict(self.run, head_branch='paired-pilot-v1')
        with patch.object(transfer, 'gh', return_value=json.dumps(info)):
            transfer.run_info('123', self.sha, 'screen')
            with self.assertRaises(ValueError):
                transfer.run_info('123', 'e' * 40, 'screen')
            with self.assertRaises(ValueError):
                transfer.run_info('123', self.sha, 'resume')

    def test_stopped_requires_explicit_marker_and_exit(self):
        with (patch.object(transfer, 'STATE', self.root), patch.object(transfer, 'SCREEN', self.root),
              patch.object(transfer.subprocess, 'check_output', return_value='inactive') as state):
            with self.assertRaises(ValueError):
                transfer.stopped()
            (self.root / 'STOP').touch()
            transfer.stopped()
            state.return_value = 'deactivating'
            with self.assertRaises(ValueError):
                transfer.stopped()
            state.return_value = 'inactive'
            (self.root / 'holdout-lock.json').touch()
            with self.assertRaises(ValueError):
                transfer.stopped()

    def test_resume_keeps_incoming_and_outgoing_archives_separate(self):
        import os
        import shutil
        original = self.root / 'old.tar.gz'
        transfer.archive(original, {'transport.json': json.dumps(dict(driver=self.sha)).encode(),
                                    'practical-v1/search.sqlite3': b'cache'})
        tag = 'lab-resume-v1-123-batch1-' + digest(original)

        def download(*args):
            self.assertEqual(args[:2], ('run', 'download'))
            shutil.copyfile(original, Path(args[-1]) / 'batch1.tar.gz')

        with (patch.dict(os.environ, GITHUB_RUN_ATTEMPT='1', GITHUB_REF_NAME=tag, GITHUB_SHA=self.sha),
              patch.object(transfer, 'STATE', self.root), patch.object(transfer, 'run_info'),
              patch.object(transfer, 'gh', side_effect=download)):
            transfer.restore()
            self.assertFalse((self.root / 'batch1.tar.gz').exists())
            self.assertTrue((self.root / 'diagnostics/transport.json').is_file())
            with patch.dict(os.environ, GITHUB_RUN_ATTEMPT='2'), self.assertRaises(ValueError):
                transfer.restore()
