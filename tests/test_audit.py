from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lab import audit, collect


class AuditTests(unittest.TestCase):
    def test_snapshot_replay_and_mask_drift(self):
        class Replay:
            def replay(self, moves):
                return moves
        with TemporaryDirectory() as tmp:
            db = collect.connect(Path(tmp) / 'test.sqlite3')
            self.addCleanup(db.close)
            for i in range(100):
                moves = ['a0a1', 'a9a8', 'a1a0', 'a8a9'] * (i + 5)
                data = dict(initial_fen=collect.FEN, result='draw', slug=str(i),
                            moves=moves, move_count=len(moves))
                collect.ingest(db, str(i), data, Replay())
            report = audit.inspect(db, Replay(), 100)
            self.assertEqual(sum(report['games'].values()), 100)
            self.assertEqual(report['results'], {'draw': 100})
            db.execute('UPDATE games SET masks=(SELECT masks FROM games WHERE rowid=1) WHERE rowid=2')
            with self.assertRaisesRegex(ValueError, 'Legal mask'):
                audit.inspect(db, Replay(), 100)
            db.execute("UPDATE games SET part='invalid' WHERE rowid=1")
            with self.assertRaisesRegex(ValueError, 'identity'):
                audit.inspect(db, Replay(), 100)
