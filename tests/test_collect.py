from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lab.collect import accept, connect, delay, FEN, FILES, game_hash, ingest, next_task, stats


class FakeEngine:
    def replay(self, moves):
        if 'a0a9' in moves:
            raise ValueError('illegal')
        return moves


class CollectTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = connect(Path(tmp.name) / 'test.db')
        self.addCleanup(self.db.close)
        self.engine = FakeEngine()
        self.game = dict(slug='one', result='draw', initial_fen=FEN, move_count=20,
                         moves=['a0a1', 'a9a8', 'a1a0', 'a8a9'] * 5)

    def test_reject_bad_replay_and_malformed(self):
        for change, reason in [({'moves': ['a0a9'] * 20}, 'illegal'), ({'result': None}, 'no_result'),
                               ({'initial_fen': ''}, 'unsupported_start'), ({'move_count': 1}, 'malformed'),
                               ({'moves': ['a0a1'], 'move_count': 1}, 'short')]:
            self.assertEqual(ingest(self.db, 'one', self.game | change, self.engine), reason)
        self.assertEqual(stats(self.db)['games'], {})

    def test_mirror_once_and_same_split(self):
        other = [m.translate(FILES) for m in self.game['moves']]
        self.assertEqual(game_hash(other), game_hash(self.game['moves']))
        self.assertEqual(ingest(self.db, 'one', self.game, self.engine), 'valid')
        self.assertEqual(ingest(self.db, 'two', self.game | dict(slug='two', moves=other), self.engine), 'duplicate')
        self.assertEqual(sum(stats(self.db)['games'].values()), 1)

    def test_paging_dedup_and_atomic_rollback(self):
        def page(*items):
            with self.db:
                accept(self.db, next_task(self.db), dict(items=list(items), next_page_num=None), self.engine)
        page({'id': 1}, {'id': 2})
        with self.assertRaises(RuntimeError):
            page({'slug': 'rollback'}, {'slug': '../invalid'})
        page({'slug': 'one'})
        page({'slug': 'one'})
        self.assertEqual(next_task(self.db)[2], 'one')
        self.assertEqual(stats(self.db)['tasks']['pending'], 1)
        self.assertGreaterEqual(delay('120'), 120)
