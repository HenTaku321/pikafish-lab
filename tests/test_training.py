import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from lab import model, train
from lab.collect import connect


class TrainingTests(unittest.TestCase):
    def test_action_space_and_orientation(self):
        self.assertEqual(len(model.INDEX), 2086)
        self.assertEqual(model.label('b0c2'), model.label('b9c7', black=True))
        self.assertEqual(model.label('b0c2'), model.label('h0g2', mirror=True))
        self.assertEqual(len(set(model.TABLES[True, True].values())), 2086)
        board = model.initial()
        self.assertEqual(sorted(model.features(board)), sorted(model.features(board, True, True)))

    def test_loss_drops_and_illegal_logits_are_masked(self):
        w = model.init(0)
        rows = list(model.samples(['b0c2'], ['b0c2h0g2'], True))
        w[-1][0] = 999
        before = model.batch(w, rows)[1]
        step = train.Adam(w)
        for _ in range(12):
            model.batch(w, rows, step)
        self.assertLess(model.batch(w, rows)[1], before)
        self.assertEqual(w[-1][0], 999)

    def test_resume_matches_uninterrupted_model(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            db = connect(folder / 'test.db')
            for part in ('train', 'valid', 'test'):
                db.execute('INSERT INTO games VALUES(?,?,?,?,?,?,?,?)',
                           (part, part, part, 'draw', 'b0c2 b9c7', zlib.compress(b'b0c2h0g2 b9c7h9g7'), 'sim', 1))
            with patch('lab.train.metrics', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    train.train(db, folder, 2)
            resume = train.train(db, folder, 2)
            fresh = train.train(db, folder / 'fresh', 2)
            self.assertEqual(resume.read_bytes(), fresh.read_bytes())
            info = json.loads((folder / 'training.json').read_text())
            self.assertEqual(info['history'][0]['train']['positions'], 4)
            self.assertEqual(info['test']['positions'], 2)
            db.close()
