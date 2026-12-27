import unittest
from lab.uci import parse_search


class UciTests(unittest.TestCase):
    def test_real_pv_order_preserved(self):
        lines = ['info depth 16 multipv 2 score cp 0 pv h2e2',
                 'info depth 17 multipv 1 score cp 12 nodes 15 time 4 pv h0g2',
                 'info depth 17 multipv 2 score cp 9 nodes 24 time 6 pv b0c2',
                 'info string lab policy=1 pick=1', 'bestmove b0c2']
        out = parse_search(lines, 17, 2)
        self.assertEqual(out['pv'][0]['pv'], ['h0g2'])
        self.assertEqual(out['best'], 'b0c2')
        self.assertEqual(out['trace']['pick'], '1')
        with self.assertRaises(ValueError):
            parse_search(lines[:2] + lines[3:], 17, 2)
