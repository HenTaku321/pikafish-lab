import unittest
from lab.uci import check_root_depth, parse_search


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

    def test_final_root_depth_trace_is_separate_and_checked(self):
        pv = ['info depth 17 multipv 1 score cp 12 pv h0g2',
              'info depth 17 multipv 2 score cp 9 pv b0c2']
        record = 'info string lab-root-depth target=17 min=17 lines=2 attempts=4 full=1'
        end = ['info string lab policy=1 pick=0', 'bestmove h0g2']
        out = parse_search([*pv, record, *end], 17, 2)
        self.assertEqual(out['trace'], {'policy': '1', 'pick': '0'})
        check_root_depth(out, 1)
        with self.assertRaisesRegex(ValueError, 'root depth trace'):
            check_root_depth(out, 0)
        for bad in [[], [record.replace('min=17', 'min=15')],
                    [record.replace('lines=2', 'lines=1')],
                    [record.replace('attempts=4', 'attempts=1')],
                    [record.replace('target=17', 'target=18')],
                    [record, record], [record + ' min=17']]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'root depth trace'):
                check_root_depth(parse_search([*pv, *bad, *end], 17, 2), 1)
        reduced = record.replace('min=17', 'min=15').replace('full=1', 'full=0')
        check_root_depth(parse_search([*pv, reduced, *end], 17, 2), 0)
