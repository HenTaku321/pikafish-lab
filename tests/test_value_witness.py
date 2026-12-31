import unittest
from lab import value_witness as rule


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.message = (rule.PREFIX+'active=1 tested=6 odd=4 first=2 second=1 failed=2 empty=1 '
                        'moves=7 layers=21 nodes=35 clipped=1')
        self.line = dict(dep=17,multi=2,pv=[dict(n=75),dict(n=75)])

    def test_exact_including_inactive(self):
        rule.verify(rule.proof([self.message]),self.line)
        off = dict.fromkeys(rule.FIELDS,0)
        for change in (dict(dep=12),dict(multi=1),dict(multi=3),dict(pv=[dict(n=75)])):
            line = dict(self.line,**change)
            rule.verify(off,line)
            with self.assertRaises(ValueError):
                rule.verify(rule.proof([self.message]),line)
        rule.verify(dict(off,active=1,tested=576,empty=576),self.line)
        with self.assertRaises(ValueError):
            rule.verify(dict(off,active=1,tested=577,empty=577),self.line)

    def test_conservation_and_caps(self):
        data = rule.proof([self.message])
        for change in [dict(odd=7),dict(clipped=4),dict(first=1),dict(moves=5),dict(moves=9),
                       dict(layers=13),dict(layers=36),dict(nodes=6),dict(nodes=76),
                       dict(active=True),dict(active=0),dict(extra=1),dict(odd=-1)]:
            with self.assertRaises(ValueError):
                rule.verify(dict(data,**change),self.line)

    def test_wire_errors(self):
        for rows in ([],[self.message]*2,[self.message+' extra=1'],[self.message.replace('odd=4','odd=-1')],
                     [self.message.replace('odd=4','tested=6')],[self.message.replace('first=2','first=０')]):
            with self.assertRaises(ValueError):
                rule.proof(rows)
