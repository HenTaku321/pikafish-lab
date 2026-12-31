import unittest
from lab import value_frontier as rule


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.message = 'info string lab-frontier active=1 tested=4 units=5 odd=2 raised=0 before=14 after=9'
        self.line = dict(dep=17,multi=2,pv=[dict(n=80),dict(n=100)])

    def test_exact_and_inactive(self):
        rule.verify(rule.proof([self.message]),self.line)
        off = {k:0 for k in rule.FIELDS}
        for change in (dict(dep=14),dict(multi=1),dict(pv=[dict(n=43)])):
            line = dict(self.line,**change)
            rule.verify(off,line)
            with self.assertRaises(ValueError):
                rule.verify(rule.proof([self.message]),line)

    def test_budget_and_activation_are_checked(self):
        data = rule.proof([self.message])
        for change in [dict(odd=5),dict(raised=5),dict(after=10),dict(units=9,before=18),
                       dict(after=0,before=5),dict(active=False),dict(active=0),dict(tested=-1)]:
            with self.assertRaises(ValueError):
                rule.verify(dict(data,**change),self.line)
        for rows in ([],[self.message]*2,[self.message+' extra=1'],[self.message.replace('units=5','odd=2')]):
            with self.assertRaises(ValueError):
                rule.proof(rows)
