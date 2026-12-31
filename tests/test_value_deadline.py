import unittest
from lab import value_deadline as rule


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(active=1,seen=124,tested=3,units=292,capped=1,opposite=1,
                      ply=174,red=1,black=1,turn=0,before=1024,after=832)
        self.line = dict(dep=17,multi=2,pv=[{},{}])
        self.wire = rule.PREFIX+' '.join(f'{k}={v}' for k,v in self.d.items())

    def test_wire_and_gate(self):
        for ply in (155,172,174):
            rule.verify(rule.proof([self.wire]),ply,self.line)
        for ply in (0,154,272):
            rule.verify(dict.fromkeys(self.d,0),ply,self.line)
            with self.assertRaises(ValueError):
                rule.verify(self.d,ply,self.line)
        for lines in ([],[self.wire]*2,[self.wire+'!'],[self.wire.replace('red=1','red=-1')]):
            with self.assertRaises(ValueError):
                rule.proof(lines)

    def test_sign_taper_and_boundary(self):
        rule.verify(dict(self.d,before=548,after=598,turn=1),171,self.line)
        for change in (dict(red=2),dict(black=2),dict(ply=172),dict(opposite=3),dict(capped=0),
                       dict(units=193),dict(units=575),dict(turn=1),dict(seen=2),dict(active=True),
                       dict(after=831),dict(before=449),dict(extra=0)):
            with self.assertRaises(ValueError):
                rule.verify(dict(self.d,**change),170,self.line)

    def test_empty_and_disabled(self):
        empty = dict.fromkeys(self.d,0)
        rule.verify(dict(empty,active=1,seen=30),180,self.line)
        for change in (dict(multi=1),dict(multi=3),dict(dep=14),dict(pv=[{}])):
            line = dict(self.line,**change)
            rule.verify(empty,180,line)
            with self.assertRaises(ValueError):
                rule.verify(self.d,180,line)
        with self.assertRaises(ValueError):
            rule.verify(dict(empty,active=1,ply=180),180,self.line)
