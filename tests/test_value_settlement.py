import unittest
from lab import value_settlement as s


class Settlement(unittest.TestCase):
    def setUp(self):
        self.d = dict(active=1,tested=8,quiet=5,escape=1,checking=2,other=3,pv=1,
                      raised=4,cut=3,outer=6,nodes=16,nesting=0)
        self.line = dict(dep=17,multi=2,pv=[dict(n=23)]*2)

    def test_counting(self):
        s.verify(self.d,self.line)
        for change in (dict(nesting=1),dict(other=9),dict(pv=0),dict(outer=0),dict(outer=9),
                       dict(nodes=7),dict(nodes=24),dict(cut=5),dict(quiet=4),
                       dict(active=True),dict(escape=2),dict(checking=-1)):
            self.assertRaises(ValueError,s.verify,dict(self.d,**change),self.line)

    def test_inactive(self):
        off = dict.fromkeys(s.FIELDS,0)
        for changes in (dict(dep=12),dict(multi=3),dict(pv=[dict(n=30)])):
            line = dict(self.line,**changes)
            s.verify(off,line)
            self.assertRaises(ValueError,s.verify,self.d,line)
        self.assertRaises(ValueError,s.verify,off,self.line)
        s.verify(dict(off,active=1),self.line)

    def test_wire(self):
        wire = s.PREFIX+' '.join(f'{k}={self.d[k]}' for k in s.FIELDS)
        self.assertEqual(s.proof([wire]),self.d)
        for lines in ([],[wire,wire],[wire+' x=0'],[wire.replace('quiet','escape')],[wire+'!']):
            self.assertRaises(ValueError,s.proof,lines)
