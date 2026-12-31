import unittest
from lab import value_scarce as s


class Scarce(unittest.TestCase):
    def setUp(self):
        self.d = dict(active=1,marked=0,tested=3,pv=1,front=1,plies=9,depths=26,nodes=41,
                      seen=12,changed=3,units=154,behind=2,other=1,
                      before0=8112,after0=8170,before1=8104,after1=8067)
        self.line = dict(dep=17,multi=2,pv=[dict(n=55)]*2)

    def test_counting(self):
        s.verify(self.d,self.line)
        for change in (dict(marked=1),dict(other=4),dict(pv=4),dict(front=3),dict(plies=6),
                       dict(plies=21),dict(depths=20),dict(depths=52),dict(nodes=2),dict(nodes=56),
                       dict(seen=1),dict(units=142),dict(units=192),dict(behind=3),
                       dict(after0=8171),dict(after1=8141),dict(other=0),dict(behind=0),
                       dict(active=True),dict(front=-1),dict(seen=1<<64)):
            self.assertRaises(ValueError,s.verify,dict(self.d,**change),self.line)

    def test_perspective(self):
        d = dict(self.d,changed=1,other=1,before0=0,after0=0,behind=1,units=96,
                 before1=12288,after1=12192)
        s.verify(d,self.line)
        self.assertRaises(ValueError,s.verify,dict(d,before1=12289,after1=12193),self.line)
        self.assertRaises(ValueError,s.verify,dict(d,units=0,behind=0,before1=7815,after1=7815),self.line)
        s.verify(dict(d,units=1,behind=0,before1=7816,after1=7815),self.line)

    def test_inactive(self):
        off = dict.fromkeys(s.FIELDS,0)
        for changes in (dict(dep=12),dict(multi=3),dict(pv=[dict(n=30)])):
            line = dict(self.line,**changes)
            s.verify(off,line)
            self.assertRaises(ValueError,s.verify,self.d,line)
        self.assertRaises(ValueError,s.verify,off,self.line)
        s.verify(dict(off,active=1),self.line)
        self.assertRaises(ValueError,s.verify,dict(off,active=1,seen=1),self.line)

    def test_wire(self):
        wire = s.PREFIX+' '.join(f'{k}={self.d[k]}' for k in s.FIELDS)
        self.assertEqual(s.proof([wire]),self.d)
        for lines in ([],[wire,wire],[wire+' x=0'],[wire.replace('marked','front')],[wire+'!']):
            self.assertRaises(ValueError,s.proof,lines)
