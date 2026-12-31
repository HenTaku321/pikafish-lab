import unittest
from lab import value_lagged as s


class Lagged(unittest.TestCase):
    def setUp(self):
        self.d = dict(active=1,lower=3,upper=3,exact=2,published=2,tested=2,positive=1,
                      rise=9,fall=12,qhits=1,odd=1,before=1000,after=997,
                      depth=9,n=4,up=3,sum=2048+119,start=500,end=509)
        self.line = dict(dep=17,multi=2,pv=[{},{}])

    def test_accounting(self):
        s.verify(self.d,self.line)
        for change in (dict(published=0),dict(published=3),dict(qhits=3),dict(odd=3),dict(positive=2),
                       dict(lower=0),dict(upper=300000),dict(exact=-1),dict(odd=True),dict(before=999),
                       dict(depth=8),dict(depth=18),dict(n=7),dict(up=2),dict(up=5),dict(sum=2048+120),
                       dict(end=508),dict(start=5,end=14),dict(rise=8,after=996),dict(fall=41,after=968)):
            self.assertRaises(ValueError,s.verify,dict(self.d,**change),self.line)

    def test_negative_truncation_and_clip(self):
        d = dict(self.d,depth=17,up=1,sum=2048-155,end=488)
        s.audit(d,True)
        self.assertRaises(ValueError,s.audit,dict(d,up=3),True)
        s.audit(dict(d,n=16,up=0,sum=0,upper=16,end=460,fall=40,after=969),True)
        self.assertRaises(ValueError,s.audit,dict(d,n=16,up=1,sum=0,upper=16,end=460,fall=40,after=969),True)

    def test_empty(self):
        off = dict.fromkeys(s.FIELDS,0)
        for changes in (dict(dep=12),dict(multi=3),dict(pv=[{}])):
            line = dict(self.line,**changes)
            s.verify(off,line)
            self.assertRaises(ValueError,s.verify,self.d,line)
        self.assertRaises(ValueError,s.verify,off,self.line)
        s.verify(dict(off,active=1,upper=2),self.line)
        self.assertRaises(ValueError,s.verify,dict(off,active=1,n=1),self.line)

    def test_wire(self):
        wire = s.PREFIX+' '.join(f'{k}={self.d[k]}' for k in s.FIELDS)
        self.assertEqual(s.proof([wire]),self.d)
        for lines in ([],[wire,wire],[wire+' x=0'],[wire.replace('exact','upper')],[wire+'!']):
            self.assertRaises(ValueError,s.proof,lines)
