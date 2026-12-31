import unittest
from lab import value_encore as s


class Encore(unittest.TestCase):
    def setUp(self):
        self.d = dict.fromkeys(s.FIELDS,0)
        self.d.update(active=1,tested=3,raised=1,odd=1,captures=1,nodes=22,
                      before=5,after=14,restored=9,replaced=2,lane0=1,lane11=2)
        self.line = dict(dep=17,multi=2,pv=[dict(n=29)]*2)

    def test_accounting(self):
        s.verify(self.d,self.line)
        for change in (dict(inside=1),dict(raised=4),dict(odd=4),dict(captures=4),dict(replaced=4),
                       dict(nodes=2),dict(nodes=30),dict(lane1=1),dict(lane11=0),dict(before=2,restored=12),
                       dict(after=10,restored=5),dict(before=26,after=34,restored=8),dict(restored=7),
                       dict(odd=-1),dict(replaced=False)):
            self.assertRaises(ValueError,s.verify,dict(self.d,**change),self.line)

    def test_lane_boundary(self):
        d = dict.fromkeys(s.FIELDS,0)
        d.update(active=1,tested=130,nodes=130,before=130,after=1430,restored=1300,lane1=128,lane2=2)
        s.audit(d,True,130)
        self.assertRaises(ValueError,s.audit,dict(d,lane1=129,lane2=1),True,130)
        self.assertRaises(ValueError,s.audit,dict(d,nodes=131),True,130)

    def test_inactive(self):
        off = dict.fromkeys(s.FIELDS,0)
        for changes in (dict(dep=12),dict(multi=3),dict(pv=[dict(n=30)])):
            line = dict(self.line,**changes)
            s.verify(off,line)
            self.assertRaises(ValueError,s.verify,self.d,line)
        self.assertRaises(ValueError,s.verify,off,self.line)
        s.verify(dict(off,active=1),self.line)
        self.assertRaises(ValueError,s.verify,dict(off,active=1,nodes=1),self.line)

    def test_wire(self):
        wire = s.PREFIX+' '.join(f'{k}={self.d[k]}' for k in s.FIELDS)
        self.assertEqual(s.proof([wire]),self.d)
        for lines in ([],[wire,wire],[wire+' x=0'],[wire.replace('inside','nodes')],[wire+'!']):
            self.assertRaises(ValueError,s.proof,lines)
