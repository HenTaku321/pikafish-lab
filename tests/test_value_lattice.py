import unittest
from lab import value_lattice as s


class Lattice(unittest.TestCase):
    def setUp(self):
        self.d = dict.fromkeys(s.FIELDS,0)
        self.d.update(active=1,tested=6,starts=2,second=1,pv=4,cut=1,all=1,odd=2,
                      inherited=1,spent=2,ranks=7,depths=92,scouts=3,raised=1,
                      ply0=3,ply1=2,ply2=1,fee0=5,fee1=1)
        self.line = dict(dep=17,multi=2,pv=[dict(n=8)]*2,root_depth=dict(attempts=2))

    def test_accounting(self):
        s.verify(self.d,self.line)
        for change in (dict(starts=3),dict(second=6),dict(pv=5),dict(odd=3),dict(odd=False),
                       dict(inherited=0),dict(spent=3),dict(ranks=9),dict(ranks=6),dict(depths=93),
                       dict(scouts=5),dict(scouts=1),dict(raised=4),dict(ply0=4),dict(fee1=2),
                       dict(ply2=0,ply4=1,depths=90),dict(inherited=10,spent=11),
                       dict(fee1=0,fee2=1,ranks=9,spent=3)):
            self.assertRaises(ValueError,s.verify,dict(self.d,**change),self.line)
        self.assertRaises(ValueError,s.audit,self.d,True,2,5)

    def test_boundaries(self):
        d = dict(self.d,fee0=2,fee1=2,fee2=1,fee3=1,scouts=4,ranks=18,spent=8)
        s.verify(d,self.line)
        s.verify(dict(d,ranks=30),self.line)
        self.assertRaises(ValueError,s.verify,dict(d,ranks=31),self.line)

    def test_off(self):
        off = dict.fromkeys(s.FIELDS,0)
        for changes in (dict(dep=12),dict(multi=3),dict(pv=[dict(n=30)])):
            line = dict(self.line,**changes)
            s.verify(off,line)
            self.assertRaises(ValueError,s.verify,self.d,line)
        self.assertRaises(ValueError,s.verify,off,self.line)
        self.assertRaises(ValueError,s.verify,dict(off,active=1),self.line)

    def test_wire(self):
        wire = s.PREFIX+' '.join(f'{k}={self.d[k]}' for k in s.FIELDS)
        self.assertEqual(s.proof([wire]),self.d)
        for lines in ([],[wire,wire],[wire+' x=0'],[wire.replace('spent','fee0')],[wire+'!']):
            self.assertRaises(ValueError,s.proof,lines)
