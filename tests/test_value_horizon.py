import unittest
from lab import value_horizon as rule


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.d = dict.fromkeys(rule.FIELDS,0)
        self.d.update(active=1,targets=2,tested=2,nodes=608,visits=8,used=6,fallback=2,full=3,
                      next=2,entered=4,returned=3,resumed=1,pv=2,
                      m0=148,r0=82*128+65,n0=100,m1=7*128+24,r1=88*128+69,n1=100,
                      m2=27*128+36,r2=54*128+45,n2=200,m3=7*128+24,r3=88*128+69,n3=202)
        self.line = dict(dep=17,multi=2,pv=[dict(n=620)]*2)
        self.wire = rule.PREFIX+' '.join(f'{k}={v}' for k,v in self.d.items())

    def test_prefix_paths_and_counts(self):
        paths = rule.verify(rule.proof([self.wire]),154,5,self.line)
        self.assertEqual(paths[('b0c2','b9c7','a3a4')],('a6a5',200))
        self.assertEqual(paths[('b0c2','b9c7','h0g2')],('h9g7',100))
        self.assertEqual(paths[('h0g2',)],('h9g7',202))

    def test_illegal_paths_or_missing_work(self):
        for delta in (dict(targets=9),dict(m0=0),dict(m2=self.d['m1']),dict(m3=148),dict(m6=148),
                      dict(n2=0),dict(m1=0,r1=0,n1=0),dict(nodes=610),dict(tested=1),dict(next=1),
                      dict(entered=2),dict(fallback=0),dict(pv=4),dict(active=True),dict(extra=1)):
            with self.assertRaises(ValueError):
                rule.verify(dict(self.d,**delta),21,10,self.line)
        with self.assertRaises(ValueError):
            rule.verify(self.d,21,10,dict(self.line,pv=[dict(n=619)]*2))

    def test_disabled_and_bad_wire(self):
        for ply,majors,delta in [(155,12,{}),(32,4,{}),(10,10,dict(dep=12)),(10,10,dict(multi=1))]:
            line = dict(self.line,**delta)
            rule.verify(dict.fromkeys(self.d,0),ply,majors,line)
            with self.assertRaises(ValueError):
                rule.verify(self.d,ply,majors,line)
        for bad in ([],[self.wire]*2,[self.wire+' extra=1'],[self.wire.replace('m0=148','m0=-1')]):
            with self.assertRaises(ValueError):
                rule.proof(bad)
