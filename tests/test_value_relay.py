import unittest

from lab import value_relay as v


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.d = dict.fromkeys(v.FIELDS,0)
        self.d.update(active=1,tested=2,solved=2,ready=1,first=3,second=1,hits=4,nodes=84,
                      m0=1,r0=128,f0=2,n0=10,w0=20,v0=32006,q0=65537,p0=65537,
                      m1=2,r1=384,f1=4,n1=30,w1=20,v1=31993,q1=65534,p1=65534)
        self.line = dict(dep=17,multi=2,pv=[dict(pv=['a0b0','b0a0','a0c0'],cp=1,n=88),
                                           dict(pv=['a0c0','d0a0','a0e0'],cp=-2,n=88)])

    def test_roundtrip(self):
        text = v.PREFIX+' '.join(f'{k}={val}' for k,val in self.d.items())
        a = v.verify(v.proof([text]),10,11,self.line)
        self.assertEqual(a['a0c0']['value'],-8)
        for lines in ([],[text,text],[text+' x=1'],[text.replace('n0=10','n0=-1')]):
            with self.assertRaises(ValueError):
                v.proof(lines)

    def test_consistency(self):
        for fault in (dict(m1=1),dict(r0=129),dict(w0=0),dict(f1=6),dict(p0=65535),dict(v0=31992),
                      dict(v1=1<<16),dict(nodes=83),dict(first=4),dict(ready=0),dict(m2=3),
                      dict(hits=True),dict(first=4,hits=5),dict(solved=1),dict(first=4,second=0)):
            with self.assertRaises(ValueError):
                v.verify(dict(self.d,**fault),10,11,self.line)

    def test_partial(self):
        d = dict(self.d,ready=0,hits=0,first=0,second=0,solved=1,f1=0,v1=0,q1=0,p1=0)
        self.assertIsNone(v.verify(d,154,5,self.line)['a0c0']['tail'])
        v.audit(dict(d,nodes=63,r1=0,w1=0),True)
        with self.assertRaises(ValueError):
            v.audit(dict(d,r1=0,nodes=83),True)
        with self.assertRaises(ValueError):
            v.audit(dict(d,f1=4),True)

    def test_gates(self):
        for ply,majors,line in [(155,8,self.line),(130,4,self.line),(7,9,dict(self.line,dep=16)),
                                (14,10,dict(self.line,multi=4)),(11,11,dict(self.line,pv=self.line['pv'][:1]))]:
            self.assertFalse(v.verify(dict.fromkeys(v.FIELDS,0),ply,majors,line))
            with self.assertRaises(ValueError):
                v.verify(self.d,ply,majors,line)
