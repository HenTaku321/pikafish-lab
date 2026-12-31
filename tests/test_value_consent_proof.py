import unittest
from copy import deepcopy

from lab import value_consent_proof as a


class ConsentProofTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(active=1,primary=100,tested=2,solved=2,nodes=64,blocked=1,
                      m0=128+20,r0=82*128+65,n0=10,q0=65524,f0=7*128+24,w0=20,c0=65548,
                      m1=7*128+24,r1=88*128+69,n1=11,q1=65526,f1=128+20,w1=19,c1=65549)
        self.off = dict(dep=17,multi=2,best='h0g2',trace=dict(eligible='1',pick='1',p2='0.8',
                        j='10',majors='12',b='1.5'),pv=[dict(pv=[m,'b9c7'],n=100,cp=10,t=2)
                                                       for m in ('b0c2','h0g2')])
        self.on = deepcopy(self.off)
        self.on.update(best='b0c2',trace=dict(self.off['trace'],eligible='0',pick='0',p2='0'))
        for p in self.on['pv']:
            p.update(n=164,t=3)

    def test_protocol(self):
        trace = a.PREFIX+' '.join(f'{k}={self.d[k]}' for k in a.FIELDS)
        self.assertEqual(a.proof(['info string other',trace]),self.d)
        for rows in ([],[trace,trace],[trace+' n=0'],[trace.replace('n0=', 'm0=')]):
            with self.assertRaises(ValueError):
                a.proof(rows)

    def test_only_veto_and_child_work(self):
        a.compare(self.off,self.on,self.d)
        self.assertEqual(a.verify(self.d,self.on)[1]['reply_cp'],-10)
        for alt in (dict(n=100),dict(cp=11),dict(pv=['h0g2'])):
            changed = deepcopy(self.on)
            changed['pv'][0].update(alt)
            with self.assertRaises(ValueError):
                a.compare(self.off,changed,self.d)
        with self.assertRaises(ValueError):
            a.compare(self.off,dict(self.on,trace=dict(self.on['trace'],b='1.0')),self.d)

    def test_boundary_direction_fallback(self):
        for changes in (dict(c1=65550),dict(c1=65536+241),dict(q1=65524)):
            self.assertEqual(len(a.audit(dict(self.d,blocked=0,**changes),True)),2)
        a.audit(dict(self.d,c1=65580,q1=65531),True)
        for changes in (dict(c1=65550),dict(solved=1),dict(q0=0),dict(nodes=63),dict(w1=0),
                        dict(tested=3),dict(m0=self.d['m1']),dict(blocked=0),dict(active=True)):
            with self.assertRaises(ValueError):
                a.audit(dict(self.d,**changes),True)

    def test_inactive_or_incomplete(self):
        empty = dict.fromkeys(a.FIELDS,0)
        self.assertEqual(a.audit(empty,False),[])
        with self.assertRaises(ValueError):
            a.audit(self.d,False)
        d = dict(self.d,solved=1,blocked=0,f1=0,w1=0,c1=0,nodes=45)
        self.assertEqual(a.audit(d,True)[1]['tail'],None)
        with self.assertRaises(ValueError):
            a.audit(dict(d,blocked=1),True)
