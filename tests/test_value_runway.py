import unittest
from lab import value_runway as rule


class Runway(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(rule.space({(4,4):'C',(4,7):'k'},True),2)
        self.assertEqual(rule.space({(4,4):'C',(4,7):'k',(5,5):'p'},True),2)
        self.assertEqual(rule.space({(4,4):'C',(4,7):'k',(4,6):'p'},True),0)
        self.assertEqual(rule.space({(4,3):'N'},True),2)
        self.assertEqual(rule.space({(4,3):'N',(4,4):'P'},True),0)
        both = {(4,3):'N',(2,3):'N',(3,6):'p'}
        self.assertEqual(rule.space(both,True),2)
        self.assertEqual(rule.space({(x,9-y):p.swapcase() for (x,y),p in both.items()},False),2)
        self.assertEqual(rule.space({(4,3):'N',(2,3):'N',(3,3):'N'},True),6)
        board = rule.replay(['b0c2','b9c7','h0g2','h9g7'])
        self.assertEqual(rule.space(board,False),rule.space(board,True))

    def test_signed_division(self):
        self.assertEqual(rule.delta(-314,63,0,13),-12)
        self.assertEqual(rule.delta(-480,64,24,0),0)
        self.assertEqual(rule.delta(0,-8,0,0),-192)
        self.assertEqual(rule.delta(-200,0,24,2),0)

    def test_proof_and_clock_witness(self):
        d = dict.fromkeys(rule.FIELDS,0)
        d.update(active=1,home=3,away=9,seen=100,tested=2,late=1,gain=20,charge=192,
                 ply0=120,red0=14,black0=14,ours0=6,theirs0=2,before0=1024,after0=1044,
                 ply1=180,turn1=1,before1=1024,after1=1216)
        wire = rule.PREFIX+' '.join(f'{k}={v}' for k,v in d.items())
        self.assertEqual(rule.proof([wire]),d)
        rule.audit(d,114,True,3,9)
        for change in (dict(home=2),dict(tested=1),dict(seen=1),dict(charge=191),dict(late=0),
                       dict(gain=30),dict(black1=1),dict(after0=1043),dict(ours1=8),dict(active=True)):
            with self.assertRaises(ValueError):
                rule.audit(dict(d,**change),114,True,3,9)
        for lines in ([],[wire,wire],[wire+'!'],[wire.replace('red0=14','red0=-14')]):
            with self.assertRaises(ValueError):
                rule.proof(lines)
        with self.assertRaises(ValueError):
            rule.audit(d,114,False,3,9)

    def test_inactive(self):
        d = dict.fromkeys(rule.FIELDS,0)
        for dep,multi,n in ((14,1,1),(12,2,2),(17,3,3),(17,2,1)):
            rule.verify(d,[],dict(dep=dep,multi=multi,pv=[{}]*n))
        with self.assertRaises(ValueError):
            rule.verify(d,[],dict(dep=17,multi=2,pv=[{},{}]))
