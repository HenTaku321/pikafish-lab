import unittest
from lab import value_capital as rule


class Capital(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(rule.PIECES),27)
        self.assertEqual([rule.stock(5,4,n) for n in (4,5,12)],[0,4,32])
        self.assertEqual(rule.stock(1,1,7),3)
        self.assertEqual(rule.stock(3,0,8),0)

    def test_integer_boundary(self):
        full = 2*(1305+720+773)
        self.assertEqual(rule.values(0,5,full,full,172),(96,96,0))
        self.assertEqual(rule.values(0,5,full,full,0),(96,0,1))
        self.assertEqual(rule.values(-201,2,full,full,-1),(15,-187,2))
        self.assertEqual(rule.values(576,2,full,full,-1),(0,0,2))
        self.assertEqual(rule.values(-192,1,full,full,64),(19,48,0))
        self.assertRaises(ValueError,rule.values,0,1,1306,0,0)

    def test_witnesses(self):
        full = 2*(1305+720+773)
        d = dict.fromkeys(rule.FIELDS,0)
        d.update(active=1,pawns=5,rooks=4,majors=12,seen=3,tested=3,kept=1,empty=1,late=1,
                 gain=29,cost=384,ply0=160,red0=52,black0=52,p0=1,w0=full,b0=full,
                 initial0=832,before0=851,after0=880,
                 ply1=172,p1=3,w1=full,b1=full,initial1=1024,before1=1120,after1=1024,
                 ply2=173,turn2=1,p2=3,w2=full,b2=full,initial2=1024,before2=928,after2=1216)
        wire = rule.PREFIX+' '.join(f'{k}={v}' for k,v in d.items())
        self.assertEqual(rule.proof([wire]),d)
        line = dict(dep=17,multi=2,pv=[{},{}])
        rule.verify(d,[],line,150)
        for change in (dict(majors=11),dict(seen=2),dict(active=True),dict(p0=6),dict(gain=30),
                       dict(turn2=0),dict(after2=1215),dict(before0=850),dict(late=0),
                       dict(red2=1),dict(w1=0),dict(initial1=1025)):
            self.assertRaises(ValueError,rule.verify,dict(d,**change),[],line,150)
        for lines in ([],[wire,wire],[wire+'!'],[wire.replace('red2=0','red2=-1')]):
            self.assertRaises(ValueError,rule.proof,lines)

    def test_off_domain(self):
        d = dict.fromkeys(rule.FIELDS,0)
        for depth,width,n in [(12,2,2),(14,1,1),(17,4,4),(17,2,1)]:
            rule.verify(d,['b0c2'],dict(dep=depth,multi=width,pv=[{}]*n))
        self.assertRaises(ValueError,rule.verify,d,[],dict(dep=17,multi=2,pv=[{},{}]))
