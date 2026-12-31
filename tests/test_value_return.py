import unittest
from lab import value_return as head


class ReturnTests(unittest.TestCase):
    def test_reflection_perspective_and_dead_pawn(self):
        b={'c7':'P','d5':'R','e9':'P','h4':'n','e2':'p'}
        opponent={s[0]+str(9-int(s[1])):p.swapcase() for s,p in b.items()}
        mirror={chr(202-ord(s[0]))+s[1]:p for s,p in b.items()}
        x=head.features(b,True,200,10)
        self.assertEqual(x[:11],[1,0,0,2,0,1,1,1,1,0,1])
        self.assertEqual(x,head.features(opponent,False,200,10))
        self.assertEqual(x,head.features(mirror,True,200,10))
        self.assertEqual(x[-2:],[0,1])

    def test_censoring_and_isolation(self):
        def game(r='U',part='train'):
            return dict(part=part,result=r,frames=[dict(ply=230,cp=20,x=[0]*24)])
        self.assertEqual([y for x,y in head.training(game())],[-60,-60])
        for result in 'WDL':
            a,b=head.training(game(result))
            self.assertEqual(a[1],-b[1])
        for part in ('valid','test','dev','screen','confirm','official','blind'):
            with self.assertRaises(ValueError):
                head.training(game(part=part))

    def test_bad_coefficients_and_trace(self):
        for x in [[32]*23,[33]*24,[0]*24,[True]*24]:
            with self.assertRaises(ValueError):
                head.encode(x)
        w=[1]*24
        x=[2]*24
        trace='info string lab-return x='+','.join(map(str,x))+' anchor=48 hits=9 units=18'
        head.verify(head.proof([trace]),x,w,20)
        with self.assertRaises(ValueError):
            head.proof([trace,trace])
        with self.assertRaises(ValueError):
            head.verify(head.proof([trace]),x,[-1]*24,20)
