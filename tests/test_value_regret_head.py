import unittest
from lab import value_regret_head as h


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.inputs = [dict(part='train',key=i,x=[int(i%2)*64]+[0]*127,
                            cp=0,gap=3+9*(i%2),different=True,bucket=23) for i in range(128)]
        self.line = dict(dep=17,multi=2,pv=[dict(n=100),dict(n=90)])

    def test_one_fit_no_validation_leak(self):
        model = h.fit(self.inputs)
        self.assertEqual(model,h.fit(self.inputs))
        self.assertEqual(len(model['option']),267)
        self.assertGreater(model['weights'][0],0)
        for update in [dict(part='valid'),dict(part='test'),dict(cp=121),dict(bucket=24),
                       dict(different=False),dict(key=1),dict(x=[0]*127)]:
            with self.assertRaises(ValueError):
                h.fit([dict(self.inputs[0],**update),*self.inputs[1:]])
        with self.assertRaises(ValueError):
            h.fit([dict(r,gap=0) for r in self.inputs])

    def test_witness_roundtrip_and_taper(self):
        weights = [1]+[0]*127
        model = dict(bias=512,weights=weights)
        self.assertEqual(h.predict([0]*128,model,-240),(512,1))
        self.assertEqual(h.predict([0]*128,model,360),(512,0))
        self.assertEqual(h.predict([0]*128,dict(model,bias=12345),0),(12345,24))
        raw = h.PREFIX+'active=1 seen=5 tested=2 units=3 v=-240 dot=512 cost=1 x='+'00'*128
        data = h.proof([raw])
        h.verify(data,self.line,model)
        for update in [dict(v=360),dict(dot=513),dict(x=0),dict(cost=2),dict(active=False),
                       dict(tested=0),dict(seen=1),dict(units=49)]:
            with self.assertRaises(ValueError):
                h.verify(dict(data,**update),self.line,model)
        for bad in [[raw,raw],[],[raw[:-1]],[raw+' a=1'],[raw.replace('v=-','v=+')]]:
            with self.assertRaises(ValueError):
                h.proof(bad)

    def test_inactive_controls(self):
        model = h.fit(self.inputs)
        zero = dict.fromkeys(h.FIELDS,0)
        for update in (dict(dep=14),dict(multi=1),dict(pv=[dict(n=50)])):
            line = dict(self.line,**update)
            h.verify(zero,line,model)
            with self.assertRaises(ValueError):
                h.verify(dict(zero,seen=1),line,model)
        for weights in ([0]*128,[1]*127,[128]*128):
            with self.assertRaises(ValueError):
                h.encode(weights,0)
