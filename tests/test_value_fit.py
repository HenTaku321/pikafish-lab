import unittest
import numpy as np
from lab import value_head as head, value_fit as fit


class ValueFitTests(unittest.TestCase):
    def test_negative_truncation(self):
        self.assertEqual([head.raw_value(x) for x in [-28,-27,27,28]], [-1,0,0,1])

    def test_legal_int8_even_at_bounds(self):
        cfg = dict(ridge=.001,max_step=3,sweeps=4)
        self.assertEqual(fit.quantize(np.eye(5),np.array([-8,4,-4,4,-4]),[0,127,-128,126,-126],cfg),
                         [-3,0,0,1,-2])

    def test_no_validation_in_fit(self):
        for part in ('valid','test'):
            with self.assertRaises(ValueError):
                fit.fit([], [({'part':part},{})], {})

    def test_exclusions(self):
        cfg = dict(bucket=23,max_cp=150)
        for score in (dict(mate=1),dict(cp=-151)):
            self.assertIsNone(fit.ordinary(dict(part='train'),
                              dict(features=dict(bucket=23,cp=0),line=dict(pv=[score])),cfg,'train'))

    def test_deterministic_native_roundtrip(self):
        base = [[0]*129 for _ in range(32)]
        f = dict(bucket=23, skip=0,total=0,cp=0,raw=0,span=144,x=[0]*127+[90])
        cfg = dict(bucket=23,max_cp=150,target_clip=50,fraction=.30,ridge=16,bias_unit=32,
                   max_step=4,sweeps=6,min_train=4)
        row = dict(features=f,line=dict(pv=[dict(cp=40)]))
        data = [({'part':'train'},row)]*40
        trial, stats = fit.fit(base,data,cfg)
        self.assertEqual((trial,stats),fit.fit(base,data,cfg))
        self.assertEqual(base[23],[0]*129)
        self.assertGreater(head.dot(trial[23],0,f['x']),0)
        self.assertEqual([i for i in range(32) if base[i] != trial[i]],[23])
        with self.assertRaises(ValueError):
            head.validate(f,trial)
