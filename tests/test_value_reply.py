import unittest
from lab import value_reply as reply


class ReplyTests(unittest.TestCase):
    def test_activation_is_bounded_and_required(self):
        raw = 'info string lab-reply active=1 saved=6 tested=2 alternate=1 raised=0 nodes=31'
        line = dict(pv=[dict(n=40),dict(n=40)],dep=17,multi=2)
        proof = reply.proof([raw])
        reply.verify(proof,line,True)
        for extra in [dict(active=0),dict(saved=0),dict(tested=3),dict(raised=3),
                      dict(alternate=3),dict(nodes=41),dict(saved=9),dict(nodes=0)]:
            with self.assertRaises(ValueError):
                reply.verify(dict(proof,**extra),line,True)
        for rows in [[],[raw,raw],[raw+' saved=0'],[raw.replace('alternate','tested')]]:
            with self.assertRaises(ValueError):
                reply.proof(rows)

    def test_no_data_outside_eligible_search(self):
        zero = dict.fromkeys(reply.FIELDS,0)
        line = dict(pv=[dict(n=40)],dep=14,multi=1)
        reply.verify(zero,line,False)
        for key in reply.FIELDS:
            with self.assertRaises(ValueError):
                reply.verify(dict(zero,**{key:1}),line,False)
