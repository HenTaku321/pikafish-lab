import unittest
from lab import value_conditional as rule


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        self.data = dict.fromkeys(rule.FIELDS,0)
        self.data.update(active=1,targets=2,tested=2,visits=9,used=8,fallback=1,full=5,nodes=312,
                         m0=128+20,r0=128*82+65,n0=110,m1=128*7+24,r1=128*88+69,n1=200)
        self.line = dict(dep=17,multi=2,pv=[dict(n=325),dict(n=325)])
        self.wire = rule.PREFIX+' '.join(f'{k}={v}' for k,v in self.data.items())

    def test_forecasts_and_terminal_child(self):
        self.assertEqual(rule.verify(rule.proof([self.wire]),self.line),
                         {'b0c2':('b9c7',110),'h0g2':('h9g7',200)})
        out = rule.verify(dict(self.data,r1=0,n1=0,nodes=112,tested=1),self.line)
        self.assertEqual(out['h0g2'],(None,0))

    def test_conservation(self):
        for change in (dict(targets=9),dict(m0=0),dict(r0=129),dict(n1=0),dict(m1=self.data['m0']),
                       dict(m3=720),dict(r1=90),dict(m0=128*90),dict(tested=3),dict(visits=10),
                       dict(nodes=311),dict(full=9),dict(active=True),dict(extra=1),dict(tested=-1)):
            with self.assertRaises(ValueError):
                rule.verify(dict(self.data,**change),self.line)
        with self.assertRaises(ValueError):
            rule.verify(self.data,dict(self.line,pv=[dict(n=320)]*2))

    def test_off_and_ungated(self):
        off = dict.fromkeys(rule.FIELDS,0)
        for change in (dict(dep=12),dict(multi=1),dict(multi=4),dict(pv=[dict(n=325)])):
            line = dict(self.line,**change)
            self.assertEqual(rule.verify(off,line),{})
            with self.assertRaises(ValueError):
                rule.verify(self.data,line)
        rule.verify(dict(off,active=1),self.line)
        with self.assertRaises(ValueError):
            rule.verify(self.data,dict(self.line,trace={'majors':'2'}))

    def test_wire_errors(self):
        for rows in ([],[self.wire]*2,[self.wire+' extra=1'],[self.wire.replace('n0=110','n0=-1')],
                     [self.wire.replace('full=5','r1=5')],[self.wire.replace('targets=2','targets=２')]):
            with self.assertRaises(ValueError):
                rule.proof(rows)
