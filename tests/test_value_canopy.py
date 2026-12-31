import unittest

from lab import value_canopy as audit


class CanopyTests(unittest.TestCase):
    def setUp(self):
        self.line = dict(dep=17,multi=2,pv=[dict(n=40),dict(n=60)])
        self.d = dict.fromkeys(audit.FIELDS,0)
        self.d.update(active=1,tested=4,nodes=50,roots=1,prior=1,odd=1,layers=47,lane2=2,lane5=2)

    def test_lane(self):
        audit.verify(self.d,self.line)
        for fault in (dict(prior=2),dict(odd=4),dict(raised=5),dict(nodes=61),dict(nodes=3),
                      dict(layers=15),dict(lane3=1),dict(roots=True),dict(active=0),
                      dict(lane2=65,tested=67,nodes=67,layers=670)):
            with self.assertRaises(ValueError):
                audit.verify(dict(self.d,**fault),dict(self.line,pv=[dict(n=80),dict(n=100)])
                             if 'lane2' in fault else self.line)

    def test_negative(self):
        off = dict.fromkeys(audit.FIELDS,0)
        for change in (dict(dep=14),dict(multi=3),dict(pv=[dict(n=60)])):
            line = dict(self.line,**change)
            audit.verify(off,line)
            with self.assertRaises(ValueError):
                audit.verify(self.d,line)

    def test_parse(self):
        row = audit.PREFIX+' '.join(f'{k}={v}' for k,v in self.d.items())
        self.assertEqual(audit.proof([row]),self.d)
        for case in ([],[row,row],[row+' extra=2'],[row[:-1]+'-1'],[row.replace('roots','odd')]):
            with self.assertRaises(ValueError):
                audit.proof(case)
