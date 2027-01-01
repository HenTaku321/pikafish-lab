import unittest

from lab import value_fates as f


class Fates(unittest.TestCase):
    def setUp(self):
        self.wire = 'v1:'+('00ff0000'*9)+('400000bf'*108)
        self.data,self.tag = f.decode(self.wire)
        self.d = dict.fromkeys(f.FIELDS,0)
        # Relative to a certain draw: 64 wins and 191 unresolved.
        self.delta = (191*320-64*256)//255
        self.d.update(active=1,seen=4,tested=2,other=1,tag=self.tag,period0=2,cost=2*self.delta)
        for i in range(2):
            for k,v in zip(f.SAMPLE,(32+i,5,5,9,1024,3,65536,65536-(1-2*i)*self.delta),strict=True):
                self.d[k+str(i)] = v

    def test_compute(self):
        for s in (-1,1):
            self.assertEqual(f.correction(self.data,1,s*384),-self.delta)
            self.assertEqual(f.correction(self.data,12,s*480),-(self.delta//2))
            self.assertEqual(f.correction(self.data,3,s*576),0)
        table = f.decode('v1:'+'00ff0000'*9+('ff000000'+'00ff0000'*8)*12)[0]
        self.assertEqual(f.correction(table,1,-750),0)
        self.assertEqual(f.correction(table,1,-384),192)
        self.assertEqual(f.correction(table,1,-336),128)
        self.assertEqual(f.correction(table,1,-288),0)
        for wire in [self.wire[:-1],self.wire.upper(),self.wire+'0',self.wire.replace('bf','c0'),
                     'off','v1:'+'00'*468]:
            self.assertRaises(ValueError,f.decode,wire)

    def test_examples(self):
        f.audit(self.d,True,12,self.wire)
        for k in ('active','seen','tested','tag','other','band0','band1','cost','after0','before1',
                  'period0','raw1','majors1','ply0'):
            self.assertRaises(ValueError,f.audit,dict(self.d,**{k:0}),True,12,self.wire)
        self.assertRaises(ValueError,f.audit,dict(self.d,cost=2*self.delta+1),True,12,self.wire)
        d = dict(self.d,ply0=271,ply1=271,period0=0,period2=1,period3=1,red0=99,red1=98,band0=9,band1=12)
        f.audit(d,True,271,self.wire)
        self.assertRaises(ValueError,f.audit,dict(d,red1=99),True,271,self.wire)
        f.audit(dict(d,red0=100),True,271,self.wire)

    def test_boundaries(self):
        off = dict.fromkeys(f.FIELDS,0)
        line = dict(dep=17,multi=2,pv=[{},{}])
        f.verify(self.d,30,line,self.wire)
        f.verify(off,272,line,self.wire)
        for change in [dict(dep=12),dict(multi=1),dict(pv=[{}])]:
            f.verify(off,0,dict(line,**change),self.wire)
            self.assertRaises(ValueError,f.verify,self.d,0,dict(line,**change),self.wire)

    def test_trace(self):
        s = f.PREFIX+' '.join(f'{k}={self.d[k]}' for k in f.FIELDS)
        self.assertEqual(f.proof([s]),self.d)
        for bad in [[],[s,s],[s+' x'],[s[:-1]+'!'],[s.replace('tag','tested')]]:
            self.assertRaises(ValueError,f.proof,bad)
