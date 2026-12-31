"""Verify disjoint non-PV scout spans, the six lane budgets and legal activation."""
PREFIX = 'info string lab-canopy '
LANES = tuple('lane'+str(i) for i in range(6))
FIELDS = ('active','tested','raised','nodes','roots','prior','odd','layers')+LANES


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Expected one full canopy report')
    out = {}
    for field,entry in zip(FIELDS,found[0],strict=True):
        k,sep,v = entry.partition('=')
        if k!=field or not sep or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Invalid canopy field')
        out[k] = int(v)
    return out


def verify(d,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    if (set(d)!=set(FIELDS) or any(type(v) is not int or v<0 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong canopy activation')
    n = d['tested']
    if (sum(d[k] for k in LANES)!=n or max(d[k] for k in LANES)>64 or d['prior']>d['roots']
            or d['roots']+d['odd']>n or d['raised']>n or not 4*n<=d['layers']<=128*n
            or bool(d['nodes'])!=bool(n) or not n<=d['nodes']<=max(p['n'] for p in line['pv'])):
        raise ValueError('Overlapping or unaccounted search')
