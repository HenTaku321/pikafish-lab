"""Validate a two-response tree with exact path keys and inclusive node accounting."""
from .value_conditional import coordinate

PREFIX = 'info string lab-horizon '
COUNT = ('active','targets','tested','nodes','visits','used','fallback','full',
         'next','entered','returned','resumed','pv')
FIELDS = COUNT+tuple(k+str(j) for j in range(24) for k in 'mrn')


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected one complete horizon report')
    data = {}
    for name,item in zip(FIELDS,rows[0],strict=True):
        k,sep,v = item.partition('=')
        if k!=name or not sep or not v.isdigit() or not v.isascii() or len(v)>20:
            raise ValueError('Malformed forecast')
        data[k] = int(v)
    return data


def audit(d,active):
    if (set(d)!=set(FIELDS) or any(type(x) is not int or x<0 for x in d.values())
            or d['active']!=int(active) or not active and any(d.values())
            or not d['targets'] and any(d[k] for k in FIELDS[1:])
            or d['targets']==1 or d['targets']>8 or d['visits']!=d['used']+d['fallback']
            or d['full']>d['used'] or d['entered']!=d['returned']+d['resumed']
            or d['pv']>d['returned'] or d['entered'] and not d['next']
            or d['visits'] and not d['tested']):
        raise ValueError('Inconsistent horizon counters')
    paths = {}
    first = later = nodes = 0
    for i in range(8):
        parent = None
        for j in range(3):
            index = str(3*i+j)
            raw,r,n = (d[k+index] for k in 'mrn')
            if not raw:
                if r or n or not j and i<d['targets']:
                    raise ValueError('Incomplete forecast')
                parent = None
                continue
            if bool(r)!=bool(n) or i>=d['targets'] or j and parent is None:
                raise ValueError('Orphaned forecast')
            move = coordinate(raw)
            reply = coordinate(r) if r else None
            key = parent+(move,) if j else (move,)
            if key in paths:
                raise ValueError('Duplicate move within a branch')
            paths[key] = (reply,n)
            nodes += 1+n
            if not j:
                parent = (move,reply) if r else None
                first += bool(r)
                nodes += bool(r)
            else:
                later += bool(r)
    if (first,later,nodes)!=(d['tested'],d['next'],d['nodes']):
        raise ValueError('Mismatched forecast budget')
    return paths


def verify(d,ply,majors,line):
    active = (ply<155 and majors>=5 and line['dep']==17 and line['multi']==2 and len(line['pv'])==2)
    paths = audit(d,active)
    if d['nodes']+d['visits']+d['entered']>max(p['n'] for p in line['pv']):
        raise ValueError('Omitted forecast nodes')
    return paths
