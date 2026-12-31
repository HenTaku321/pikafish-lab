"""Verify the fixed child budget and include every forecast edge in the main node count."""
PREFIX = 'info string lab-conditional '
LIMIT = 8
COUNTS = ('active','targets','tested','nodes','visits','used','fallback','full')
FIELDS = COUNTS+tuple(k+str(i) for i in range(LIMIT) for k in 'mrn')


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected one complete conditional trace')
    out = {}
    for name,item in zip(FIELDS,rows[0],strict=True):
        key,sep,s = item.partition('=')
        if name!=key or not sep or not s.isascii() or not s.isdigit() or len(s)>20:
            raise ValueError('Invalid conditional field')
        out[key] = int(s)
    return out


def coordinate(raw):
    a,b = divmod(raw,128)
    if a==b or min(a,b)<0 or max(a,b)>=90:
        raise ValueError('Not a board move')
    return ''.join('abcdefghi'[s%9]+str(s//9) for s in (a,b))


def predictions(data):
    rows = {}
    for i in range(LIMIT):
        m,r,n = (data[k+str(i)] for k in 'mrn')
        if i>=data['targets']:
            if m or r or n:
                raise ValueError('Nonempty inactive branch')
            continue
        move = coordinate(m)
        if move in rows or bool(r)!=bool(n):
            raise ValueError('Duplicate root or missing child evidence')
        rows[move] = (coordinate(r) if r else None,n)
    return rows


def audit(data,active):
    if (set(data)!=set(FIELDS) or any(type(x) is not int or x<0 for x in data.values())
            or data['active']!=int(active) or not active and any(data.values())
            or not data['targets'] and any(data[k] for k in FIELDS[1:])
            or data['targets']==1 or data['targets']>LIMIT):
        raise ValueError('Wrong conditional activation')
    rows = predictions(data)
    if (data['tested']!=sum(r is not None for r,n in rows.values())
            or data['nodes']!=sum(n+1 for r,n in rows.values())
            or not data['tested'] and data['visits'] or data['full']>data['used']
            or data['visits']!=data['used']+data['fallback']):
        raise ValueError('Invalid conditional tree accounting')
    return rows


def verify(data,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    rows = audit(data,active)
    if (data['nodes']+data['visits']>max(p['n'] for p in line['pv'])
            or rows and line.get('trace') and int(line['trace']['majors'])<3):
        raise ValueError('Out-of-budget conditional search')
    return rows
