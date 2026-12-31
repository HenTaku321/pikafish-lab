"""Evidence for the D17 frontier. Only validate actual backed-up values on complete batches."""
from .value_conditional import coordinate

PREFIX = 'info string lab-relay '
LIMIT = 6
COUNTS = ('active','tested','solved','ready','nodes','hits','first','second')
DETAIL = 'mrnfwvqp'
FIELDS = COUNTS+tuple(k+str(i) for i in range(LIMIT) for k in DETAIL)


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected one relay trace')
    out = {}
    for key,item in zip(FIELDS,rows[0],strict=True):
        name,sep,n = item.partition('=')
        if name!=key or not sep or not n.isdigit() or not n.isascii() or len(n)>20:
            raise ValueError('Invalid relay field')
        out[name] = int(n)
    return out


def audit(d,active):
    if (set(d)!=set(FIELDS) or any(type(x) is not int or x<0 for x in d.values())
            or d['active']!=int(active) or not active and any(d.values())
            or not d['tested'] and any(d[k] for k in FIELDS[1:])
            or d['tested']>LIMIT or d['ready'] not in (0,1)
            or d['tested']!=d['solved']+int(not d['ready'] and bool(d['tested']))
            or d['hits']!=d['first']+d['second'] or not d['ready'] and d['hits']
            or d['ready'] and (d['solved']<2 or d['first']<d['solved'] or d['second']<d['solved']-1)):
        raise ValueError('Wrong relay budget or activation')
    nodes = 0
    rows = {}
    for i in range(LIMIT):
        raw = [d[k+str(i)] for k in DETAIL]
        if i>=d['tested']:
            if any(raw):
                raise ValueError('Unexpected extra search')
            continue
        m,r,n,f,w,v,q,p = raw
        move = coordinate(m)
        if (move in rows or bool(f)!=(i<d['solved']) or r and not n or w and not r
                or not f and (v or q or p) or f and (not w or not 0<v<64002
                or not 0<q<131072 or not 0<p<131072)):
            raise ValueError('Bad relay path')
        nodes += 1+n+bool(r)+w
        rows[move] = dict(reply=coordinate(r) if r else None,n=n,tail=coordinate(f) if f else None,w=w,
                          value=v-32001 if v else None,local=q-65536 if q else None,root=p-65536 if p else None)
    if d['nodes']!=nodes:
        raise ValueError('Mismatched subtree work')
    return rows


def verify(d,ply,majors,line):
    active = ply<155 and majors>=5 and line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    rows = audit(d,active)
    if d['nodes']+d['hits']>max(p['n'] for p in line['pv']):
        raise ValueError('Missing relay nodes')
    if d['ready']:
        scores = sorted((r['value'] for r in rows.values()),reverse=True)
        moves = [p['pv'][0] for p in line['pv']]
        if len(set(moves))!=2 or any(m not in rows for m in moves):
            raise ValueError('Unsolved root move')
        for p,m,score in zip(line['pv'],moves,scores[:2],strict=True):
            row = rows[m]
            if (p['pv'][1:3]!=[row['reply'],row['tail']] or p.get('cp')!=row['root']
                    or row['value']!=score):
                raise ValueError('PV or backed-up score mismatch')
    return rows
