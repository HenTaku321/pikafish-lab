"""Audit a post-PV consent test; root scores are never derived from the two children."""
from .value_conditional import coordinate

PREFIX = 'info string lab-consent '
COUNTS = ('active','primary','tested','solved','nodes','blocked')
PATH = 'mrnqfwc'
FIELDS = COUNTS+tuple(k+str(i) for i in range(2) for k in PATH)


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected one consent trace')
    out = {}
    for key,item in zip(FIELDS,rows[0],strict=True):
        name,sep,n = item.partition('=')
        if name!=key or not sep or not n.isascii() or not n.isdigit() or len(n)>20:
            raise ValueError('Invalid consent field')
        out[key] = int(n)
    return out


def audit(d,active):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or v<0 for v in d.values())
            or d['active']!=int(active) or bool(d['primary'])!=active
            or not active and any(d.values()) or d['tested']>2 or d['solved']>2
            or d['tested']!=d['solved']+int(d['tested']>0 and d['solved']<2)):
        raise ValueError('Invalid consent scope')
    rows = []
    work = 0
    for i in range(2):
        raw = [d[k+str(i)] for k in PATH]
        if i>=d['tested']:
            if any(raw):
                raise ValueError('Unused path is populated')
            continue
        m,r,n,q,f,w,c = raw
        if (bool(f)!=(i<d['solved']) or bool(q)!=bool(r) or bool(c)!=bool(f)
                or r and not n or w and not r or f and not w or max(q,c)>=131072):
            raise ValueError('Broken child evidence')
        rows.append(dict(move=coordinate(m),reply=coordinate(r) if r else None,n=n,
                         reply_cp=q-65536 if r else None,tail=coordinate(f) if f else None,
                         w=w,child_cp=c-65536 if f else None))
        work += 1+n+bool(r)+w
    blocked = False
    if d['solved']==2 and all(abs(r[k])<=240 for r in rows for k in ('reply_cp','child_cp')):
        a,b = rows
        x,y = a['reply_cp']-b['reply_cp'],b['child_cp']-a['child_cp']
        blocked = x+y<0 or min(x,y)<-6
    if (d['blocked']!=int(blocked) or d['nodes']!=work
            or len({r['move'] for r in rows})!=len(rows)):
        raise ValueError('Invalid veto, nodes or path identity')
    return rows


def verify(d,line):
    pv,t = line['pv'],line['trace']
    active = line['dep']==17 and line['multi']==2 and len(pv)==2 and t is not None
    rows = audit(d,active)
    if not active:
        return rows
    if any(p['n']!=d['primary']+d['nodes'] for p in pv):
        raise ValueError('Incomplete node accounting')
    if any(p['pv'][0]!=r['move'] for p,r in zip(pv,rows)):
        raise ValueError('Different root lines')
    if (rows and (int(t['majors'])<=2 or t['j']=='-1' or any('cp' not in p for p in pv)
                 or not 0<=pv[0]['cp']<=40 or not 0<=pv[0]['cp']-pv[1]['cp']<=6
                 or t['eligible']!=str(1-d['blocked']))
            or not rows and t['eligible']=='1' and len(pv[0]['pv'])>=2
            or d['blocked'] and (t['pick']!='0' or float(t['p2']) or line['best']!=pv[0]['pv'][0])):
        raise ValueError('Invalid eligibility or draw')
    return rows


def compare(before,after,d):
    verify(d,after)
    def untimed(line):
        return dict(line,pv=[{k:v for k,v in p.items() if k!='t'} for p in line['pv']])
    want = untimed(before)
    if d['active'] and bool(d['tested'])!=(before['trace']['eligible']=='1'
                                          and len(before['pv'][0]['pv'])>=2):
        raise ValueError('Different original eligibility')
    if d['blocked']:
        want.update(best=before['pv'][0]['pv'][0],
                    trace=dict(before['trace'],eligible='0',pick='0',p2='0'))
    for p in want['pv']:
        p['n'] += d['nodes']
    if want!=untimed(after):
        raise ValueError('Unexpected main search, logits or sampling change')
