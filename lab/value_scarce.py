"""Reconcile disjoint defense spans and static values in each perspective."""
PREFIX = 'info string lab-scarce '
FIELDS = ('active','marked','tested','pv','front','plies','depths','nodes','seen','changed',
          'units','behind','other','before0','after0','before1','after1')


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing scarcity evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed scarcity evidence')
        result[k] = int(v)
    return result


def audit(d,active,nodes):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or not 0<=v<1<<64 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong scarcity activation')
    n,f,p = d['tested'],d['front'],d['plies']
    if (d['marked'] or max(f,d['pv'])>n or not n<=d['nodes']<=nodes
            or not 7*n<=d['depths']<=17*n or (p-n)%2 or not 3*n-2*f<=p<=9*n-8*f
            or not n and (d['seen'] or d['nodes'])):
        raise ValueError('Invalid marked path counts')
    m,b,o,u = (d[k] for k in ('changed','behind','other','units'))
    if not max(o,b)<=m<=d['seen']:
        raise ValueError('Invalid marked leaf counts')
    for i,count in enumerate((m-o,o)):
        a,z = d[f'before{i}'],d[f'after{i}']
        if not count:
            if a or z:
                raise ValueError('Unexpected perspective witness')
            continue
        s = 1-2*i
        v = s*(a-8192)
        delta = min(96,(384-v)//8)
        if abs(v)>4096 or delta<=0 or z!=a+s*delta:
            raise ValueError('Wrong branch adjustment')
        b -= int(v<0)
        u -= delta
        m -= 1
    if not 0<=b<=m or not 48*b+m-b<=u<=96*b+48*(m-b):
        raise ValueError('Inconsistent marked value totals')


def verify(d,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,active,max(p['n'] for p in line['pv']))
