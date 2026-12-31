"""Reconcile ranked core edges with the public final-depth and node traces."""
PREFIX = 'info string lab-lattice '
LEVELS = tuple(f'ply{i}' for i in range(7))
FEES = tuple(f'fee{i}' for i in range(4))
FIELDS = ('active','tested','starts','second','pv','cut','all','odd','inherited','spent',
          'ranks','depths','scouts','raised')+LEVELS+FEES


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing lattice evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed lattice evidence')
        result[k] = int(v)
    return result


def audit(d,active,attempts,nodes):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or not 0<=v<1<<64 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong lattice activation')
    if not active:
        return
    n,a,p = d['tested'],d['starts'],d['pv']
    levels = [d[k] for k in LEVELS]
    fees = [d[k] for k in FEES]
    if (a!=attempts or not 2<=a<=levels[0]<=15*a or not levels[0]<=p<=n<=nodes
            or not 0<d['second']<n or p+d['cut']+d['all']!=n
            or sum(levels)!=n or sum(levels[1::2])!=d['odd'] or sum(fees)!=n
            or any(b and not a for a,b in zip(levels,levels[1:]))
            or sum((16-i)*v for i,v in enumerate(levels))!=d['depths']
            or not d['raised']<=d['scouts']<=n-a or not a<=n-d['scouts']<=min(p,fees[0])):
        raise ValueError('Invalid core accounting')
    minimum = sum(v<<i for i,v in enumerate(fees))
    charge = sum(i*v for i,v in enumerate(fees))
    if (not minimum<=d['ranks']<=2*minimum-n or d['spent']-d['inherited']!=charge
            or d['inherited']>3*(n-levels[0]) or d['spent']>3*n
            or fees[1]>2*fees[0] or fees[2]>2*fees[1] or fees[3]>2*fees[2]):
        raise ValueError('Path cost or rank inconsistent')


def verify(d,line):
    audit(d,line['dep']==17 and line['multi']==2 and len(line['pv'])==2,
          line['root_depth']['attempts'],max(r['n'] for r in line['pv']))
