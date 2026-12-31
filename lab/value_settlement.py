"""Audit additional forcing edges and disjoint subtree spans in quiescence."""
PREFIX = 'info string lab-settlement '
FIELDS = ('active','tested','quiet','escape','checking','other','pv','raised','cut','outer','nodes','nesting')


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing settlement evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed settlement evidence')
        result[k] = int(v)
    return result


def audit(d,active,nodes):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or v<0 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong settlement activation')
    n = d['tested']
    if (d['quiet']+d['escape']+d['checking']!=n or d['nesting']
            or not d['cut']<=d['raised']<=n or d['raised']-d['cut']>d['pv']
            or max(d['pv'],d['other'],d['outer'])>n or bool(n)!=bool(d['outer'])
            or bool(n)!=bool(d['nodes']) or not n<=d['nodes']<=nodes):
        raise ValueError('Inconsistent forcing-edge accounting')


def verify(d,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,active,max(p['n'] for p in line['pv']))
