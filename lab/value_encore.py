"""Check one retry per exhausted node and per-iteration, per-PV quotas."""
PREFIX = 'info string lab-encore '
LANES = tuple(f'lane{i}' for i in range(12))
FIELDS = ('active','inside','tested','raised','odd','captures','nodes','before','after','restored','replaced')+LANES


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing encore evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed encore evidence')
        result[k] = int(v)
    return result


def audit(d,active,nodes):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or not 0<=v<1<<64 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong encore activation')
    n = d['tested']
    if (d['inside'] or sum(d[k] for k in LANES)!=n or max(d[k] for k in LANES)>128
            or max(d['raised'],d['odd'],d['captures'],d['replaced'])>n
            or not n<=d['nodes']<=nodes or bool(d['nodes'])!=bool(n)
            or not n<=d['before']<=9*n or not 3*n<=d['after']<=11*n
            or not 2*n<=d['restored']<=10*n or d['after']-d['before']!=d['restored']):
        raise ValueError('Unexpected retry, depth or span accounting')


def verify(d,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,active,max(p['n'] for p in line['pv']))
