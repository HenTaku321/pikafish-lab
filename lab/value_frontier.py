"""Strict audit of in-tree depth accounting. Never read timing as a decision input."""
FIELDS = ('active','tested','units','odd','raised','before','after')


def proof(lines):
    matches = [s.split()[3:] for s in lines if s.startswith('info string lab-frontier ')]
    if len(matches)!=1 or len(matches[0])!=len(FIELDS):
        raise ValueError('Expected one complete path budget trace')
    result = {}
    for name,item in zip(FIELDS,matches[0],strict=True):
        key,sep,v = item.partition('=')
        if name!=key or not sep or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Unexpected path budget field')
        result[name] = int(v)
    return result


def verify(data,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    if (set(data)!=set(FIELDS) or any(type(v) is not int or v<0 for v in data.values())
            or data['active']!=int(active) or not active and any(data.values())):
        raise ValueError('Wrong path budget activation')
    n = data['tested']
    if (n>max(v['n'] for v in line['pv']) or data['odd']>n or data['raised']>n
            or not n<=data['units']<=2*n or not n<=data['after']<=128*n
            or data['before']-data['after']!=data['units']):
        raise ValueError('Incorrect path budget accounting')
