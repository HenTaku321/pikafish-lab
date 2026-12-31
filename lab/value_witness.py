"""Check all legal-support counters, for live searches and replay alike."""
PREFIX = 'info string lab-witness '
FIELDS = ('active','tested','odd','first','second','failed','empty','moves','layers','nodes','clipped')


def proof(lines):
    matches = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(matches)!=1 or len(matches[0])!=len(FIELDS):
        raise ValueError('Expected one complete legal witness trace')
    result = {}
    for name,item in zip(FIELDS,matches[0],strict=True):
        key,sep,v = item.partition('=')
        if name!=key or not sep or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Unexpected legal witness field')
        result[name] = int(v)
    return result


def verify(data,line):
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    if (set(data)!=set(FIELDS) or any(type(v) is not int or v<0 for v in data.values())
            or data['active']!=int(active) or not active and any(data.values())):
        raise ValueError('Wrong legal witness activation')
    n = data['tested']
    first,second,failed = (data[k] for k in ('first','second','failed'))
    moves = data['moves']
    if (n>6*2*48 or data['odd']>n or first+second+failed+data['empty']!=n
            or data['clipped']>first+second or not 0<=moves-first-2*second-failed<=failed
            or not 2*moves<=data['layers']<=5*moves or bool(moves)!=bool(data['nodes'])
            or not moves<=data['nodes']<=max(v['n'] for v in line['pv'])):
        raise ValueError('Invalid legal witness budget or bounds')
