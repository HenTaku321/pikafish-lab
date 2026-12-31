"""Check the optimistic natural-clock horizon, value witness and aggregate bounds."""
PREFIX = 'info string lab-deadline '
COUNTS = ('active','seen','tested','units','capped','opposite')
SAMPLE = ('ply','red','black','turn','before','after')
FIELDS = COUNTS+SAMPLE


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected one complete horizon trace')
    out = {}
    for name,item in zip(FIELDS,rows[0],strict=True):
        k,sep,v = item.partition('=')
        if name!=k or not sep or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Invalid horizon field')
        out[k] = int(v)
    return out


def audit(d,ply,active):
    if (set(d)!=set(FIELDS) or any(type(x) is not int or x<0 for x in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong deadline activation')
    n = d['tested']
    if n>d['seen'] or d['capped']>n or d['opposite']>n:
        raise ValueError('Inconsistent deadline totals')
    if not n:
        if d['units'] or any(d[k] for k in SAMPLE):
            raise ValueError('Unexpected nonzero adjustment')
        return
    cost = min(192,max(0,576-abs(d['before']-1024))//2)
    turn = d['turn']
    if (not ply<=d['ply'] or d['ply']+100<=272+max(d['red'],d['black'])
            or not cost or turn not in (0,1) or d['after']!=d['before']+(2*turn-1)*cost
            or not turn<=d['opposite']<n+turn):
        raise ValueError('Invalid deadline sample')
    others = n-1
    capped = d['capped']-(cost==192)
    left = d['units']-cost-192*capped
    if not 0<=capped<=others or not others-capped<=left<=191*(others-capped):
        raise ValueError('Invalid deadline cost distribution')


def verify(d,ply,line):
    active = 155<=ply<272 and line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,ply,active)
