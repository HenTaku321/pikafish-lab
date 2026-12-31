"""Independent stock accounting from moves, material witnesses and the clock."""
from .value_runway import replay, trunc

PREFIX = 'info string lab-capital '
COUNTS = ('active','pawns','rooks','majors','seen','tested','kept','empty','late','gain','cost')
SAMPLE = ('ply','red','black','turn','p','w','b','initial','before','after')
FIELDS = COUNTS+tuple(k+str(i) for i in range(3) for k in SAMPLE)
PIECES = {1305*r+720*n+773*c:(r,n,c) for r in range(3) for n in range(3) for c in range(3)}


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Missing or duplicate stock evidence')
    d = {}
    for name,token in zip(FIELDS,rows[0],strict=True):
        key,sep,v = token.partition('=')
        if name!=key or not sep or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Invalid stock evidence field')
        d[key] = int(v)
    return d


def stock(p,r,m):
    return min(2,p)*min(2,r)*max(0,m-4)


def values(x,p,w,b,t):
    if w not in PIECES or b not in PIECES:
        raise ValueError('Impossible material')
    a,c = PIECES[w],PIECES[b]
    k = stock(p,a[0]+c[0],sum(a)+sum(c))
    amount = -192 if t<0 else 3*k*min(t,64)//64
    phase = min(2160,max(0,min(w,b)-1305))
    old = 96*phase*max(0,240-abs(x))//(2160*240)
    new = trunc(amount*min(384,max(0,576-abs(x))),384)
    return old,new,2 if t<0 else int(amount==0)


def audit(d,ply,active,root):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or v<0 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Incorrect stock activation')
    if not active:
        return
    p0,w0,b0 = root
    a,c = PIECES[w0],PIECES[b0]
    if (d['pawns'],d['rooks'],d['majors'])!=(p0,a[0]+c[0],sum(a)+sum(c)):
        raise ValueError('Root stock mismatch')
    counts = [d[k] for k in ('kept','empty','late')]
    gain,cost = d['gain'],d['cost']
    if not sum(counts)==d['tested']<=d['seen']:
        raise ValueError('Incorrect stock accounting')
    for i,count in enumerate(counts):
        witness = [d[k+str(i)] for k in SAMPLE]
        if not count:
            if any(witness):
                raise ValueError('Unexpected nonempty stock witness')
            continue
        at,red,black,turn,p,w,b,initial,before,after = witness
        x,sign = initial-1024,1-2*turn
        old,new,bucket = values(x,p,w,b,172-at+max(red,black))
        # A null swaps the side without incrementing gamePly; a later capture
        # revalidates both clocks but does not restore ply parity.
        if (at<ply or turn not in (0,1) or p>p0 or max(red,black)>at
                or any(v>v0 for s,s0 in ((w,w0),(b,b0)) for v,v0 in zip(PIECES[s],PIECES[s0],strict=True))
                or i!=bucket or old==new or before!=initial+sign*old or after!=initial+sign*new):
            raise ValueError('Invalid stock adjustment')
        counts[i] -= 1
        gain -= max(0,new-old)
        cost -= max(0,old-new)
    kept,empty,late = counts
    if (not 0<=gain<=96*kept or not empty+late<=cost<=96*(kept+empty)+288*late
            or not kept+empty+late<=gain+cost<=96*(kept+empty)+288*late):
        raise ValueError('Out-of-range stock adjustment totals')


def verify(d,hist,line,offset=0):
    board = replay(hist)
    p = sum(v==('p' if len(hist)%2 else 'P') for v in board.values())
    sides = [sum(1305*(v.lower()=='r')+720*(v.lower()=='n')+773*(v.lower()=='c')
                 for v in board.values() if v.isupper()==red) for red in (True,False)]
    ply = len(hist)+offset
    active = ply<272 and line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,ply,active,(p,*sides))
