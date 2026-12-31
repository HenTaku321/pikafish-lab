"""Independent geometry, integer operation order and finite-horizon search trace."""
from collections import Counter

PREFIX = 'info string lab-runway '
SAMPLE = ('ply','red','black','turn','ours','theirs','before','after')
FIELDS = ('active','home','away','seen','tested','gain','charge','late')+tuple(
    k+str(i) for i in range(2) for k in SAMPLE)


def proof(lines):
    rows = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Expected a single complete runway report')
    data = {}
    for k,item in zip(FIELDS,rows[0],strict=True):
        name,eq,value = item.partition('=')
        if k!=name or not eq or not value.isascii() or not value.isdigit() or len(value)>20:
            raise ValueError('Malformed runway trace')
        data[k] = int(value)
    return data


def replay(hist):
    ranks = ('RNBAKABNR','',' C     C ','P P P P P','','','p p p p p',' c     c ','','rnbakabnr')
    board = {(x,y):p for y,row in enumerate(ranks) for x,p in enumerate(row) if p!=' '}
    for i,m in enumerate(hist):
        start,end = [(ord(m[j])-97,int(m[j+1])) for j in (0,2)]
        if (start not in board or board[start].isupper()!=(i%2==0)
                or end in board and board[end].isupper()==board[start].isupper()):
            raise ValueError('Inconsistent history for geometry')
        board[end] = board.pop(start)
    return board


def space(board,red):
    blocked = set(board)
    reach = Counter()
    for (x,y),p in board.items():
        if p.lower()=='p' and p.isupper()!=red:
            blocked.add((x,y+(-1 if red else 1)))
            if (y>=5)!=red:
                blocked.update(((x+1,y),(x-1,y)))

    def add(a,b):
        if 0<=a<=8 and 0<=b<=9 and (b>=5)==red and (a,b) not in blocked:
            reach[a,b]+=1

    for (x,y),p in board.items():
        if p.isupper()!=red or p.lower() not in 'rcn':
            continue
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            if p.lower()=='n':
                if (x+dx,y+dy) not in board:
                    for step in (-1,1):
                        add(x+2*dx+step*dy,y+2*dy+step*dx)
            else:
                for i in range(1,10):
                    a,b = x+i*dx,y+i*dy
                    if (a,b) in board:
                        break
                    add(a,b)
    return min(24,sum(min(2,n) for n in reach.values()))


def trunc(n,d):
    return (-1 if n<0 else 1)*(abs(n)//d)


def delta(v,margin,ours,theirs):
    raw = 24*margin if margin<0 else trunc((4*ours-2*theirs)*margin,64)
    return trunc(raw*min(320,max(0,480-abs(v))),320)


def audit(d,ply,enabled,home,away):
    if (set(d)!=set(FIELDS) or any(type(x) is not int or x<0 for x in d.values())
            or d['active']!=int(enabled) or not enabled and any(d.values())
            or enabled and (d['home'],d['away'])!=(home,away)):
        raise ValueError('Wrong activation or root space')
    n,late,gain,charge = (d[k] for k in ('tested','late','gain','charge'))
    if not late<=n<=d['seen']:
        raise ValueError('Invalid leaf counts')
    spare = [n-late,late]
    for i in range(2):
        fields = [d[k+str(i)] for k in SAMPLE]
        if not spare[i]:
            if any(fields):
                raise ValueError('Extra sample')
            continue
        p,r,b,turn,a,c,before,after = fields
        margin = min(64,max(-8,172-p+max(r,b)))
        change = delta(before-1024,margin,a,c)
        if (p<ply or turn not in (0,1) or max(a,c)>24 or i and (a or c)
                or (margin<0)!=bool(i) or not change or after!=before+(1-2*turn)*change):
            raise ValueError('Inconsistent leaf utility')
        gain -= max(0,change)
        charge -= max(0,-change)
        spare[i]-=1
    early,late = spare
    if (not 0<=gain<=early*96 or not late<=charge<=late*192+early*48
            or gain+charge<early+late or gain*48+max(0,charge-192*late)*96>96*48*early):
        raise ValueError('Inconsistent units')


def verify(d,hist,line,offset=0):
    board = replay(hist)
    red = len(hist)%2==0
    ply = len(hist)+offset
    enabled = ply<272 and line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    audit(d,ply,enabled,space(board,red),space(board,not red))
