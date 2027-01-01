"""Independent four-endpoint wire decoder and integer in-search witness checks."""
from functools import lru_cache

PREFIX = 'info string lab-fates '
SAMPLE = ('ply','red','black','majors','raw','band','before','after')
PERIODS = tuple(f'period{i}' for i in range(4))
FIELDS = ('active','tag','seen','tested','other','gain','cost')+PERIODS+tuple(
    k+str(i) for i in range(2) for k in SAMPLE)


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing outcome evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed outcome evidence')
        result[k] = int(v)
    return result


@lru_cache(maxsize=4)
def decode(wire):
    if (type(wire) is not str or len(wire)!=939 or not wire.startswith('v1:')
            or any(c not in '0123456789abcdef' for c in wire[3:])):
        raise ValueError('Incorrect outcome table encoding')
    data = bytes.fromhex(wire[3:])
    tag = 0
    for x in data:
        tag = (tag*257+x)%(1<<64)
    if any(sum(data[j:j+4])!=255 for j in range(0,len(data),4)):
        raise ValueError('Unnormalized probabilities')
    return data,tag


def trunc(n,d):
    return (-1 if n<0 else 1)*(abs(n)//d)


def correction(data,b,raw):
    if not 1<=b<=12:
        raise ValueError('Invalid outcome band')
    x = min(768,max(0,384+raw))
    i,w = divmod(x,96)

    def probability(row,k):
        start = 36*row+4*i+k
        return (96-w)*data[start]+(w*data[start+4] if w else 0)

    num = sum(p*(probability(b,k)-probability(0,k)) for k,p in enumerate((256,0,-384,-320)))
    v = min(192,max(-192,trunc(num,255*96)))
    return trunc(v*min(192,max(0,576-abs(raw))),192)


def example(d,turn,start,data):
    sample = [d[k+str(turn)] for k in SAMPLE]
    if not (d['other'] if turn else d['tested']-d['other']):
        if any(sample):
            raise ValueError('Unexpected example')
        return 0
    ply,red,black,m,shift,b,before,after = sample
    if (not start<=ply<272 or max(red,black)>min(100,ply) or m>12 or not 448<shift<1600
            or not 32768<=before<=98304 or not 32768<=after<=98304):
        raise ValueError('Invalid example inputs')
    stage = 0 if ply<84 else 1 if ply<=172 else 2 if ply<=172+max(red,black) else 3
    if b!=1+stage*3+int(m>4)+int(m>8) or not d[PERIODS[stage]]:
        raise ValueError('Mismatched example bucket')
    sign = 1-2*turn
    change = correction(data,b,sign*(shift-1024))
    if not change or sign*(after-before)!=change:
        raise ValueError('Inconsistent outcome correction')
    return change


def audit(d,active,start,wire):
    data,tag = decode(wire)
    if (set(d)!=set(FIELDS) or any(type(v) is not int or not 0<=v<1<<64 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Inconsistent outcome activation')
    if not active:
        return
    n = d['tested']
    if (d['tag']!=tag or not d['other']<=n<=d['seen'] or not n<=d['gain']+d['cost']<=192*n
            or sum(d[k] for k in PERIODS)!=n or start>=84 and d['period0']
            or start>172 and d['period1']):
        raise ValueError('Inconsistent outcome accounting')
    a,b = [example(d,t,start,data) for t in range(2)]
    if (d['gain']<max(a,0)+max(b,0) or d['cost']<max(-a,0)+max(-b,0)
            or not 0<=d['gain']+d['cost']-abs(a)-abs(b)<=192*(n-int(bool(a))-int(bool(b)))):
        raise ValueError('Inconsistent outcome totals')


def verify(d,start,line,wire):
    audit(d,line['dep']==17 and line['multi']==2 and len(line['pv'])==2 and start<272,start,wire)
