"""Bounded prior-iteration inference with an independently requantized example."""
PREFIX = 'info string lab-lagged '
SAMPLE = ('depth','n','up','sum','start','end')
FIELDS = ('active','lower','upper','exact','published','tested','positive','rise','fall',
          'qhits','odd','before','after')+SAMPLE


def proof(lines):
    found = [line[len(PREFIX):].split() for line in lines if line.startswith(PREFIX)]
    if len(found)!=1 or len(found[0])!=len(FIELDS):
        raise ValueError('Missing lagged evidence')
    result = {}
    for k,token in zip(FIELDS,found[0],strict=True):
        name,eq,v = token.partition('=')
        if k!=name or not eq or not v.isascii() or not v.isdigit() or len(v)>20:
            raise ValueError('Malformed lagged evidence')
        result[k] = int(v)
    return result


def audit(d,active):
    if (set(d)!=set(FIELDS) or any(type(v) is not int or not 0<=v<1<<64 for v in d.values())
            or d['active']!=int(active) or not active and any(d.values())):
        raise ValueError('Wrong lagged activation')
    total = d['lower']+d['upper']+d['exact']
    k,p = d['tested'],d['positive']
    if (total>9*2048*16 or not int(k>0)<=d['published']<=min(total//3,9*2048)
            or max(p,d['qhits'],d['odd'])>k or not p<=d['rise']<=40*p
            or not k-p<=d['fall']<=40*(k-p)
            or d['after']-d['before']!=d['rise']-d['fall']
            or not 80*k<=d['before']<=944*k or not 40*k<=d['after']<=984*k):
        raise ValueError('Invalid calibration totals')
    if not k:
        if any(d[t] for t in SAMPLE):
            raise ValueError('Unexpected first sample')
        return
    n,up,s = d['n'],d['up'],d['sum']-2048
    if (not 9<=d['depth']<=17 or not 3<=n<=min(total,16) or up>n
            or not up-128*(n-up)<=s<=128*up-(n-up)
            or 4*(up if s>0 else n-up)<3*n):
        raise ValueError('Invalid support for first prediction')
    change = min(40,abs(s)//(2*n+4))*(1 if s>0 else -1)
    count,units = (p,d['rise']) if s>0 else (k-p,d['fall'])
    if (not change or d['end']-d['start']!=change or not 80<=d['start']<=944
            or not 1<=count or not count-1<=units-abs(change)<=40*(count-1)
            or not 80*(k-1)<=d['before']-d['start']<=944*(k-1)):
        raise ValueError('Calibration evidence does not reproduce')


def verify(d,line):
    audit(d,line['dep']==17 and line['multi']==2 and len(line['pv'])==2)
