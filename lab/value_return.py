"""Training-only finite-horizon return residual. All scoring inputs precede the move."""
from collections import Counter
import math

import numpy as np

from .value_fit import quantize

CFG = dict(horizon=8, ridge=8, max_step=32, sweeps=8, cp_clip=80, outcome=100, future_weight=.60,
           scale=1.6, cap_fee=60, start=120, ramp=80, bound=48, dimension=24)


def features(board, red, ply, clock):
    """Mirror-invariant, root-oriented. Two structural blocks and two common clocks."""
    if type(red) is not bool or type(clock) is not int or not 0 <= clock <= 100 or not 0 <= ply <= 272:
        raise ValueError('Bad pre-move position')
    x = []
    for us in (red,not red):
        pieces = Counter()
        majors = pawns = deep = center = 0
        left = right = False
        for sq,piece in board.items():
            if piece.isupper() != us:
                continue
            p = piece.lower()
            pieces[p] += 1
            file = sq[0]
            rank = int(sq[1]) if us else 9-int(sq[1])
            if rank < 5 or p not in 'rncp' or p == 'p' and rank == 9:
                continue
            majors += p != 'p'
            pawns += p == 'p'
            deep += rank >= 7 and file in 'cdefg'
            center += p != 'p' and file in 'def'
            left |= file in 'abc'
            right |= file in 'ghi'
        x.extend([pieces['r'],pieces['n'],pieces['c'],pieces['p'],pieces['a']+pieces['b'],
                  majors,pawns,deep,center,int(left and right),int(majors and pawns > 0)])
    return x + [min(8,clock//12),max(0,min(8,(clock+272-ply-76)//4))]


def encode(weights):
    if (len(weights) != CFG['dimension'] or not any(weights)
            or any(type(w) is not int or not -32 <= w <= 32 for w in weights)):
        raise ValueError('Bad return coefficients')
    return 'v1:'+bytes(w+32 for w in weights).hex()


def proof(lines):
    rows = [s.split()[3:] for s in lines if s.startswith('info string lab-return ')]
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError('Absent or duplicate return evidence')
    data = dict(item.split('=',1) for item in rows[0])
    if set(data) != {'x','anchor','hits','units'}:
        raise ValueError('Wrong return evidence')
    x = [int(v) for v in data.pop('x').split(',')]
    return dict(x=x,**{k:int(v) for k,v in data.items()})


def verify(info, x, weights, nodes):
    encode(weights)
    if (set(info) != {'x','anchor','hits','units'} or info['x'] != x
            or info['anchor'] != sum(v*w for v,w in zip(x,weights,strict=True))
            or not 0 <= info['hits'] <= nodes+1
            or not info['hits'] <= info['units'] <= info['hits']*CFG['bound']):
        raise ValueError('Unexpected native return vector or counters')


def training(record):
    """One unit of mass per game. Opposite perspective supplies the signed loss,
    not a second game. U is censored for WDL, and has a separate late deadline cost.
    """
    if (record['part'] != 'train' or record['result'] not in ('W','D','L','U')
            or not record['frames']):
        raise ValueError('Not a training trajectory')
    rows = record['frames']
    result = record['result']
    final = CFG['outcome']*{'W':1,'D':0,'L':-1,'U':0}[result]
    data = []
    for i,row in enumerate(rows):
        x,ply,cp = row['x'],row['ply'],row['cp']
        if (len(x) != CFG['dimension'] or any(type(v) is not int or not 0 <= v <= 12 for v in x)
                or type(cp) is not int or ply != rows[0]['ply']+2*i or not 12 <= ply < 272):
            raise ValueError('Invalid training frame')
        if abs(cp) > CFG['cp_clip']:
            continue
        j = i+CFG['horizon']
        future = rows[j]['cp'] if j < len(rows) else final
        future = min(CFG['outcome'],max(-CFG['outcome'],future))
        # Never backfill an unobserved result at the ply cap.
        if result == 'U':
            delta = future-cp if j < len(rows) else 0
            cost = CFG['cap_fee'] * min(1,max(0,(ply-CFG['start'])/CFG['ramp']))
        else:
            delta = final-cp+CFG['future_weight']*(future-final)
            cost = 0
        target = CFG['scale']*delta
        data.extend([(x,target-cost),(x[11:22]+x[:11]+x[22:],-target-cost)])
    return data


def solve(groups):
    design,targets,mass = [],[],[]
    for group in groups:
        for x,y in group:
            design.append(x)
            targets.append(y)
            mass.append(1/len(group))
    if not design:
        raise ValueError('No ordinary positions')
    x = np.array(design,dtype=np.float64)
    y = np.array(targets,dtype=np.float64)
    # The intercept cancels in a leaf minus root residual, so do not serialize it.
    mx,my = np.average(x,axis=0,weights=mass), np.average(y,weights=mass)
    w = np.sqrt(mass)
    weights = quantize((x-mx)*w[:,None],(y-my)*w,[0]*CFG['dimension'],CFG)
    return weights,float(my - mx@weights)


def fit(games):
    if len(games) < 4 or len({g['key'] for g in games}) != len(games):
        raise ValueError('Expected disjoint training games')
    groups = [training(g) for g in games]
    if sum(bool(g) for g in groups) < 4:
        raise ValueError('Too few ordinary trajectories')
    errors = []
    for i,test in enumerate(groups):
        if test:
            weights,bias = solve(groups[:i]+groups[i+1:])
            errors.append(sum((bias+sum(v*w for v,w in zip(x,weights,strict=True))-y)**2
                              for x,y in test)/len(test))
    weights,_ = solve(groups)
    return dict(weights=weights,option=encode(weights),positions=sum(map(len,groups))//2,
                by_game=[len(group)//2 for group in groups],loo_rmse=math.sqrt(sum(errors)/len(errors)))
