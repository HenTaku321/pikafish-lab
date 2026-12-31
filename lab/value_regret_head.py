"""Q8 response-cost head on frozen serialized NNUE inputs. No training data in this module."""
import re

import numpy as np

from .value_fit import quantize

CFG = dict(bucket=23,width=128,max_cp=120,target_cap=32,scale=256,units_per_cp=4,charge_cap=24,
           ridge_per_row=1024,sweeps=8,max_step=127,min_train=128,min_valid=32,min_changed=20,min_positive=8)
BIAS = 1<<22
PREFIX = 'info string lab-regret '
FIELDS = ('active','seen','tested','units','v','dot','cost','x')


def encode(weights,bias):
    if (type(bias) is not int or not -BIAS<=bias<BIAS or len(weights)!=CFG['width']
            or any(type(w) is not int or not -127<=w<=127 for w in weights) or not any(weights)):
        raise ValueError('Bad response coefficients')
    return f'r1:{bias+BIAS:08x}'+bytes(w+127 for w in weights).hex()


def check_rows(rows,part):
    if (part not in ('train','valid') or len({r['key'] for r in rows})!=len(rows)
            or len(rows)<CFG['min_'+part]):
        raise ValueError('Wrong split or too few independent positions')
    for row in rows:
        if (row['part']!=part or row['bucket']!=CFG['bucket'] or type(row['cp']) is not int
                or abs(row['cp'])>CFG['max_cp'] or type(row['gap']) is not int
                or type(row['different']) is not bool or not row['different'] and row['gap']
                or len(row['x'])!=CFG['width'] or any(type(x) is not int or not 0<=x<=127 for x in row['x'])):
            raise ValueError('Bad response example')


def target(row):
    return max(0,min(CFG['target_cap'],row['gap']))


def fit(rows):
    check_rows(rows,'train')
    if (sum(r['different'] for r in rows)<CFG['min_changed']
            or sum(r['gap']>0 for r in rows)<CFG['min_positive']):
        raise ValueError('Insufficient response contrasts')
    x = np.asarray([r['x'] for r in rows],dtype=np.float64)
    y = np.asarray([target(r) for r in rows],dtype=np.float64)*CFG['scale']*CFG['units_per_cp']
    mx,my = x.mean(axis=0),y.mean()
    weights = quantize(x-mx,y-my,[0]*CFG['width'],dict(CFG,ridge=CFG['ridge_per_row']*len(rows)))
    bias = round(float(my-mx@weights))
    return dict(weights=weights,bias=bias,option=encode(weights,bias),mean=float(my/(CFG['scale']*CFG['units_per_cp'])))


def predict(x,model,v):
    total = model['bias'] + sum(w*k for w,k in zip(model['weights'],x,strict=True))
    cost = min(CFG['charge_cap'],(max(0,total)+128)//256)
    return total,cost*max(0,min(240,360-abs(v)))//240


def metrics(rows,model):
    check_rows(rows,'valid')
    observed = [target(r) for r in rows]
    forecast = [predict(r['x'],model,0)[1]/CFG['units_per_cp'] for r in rows]
    def error(pred):
        diff = [p-o for p,o in zip(pred,observed,strict=True)]
        return dict(mae=sum(map(abs,diff))/len(diff),mse=sum(d*d for d in diff)/len(diff))
    return dict(n=len(rows),baseline=error([model['mean']]*len(rows)),estimated=error(forecast),
                nonzero=sum(v>0 for v in forecast),unique=len(set(forecast)))


def proof(lines):
    records = [s[len(PREFIX):].split() for s in lines if s.startswith(PREFIX)]
    if len(records)!=1 or len(records[0])!=len(FIELDS):
        raise ValueError('Expected one complete response trace')
    evidence = {}
    for name,item in zip(FIELDS,records[0],strict=True):
        k,sep,v = item.partition('=')
        if k!=name or not sep:
            raise ValueError('Unknown response field')
        if k=='x':
            if v=='-':
                evidence[k] = 0
            elif re.fullmatch('[0-9a-f]{256}',v):
                # Store the full witness as a lossless integer, including a nonempty marker.
                evidence[k] = int('1'+v,16)
            else:
                raise ValueError('Bad native response input')
        else:
            if not re.fullmatch('-?[0-9]{1,20}' if k=='v' else '[0-9]{1,20}',v):
                raise ValueError('Bad response counter')
            evidence[k] = int(v)
    return evidence


def verify(info,line,model):
    encode(model['weights'],model['bias'])
    active = line['dep']==17 and line['multi']==2 and len(line['pv'])==2
    if (info.keys()!=set(FIELDS) or any(type(v) is not int for v in info.values())
            or info['active']!=int(active) or not active and any(info.values())
            or not 0<=info['tested']<=info['seen']<=2*max(p['n'] for p in line['pv'])+32
            or not info['tested']<=info['units']<=CFG['charge_cap']*info['tested']):
        raise ValueError('Incorrect response accounting')
    if not info['tested']:
        if any(info[k] for k in ('v','dot','cost','x')):
            raise ValueError('Unexpected response witness')
        return
    if (info['x']>>1024)!=1 or not 0<info['cost']<=info['units'] or abs(info['v'])>=360:
        raise ValueError('Missing response witness')
    x = list(info['x'].to_bytes(129,'big')[1:])
    if max(x)>127 or predict(x,model,info['v'])!=(info['dot'],info['cost']):
        raise ValueError('Wrong quantized response charge')
