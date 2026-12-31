"""Synthetic CI regression. No uploaded games, weights or search cache."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_return as model


def board(hist):
    ranks = ('RNBAKABNR','',' C     C ','P P P P P','','','p p p p p',' c     c ','','rnbakabnr')
    pieces = {f+str(i):p for i,r in enumerate(ranks) for f,p in zip('abcdefghi',r) if p!=' '}
    for move in hist:
        pieces[move[2:]] = pieces.pop(move[:2])
    return pieces


def check(binary,net):
    start = time.monotonic()
    disk = shutil.disk_usage('.').free
    if disk < 1 << 30:
        raise RuntimeError('Insufficient free disk')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    positions = [prefix[:9],prefix]
    xs = [model.features(board(h),len(h)%2==0,len(h),0) for h in positions]
    data = [dict(key=i,part='train',result=r,frames=[dict(ply=12+i%2,cp=0,x=xs[i%2])])
            for i,r in enumerate(('W','L','D','U','W','L'))]
    fit = model.fit(data)
    assert fit == model.fit(data)
    weights = [0,2,3,1,7,12,10,14,7,4,6]+[0,-2,-3,-1,-7,-12,-10,-14,-7,-4,-6]+[2,4]
    nodes = ms = hits = 0
    with uci.Engine(binary, net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1) as proc:
        proc.replay(prefix)
        for hist,x in zip(positions,xs,strict=True):
            trials = []
            for coeff in (None,weights,None):
                proc.configure(LabReturn=model.encode(coeff) if coeff else 'off')
                capture = []
                line = uci.search(proc,hist,17,2,capture=capture)
                n = max(p['n'] for p in line['pv'])
                nodes += n
                ms += max(p['t'] for p in line['pv'])
                if coeff:
                    trace = model.proof(capture)
                    model.verify(trace,x,weights,n)
                    assert trace['hits'] and trace['units']
                    hits += trace['hits']
                else:
                    assert not any('lab-return ' in s for s in capture)
                for p in line['pv']:
                    del p['t']
                trials.append(line)
            assert trials[0] == trials[2] != trials[1]
        for option in ['v2:', 'v1:'+'20'*24, 'v1:'+'41'*24, 'v1:'+'1f'*23]:
            try:
                proc.configure(LabReturn=option)
            except RuntimeError as exc:
                assert 'ERROR invalid LabReturn' in str(exc)
                list(proc.until('readyok'))
            else:
                raise RuntimeError('Accepted malformed weights')
    print('Return smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          hits=hits,free_before=disk,free_after=shutil.disk_usage('.').free))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
