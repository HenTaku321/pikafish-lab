"""Synthetic nested path validation only; never reads a private game."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_deadline, value_horizon as rule
from .deadline_smoke import Synthetic


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free < 1 << 30:
        raise RuntimeError('Not enough space')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    children = []
    hits = nodes = ms = 0
    with Synthetic(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,LabDeadline='true',
                   LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,offset,hist in [(17,2,0,prefix[:9]),(17,2,0,prefix),(12,2,0,prefix),
                                        (14,1,0,prefix),(17,2,164,prefix)]:
            positive = depth==17 and width==2 and not offset
            tries = []
            proc.start = offset
            for enabled in (False,True,False):
                proc.configure(LabHorizon='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                clock = value_deadline.proof(capture)
                value_deadline.verify(clock,offset+len(hist),line)
                if enabled:
                    data = rule.proof(capture)
                    paths = rule.verify(data,offset+len(hist),12,line)
                    print('Horizon evidence',depth,width,offset,{k:data[k] for k in rule.COUNT})
                    hits += data['returned']
                    for branch,(reply,n) in paths.items():
                        assert reply and n
                        children.append((hist+list(branch),reply,n))
                else:
                    assert not any(s.startswith(rule.PREFIX) for s in capture)
                for p in line['pv']:
                    del p['t']
                tries.append((line,clock))
            assert tries[0]==tries[2]
            if positive:
                assert data['tested']==8 and data['next'] and data['returned'] and tries[0]!=tries[1]
            else:
                assert tries[0]==tries[1]
    assert 16<len(children)<=48 and hits
    with uci.Engine(binary,net,LabPressure=0) as proc:
        for hist,reply,n in children:
            proc.replay(hist+[reply])
            line = uci.search(proc,hist,14,1)
            p, = line['pv']
            assert (reply,n)==(line['best'],p['n']), (reply,n,line)
            nodes += p['n']
            ms += p['t']
    print('Horizon smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          matched=len(children),hits=hits,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
