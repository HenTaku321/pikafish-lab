"""Synthetic single-thread controls; independently search every selected child."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_conditional as rule


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free < 1 << 30:
        raise RuntimeError('Not enough space')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    tests = nodes = ms = hits = 0
    children = []
    with uci.Engine(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                    LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,hist in [(17,2,prefix[:9]),(17,2,prefix),(12,2,prefix),(14,1,prefix)]:
            positive = depth==17 and width==2
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabConditional='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    data = rule.proof(capture)
                    rows = rule.verify(data,line)
                    print('Conditional evidence',depth,width,{k:data[k] for k in rule.COUNTS})
                    tests += data['tested']
                    hits += data['used']
                    for move,(reply,n) in rows.items():
                        assert reply and n
                        children.append((hist+[move],reply,n))
                else:
                    assert not any(s.startswith(rule.PREFIX) for s in capture)
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if positive:
                assert data['tested']==rule.LIMIT and data['full'] and tries[0]!=tries[1]
            else:
                assert tries[0]==tries[1]
    assert len(children)==tests==2*rule.LIMIT and hits
    with uci.Engine(binary,net,LabPressure=0) as proc:
        for hist,reply,n in children:
            proc.replay(hist+[reply])
            line = uci.search(proc,hist,14,1)
            p, = line['pv']
            assert (reply,n)==(line['best'],p['n']), (reply,n,line)
            nodes += p['n']
            ms += p['t']
    print('Conditional smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          matched=tests,hits=hits,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
