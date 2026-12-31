"""Only synthetic positions, no model files or game records from private runs."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_frontier as frontier


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free < 1 << 30:
        raise RuntimeError('Insufficient free disk')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    tests = nodes = ms = restored = 0
    with uci.Engine(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                    LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,hist in [(17,2,prefix[:9]),(17,2,prefix),(12,2,prefix),(14,1,prefix)]:
            valid = depth==17 and width==2
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabFrontier='true' if enabled else 'false')
                captured = []
                line = uci.search(proc,hist,depth,width,capture=captured)
                uci.check_root_depth(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    trace = frontier.proof(captured)
                    frontier.verify(trace,line)
                    tests += trace['tested']
                    restored += trace['units']
                    print('Frontier evidence',depth,width,trace)
                else:
                    assert not any('lab-frontier ' in s for s in captured)
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if not valid or not trace['tested']:
                assert tries[0]==tries[1]
            else:
                assert tries[0]!=tries[1]
    assert tests and restored
    print('Frontier smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          tests=tests,restored=restored,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
