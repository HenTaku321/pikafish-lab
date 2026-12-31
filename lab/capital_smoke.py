"""Synthetic positions only. Test switchback identity including node counts."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_capital as rule
from .deadline_smoke import Synthetic


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free<1<<30:
        raise RuntimeError('Not enough space')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    nodes = ms = tested = late = 0
    with Synthetic(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                   LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,offset,hist in [(17,2,0,prefix[:9]),(17,2,0,prefix),(17,2,170,prefix),
                                        (12,2,0,prefix),(14,1,0,prefix)]:
            tries = []
            proc.start = offset
            for enabled in (False,True,False):
                proc.configure(LabCapital='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    d = rule.proof(capture)
                    rule.verify(d,hist,line,offset)
                    tested += d['tested']
                    late += d['late']
                    print('Capital evidence',depth,width,offset+len(hist),d)
                else:
                    assert not any(s.startswith(rule.PREFIX) for s in capture)
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if depth==17 and width==2:
                assert tries[0]!=tries[1] and d['tested']
                assert bool(d['late'])==bool(offset)
                assert d['late']==d['tested'] if offset else d['kept']
            else:
                assert tries[0]==tries[1] and not d['active']
    assert 0<late<tested
    print('Capital smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          tests=tested,late=late,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
