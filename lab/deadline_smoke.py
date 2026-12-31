"""Test exact leaf arithmetic and the same board on both sides of the time gate."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_deadline as rule


class Synthetic(uci.Engine):
    start = 0

    def send(self,cmd):
        if self.start and cmd.startswith('position startpos'):
            fen = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 '
            cmd = cmd.replace('startpos','fen '+fen+str(1+self.start//2))
        super().send(cmd)


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free < 1 << 30:
        raise RuntimeError('Not enough space')
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    tests = nodes = ms = units = 0
    with Synthetic(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                   LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,offset,hist in [(17,2,164,prefix[:9]),(17,2,164,prefix),(17,2,0,prefix),
                                        (12,2,164,prefix),(14,1,164,prefix)]:
            positive = depth==17 and width==2 and offset
            tries = []
            proc.start = offset
            for enabled in (False,True,False):
                proc.configure(LabDeadline='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    data = rule.proof(capture)
                    rule.verify(data,offset+len(hist),line)
                    print('Deadline evidence',depth,width,offset+len(hist),data)
                    tests += data['tested']
                    units += data['units']
                else:
                    assert not any(s.startswith(rule.PREFIX) for s in capture)
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if positive:
                assert data['tested'] and tries[0]!=tries[1]
            else:
                assert tries[0]==tries[1]
    assert tests and units
    print('Deadline smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          tests=tests,units=units,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
