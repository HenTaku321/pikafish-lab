"""Lattice switchbacks on synthetic histories; verify both sides are reached."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci,value_lattice as audit


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free<1<<30:
        raise RuntimeError('Not enough space')
    seq = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    ms = nodes = hits = original = changed = 0
    with uci.Engine(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                    LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(seq)
        for depth,width,hist in [(17,2,seq[:9]),(17,2,seq),(12,2,seq),(14,1,seq)]:
            positive = depth==17 and width==2
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabLattice='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                count = max(p['n'] for p in line['pv'])
                nodes += count
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    d = audit.proof(capture)
                    audit.verify(d,line)
                    print('Lattice evidence',depth,width,len(hist),d)
                    hits += d['tested']
                    changed += count if positive else 0
                else:
                    assert not any(s.startswith(audit.PREFIX) for s in capture)
                    original += count if positive and not tries else 0
                for pv in line['pv']:
                    del pv['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if positive:
                assert tries[0]!=tries[1] and d['tested']
                assert 0<d['odd']<d['tested'] and min(d['cut'],d['all'],d['ply6'],d['fee3'],d['inherited'])>0
            else:
                assert tries[0]==tries[1] and not d['active']
    assert changed<=24_000_000 and resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss<1<<20
    print('Lattice smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          hits=hits,original=original,changed=changed,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
