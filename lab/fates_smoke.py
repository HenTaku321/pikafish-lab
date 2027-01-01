"""Synthetic outcome distributions and histories. Verify switchbacks on both sides."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci,value_fates as audit
from .deadline_smoke import Synthetic


def table():
    data = bytearray()
    for row in range(13):
        for i in range(9):
            if row==0:
                data.extend((60+i,135-i,10,50))
            elif row<=9:
                data.extend((90+2*i+row,110-2*i-row,10,45))
            else:
                data.extend((30+i,30-i,5,190))
    return 'v1:'+data.hex()


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free<1<<30:
        raise RuntimeError('Not enough space')
    wire = table()
    with uci.Engine(binary,net) as test:
        try:
            test.configure(LabFates=wire[:-2]+'ff')
        except RuntimeError as e:
            assert 'ERROR invalid LabFates' in str(e)
        else:
            raise AssertionError('Invalid outcome vector accepted')
    seq = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    nodes = ms = hits = changed = original = 0
    with Synthetic(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                   LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(seq)
        for depth,width,offset,hist in [(17,2,0,seq[:9]),(17,2,0,seq),(17,2,170,seq),
                                        (12,2,0,seq),(14,1,0,seq)]:
            positive = depth==17 and width==2
            proc.start = offset
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabFates=wire if enabled else 'off')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                count = max(p['n'] for p in line['pv'])
                nodes += count
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    d = audit.proof(capture)
                    audit.verify(d,offset+len(hist),line,wire)
                    print('Fates evidence',depth,width,offset+len(hist),d)
                    hits += d['tested']
                    changed += count if positive else 0
                else:
                    assert not any(s.startswith(audit.PREFIX) for s in capture)
                    original += count if positive and not tries else 0
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if positive:
                assert tries[0]!=tries[1] and 0<d['other']<d['tested']
                assert d['period3'] and d['cost'] if offset else d['period0'] and d['gain']
            else:
                assert tries[0]==tries[1] and not d['active']
    assert changed<=24_000_000 and resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss<1<<20
    print('Fates smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          hits=hits,original=original,changed=changed,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
