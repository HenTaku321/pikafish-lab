"""Check the independent D14 responder and D15 continuations with synthetic UCI only."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci,value_relay as audit
from .deadline_smoke import Synthetic


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free<1<<30:
        raise RuntimeError('Not enough space')
    seq = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    ms = nodes = hits = original = changed = 0
    children = []
    with Synthetic(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                   LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(seq)
        for depth,width,offset,hist in [(17,2,0,seq[:9]),(17,2,0,seq),(12,2,0,seq),
                                        (14,1,0,seq),(17,2,164,seq)]:
            positive = depth==17 and width==2 and not offset
            proc.start = offset
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabRelay='true' if enabled else 'false')
                capture = []
                line = uci.search(proc,hist,depth,width,capture=capture)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                count = max(p['n'] for p in line['pv'])
                nodes += count
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    d = audit.proof(capture)
                    rows = audit.verify(d,offset+len(hist),12,line)
                    print('Relay evidence',depth,width,offset,{k:d[k] for k in audit.COUNTS})
                    hits += d['hits']
                    changed += count if positive else 0
                    for move,row in rows.items():
                        children.append((hist+[move],row))
                else:
                    assert not any(s.startswith(audit.PREFIX) for s in capture)
                    original += count if positive and not tries else 0
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2]
            if positive:
                assert d['ready'] and d['solved']==audit.LIMIT and tries[0]!=tries[1]
            else:
                assert not d['active'] and tries[0]==tries[1]
    assert len(children)==2*audit.LIMIT and hits
    with uci.Engine(binary,net,LabPressure=0) as proc:
        for hist,row in children:
            proc.replay(hist+[row['reply'],row['tail']])
            a, = uci.search(proc,hist,14,1)['pv']
            b, = uci.search(proc,hist+[row['reply']],15,1)['pv']
            assert (a['pv'][0],a['n'])==(row['reply'],row['n']), (row,a)
            assert (b['pv'][0],b['n'],b['cp'])==(row['tail'],row['w'],row['local']), (row,b)
            nodes += a['n']+b['n']
            ms += a['t']+b['t']
    print('Relay smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          hits=hits,matched=2*len(children),original=original,changed=changed,
          free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
