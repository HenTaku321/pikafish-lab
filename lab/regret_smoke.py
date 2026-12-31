"""Bounded synthetic A/B/A and inactive controls for the response head."""
from pathlib import Path
import resource
import shutil
import sys
import time

from . import uci, value_regret_head as head


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free < 1<<30:
        raise RuntimeError('Insufficient disk')
    rows = [dict(key=i,part='train',bucket=23,x=[(i%2)*64]+[0]*127,cp=0,
                 different=True,gap=2+4*(i%2)) for i in range(128)]
    fitted = head.fit(rows)
    assert fitted==head.fit(rows)
    weights = [(i%11)-5 for i in range(128)]
    synthetic = dict(weights=weights,bias=3072,option=head.encode(weights,3072))
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    nodes = ms = hits = 0
    with uci.Engine(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                    LabRootRecheck=1,LabPressure=48,LabInitiative=2) as proc:
        proc.replay(prefix)
        for depth,width,hist,model in [(17,2,prefix[:9],fitted),(17,2,prefix,synthetic),
                                       (12,2,prefix,fitted),(14,1,prefix,synthetic)]:
            active = depth==17 and width==2
            tries = []
            for enabled in (False,True,False):
                proc.configure(LabRegret=model['option'] if enabled else 'off')
                captured = []
                line = uci.search(proc,hist,depth,width,capture=captured)
                uci.check_root_depth(line,1)
                nodes += max(p['n'] for p in line['pv'])
                ms += max(p['t'] for p in line['pv'])
                if enabled:
                    info = head.proof(captured)
                    head.verify(info,line,model)
                    assert bool(info['tested'])==active
                    hits += info['tested']
                    print('Regret evidence',depth,width,{k:v for k,v in info.items() if k!='x'})
                else:
                    assert not any(s.startswith(head.PREFIX) for s in captured)
                for p in line['pv']:
                    del p['t']
                tries.append(line)
            assert tries[0]==tries[2] and (tries[0]!=tries[1])==active
        for option in ['r1:', 'r1:00400000'+'7f'*128, 'r1:00400000'+'ff'*128, 'r1:ffffffff'+'01'*128]:
            try:
                proc.configure(LabRegret=option)
            except RuntimeError as exc:
                assert 'ERROR invalid LabRegret' in str(exc)
                list(proc.until('readyok'))
            else:
                raise RuntimeError('Accepted invalid response weights')
    print('Regret smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          hits=hits,free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
