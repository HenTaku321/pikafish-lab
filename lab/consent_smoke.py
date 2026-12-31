"""Synthetic UCI policy switchback and clean standalone child checks."""
from pathlib import Path
import resource
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from . import model,uci,value_consent_proof as audit


def check(binary,net):
    start = time.monotonic()
    free = shutil.disk_usage('.').free
    if free<1<<30:
        raise RuntimeError('Not enough space')
    seq = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5 c4c5 g5g4'.split()
    nodes = ms = roots = blocked = added = primary = 0
    children = []

    def search(proc,hist,depth,width):
        nonlocal ms,nodes
        capture = []
        line = uci.search(proc,hist,depth,width,capture=capture)
        nodes += max(r['n'] for r in line['pv'])
        ms += max(r['t'] for r in line['pv'])
        return line,capture

    with TemporaryDirectory() as tmp:
        policy = Path(tmp)/'synthetic.lab'
        model.export(policy,model.init(166))
        with uci.Engine(binary,net,LabNaturalClock=1,LabTension=1,LabFullRootDepth=1,
                        LabRootRecheck=1,LabPressure=48,LabInitiative=2,LabPolicyFile=policy) as proc:
            proc.replay(seq)

            def go(hist,depth,width,on):
                proc.configure(LabConsent='true' if on else 'false')
                line,capture = search(proc,hist,depth,width)
                uci.check_root_depth(line,1)
                uci.check_root_recheck(line,1)
                if on:
                    return line,audit.proof(capture)
                assert not any(s.startswith(audit.PREFIX) for s in capture)
                return line

            def cycle(hist,depth,width,off):
                line,d = go(hist,depth,width,True)
                audit.compare(off,line,d)
                back = go(hist,depth,width,False)
                for item in (off,back):
                    for p in item['pv']:
                        del p['t']
                assert off==back
                print('Consent evidence',depth,width,len(hist),{k:d[k] for k in audit.COUNTS})
                return audit.verify(d,line),d

            for hist in [seq[:i] for i in range(len(seq)+1)]+[['b2e2']]:
                roots += 1
                off = go(hist,17,2,False)
                if off['trace']['eligible']!='1':
                    continue
                rows,d = cycle(hist,17,2,off)
                assert d['solved']==2
                primary += d['primary']
                added += d['nodes']
                blocked += d['blocked']
                for row in rows:
                    children.append((hist+[row['move']],row))
                if len(children)==4:
                    break
            assert len(children)==4
            for depth,width in [(12,2),(17,3),(14,1)]:
                if width==1:
                    proc.configure(LabPolicyWeight=0)
                rows,d = cycle(seq,depth,width,go(seq,depth,width,False))
                assert not rows and not d['active']
    with uci.Engine(binary,net,LabPressure=0) as proc:
        for hist,row in children:
            proc.replay(hist+[row['reply'],row['tail']])
            a, = search(proc,hist,14,1)[0]['pv']
            b, = search(proc,hist+[row['reply']],15,1)[0]['pv']
            assert (a['pv'][0],a['n'],a['cp'])==(row['reply'],row['n'],row['reply_cp']), (row,a)
            assert (b['pv'][0],b['n'],b['cp'])==(row['tail'],row['w'],row['child_cp']), (row,b)
    print('Consent smoke',dict(seconds=round(time.monotonic()-start,3),nodes=nodes,engine_ms=ms,
          nps=1000*nodes//ms,peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          blocked=blocked,roots=roots,matched=2*len(children),primary=primary,added=added,
          free_before=free,free_after=shutil.disk_usage('.').free))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
