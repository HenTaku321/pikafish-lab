"""CI-only bounded native regression check. Synthetic continuations, no private inputs."""
import json
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from . import uci, value_fit, value_head
from .paths import digest, NET_SHA


def check(binary, net):
    start = time.monotonic()
    disk = shutil.disk_usage('.').free
    if disk < 1 << 30:
        raise RuntimeError('Insufficient free disk')
    raw = value_head.load_base(net)
    base = value_head.heads(raw)
    prefix = 'b0c2 b9c7 h0g2 h9g7 c3c4 c6c5 g3g4 g6g5'.split()
    samples = []
    with uci.Engine(binary, net) as proc:
        proc.replay(prefix)
        for n in range(1, 9):
            hist = prefix[:n]
            f = value_head.sample(proc,hist,base)
            line = uci.search(proc,hist,20,1)
            samples.append((dict(history=hist,part='train'), dict(features=f,line=line)))
    ms = sum(r['line']['pv'][0]['t'] for _,r in samples)
    nodes = sum(r['line']['pv'][0]['n'] for _,r in samples)
    config = dict(bucket=23, max_cp=150, target_clip=50, fraction=.30, ridge=16, bias_unit=32,
                  max_step=4, sweeps=6, min_train=4)
    trial, fit = value_fit.fit(base, samples, config)
    assert trial != base and fit['changed'] and fit['used'] >= 4
    assert trial[:23]+trial[24:] == base[:23]+base[24:]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'test.nnue'
        path.write_bytes(value_head.encode(raw,trial))
        differences = 0
        with uci.Engine(binary, path) as proc:
            for sample, record in samples:
                item = value_head.sample(proc,sample['history'],trial)
                assert item['x'] == record['features']['x'] and item['skip'] == record['features']['skip']
                differences += int(item['total'] != record['features']['total'])
        assert differences and digest(net) == NET_SHA
    print('Value head CI:', json.dumps(dict(seconds=round(time.monotonic()-start,3),
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          free_before=disk, free_after=shutil.disk_usage('.').free, calls=8, nodes=nodes, ms=ms,
          nps=1000*nodes//ms, changed=fit['changed'], native=differences)))


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
