"""Read small status records, never weights or match histories."""
import json
from pathlib import Path
import sqlite3
import sys
from .collect import stats

state = Path(sys.argv[1])
file = state / 'corpus.sqlite3'
if file.exists():
    db = sqlite3.connect(file.as_uri() + '?mode=ro', uri=True, timeout=2)
    print(json.dumps(stats(db)))
    db.close()
for name, keys in [('campaign', ('stage', 'verdict', 'details')),
                   ('audit', ('games', 'positions')),
                   ('training', ('epoch', 'epochs', 'best_epoch', 'test', 'signature', 'weights_sha256')),
                   ('playing', ('group', 'split', 'index', 'player', 'ply', 'playing'))]:
    path = state / (name + '.json')
    if path.is_file():
        data = json.loads(path.read_text())
        print(name, json.dumps({key: data[key] for key in keys if key in data}, ensure_ascii=False))
if (state / 'progress.txt').is_file():
    print((state / 'progress.txt').read_text()[:2000])
if (state / 'screen.json').is_file():
    descriptor = json.loads((state / 'screen.json').read_text())
    print('Last screen:', descriptor)
    folder = state / 'diagnostics' / descriptor['name']
    for key in ('running', 'batch-1', 'batch-2', 'verified', 'verdict'):
        path = folder / (key + '.json')
        if path.is_file():
            data = json.loads(path.read_text())
            if key.startswith('batch'):
                data = {k: dict(v['counts'], extra_wins=v['extra_wins'], passed=v['passed'])
                        for k, v in data.items()}
            print(key, data)
pilot = state / 'diagnostics/paired-pilot-v1'
if (pilot / 'summary.json').is_file():
    result = json.loads((pilot / 'summary.json').read_text())
    print('Paired pilot v1:', dict(pairs=len(result['pairs']), verified=(pilot / 'verified.json').is_file(),
          **{k: result[k] for k in ('checked', 'differences', 'potential_wins', 'reverse_risks',
                                     'win_draw', 'unresolved_pairs', 'violations', 'next_step')}))
elif (pilot / 'running.json').is_file():
    print('Paired pilot v1 checkpoint:', json.loads((pilot / 'running.json').read_text()))
if (state / 'STOP').exists():
    print('STOP')
