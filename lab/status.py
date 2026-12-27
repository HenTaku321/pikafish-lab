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
if (state / 'STOP').exists():
    print('STOP')
