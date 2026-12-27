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
for name in ['progress.txt', 'training.json', 'campaign.json']:
    path = state / name
    if path.is_file():
        print(path.read_text()[:2000])
if (state / 'STOP').exists():
    print('STOP')
