"""Replay the complete training snapshot using the match binary before learning."""
from collections import Counter
from contextlib import closing
import hashlib
import sqlite3
import zlib

from .collect import game_hash, split
from .paths import STATE, NET, digest
from .state import atomic_json
from .uci import Engine


def inspect(db, engine, size):
    counts, positions, results = Counter(), Counter(), Counter()
    fingerprint = hashlib.sha256()
    rows = db.execute('SELECT hash,part,result,moves,masks,source FROM games ORDER BY rowid LIMIT ?', (size,))
    for key, part, result, raw, masks, source in rows:
        moves = raw.split()
        if (source != 'Xiangqi.com' or len(moves) < 20 or game_hash(moves) != key
                or part != split(key) or result not in ('red_win', 'black_win', 'draw')):
            raise ValueError('Unexpected game identity, split or result')
        legal = engine.replay(moves)
        if ' '.join(legal).encode() != zlib.decompress(masks):
            raise ValueError('Legal mask changed on replay')
        counts[part] += 1
        results[result] += 1
        positions[part] += len(moves)
        fingerprint.update((key + part + result + raw).encode())
        fingerprint.update(masks)
    if counts.total() != size or set(counts) != {'train', 'valid', 'test'}:
        raise ValueError('Incomplete game snapshot')
    return dict(games=counts, positions=positions, results=results, snapshot=fingerprint.hexdigest())


def snapshot(binary, size=1000):
    with closing(sqlite3.connect((STATE / 'corpus.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        with Engine(binary, NET) as engine:
            data = inspect(db, engine, size)
    data.update(commit=binary.parent.name, binary=digest(binary))
    atomic_json(STATE / 'audit.json', data)
    print('Verified corpus:', data, flush=True)
    return data
