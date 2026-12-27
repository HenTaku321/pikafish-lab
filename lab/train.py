"""Bounded-memory NumPy Adam trainer. A checkpoint commits one block of games."""
import argparse
from contextlib import closing
import hashlib
import json
import math
import sqlite3
import zlib

import numpy as np

from . import model
from .paths import STATE, DEFAULT_SEED, digest
from .state import atomic_json


class Adam:
    def __init__(self, weights):
        self.weights = weights
        self.m = [np.zeros_like(w) for w in weights]
        self.v = [np.zeros_like(w) for w in weights]
        self.step = 0

    def __call__(self, grads):
        self.step += 1
        eta = .001 * math.sqrt(1 - .999 ** self.step) / (1 - .9 ** self.step)
        for w, m, v, g in zip(self.weights, self.m, self.v, grads, strict=True):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * np.square(g)
            w -= eta * m / (np.sqrt(v) + 1e-8)

    def save(self, file, state, best):
        with file.with_suffix('.part').open('wb') as f:
            np.savez(f, *self.weights, *self.m, *self.v, *best, step=self.step, meta=json.dumps(state))
        file.with_suffix('.part').replace(file)

    def restore(self, file):
        with np.load(file, allow_pickle=False) as z:
            self.step = int(z['step'])
            for i, x in enumerate(self.weights + self.m + self.v):
                x[:] = z[f'arr_{i}']
            return json.loads(str(z['meta'])), [z[f'arr_{i}'] for i in range(18, 24)]


def metrics(sums):
    n, loss, one, three = map(float, sums)
    if not n:
        raise ValueError('Empty split')
    return {'positions': int(n), 'nll': loss/n, 'top1': one/n, 'top3': three/n}


def run_batches(weights, games, update=None, rng=None, ranks=None):
    sums = np.zeros(4)
    buf = []

    def flush():
        if rng is not None:
            rng.shuffle(buf)
        for i in range(0, len(buf), 128):
            sums[:] += model.batch(weights, buf[i:i+128], update, ranks)
        buf.clear()

    for moves, masks in games:
        for sample in model.samples(moves.split(), zlib.decompress(masks).decode().split(), update is not None):
            buf.append(sample)
            if len(buf) == 2048:
                flush()
    flush()
    return sums


def identify(db, seed, epochs):
    # Include row order (batch order), legal masks and training source, not just a filename.
    h = hashlib.sha256(f'{seed}/{epochs}/{np.__version__}'.encode())
    for path in (__file__, model.__file__):
        h.update(digest(path).encode())
    counts = dict(train=0, valid=0, test=0)
    for key, part, moves, masks in db.execute('SELECT hash,part,moves,masks FROM games ORDER BY rowid'):
        counts[part] += 1
        h.update((key + part + moves).encode())
        h.update(masks)
    if not min(counts.values()):
        raise ValueError('Need at least one game per split')
    return h.hexdigest(), counts


def train(db, root, epochs=5, seed=DEFAULT_SEED):
    signature, counts = identify(db, seed, epochs)
    directory = root / 'models' / signature
    directory.mkdir(parents=True, exist_ok=True)
    exported = directory / 'policy.lab'
    summary = directory / 'metrics.json'
    if summary.exists():
        record = json.loads(summary.read_text())
        if record['weights_sha256'] != digest(exported):
            raise ValueError('Model checksum mismatch')
        atomic_json(root / 'training.json', record)
        return exported
    checkpoint = directory / 'resume.npz'
    weights = model.init(seed)
    adam = Adam(weights)
    best = [w.copy() for w in weights]
    progress = dict(signature=signature, counts=counts, seed=seed, epochs=epochs, history=[],
                    epoch=0, cursor=0, sums=[0.] * 4, best_loss=1e30)
    if checkpoint.exists():
        progress, best = adam.restore(checkpoint)
        if progress['signature'] != signature:
            raise ValueError('Checkpoint does not match corpus')

    def split(which):
        return db.execute('SELECT moves,masks FROM games WHERE part=? ORDER BY rowid', (which,))

    while progress['epoch'] < epochs:
        epoch = progress['epoch']
        cursor = progress['cursor']
        rows = db.execute("SELECT rowid,moves,masks FROM games WHERE part='train' AND rowid>? ORDER BY rowid",
                          (cursor,))
        while block := rows.fetchmany(128):
            rng = np.random.default_rng([seed, epoch, cursor])
            sums = run_batches(weights, ((m, l) for _, m, l in block), adam, rng)
            cursor = block[-1][0]
            progress.update(cursor=cursor, sums=(sums + progress['sums']).tolist())
            adam.save(checkpoint, progress, best)
        validation = metrics(run_batches(weights, split('valid')))
        if validation['nll'] < progress['best_loss']:
            best = [p.copy() for p in weights]
            progress.update(best_epoch=epoch+1, best_loss=validation['nll'])
        report = dict(epoch=epoch+1, train=metrics(progress['sums']), valid=validation)
        progress['history'].append(report)
        progress.update(epoch=epoch+1, cursor=0, sums=[0.] * 4)
        adam.save(checkpoint, progress, best)
        atomic_json(root / 'training.json', progress)
        print(json.dumps(report))
    ranks = np.zeros(4, dtype=np.int64)
    test = metrics(run_batches(best, split('test'), ranks=ranks))
    test['human_move_rank'] = dict(zip(('1', '2-3', '4-10', '>10'), ranks.tolist(), strict=True))
    progress['test'] = test
    model.export(exported, best)
    progress.update(weights_sha256=digest(exported), source='Xiangqi.com Game Database')
    atomic_json(summary, progress)
    atomic_json(root / 'training.json', progress)
    print('Frozen test:', progress['test'])
    return exported


def limit_snapshot(db, size):
    # Keep the original rowids and batch order even after more games have been appended.
    last = db.execute('SELECT rowid FROM main.games ORDER BY rowid LIMIT 1 OFFSET ?', (size-1,)).fetchone()
    if size < 1 or not last:
        raise ValueError('Snapshot unavailable')
    db.execute(f'CREATE TEMP VIEW games AS SELECT rowid AS rowid,* FROM main.games WHERE rowid <= {int(last[0])}')


def from_corpus(epochs=5, seed=DEFAULT_SEED, minimum=1000, size=None):
    with closing(sqlite3.connect((STATE / 'corpus.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        if size is not None:
            limit_snapshot(db, size)
        if db.execute('SELECT count(*) FROM games').fetchone()[0] < minimum:
            raise SystemExit(f'Need {minimum} validated games; resume collection')
        return train(db, STATE, epochs, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--size', type=int, help='train on the first N validated games')
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0:
        parser.error('Invalid training configuration')
    print(from_corpus(args.epochs, args.seed, size=args.size))
