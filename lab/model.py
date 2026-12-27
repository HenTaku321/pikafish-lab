"""Side-to-move relative Xiangqi policy. Layout is shared with engine/src/lab_policy.cpp."""
import numpy as np

from .collect import FEN

PIECES = 'RACPNBK'
MAGIC = b'PFLAB001'
SHAPES = ((1260, 64), (64,), (64, 32), (32,), (32, 2086), (2086,))


def actions():
    moves = set()
    for src in range(90):
        for dst in range(90):
            dx, dy = abs(src % 9 - dst % 9), abs(src // 9 - dst // 9)
            if src != dst and (not dx or not dy or dx * dy == 2):
                moves.add(90 * src + dst)
    for step, nodes in [(1, (3, 5, 13, 21, 23)), (2, (2, 6, 18, 22, 26, 38, 42))]:
        for src in nodes:
            for dst in nodes:
                if abs(src % 9 - dst % 9) == abs(src // 9 - dst // 9) == step:
                    moves.add(90 * src + dst)
                    moves.add(90 * (89 - src) + 89 - dst)
    assert len(moves) == 2086
    return sorted(moves)


CODES = actions()
INDEX = {code: i for i, code in enumerate(CODES)}


def orient(sq, black=False, mirror=False):
    rank, file = divmod(sq, 9)
    return (9 - rank if black else rank) * 9 + (8 - file if mirror else file)


def squares(move):
    return ord(move[0]) - 97 + 9 * int(move[1]), ord(move[2]) - 97 + 9 * int(move[3])


def label(move, black=False, mirror=False):
    a, b = squares(move)
    return INDEX[orient(a, black, mirror) * 90 + orient(b, black, mirror)]


def initial():
    board = {}
    for y, row in enumerate(reversed(FEN.split()[0].split('/'))):
        x = 0
        for ch in row:
            if ch.isdigit():
                x += int(ch)
            else:
                board[9 * y + x] = PIECES.index(ch.upper()) + 7 * ch.islower()
                x += 1
    return board


def features(board, black=False, mirror=False):
    return [((p + 7 * black) % 14) * 90 + orient(sq, black, mirror) for sq, p in board.items()]


def advance(board, move):
    src, dst = squares(move)
    board[dst] = board.pop(src)


# Lookup tables avoid parsing millions of legal moves a second time during training.
def move_table(black, mirror):
    def square(sq):
        return chr(97 + sq % 9) + str(sq // 9)
    return {square(a) + square(b): INDEX[orient(a, black, mirror) * 90 + orient(b, black, mirror)]
            for a, b in map(lambda c: divmod(c, 90), CODES)}


TABLES = {(b, m): move_table(b, m) for b in (False, True) for m in (False, True)}


def samples(moves, masks, augment):
    board = initial()
    for ply, (move, mask) in enumerate(zip(moves, masks, strict=True)):
        black = bool(ply % 2)
        for mirror in ((False, True) if augment else (False,)):
            table = TABLES[black, mirror]
            legal = [table[mask[k:k+4]] for k in range(0, len(mask), 4)]
            target = table[move]
            if target not in legal:
                raise ValueError('Illegal target in corpus')
            yield features(board, black, mirror), legal, target
        advance(board, move)


def init(seed):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=s) * (2 / (32 if i == 0 else s[0])) ** .5).astype('f')
            if len(s) == 2 else np.zeros(s, 'f') for i, s in enumerate(SHAPES)]


def forward(params, x):
    w, b, v, c, u, d = params
    a = np.maximum(x @ w + b, 0)
    h = np.maximum(a @ v + c, 0)
    return a, h, h @ u + d


def batch(params, rows, update=None, ranks=None):
    n = len(rows)
    x = np.zeros((n, 1260), 'f')
    mask = np.zeros((n, 2086), bool)
    y = np.empty(n, np.int32)
    for i, (active, legal, target) in enumerate(rows):
        x[i, active] = 1
        mask[i, legal] = True
        y[i] = target
    a, h, scores = forward(params, x)
    idx = np.arange(n)
    scores[~mask] = -np.inf
    scores -= scores.max(axis=1, keepdims=True)
    rank = 1 + np.sum(scores > scores[idx, y, None], axis=1)
    if ranks is not None:
        ranks += np.bincount(np.searchsorted([1, 3, 10], rank), minlength=4)
    p = np.exp(scores)
    norm = p.sum(axis=1, keepdims=True)
    loss = np.log(norm[:, 0]) - scores[idx, y]
    if not np.isfinite(loss).all():
        raise ValueError('Non-finite model')
    if update is not None:
        p /= norm
        p[idx, y] -= 1
        p /= n
        dh = (p @ params[4].T) * (h > 0)
        da = (dh @ params[2].T) * (a > 0)
        update([x.T @ da, da.sum(0), a.T @ dh, dh.sum(0), h.T @ p, p.sum(0)])
    return np.array([n, loss.sum(dtype='d'), (rank == 1).sum(), (rank <= 3).sum()], dtype='d')


def export(path, params):
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        f.write(MAGIC)
        f.write(np.asarray(CODES, '<u2').tobytes())
        for tensor, shape in zip(params, SHAPES, strict=True):
            if tensor.shape != shape or not np.isfinite(tensor).all():
                raise ValueError('Invalid parameters')
            f.write(tensor.astype('<f4', copy=False).tobytes())
    tmp.replace(path)
