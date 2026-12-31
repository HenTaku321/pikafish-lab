"""Native NNUE output heads only. Never replace the reference network."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
import tempfile

import zstandard as zstd

from . import uci
from .paths import NET_SHA

WIDTH, STACKS = 128, 32
HEAD = struct.Struct('<i128b')
STRIDE = 4 + 32 * (4 + 1024) + 32 * (4 + 64) + HEAD.size


def load_base(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != NET_SHA:
        raise ValueError('Unpinned reference NNUE')
    raw = zstd.ZstdDecompressor().decompress(data)
    heads(raw)
    return raw


def heads(raw):
    if len(raw) <= STACKS * STRIDE or struct.unpack_from('<I', raw)[0] != 0x6A448AFA:
        raise ValueError('Wrong NNUE version or size')
    rows = []
    for b in range(STACKS):
        start = len(raw) - (STACKS - b) * STRIDE
        if struct.unpack_from('<I', raw, start)[0] != 0x63337116:
            raise ValueError('Wrong architecture or stack offset')
        rows.append(list(HEAD.unpack_from(raw, start + STRIDE - HEAD.size)))
    return rows


def encode(raw, rows):
    """Only fc_2's little-endian bias and int8 weights may differ. No shared buffers."""
    heads(raw)
    if len(rows) != STACKS:
        raise ValueError('Wrong head count')
    out = bytearray(raw)
    for b, row in enumerate(rows):
        if (len(row) != WIDTH + 1 or not all(type(x) is int for x in row)
                or abs(row[0]) > 1 << 24 or any(not -128 <= x <= 127 for x in row[1:])):
            raise ValueError('Invalid output head')
        HEAD.pack_into(out, len(raw) - (STACKS - 1 - b) * STRIDE - HEAD.size, *row)
    return zstd.ZstdCompressor(level=1, threads=0, write_checksum=True).compress(out)


def raw_value(total):
    # Both C++ signed divisions truncate towards zero, including negative scores.
    return (1 if total >= 0 else -1) * (abs(total) * 600 // (128 * 64 * 2))


def dot(head, skip, features):
    return head[0] + skip + sum(w * x for w, x in zip(head[1:], features, strict=True))


def validate(row, weights):
    b, x = row['bucket'], row['x']
    if (type(b) is not int or not 0 <= b < STACKS or len(x) != WIDTH
            or any(type(v) is not int or not 0 <= v <= 127 for v in x)
            or any(type(row[k]) is not int for k in ('skip', 'total', 'raw', 'cp', 'span'))
            or row['span'] <= 0 or dot(weights[b], row['skip'], x) != row['total']
            or raw_value(row['total']) != row['raw']):
        raise ValueError('Native head and exported features disagree')


def sample(proc, hist, weights):
    if len(hist) > 1024 or any(not uci.ICCS.fullmatch(move) for move in hist):
        raise ValueError('Invalid sample history')
    proc.send('position startpos' + (' moves ' + ' '.join(hist) if hist else ''))
    proc.send('labvalue')
    proc.send('isready')
    lines = [s for s in proc.until('readyok') if s.startswith('labvalue ')]
    if lines == ['labvalue check']:
        return None
    if len(lines) != 1 or not lines[0].startswith('labvalue v1 '):
        raise ValueError('Missing or ambiguous labvalue reply')
    b, skip, total, raw, cp, span, *x = map(int, lines[0].split()[2:])
    row = dict(bucket=b, skip=skip, total=total, raw=raw, cp=cp, span=span, x=x)
    validate(row, weights)
    return row


def smoke(binary, net):
    """Real AVX2 forward pass, file-order dot product and in-search A/B/A on synthetic inputs."""
    raw = load_base(net)
    base, test = heads(raw), heads(raw)
    for row in test:
        row[0] += 2048
    with tempfile.TemporaryDirectory() as folder:
        trial = Path(folder) / 'probe.nnue'
        trial.write_bytes(encode(raw, test))
        histories = [[], ['b0c2'], ['b0c2', 'b9c7']]

        def probe(path, weights):
            with uci.Engine(binary, path) as proc:
                rows = [sample(proc, hist, weights) for hist in histories]
                line = uci.search(proc, [], 5, 1)
                return rows, [(p['pv'], p.get('cp'), p['n']) for p in line['pv']]

        original, a = probe(net, base)
        changed, b = probe(trial, test)
        assert a != b and (original, a) == probe(net, base)
        for before, after in zip(original, changed, strict=True):
            assert before['x'] == after['x'] and before['skip'] == after['skip']
            assert before['total'] + 2048 == after['total'] and before['raw'] != after['raw']
        print('Verified serialized fc_2, skip, quantized score and native EvalFile A/B/A')


if __name__ == '__main__':
    smoke(*map(Path, sys.argv[1:]))
