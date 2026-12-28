"""Read-only adapter to the frozen local match kit. No online play or training data."""
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .paths import ROOT, NET, NET_SHA, digest
from .uci import ICCS

MOBILE = ROOT.parent / 'mobile'
KIT = MOBILE / 'scripts/xiangqi_precise'
MAIN = MOBILE / 'output/xiangqi-rank166-rapid-wins-100-2026-09-26'
BLIND = MAIN / 'actions-seed-20261227/holdout/manifest.json'
PACKAGES = MOBILE / '.dart_tool/package_config.json'
LIB = Path('/usr/lib/lichess-zh/lib/libmultistockfish_pikafish.so')
SDK = Path.home() / 'toolchains/flutter-3.50.3/bin/cache/dart-sdk/bin/dart'
DART = SDK if SDK.is_file() else Path(shutil.which('dart') or 'dart')
PINNED = {
    'inputs.sha256': 'c5a6d44e753f2033098b83486c46249f718674b94bf43f2af552f82a1e950bc1',
    'goal.py': '96467de81d64dfef77037ab69ceeb42b1d509a59dbf0966303cfe149c39f7f5a',
    'rules.dart': 'f8d96f96b47430367daa77d506ed600453d9edc5b3cbe9b22dee419f6ae735f6',
    'engine.py': '82d0818945f657b46a1ddd7501a6813d97cdd756547ce94f7d6e8368aa38b02c',
    'libmultistockfish_pikafish.so': '6aa56543b00c25ec03b2bd6dc3ddcfcbf0f2c30fcf5e66b3f774a56b245ce793',
    'xiangqi_com_protocol.dart': 'd6b75b9aa4920d850b82921671d8ce33d2a38e3321e101788d48ace4b2e31c63',
    'xiangqi_move.dart': '791d2b669bc575f59c848ecbbc44b07fd4395b9bcf2f5bcd5e09e93ea03110c4',
}


def verify_kit(*, rules_only=False):
    model = MOBILE / 'lib/src/model/xiangqi'
    paths = [MAIN / 'inputs.sha256', KIT / 'goal.py', KIT / 'engine.py', KIT / 'rules.dart', LIB,
             model / 'online/xiangqi_com_protocol.dart', model / 'xiangqi_move.dart']
    for path in paths:
        if digest(path) != PINNED[path.name]:
            raise ValueError(f'Changed match input: {path.name}')
    # Only read names from the pinned list. build() has already checked the network.
    for row in (MAIN / 'inputs.sha256').read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        if rules_only and not name.startswith('../../lib/'):
            # The opponent library and network are pinned separately. No competition games.
            continue
        path = MAIN / name
        actual = NET_SHA if path == NET else PINNED[LIB.name] if path == LIB else digest(path)
        if actual != expected:
            raise ValueError(f'Changed match input: {path.name}')
    spec = importlib.util.spec_from_file_location('precise_goal', KIT / 'goal.py')
    goal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(goal)
    return goal, dict(PINNED, packages=digest(PACKAGES), dart=digest(DART))


@contextmanager
def session(args):
    proc = subprocess.Popen(args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            env=dict(os.environ, DART_SUPPRESS_ANALYTICS='true', MALLOC_ARENA_MAX='1'))

    def request(data):
        print(json.dumps(data, separators=(',', ':')), file=proc.stdin, flush=True)
        raw = proc.stdout.readline()
        if not raw:
            raise RuntimeError(f'Match worker closed: {args[0]} ({proc.poll()})')
        return json.loads(raw)

    try:
        yield request
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        proc.stdout.close()


@contextmanager
def referee():
    # Share the original arena lock without creating or truncating files in the client.
    with (MAIN / 'batch.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with session([DART, '--old_gen_heap_size=128', f'--packages={PACKAGES}', KIT / 'rules.dart']) as ask:
            yield lambda **kw: ask(kw)


def opponent():
    return session([sys.executable, '-Bu', '-m', 'lab.legacy', KIT / 'engine.py', PINNED['engine.py']])


def records(data, size):
    rows = json.loads(data)['games']
    if (len(rows) != size or len({g['id'] for g in rows}) != size or
            any(g['winner_side'] not in ('red', 'black') for g in rows)):
        raise ValueError('Invalid match manifest')
    return rows


def opening(row, ask, expected=None):
    game = ask(source=row['uci_moves'])['history']
    side = 'black' if row['winner_side'] == 'red' else 'red'
    prefix = game[:12 + int(side == 'black')]
    if (len(prefix) >= len(game) or not all(ICCS.fullmatch(m) for m in game) or
            (expected is not None and game != expected)):
        raise ValueError('Invalid opening or source coordinate mismatch')
    return side, prefix, game


def baseline_check(index, result):
    path = MAIN / f'arena14/{index:03}-old.json'
    if path.is_file():
        ref = json.loads(path.read_text())
        if ref['reason'] == 'plyLimit' and len(ref['hist']) == 240:
            drift = result['hist'][:240] != ref['hist']
        else:
            drift = any(ref[k] != result[k] for k in ('hist', 'result', 'reason', 'alt'))
        if drift:
            raise ValueError(f'Legacy baseline drift at pair {index}')


def baseline_cache(index, prefix):
    """Reuse only the original baseline's exact historical path; never seed trial play."""
    path = MAIN / f'arena14/{index:03}-old.json'
    if not path.is_file():
        return {}
    hist = json.loads(path.read_text())['hist']
    if hist[:len(prefix)] != prefix:
        raise ValueError('Legacy start mismatch')
    saved = {}
    with (MAIN / f'arena14/{index:03}.jsonl').open() as stream:
        for raw in stream:
            past, line = json.loads(raw)
            ply = len(past)
            width = 2 - (ply - len(prefix)) % 2
            if (line['dep'] == 14 and line['multi'] == width and len(prefix) < ply < len(hist)
                    and past == hist[:ply] and hist[ply] in [v['pv'][0] for v in line['pv']]
                    and (width == 2 or line['best'] == hist[ply])):
                saved[tuple(past), width] = {k: line[k] for k in ('dep', 'multi', 'best', 'pv')}
    return saved
