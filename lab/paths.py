import hashlib
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get('LAB_STATE', ROOT.parent / 'output/pikafish-lab'))
NET = Path('/usr/lib/lichess-zh/data/flutter_assets/assets/pikafish/pikafish.nnue')
NET_SHA = '10b84dd80bb4e324aa389cab327feeb7b4c44578e35a86105d4fcd5f840c3ac7'
DEFAULT_SEED = 166


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(sha=None):
    current = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    folder = STATE / 'builds' / (sha or current)
    if not folder.is_dir() or len(folder.name) != 40 or any(x not in '0123456789abcdef' for x in folder.name):
        raise RuntimeError('Install the exact Actions artifact using ./get-build RUN_ID')
    sums = {name: value for value, name in (l.split() for l in (folder / 'SHA256SUMS').read_text().splitlines())}
    binary = folder / 'pikafish-lab'
    if ((folder / 'HEAD').read_text().strip() != folder.name or
            digest(binary) != sums['pikafish-lab'] or digest(NET) != NET_SHA):
        raise RuntimeError('Unexpected engine build or network')
    return binary
