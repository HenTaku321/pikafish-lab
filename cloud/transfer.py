"""Publish only a stopped screen, or restore a digest-bound diagnostic checkpoint."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud.pack import OUT, PINS, SCREEN, archive, dump
from lab import paired_pilot as pilot, screen
from lab.paths import ROOT, STATE, digest
from lab.match import check_line

TAG = re.compile(r'lab-(screen|resume)-v1-([1-9][0-9]{0,19})-(?:(batch1|screen|result)-)?([0-9a-f]{64})')
GAME = r'[12]-[0-4]-(?:0[1-9]|1[0-6])\.json'
ALLOWED = re.compile(r'transport\.json|practical-v1/(?:' + GAME +
    r'|(?:plan|samples|starts|compatibility|running|batch-[12]|summary|verified|verdict)\.json|search\.sqlite3)'
    r'|paired-pilot-v1/(?:(?:0[1-8]-pv[12]|plan|running|starts|summary|verified)\.json|report\.md|search\.sqlite3)')


def gh(*args):
    return subprocess.check_output(['gh', *args], text=True).strip()


def run_info(run, sha, kind):
    info = json.loads(gh('api', f'repos/{{owner}}/{{repo}}/actions/runs/{run}', '--jq',
                         '{head_sha,head_branch,conclusion,path,event}'))
    if (info['head_sha'] != sha or info['event'] != 'push'
            or info['path'] != '.github/workflows/diagnostic.yml'
            or (kind == 'screen' and (info['head_branch'] != 'paired-pilot-v1' or info['conclusion'] != 'success'))
            or (kind == 'resume' and (not TAG.fullmatch(info['head_branch'])
                or info['conclusion'] not in ('failure', 'timed_out', 'cancelled')))):
        raise ValueError('Wrong driver or no successful preflight / failed diagnostic')


def clean_cache(path):
    # Read the WAL through SQLite. Never transfer unrelated tables, pages or deleted content.
    with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(
            path.resolve().as_uri() + '?mode=ro', uri=True)) as src:
        src.execute('PRAGMA trusted_schema=OFF')
        if (src.execute('PRAGMA quick_check').fetchone() != ('ok',) or
                src.execute("SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
                != [('table', 'moves')]):
            raise ValueError('Unexpected search database')
        target = Path(tmp) / 'cache'
        with closing(sqlite3.connect(target)) as dst:
            dst.execute('CREATE TABLE moves(key BLOB PRIMARY KEY, line TEXT NOT NULL) WITHOUT ROWID')
            with dst:
                for key, line in src.execute('SELECT key,line FROM moves ORDER BY key'):
                    value = json.loads(line)
                    if not isinstance(key, bytes) or len(key) != 32 or value['dep'] not in (14, 17):
                        raise ValueError('Unexpected search row')
                    check_line(value, value["dep"], value["multi"])
                    dst.execute('INSERT INTO moves VALUES(?,?)', (key, line))
        return target.read_bytes()


def stopped():
    service = subprocess.check_output(['systemctl', '--user', 'show', 'pikafish-lab.service',
                                       '--property=ActiveState', '--value'], text=True).strip()
    if (service not in ('inactive', 'failed') or not (STATE / 'STOP').is_file()
            or (STATE / 'holdout-lock.json').exists() or any((STATE / 'arena/B').glob('*/blind.json'))
            or (SCREEN / 'summary.json').exists() or (STATE / 'diagnostics/paired-pilot-v1').exists()):
        raise ValueError('Need a stopped, unfinished screen with no reservation or pilot')


def snapshot(preflight):
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT):
        raise ValueError('Dirty driver')
    run_info(preflight, sha, 'screen')
    stopped()
    if any(digest(SCREEN / f) != sha256 for f, sha256 in PINS.items()):
        raise ValueError('Screen inputs changed')
    files = {}
    for path in SCREEN.iterdir():
        if (re.fullmatch(GAME, path.name) or path.name in ('batch-1.json', 'batch-2.json', 'running.json')):
            if path.is_symlink():
                raise ValueError('Linked record')
            files['practical-v1/' + path.name] = dump(screen.read(path))
    files['practical-v1/search.sqlite3'] = clean_cache(SCREEN / 'search.sqlite3')
    files['handoff.json'] = dump(dict(preflight=preflight, driver=sha, engine=pilot.ENGINE_COMMIT,
                                      pins=PINS, stopped=True, reserved=False))
    stopped()
    archive(OUT / f'handoff-{preflight}.tar.gz', files)
    print('Sealed games:', sum(bool(re.fullmatch(GAME, Path(key).name)) for key in files))


def unpack(path, dest, sha, preflight=None):
    files = {}
    with tarfile.open(path, 'r:gz') as tar:
        total = 0
        for entry in tar:
            total += entry.size
            if (not entry.isfile() or entry.name in files or total > 256 << 20 or
                    not (ALLOWED.fullmatch(entry.name) or (preflight and entry.name == 'handoff.json'))):
                raise ValueError('Unexpected diagnostic member')
            if preflight and not (entry.name == 'handoff.json' or re.fullmatch(
                    r'practical-v1/(?:' + GAME + r'|(?:running|batch-[12])\.json|search\.sqlite3)', entry.name)):
                raise ValueError('Not a local screen checkpoint')
            files[entry.name] = tar.extractfile(entry).read()
    if preflight:
        if json.loads(files.pop('handoff.json')) != dict(preflight=preflight, driver=sha,
                engine=pilot.ENGINE_COMMIT, pins=PINS, stopped=True, reserved=False):
            raise ValueError('Wrong handoff')
    elif json.loads(files['transport.json'])['driver'] != sha:
        raise ValueError('Driver mismatch')
    if 'practical-v1/search.sqlite3' not in files:
        raise ValueError('Missing screen cache')
    dest.mkdir(mode=0o700)
    for name, blob in files.items():
        output = dest / name
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(blob)
    print('Restored', len(files), 'diagnostic records')


def restore():
    if os.environ['GITHUB_RUN_ATTEMPT'] != '1':
        raise ValueError('Do not rerun from scratch; resume a sealed artifact')
    kind, run, part, expected = TAG.fullmatch(os.environ['GITHUB_REF_NAME']).groups()
    sha = os.environ['GITHUB_SHA']
    run_info(run, sha, kind)
    # A resumed job may seal a new checkpoint under the same stage name.
    # Keep the downloaded archive out of the outgoing artifact directory.
    with tempfile.TemporaryDirectory(dir=STATE) as incoming:
        if kind == 'screen' and not part:
            name = f'handoff-{run}.tar.gz'
            gh('release', 'download', 'lab-inputs-v1', '--pattern', name, '--dir', incoming)
        elif kind == 'resume' and part:
            name = part + '.tar.gz'
            gh('run', 'download', run, '--name', part, '--dir', incoming)
        else:
            raise ValueError('Bad checkpoint tag')
        path = Path(incoming) / name
        if digest(path) != expected:
            raise ValueError('Changed checkpoint')
        unpack(path, STATE / 'diagnostics', sha, run if kind == 'screen' else None)


def seal(part):
    root = STATE / 'diagnostics'
    files = {}
    for path in [root / 'transport.json', *(root / 'practical-v1').glob('*'), *(root / 'paired-pilot-v1').glob('*')]:
        name = str(path.relative_to(root))
        if ALLOWED.fullmatch(name) and path.is_file() and not path.is_symlink():
            files[name] = clean_cache(path) if path.suffix == '.sqlite3' else path.read_bytes()
    archive(STATE / (part + '.tar.gz'), files)
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as out:
        print('###', part, '·', sum(bool(re.fullmatch(GAME, Path(n).name)) for n in files), 'screen games', file=out)
        if (SCREEN / 'verified.json').exists():
            summary = screen.read(SCREEN / 'summary.json')
            print('Verified ranking:', summary['ranking'], file=out)
            for i, batch in enumerate(summary['batches'], 1):
                for arm, value in batch.items():
                    print(f"- Batch {i} arm {arm}: {value['counts']} · passed={value['passed']}", file=out)
        pilot_dir = root / 'paired-pilot-v1'
        if (pilot_dir / 'verified.json').is_file():
            print('\n' + (pilot_dir / 'report.md').read_text(), file=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='op', required=True)
    subs.add_parser('snapshot').add_argument('preflight', type=str)
    subs.add_parser('restore')
    subs.add_parser('seal').add_argument('part', choices=['batch1', 'screen', 'result'])
    args = parser.parse_args()
    if args.op == 'snapshot':
        if not re.fullmatch('[1-9][0-9]{0,19}', args.preflight):
            parser.error('Invalid run id')
        snapshot(args.preflight)
    elif os.environ.get('GITHUB_ACTIONS') != 'true':
        parser.error('Actions only')
    elif args.op == 'seal':
        seal(args.part)
    else:
        restore()
