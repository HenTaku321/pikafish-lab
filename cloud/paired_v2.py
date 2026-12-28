"""Release only frozen prefixes and the aggregate v1 record. Isolate all v2 results."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from cloud import fetch, pack, runner, transfer
from lab import guard, paired_pilot as pilot, paired_v2 as v2
from lab.paths import ROOT, STATE, digest
from lab.screen import read
from lab.state import atomic_json, fingerprint

OLD = '52208244817'
ZIP = 'd72b1f2e8ec6312b8017a9f70ef2d2e3b936a63816331141492bd328ee844b9b'
INPUT = '1f603e56a0bfc0e31be0612120d10d8e1cf876d6b133183c4f8295dc078d1a7a'
PREFIXES = '907caf328df6bed25910f27ccfb334c3d0ceb900e9235f41e33aece308804980'
SCREEN = '1d577eba4dd8484e36063ae4832e8c3f7bb99d4679650dc84a1ed2009fd44eb4'
OUT = STATE / 'cloud-v2'
FOLDER = STATE / 'diagnostics/paired-pilot-v2'
PAYLOAD = 'prefixes-v2.json'
TAG = 'lab-paired-v2-32'
RESUME = re.compile(r'lab-paired-v2-resume-([1-9][0-9]{0,19})-([0-9a-f]{64})')
ALLOWED = re.compile(r'(?:(?:0[1-9]|[12][0-9]|3[0-2])-pv[12]|plan|running|starts|summary|verified)\.json|search\.sqlite3|report\.md')


def verified_prior():
    directory = pack.OUT / OLD
    info = read(directory / 'receipt.json')
    log = (directory / 'audit.log').read_text().splitlines()
    if (info['run'] != OLD or info['sha256'] != ZIP or info['driver'] != v2.PRIOR_DRIVER
            or info['artifact'] != 18015659939 or 'Local screen replay verified. Ranking: []' not in log
            or 'Local paired replay verified' not in log or not any('Finished with result: success' in s for s in log)):
        raise ValueError('Missing original successful local replay')
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        shutil.copyfile(directory / 'result.zip', root / 'result.zip')
        fetch.extract(root, info)
        prior = root / 'diagnostics/paired-pilot-v1'
        screen = root / 'diagnostics/practical-v1'
        if (read(screen / 'verified.json') != dict(summary=SCREEN)
                or fingerprint(read(screen / 'summary.json')) != SCREEN
                or read(screen / 'verdict.json') != dict(verdict='screen_failed', ranking=[])
                or fingerprint(read(prior / 'plan.json')) != v2.PRIOR_PLAN
                or read(prior / 'verified.json') != dict(summary=v2.PRIOR_SUMMARY, report=digest(prior / 'report.md'))
                or fingerprint(read(prior / 'summary.json')) != v2.PRIOR_SUMMARY
                or read(prior / 'starts.json')['checked'] != v2.CHECKED):
            raise ValueError('Unexpected v1 outcome')
        for path in (root / 'diagnostics').rglob('*'):
            if path.is_file() and digest(path) != digest(directory / path.relative_to(root)):
                raise ValueError('Local v1 artifact drift')
        return read(prior / 'summary.json')


def no_reservation():
    if (STATE / 'holdout-lock.json').exists() or any((STATE / 'arena/B').glob('*/blind.json')):
        raise ValueError('Experiments locked')


def local_data():
    games = pilot.training_rows(STATE / 'corpus.sqlite3')
    return dict(prefixes=v2.probes(games), prior=verified_prior())


def config(data, *, local=False):
    rows, prior = data['prefixes'], data['prior']
    if (sha256(pack.dump(data)).hexdigest() != INPUT or fingerprint(rows) != PREFIXES
            or fingerprint(prior) != v2.PRIOR_SUMMARY or len(rows) != 986):
        raise ValueError('Unexpected frozen v2 payload')
    head = runner.checkout(ROOT)
    old = None if local else read(runner.SEED / 'prefixes.json')
    plan, binary, model, goal, old = pilot.inputs(head, frozen_prefixes=old)
    if local:
        packages = read(pack.OUT / OLD / 'diagnostics/transport.json')['source_packages']
        if plan['inputs']['fixtures']['packages'] != packages:
            raise ValueError('Local package drift')
        plan['inputs']['fixtures']['packages'] = runner.PACKAGES
    if (fingerprint(dict(plan, driver=v2.PRIOR_DRIVER)) != v2.PRIOR_PLAN
            or fingerprint(old[:v2.CHECKED]) != v2.PRIOR_PROBES):
        raise ValueError('Original B environment drift')
    excluded = {v2.opening(r) for r in old[:v2.CHECKED]}
    if any(v2.opening(row) in excluded for row in rows):
        raise ValueError('Reused v1 opening')
    plan.update(name='paired-pilot-v2', probes=PREFIXES, max_probes=len(rows), max_pairs=v2.PAIRS,
                prior_run=OLD, prior_summary=v2.PRIOR_SUMMARY, prior_checked=v2.CHECKED, rule=v2.RULE,
                waves=v2.WAVES, payload=INPUT, folds='alternating', test='one-sided-exact-0.05')
    return plan, binary, model, goal, rows


def stopped():
    no_reservation()
    status = subprocess.check_output(['systemctl', '--user', 'show', 'pikafish-lab.service',
                                      '--property=ActiveState', '--value'], text=True).strip()
    if status != 'inactive' or not (STATE / 'STOP').is_file():
        raise ValueError('Expected stopped local service and preserved STOP')


def prepare():
    stopped()
    OUT.mkdir(mode=0o700, exist_ok=True)
    data = local_data()
    params = config(data, local=True)
    path = OUT / PAYLOAD
    if not path.exists():
        with path.open('xb') as stream:
            stream.write(pack.dump(data))
    if digest(path) != INPUT:
        raise ValueError('Refusing to replace existing input')
    stopped()
    print(len(data['prefixes']), 'prefixes; plan', fingerprint(params[0]), 'payload', INPUT)


def run_info(run, *, failed=False):
    if not re.fullmatch(r'[1-9][0-9]{0,19}', run):
        raise ValueError('Invalid run id')
    base = 'repos/{owner}/{repo}/actions/runs/' + run
    item = json.loads(transfer.gh('api', base))
    if (item['event'] != 'push' or item['run_attempt'] != 1 or item['head_sha'] != runner.checkout(ROOT)
            or item['path'] != '.github/workflows/paired-v2.yml'
            or not (item['head_branch'] == TAG or RESUME.fullmatch(item['head_branch']))
            or item['conclusion'] not in (('failure', 'timed_out', 'cancelled') if failed else ('success',))):
        raise ValueError('Unexpected paired v2 run')
    return base, item


def unpack(path, folder, head):
    files, total = {}, 0
    with tarfile.open(path, 'r:gz') as archive:
        for entry in archive:
            total += entry.size
            if (not entry.isfile() or entry.name in files or not ALLOWED.fullmatch(entry.name)
                    or total > 256 << 20):
                raise ValueError('Unexpected paired v2 member')
            files[entry.name] = archive.extractfile(entry).read()
    plan = json.loads(files['plan.json'])
    if (plan['driver'] != head or plan['payload'] != INPUT or 'search.sqlite3' not in files
            or plan['name'] != 'paired-pilot-v2'):
        raise ValueError('Unexpected v2 driver or payload')
    folder.mkdir(mode=0o700, parents=True)
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
    v2.check_progress(folder, False)


def restore():
    tag = os.environ['GITHUB_REF_NAME']
    if os.environ['GITHUB_RUN_ATTEMPT'] != '1' or os.environ['GITHUB_SHA'] != runner.checkout(ROOT):
        raise ValueError('No reruns or different driver')
    if tag == TAG:
        return
    run, checksum = RESUME.fullmatch(tag).groups()
    run_info(run, failed=True)
    with TemporaryDirectory(dir=STATE) as tmp:
        transfer.gh('run', 'download', run, '--name', 'interrupted', '--dir', tmp)
        path = Path(tmp) / 'interrupted.tar.gz'
        if digest(path) != checksum:
            raise ValueError('Wrong interrupted archive')
        unpack(path, FOLDER, os.environ['GITHUB_SHA'])


def seal(part):
    if part not in ('starts', 'pair08', 'pair16', 'pair24', 'result', 'interrupted'):
        raise ValueError('Invalid checkpoint name')
    files = {p.name: transfer.clean_cache(p) if p.suffix == '.sqlite3' else p.read_bytes()
             for p in FOLDER.iterdir() if ALLOWED.fullmatch(p.name) and p.is_file() and not p.is_symlink()}
    if part == 'result' and 'verified.json' not in files:
        raise ValueError('Missing final verification')
    pack.archive(STATE / (part + '.tar.gz'), files)
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as out:
        print('###', part, '·', sum('-pv' in name for name in files), 'branches', file=out)
        if part == 'result':
            print(files['report.md'].decode(), file=out)


def play(through):
    cg = guard.verify()
    if (runner.checkout(ROOT) != os.environ['GITHUB_SHA'] or (STATE / 'STOP').exists()
            or guard.available() < 3 * guard.GIB or shutil.disk_usage(STATE).free < 2 * guard.GIB):
        raise ValueError('Expected isolated, pinned Actions runner')
    no_reservation()
    path = STATE / PAYLOAD
    if digest(path) != INPUT:
        raise ValueError('Unexpected input archive')
    data = read(path)
    params = config(data)
    print('Verified v2 plan', fingerprint(params[0]), '· exact v1 baseline and 986 candidate prefixes')
    if through is None:
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    v2.run(FOLDER, params, data['prior'], through, cgroup=cg)
    if through == v2.PAIRS:
        v2.verify(FOLDER, params, data['prior'], publish=True)


def download(run):
    base, item = run_info(run)
    assets = json.loads(transfer.gh('api', base + '/artifacts'))['artifacts']
    asset, = [a for a in assets if a['name'] == 'result' and not a['expired']]
    if (not re.fullmatch('sha256:[a-f0-9]{64}', asset['digest']) or not isinstance(asset['id'], int)
            or not 0 < asset['size_in_bytes'] <= 128 << 20):
        raise ValueError('Invalid artifact metadata')
    info = dict(run=run, driver=item['head_sha'], tag=item['head_branch'],
                artifact=asset['id'], sha256=asset['digest'][7:])
    dest = OUT / run
    if dest.exists():
        raise FileExistsError('Already downloaded')
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp) / 'download'
        root.mkdir(mode=0o700)
        with (root / 'result.zip').open('xb') as fp:
            subprocess.run(['gh', 'api', 'repos/{owner}/{repo}/actions/artifacts/' + str(asset['id']) + '/zip'],
                           stdout=fp, check=True)
        extract(root / 'result.zip', root, info)
        atomic_json(root / 'receipt.json', info)
        root.rename(dest)
    print('Downloaded paired v2', run, '; local replay pending')


def extract(packed, root, info):
    if digest(packed) != info['sha256']:
        raise ValueError('Wrong v2 artifact digest')
    path = root / 'result.tar.gz'
    with ZipFile(packed) as archive:
        member, = archive.infolist()
        if member.filename != path.name or not 0 < member.file_size <= 128 << 20:
            raise ValueError('Wrong v2 archive')
        with path.open('xb') as fp:
            fp.write(archive.read(member))
    unpack(path, root / 'paired-pilot-v2', info['driver'])


def replay(run):
    guard.verify()
    if not re.fullmatch(r'[1-9][0-9]{0,19}', run):
        raise ValueError('Invalid run id')
    root = OUT / run
    info = read(root / 'receipt.json')
    if (info['driver'] != runner.checkout(ROOT) or info['run'] != run
            or not (info['tag'] == TAG or RESUME.fullmatch(info['tag']))):
        raise ValueError('Require the exact paired v2 checkout')
    data = local_data()
    with TemporaryDirectory(dir=OUT) as tmp:
        extract(root / 'result.zip', Path(tmp), info)
        def inventory(folder):
            return {p.name: digest(p) for p in (folder / 'paired-pilot-v2').iterdir()}
        if inventory(Path(tmp)) != inventory(root):
            raise ValueError('Downloaded paired records changed')
    v2.verify(root / 'paired-pilot-v2', config(data, local=True), data['prior'])


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['prepare']:
            prepare()
        case ['fetch', run]:
            download(run)
        case ['restore'] if os.environ.get('GITHUB_ACTIONS') == 'true':
            restore()
        case ['seal', part] if os.environ.get('GITHUB_ACTIONS') == 'true':
            seal(part)
        case ['play', boundary] if os.environ.get('GITHUB_ACTIONS') == 'true':
            play(None if boundary == 'check' else int(boundary))
        case _:
            raise SystemExit('Usage: python3 -B -m cloud.paired_v2 prepare | fetch RUN_ID')
