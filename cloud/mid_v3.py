"""Digest-pinned B/B3 transport; only anonymous prefixes and v2 smoke probes cross the boundary."""
from contextlib import closing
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

from cloud import pack, paired_v2 as previous, runner, transfer
from lab import arena, fixtures, guard, mid_review as review, mid_v3 as mid, paired_pilot as pilot, screen, uci
from lab.paths import NET, ROOT, STATE, digest
from lab.screen import read
from lab.state import atomic_json, fingerprint

INPUT = '0ac47c6d57b8a0fb0d814d2a4ad6067290d743b397eb69b6217c3b10272a532f'
REVIEW = 'c0fedae3bbdd635b25fce295e26bbf8f05301996de7a43bd0844a6c3aac66305'
PACKAGES = '0dd881213cce8b76c36ecc4942aba36b41bfaa6750ab0fb586a26f32c154d1e3'
OUT = STATE / 'cloud-v3'
PAYLOAD = 'prefixes-v3.json'
FOLDER = STATE / 'diagnostics/mid-v3'
TAG = 'lab-mid-v3-32'
RESUME = re.compile(r'lab-mid-v3-resume-([1-9][0-9]{0,19})-([a-f0-9]{64})')
ALLOWED = re.compile(r'(?:(?:0[1-9]|[12][0-9]|3[0-2])-B3?|batch-[12]|running|plan|starts|summary|verified)\.json|search\.sqlite3|report\.md')
PARTS = ['starts'] + [f'pair{i:02}' for i in range(4, 33, 4)]


def local_data():
    previous.no_reservation()
    folder = OUT / 'review-v2'
    if (read(folder / 'verified.json') != dict(trajectories=REVIEW, report=digest(folder / 'report.md'))
            or fingerprint(read(folder / 'trajectories.json')) != REVIEW):
        raise ValueError('Complete the frozen v2 review first')
    colors = mid.sample(STATE / 'corpus.sqlite3')
    with fixtures.referee() as ask:
        rows = mid.select(colors, ask)
    # Four historical, already played positions, independent of the new screen.
    src = previous.OUT / review.PRIOR / 'paired-pilot-v2'
    version = fingerprint(read(src / 'plan.json'))
    probes = []
    with closing(arena.Cache(src / 'search.sqlite3', replay=True)) as cache:
        for name, ply in [('27-pv1', 80), ('27-pv1', 66), ('03-pv1', 107), ('02-pv2', 127)]:
            h = read(src / (name + '.json'))['game']['hist'][:ply]
            line = cache.lookup(version + ':trial', h, 17, 2, None)
            opp = cache.lookup(version + ':opponent', h + [line['best']], 14, 1, None)
            probes.append(dict(history=h, trial=fingerprint(runner.stable(line)),
                               opponent=fingerprint(runner.stable(opp))))
    print('Distinct openings after transposition exclusion:', {k: len(v) for k, v in colors.items()})
    return dict(starts=rows, probes=probes)


def config(data, *, local=False):
    if sha256(pack.dump(data)).hexdigest() != INPUT:
        raise ValueError('Unexpected v3 payload')
    rows = data['starts']
    mid.check_starts(rows)
    head = runner.checkout(ROOT)
    old = None if local else read(runner.SEED / 'prefixes.json')
    plan, binary, model, goal, _ = pilot.inputs(head, frozen_prefixes=old)
    if local:
        if plan['inputs']['fixtures']['packages'] != PACKAGES:
            raise ValueError('Local package drift')
        plan['inputs']['fixtures']['packages'] = runner.PACKAGES
    if fingerprint(dict(plan, driver=previous.v2.PRIOR_DRIVER)) != previous.v2.PRIOR_PLAN:
        raise ValueError('Original B runtime drift')
    plan.update(name='mid-v3', probes=fingerprint(rows), max_probes=32, max_pairs=32, rounds=[7, 7],
                gap_by_arm={'B': [6, 6], 'B3': [2, 6]}, ending_max=4, sparse_max=2, payload=INPUT,
                source=mid.CORPUS, review=REVIEW, batches=[16, 16], gate='net>=1,L=violations=newU=0,coverage=1,alt>=2%')
    return plan, binary, model, goal, rows


def prepare():
    guard.verify()
    OUT.mkdir(mode=0o700, exist_ok=True)
    data = local_data()
    params = config(data, local=True)
    path = OUT / PAYLOAD
    if not path.exists():
        with path.open('xb') as fp:
            fp.write(pack.dump(data))
    if digest(path) != INPUT:
        raise ValueError('Refusing to replace v3 input')
    print('Mid-v3 plan', fingerprint(params[0]), 'payload', INPUT, '32 starts and 4 historical probes')


def preflight(params, probes):
    plan, binary, model, _, rows = params
    with fixtures.referee() as ask:
        if mid.select({side: rows[i::2] for i, side in enumerate(('red', 'black'))}, ask) != rows:
            raise ValueError('Changed positions')
    with uci.Engine(binary, NET) as engine, fixtures.opponent() as opponent:
        screen.configure(engine, model, screen.BASE)
        for probe, (majors, gap) in zip(probes, [(5, 2), (5, 3), (4, 3), (4, 6)], strict=True):
            h = probe['history']
            if screen.material(h)[-1] != majors:
                raise ValueError('Changed boundary probe')
            lines = []
            for arm in mid.ARMS:
                policy = mid.effective(arm, majors)
                line = mid.search(engine, h, 2, policy)
                mid.validate_line(line, majors, policy)
                lines.append(line)
            a, b = lines
            mid.same_root(a, b)
            fixed = opponent([h + [a['best']], 1])
            if (fingerprint(runner.stable({k: v for k, v in a.items() if k != 'limit_cp'})) != probe['trial']
                    or fingerprint(runner.stable(fixed)) != probe['opponent']
                    or a['pv'][0]['cp'] - a['pv'][1]['cp'] != gap or a['trace']['pick'] != '1'
                    or (b['trace']['pick'] == '1') != (majors <= 4 or gap <= 2)):
                raise ValueError('Drifted reference or gap boundary')
    print('Preflight OK: 32 referee starts, 4 exact B/opponent references, 4 B3 boundary checks', fingerprint(plan))


def play(boundary):
    cg = guard.verify()
    previous.no_reservation()
    if (runner.checkout(ROOT) != os.environ['GITHUB_SHA'] or (STATE / 'STOP').exists()
            or guard.available() < 3 * guard.GIB or shutil.disk_usage(STATE).free < 2 * guard.GIB
            or digest(STATE / PAYLOAD) != INPUT):
        raise ValueError('Expected isolated pinned Actions runtime')
    data = read(STATE / PAYLOAD)
    params = config(data)
    if boundary == 'check':
        preflight(params, data['probes'])
        return
    n = int(boundary)
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    if n == 0 and (FOLDER / 'starts.json').exists():
        # Validate the restored prefix (including any partial pair) before any live search.
        mid.check_resume(FOLDER, params)
    result = mid.run(FOLDER, params, n, cgroup=cg)
    if result is not None:
        mid.verify(FOLDER, params, publish=True)


def seal(part):
    if part not in PARTS + ['interrupted', 'result']:
        raise ValueError('Unexpected checkpoint')
    count = mid.progress(FOLDER)
    if part in PARTS and count < PARTS.index(part) * 8:
        raise ValueError('Incomplete checkpoint boundary')
    if part == 'result' and not (FOLDER / 'verified.json').is_file():
        raise ValueError('No verified final comparison')
    files = {p.name: transfer.clean_cache(p) if p.name == 'search.sqlite3' else p.read_bytes()
             for p in FOLDER.iterdir() if ALLOWED.fullmatch(p.name) and p.is_file() and not p.is_symlink()}
    if not {'plan.json', 'starts.json', 'search.sqlite3'} <= files.keys():
        raise ValueError('Missing v3 inputs')
    pack.archive(STATE / (part + '.tar.gz'), files)
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as fp:
        print('###', part, count, 'games', file=fp)
        if part == 'result':
            print(files['report.md'].decode(), file=fp)
    if part == 'pair16':
        with open(os.environ['GITHUB_OUTPUT'], 'a') as fp:
            print('advance=' + str(read(FOLDER / 'batch-1.json')['passed']).lower(), file=fp)


def unpack(path, folder, head):
    files, total = {}, 0
    with tarfile.open(path, 'r:gz') as archive:
        for entry in archive:
            total += entry.size
            if (not entry.isfile() or not ALLOWED.fullmatch(entry.name) or entry.name in files
                    or total > 256 << 20):
                raise ValueError('Unexpected mid-v3 member')
            files[entry.name] = archive.extractfile(entry).read()
    plan = json.loads(files['plan.json'])
    if (plan['driver'] != head or plan['payload'] != INPUT or plan['name'] != 'mid-v3'
            or 'search.sqlite3' not in files or fingerprint(json.loads(files['starts.json'])) != plan['probes']):
        raise ValueError('Invalid mid-v3 payload or driver')
    folder.mkdir(mode=0o700, parents=True)
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
    return mid.progress(folder)


def run_info(run, *, failed=False):
    if not re.fullmatch('[1-9][0-9]{0,19}', run):
        raise ValueError('Bad run ID')
    base = 'repos/{owner}/{repo}/actions/runs/' + run
    item = json.loads(transfer.gh('api', base))
    if (item['event'] != 'push' or item['run_attempt'] != 1 or item['head_sha'] != runner.checkout(ROOT)
            or item['path'] != '.github/workflows/mid-v3.yml' or item['status'] != 'completed'
            or not (item['head_branch'] == TAG or RESUME.fullmatch(item['head_branch']))
            or item['conclusion'] not in (('failure', 'timed_out', 'cancelled') if failed else ('success',))):
        raise ValueError('Wrong v3 run or driver')
    return base, item


def get(run, root, *, failed=False):
    base, item = run_info(run, failed=failed)
    assets = json.loads(transfer.gh('api', base + '/artifacts'))['artifacts']
    name = 'interrupted' if failed else 'result'
    asset, = [a for a in assets if a['name'] == name and not a['expired']]
    if (not re.fullmatch('sha256:[a-f0-9]{64}', asset['digest']) or not isinstance(asset['id'], int)
            or not 0 < asset['size_in_bytes'] <= 128 << 20):
        raise ValueError('Wrong v3 artifact')
    info = dict(run=run, driver=item['head_sha'], tag=item['head_branch'], artifact=asset['id'],
                sha256=asset['digest'][7:])
    with (root / (name + '.zip')).open('xb') as fp:
        subprocess.run(['gh', 'api', 'repos/{owner}/{repo}/actions/artifacts/' + str(asset['id']) + '/zip'],
                       stdout=fp, check=True)
    path = extract(root / (name + '.zip'), root, info, name)
    return info, path, max((PARTS.index(a['name']) * 8 for a in assets if a['name'] in PARTS), default=0)


def extract(packed, root, info, name='result'):
    if digest(packed) != info['sha256']:
        raise ValueError('Wrong mid-v3 artifact digest')
    path = root / (name + '.tar.gz')
    with ZipFile(packed) as archive:
        member, = archive.infolist()
        if member.filename != path.name or not 0 < member.file_size <= 128 << 20:
            raise ValueError('Wrong mid-v3 archive')
        with path.open('xb') as fp:
            fp.write(archive.read(member))
    return path


def restore():
    tag = os.environ['GITHUB_REF_NAME']
    head = runner.checkout(ROOT)
    if os.environ['GITHUB_RUN_ATTEMPT'] != '1' or os.environ['GITHUB_SHA'] != head:
        raise ValueError('No reruns or different driver')
    if tag == TAG:
        return
    run, checksum = RESUME.fullmatch(tag).groups()
    with TemporaryDirectory(dir=STATE) as tmp:
        _, path, floor = get(run, Path(tmp), failed=True)
        if digest(path) != checksum or unpack(path, FOLDER, head) < floor:
            raise ValueError('Truncated or stale interrupted checkpoint')


def download(run):
    previous.stopped()
    dest = OUT / run
    if dest.exists():
        raise FileExistsError('Already downloaded')
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp) / 'download'
        root.mkdir(mode=0o700)
        info, path, floor = get(run, root)
        folder = root / 'mid-v3'
        if unpack(path, folder, info['driver']) != floor or not (folder / 'verified.json').is_file():
            raise ValueError('Not a verified final checkpoint')
        atomic_json(root / 'receipt.json', info)
        root.rename(dest)
    print('Downloaded mid-v3', run, '; local replay pending')


def replay(run):
    guard.verify()
    if not re.fullmatch('[1-9][0-9]{0,19}', run):
        raise ValueError('Bad run ID')
    root = OUT / run
    info = read(root / 'receipt.json')
    if (info['driver'] != runner.checkout(ROOT) or info['run'] != run
            or not (info['tag'] == TAG or RESUME.fullmatch(info['tag']))):
        raise ValueError('Wrong v3 run or local driver')
    with TemporaryDirectory(dir=OUT) as tmp:
        path = extract(root / 'result.zip', Path(tmp), info)
        unpack(path, Path(tmp) / 'mid-v3', info['driver'])
        def inventory(folder):
            return {p.name: digest(p) for p in (folder / 'mid-v3').iterdir()}
        if inventory(Path(tmp)) != inventory(root):
            raise ValueError('Changed local v3 records')
    params = config(local_data(), local=True)
    result = mid.verify(root / 'mid-v3', params)
    if result['candidate']:
        mid.persist(root / 'candidate.json', dict(plan=params[0], summary=fingerprint(result)), False)


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['fetch', run]:
            download(run)
        case ['restore'] if os.environ.get('GITHUB_ACTIONS') == 'true':
            restore()
        case ['seal', part] if os.environ.get('GITHUB_ACTIONS') == 'true':
            seal(part)
        case ['play', boundary] if os.environ.get('GITHUB_ACTIONS') == 'true':
            play(boundary)
        case _:
            raise SystemExit('Usage: python3 -B -m cloud.mid_v3 fetch RUN_ID')
