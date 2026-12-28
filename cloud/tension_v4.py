"""Isolated Actions diagnostic: frozen B/B3 controls and late one-way tension switch."""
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

from cloud import pack, mid_v3 as prior, paired_v2 as previous, runner, transfer
from lab import arena, fixtures, guard, mid_v3 as mid, paired_pilot as pilot, screen, tension_v4 as trial, uci
from lab.paths import NET, ROOT, STATE, digest
from lab.screen import read
from lab.state import atomic_json, fingerprint

PRIOR = '52233259663'
DRIVER = 'b75447ed540c3a0accc9a12b60b18277144da1f6'
ZIP = '004340017cd3697d75afcf5c08155480be633874bb42af842da254336d0d3706'
SUMMARY = '82c65eba1eba1141ae5fab74853ef7fe1e07e7b0bda210dbdf44a53810b3fe65'
STARTS = '7687865a5bc2823feec4199a4579e0ffc94d7825960681a48af980b5e5cf5c2e'
INPUT = '1156fa75d87af833ccfd65ae38613b24f268903c89b288e4820155a177a86f13'
OUT = STATE / 'cloud-v4'
PAYLOAD = 'prefixes-v4.json'
FOLDER = STATE / 'diagnostics/tension-v4'
TAG = 'lab-tension-v4-32'
RESUME = re.compile(r'lab-tension-v4-resume-([1-9][0-9]{0,19})-([a-f0-9]{64})')
ALLOWED = re.compile(r'(?:(?:0[1-9]|[12][0-9]|3[0-2])-B[34]?|batch-[12]|running|plan|starts|summary|verified)\.json|search\.sqlite3|report\.md')
PARTS = ['starts'] + [f'trio{i:02}' for i in range(4, 33, 4)]


def prior_data():
    root = prior.OUT / PRIOR
    receipt = read(root / 'receipt.json')
    log = (root / 'audit.log').read_text().splitlines()
    if (receipt['run'] != PRIOR or receipt['driver'] != DRIVER or receipt['sha256'] != ZIP
            or receipt['tag'] != prior.TAG or 'Mid-v3 replay verified' not in log
            or not any('Finished with result: success' in s for s in log)):
        raise ValueError('Missing local v3 audit')
    with TemporaryDirectory(dir=prior.OUT) as tmp:
        folder = Path(tmp) / 'mid-v3'
        tar = prior.extract(root / 'result.zip', Path(tmp), receipt)
        count = prior.unpack(tar, folder, DRIVER)
        frozen = read(folder / 'starts.json')
        if (count != 32 or fingerprint(frozen) != STARTS or fingerprint(read(folder / 'summary.json')) != SUMMARY
                or read(folder / 'verified.json') != dict(summary=SUMMARY, report=digest(folder / 'report.md'))):
            raise ValueError('Invalid prior result')
        mid.check_starts(frozen)
        version = fingerprint(read(folder / 'plan.json'))
        # Choose a single historical B3 trajectory for the switch and latch probes.
        # Never select new openings from old results or by their trigger opportunities.
        probes = []
        opportunities = unresolved = 0
        with closing(arena.Cache(folder / 'search.sqlite3', replay=True)) as cache:
            for index, row in enumerate(frozen[:16], 1):
                entry = read(folder / f'{index:02}-B3.json')
                if entry.pop('checksum') != fingerprint(entry) or entry['version'] != version:
                    raise ValueError('Corrupt prior trajectory')
                g = entry['game']
                moves = g['hist']
                states = [trial.roots(moves[:p]) for p in range(len(row['history']), len(moves), 2)]
                at = states[-1]['trigger']
                if at is None:
                    continue
                opportunities += 1
                unresolved += g['result'] == 'U'
                after = next((s['ply'] for s in states if s['last_capture'] > at and s['quiet'] < trial.QUIET), None)
                if after is None or probes:
                    continue
                for ply in (at - 2, at, after, len(row['history'])):
                    h = moves[:ply]
                    state = trial.roots(h)
                    name = mid.key('B3', state['majors'])
                    line = cache.lookup(version + ':' + name, h, 17, 2, None)
                    probes.append(dict(history=h, reference=fingerprint(runner.stable(line))))
        if (opportunities, unresolved, len(probes)) != (8, 3, 4):
            raise ValueError('Historical switch regression')
        print('Historical B3 trigger opportunities: 8/16 including 3/3 unresolved')
        return frozen, probes


def local_data():
    previous.no_reservation()
    frozen, probes = prior_data()
    colors = trial.candidates(mid.snapshot(STATE / 'corpus.sqlite3'), frozen)
    with fixtures.referee() as ask:
        rows = mid.select(colors, ask)
    trial.check_starts(rows, frozen)
    # The already published v3 probe set also checks the original B and depth-14 opponent.
    if digest(prior.OUT / prior.PAYLOAD) != prior.INPUT:
        raise ValueError('Changed v3 reference probes')
    print('Distinct openings after exclusions:', {k: len(v) for k, v in colors.items()})
    return dict(starts=rows, probes=probes, controls=read(prior.OUT / prior.PAYLOAD)['probes'])


def config(data, *, local=False):
    if sha256(pack.dump(data)).hexdigest() != INPUT:
        raise ValueError('Unexpected v4 payload')
    rows = data['starts']
    trial.check_starts(rows)
    head = runner.checkout(ROOT)
    old = None if local else read(runner.SEED / 'prefixes.json')
    plan, binary, model, goal, _ = pilot.inputs(head, frozen_prefixes=old)
    if local:
        if plan['inputs']['fixtures']['packages'] != prior.PACKAGES:
            raise ValueError('Local package drift')
        plan['inputs']['fixtures']['packages'] = runner.PACKAGES
    if fingerprint(dict(plan, driver=previous.v2.PRIOR_DRIVER)) != previous.v2.PRIOR_PLAN:
        raise ValueError('Original B runtime drift')
    plan.update(name='tension-v4', probes=fingerprint(rows), max_probes=32, max_pairs=32, max_games=96,
                gap_by_arm={'B': [6, 6], 'B3': [2, 6], 'B4': [2, 6]}, ending_max=4, sparse_max=2,
                switch=dict(arm='B4', from_ply=trial.START, no_capture=trial.QUIET, values=trial.VALUES,
                            both_above=trial.VALUES['r'], latch=True), rounds=[7, 7], payload=INPUT,
                source=mid.CORPUS, excluded_v3=STARTS, prior=SUMMARY, batches=[16, 16],
                gate='W>B and (W>B3 or (W=B3 and U<B3)); L=violations=newU_vs_either=0, coverage=1, alt>=2%')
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
        raise ValueError('Refusing to replace v4 input')
    print('Tension-v4 plan', fingerprint(params[0]), 'payload', INPUT, '32 starts and 4 control and 4 switch probes')


def preflight(params, data):
    plan, binary, model, _, _ = params
    prior.preflight(params, data['controls'])
    switch = len(data['probes'][1]['history'])
    with uci.Engine(binary, NET) as engine:
        screen.configure(engine, model, screen.BASE)
        for probe, expected in zip(data['probes'], (None, switch, switch, None), strict=True):
            h = probe['history']
            state = trial.roots(h)
            if state['trigger'] != expected or (expected and len(h) > switch and state['last_capture'] <= switch):
                raise ValueError('Historical switch boundary drift')
            lines = {}
            # Run the reset probe immediately after a disabled B4 search.
            for arm in ('B4', 'B3') if len(h) < 14 else ('B3', 'B4'):
                policy = trial.policy_for(arm, state)
                line = trial.search(engine, h, 2, policy)
                mid.validate_line(line, state['majors'], policy)
                lines[arm] = fingerprint(runner.stable(line))
            if lines['B3'] != probe['reference'] or (expected is None and lines['B4'] != lines['B3']):
                raise ValueError('Changed baseline or pre-trigger drift')
    print('Tension-v4 preflight OK: before, switch, post-capture latch, reset', fingerprint(plan))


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
        preflight(params, data)
        return
    n = int(boundary)
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    if n == 0 and (FOLDER / 'starts.json').exists():
        # Validate the restored prefix (including any partial triple) before any live search.
        trial.check_resume(FOLDER, params)
    result = trial.run(FOLDER, params, n, cgroup=cg)
    if result is not None:
        trial.verify(FOLDER, params, publish=True)


def seal(part):
    if part not in PARTS + ['interrupted', 'result']:
        raise ValueError('Unexpected checkpoint')
    count = trial.progress(FOLDER)
    if part in PARTS and count < PARTS.index(part) * trial.CHUNK:
        raise ValueError('Incomplete checkpoint boundary')
    if part == 'result' and not (FOLDER / 'verified.json').is_file():
        raise ValueError('No verified final comparison')
    files = {p.name: transfer.clean_cache(p) if p.name == 'search.sqlite3' else p.read_bytes()
             for p in FOLDER.iterdir() if ALLOWED.fullmatch(p.name) and p.is_file() and not p.is_symlink()}
    if not {'plan.json', 'starts.json', 'search.sqlite3'} <= files.keys():
        raise ValueError('Missing v4 inputs')
    pack.archive(STATE / (part + '.tar.gz'), files)
    with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as fp:
        print('###', part, count, 'games', file=fp)
        if part == 'result':
            print(files['report.md'].decode(), file=fp)
    if part == 'trio16':
        with open(os.environ['GITHUB_OUTPUT'], 'a') as fp:
            print('advance=' + str(read(FOLDER / 'batch-1.json')['passed']).lower(), file=fp)


def unpack(path, folder, head):
    files, total = {}, 0
    with tarfile.open(path, 'r:gz') as archive:
        for entry in archive:
            total += entry.size
            if (not entry.isfile() or not ALLOWED.fullmatch(entry.name) or entry.name in files
                    or total > 256 << 20):
                raise ValueError('Unexpected tension-v4 member')
            files[entry.name] = archive.extractfile(entry).read()
    plan = json.loads(files['plan.json'])
    if (plan['driver'] != head or plan['payload'] != INPUT or plan['name'] != 'tension-v4'
            or 'search.sqlite3' not in files or fingerprint(json.loads(files['starts.json'])) != plan['probes']):
        raise ValueError('Invalid tension-v4 payload or driver')
    folder.mkdir(mode=0o700, parents=True)
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
    return trial.progress(folder)


def run_info(run, *, failed=False):
    if not re.fullmatch('[1-9][0-9]{0,19}', run):
        raise ValueError('Bad run ID')
    base = 'repos/{owner}/{repo}/actions/runs/' + run
    item = json.loads(transfer.gh('api', base))
    if (item['event'] != 'push' or item['run_attempt'] != 1 or item['head_sha'] != runner.checkout(ROOT)
            or item['path'] != '.github/workflows/tension-v4.yml' or item['status'] != 'completed'
            or not (item['head_branch'] == TAG or RESUME.fullmatch(item['head_branch']))
            or item['conclusion'] not in (('failure', 'timed_out', 'cancelled') if failed else ('success',))):
        raise ValueError('Wrong v4 run or driver')
    return base, item


def get(run, root, *, failed=False):
    base, item = run_info(run, failed=failed)
    assets = json.loads(transfer.gh('api', base + '/artifacts'))['artifacts']
    name = 'interrupted' if failed else 'result'
    asset, = [a for a in assets if a['name'] == name and not a['expired']]
    if (not re.fullmatch('sha256:[a-f0-9]{64}', asset['digest']) or not isinstance(asset['id'], int)
            or not 0 < asset['size_in_bytes'] <= 128 << 20):
        raise ValueError('Wrong v4 artifact')
    info = dict(run=run, driver=item['head_sha'], tag=item['head_branch'], artifact=asset['id'],
                sha256=asset['digest'][7:])
    with (root / (name + '.zip')).open('xb') as fp:
        subprocess.run(['gh', 'api', 'repos/{owner}/{repo}/actions/artifacts/' + str(asset['id']) + '/zip'],
                       stdout=fp, check=True)
    path = extract(root / (name + '.zip'), root, info, name)
    return info, path, max((PARTS.index(a['name']) * trial.CHUNK for a in assets if a['name'] in PARTS), default=0)


extract = prior.extract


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
    if not re.fullmatch('[1-9][0-9]{0,19}', run):
        raise ValueError('Bad run ID')
    dest = OUT / run
    if dest.exists():
        raise FileExistsError('Already downloaded')
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp) / 'download'
        root.mkdir(mode=0o700)
        info, path, floor = get(run, root)
        folder = root / 'tension-v4'
        if unpack(path, folder, info['driver']) != floor or not (folder / 'verified.json').is_file():
            raise ValueError('Not a verified final checkpoint')
        atomic_json(root / 'receipt.json', info)
        root.rename(dest)
    print('Downloaded tension-v4', run, '; local replay pending')


def replay(run):
    guard.verify()
    if not re.fullmatch('[1-9][0-9]{0,19}', run):
        raise ValueError('Bad run ID')
    root = OUT / run
    info = read(root / 'receipt.json')
    if (info['driver'] != runner.checkout(ROOT) or info['run'] != run
            or not (info['tag'] == TAG or RESUME.fullmatch(info['tag']))):
        raise ValueError('Wrong v4 run or local driver')
    with TemporaryDirectory(dir=OUT) as tmp:
        path = extract(root / 'result.zip', Path(tmp), info)
        unpack(path, Path(tmp) / 'tension-v4', info['driver'])
        def inventory(folder):
            return {p.name: digest(p) for p in (folder / 'tension-v4').iterdir()}
        if inventory(Path(tmp)) != inventory(root):
            raise ValueError('Changed local v4 records')
    params = config(local_data(), local=True)
    result = trial.verify(root / 'tension-v4', params)
    if result['candidate']:
        trial.persist(root / 'candidate.json', dict(plan=params[0], summary=fingerprint(result)), False)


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
            raise SystemExit('Usage: python3 -B -m cloud.tension_v4 fetch RUN_ID')
