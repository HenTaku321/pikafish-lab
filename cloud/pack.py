"""Create a reproducible, allowlisted public diagnostic payload. No client tree or raw DB."""
from contextlib import closing
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit, unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import arena, fixtures as kit, paired_pilot as pilot, screen
from lab.paths import ROOT, STATE, build, digest
from lab.state import fingerprint

SCREEN = STATE / 'diagnostics/practical-v1'
OUT = STATE / 'cloud-v1'
PINS = {
    'plan.json': 'f06c88203ee74a349b48af6f6b4bccfdf28962361295779bf70839d3aa60913c',
    'samples.json': 'dcdc25f2bcc38d942d035ba109f6fce7a539ee6f317d221b7ec8a553a5ae2dbc',
    'starts.json': 'f7599f02c473dd263cd02319583a09ee8be2c00ba5aff8c8ea43e3cd290279b2',
    'compatibility.json': '98aad1eccbb4ba47fe0014babbbd22405c0d1470495d5cc99382ecb46b68ec0c',
}
PACKAGES = {'collection': '1.19.1', 'fast_immutable_collections': '12.1.0', 'meta': '1.19.0'}
SOURCE = 'f9dd136b39b0e5b81030ca52db242f6db53287a9'


def dump(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def archive(path, files):
    # No local user, timestamps, host paths, symlinks or tar directory metadata.
    forbidden = [b'/home/', b'ghp_', b'github_pat_', b'-----begin private key', b'@users.noreply.github.com']
    if len(Path.home().name) > 5:
        forbidden.append(Path.home().name.lower().encode())
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as fp, gzip.GzipFile(filename='', fileobj=fp, mode='wb', mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode='w|') as tar:
        for name, blob in sorted(files.items()):
            if (Path(name).is_absolute() or '..' in Path(name).parts or '/home/' in name
                    or any(word in blob.lower() for word in forbidden)):
                raise ValueError('Unsafe payload member: ' + name)
            item = tarfile.TarInfo(name)
            item.size = len(blob)
            tar.addfile(item, io.BytesIO(blob))
    if path.exists() and digest(path) != digest(tmp):
        raise ValueError('Refusing to replace a different payload')
    tmp.replace(path)
    print(path.name, digest(path), len(files), 'files', path.stat().st_size, 'bytes')


def packages(files):
    entries = {p['name']: p for p in screen.read(kit.PACKAGES)['packages']}
    config = [entries['lichess_mobile']]
    if config[0]['rootUri'] != '../':
        raise ValueError('Nonportable client package')
    for name, version in PACKAGES.items():
        entry = entries[name]
        uri = urlsplit(entry['rootUri'])
        root = Path(unquote(uri.path))
        if uri.scheme != 'file' or root.name != name + '-' + version or root.parent.name != 'pub.dev':
            raise ValueError('Unexpected Dart dependency')
        config.append(dict(entry, rootUri='../vendor/' + root.name + '/'))
        for file in [root / 'LICENSE', *sorted((root / 'lib').rglob('*.dart'))]:
            if not file.resolve().is_relative_to(root.resolve()) or file.is_symlink():
                raise ValueError('Linked package input')
            files['mobile/vendor/' + str(file.relative_to(root.parent))] = file.read_bytes()
    return dump(dict(configVersion=2, packages=config))


def probes():
    plan, samples, batches = (screen.read(SCREEN / f) for f in ('plan.json', 'samples.json', 'starts.json'))
    version = fingerprint([plan, samples])
    roots = [next(r for r in batches[0] if r['kind'] == k and r['side'] == s)
             for k in ('ending', 'equal') for s in ('red', 'black')]
    def missing():
        raise ValueError('No local reference')
    with closing(arena.Cache(SCREEN / 'search.sqlite3', replay=True)) as cache:
        result = {}
        for arm in ('fixed', 'compat:0', 'compat:1', 'B:1', 'B:2'):
            lines = []
            for row in roots:
                depth, width = (14, 1) if arm == 'fixed' else (17, 2)
                lines.append(cache.lookup(version + ':' + arm, row['history'], depth, width, missing))
            result[arm] = lines
    return result


def seed():
    binary = build(pilot.ENGINE_COMMIT)
    goal, checks = kit.verify_kit(rules_only=True)
    plan = screen.read(SCREEN / 'plan.json')
    if (digest(binary) != pilot.ENGINE_SHA or plan['inputs']['fixtures'] != checks or
            digest(build(screen.PREVIOUS)) != plan['previous'] or goal.PLY_LIMIT != 272):
        raise ValueError('Drifted frozen kit')
    files = {}
    for name, sha in PINS.items():
        if digest(SCREEN / name) != sha:
            raise ValueError('Screen drift: ' + name)
        files['seed/' + name] = (SCREEN / name).read_bytes()
    files['seed/reference.json'] = dump(probes())
    files['seed/prefixes.json'] = dump(pilot.probes(pilot.training_rows(STATE / 'corpus.sqlite3')))
    _, models = screen.prepare(SCREEN, binary, True)
    for model in models.values():
        folder = 'models/' + model.parent.name + '/'
        files[folder + 'policy.lab'] = model.read_bytes()
        report = screen.read(model.parent / 'metrics.json')
        files[folder + 'metrics.json'] = dump(dict(signature=report['signature'], counts=report['counts'],
            test=dict(positions=report['test']['positions']), weights_sha256=report['weights_sha256']))
    # Only the pinned names/digests are needed by verify_kit(rules_only=True), never the formal files.
    files[str((kit.MAIN / 'inputs.sha256').relative_to(ROOT.parent))] = (kit.MAIN / 'inputs.sha256').read_bytes()
    for name in ['engine.py', 'goal.py', 'rules.dart']:
        files['mobile/scripts/xiangqi_precise/' + name] = (kit.KIT / name).read_bytes()
    for name in ['game/hint_move_picker', 'xiangqi/online/xiangqi_com_protocol', 'xiangqi/xiangqi_move',
                 'xiangqi/xiangqi_adjudication', 'xiangqi/xiangqi_rules', 'xiangqi/xiangqi_position']:
        file = kit.MOBILE / ('lib/src/model/' + name + '.dart')
        files[str(file.relative_to(ROOT.parent))] = file.read_bytes()
    for name in ['LICENSE', 'COPYING.md']:
        files['mobile/' + name] = (kit.MOBILE / name).read_bytes()
    files['mobile/.dart_tool/package_config.json'] = packages(files)
    files[kit.LIB.name] = kit.LIB.read_bytes()
    # Include corresponding source and Linux build definitions alongside the fixed opponent.
    src = subprocess.check_output(['git', '-C', ROOT.parent / 'dart-multistockfish', 'archive', SOURCE,
        'LICENSE', 'pkgs/multistockfish_pikafish/linux', 'pkgs/multistockfish_pikafish/ios/multistockfish_pikafish/Sources'])
    with tarfile.open(fileobj=io.BytesIO(src)) as tar:
        for entry in tar:
            if entry.isfile():
                files['opponent-source/' + entry.name] = tar.extractfile(entry).read()
    files['NOTICE'] = (f'Fixed Pikafish opponent: dart-multistockfish {SOURCE}, GPLv3, source included.\n'
        'Lichess Mobile adjudication subset (GPLv3+, see mobile/COPYING.md); local Xiangqi changes.\n'
        'Human policies and diagnostic prefixes: Xiangqi.com Game Database. No formal games.\n').encode()
    print('portable packages', hashlib.sha256(files['mobile/.dart_tool/package_config.json']).hexdigest())
    print('prefixes', fingerprint(json.loads(files['seed/prefixes.json'])))
    archive(OUT / 'inputs-v1.tar.gz', files)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, mode=0o700)
    seed()
