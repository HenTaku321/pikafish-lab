"""Fetch a successful tagged diagnostic into a new, isolated directory. Never install over a run."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud.transfer import OUT, TAG, gh, unpack
from lab.paths import digest
from lab.state import atomic_json


def metadata(run):
    if not re.fullmatch(r'[1-9][0-9]{0,19}', run):
        raise ValueError('Invalid run id')
    endpoint = 'repos/{owner}/{repo}/actions/runs/' + run
    item = json.loads(gh('api', endpoint))
    if (item['conclusion'] != 'success' or item['event'] != 'push' or item['run_attempt'] != 1
            or item['path'] != '.github/workflows/diagnostic.yml' or not TAG.fullmatch(item['head_branch'])
            or not re.fullmatch('[0-9a-f]{40}', item['head_sha'])):
        raise ValueError('Expected a successful diagnostic tag run')
    assets = json.loads(gh('api', endpoint + '/artifacts'))['artifacts']
    artifact, = [a for a in assets if a['name'] == 'result' and not a['expired']]
    if (not re.fullmatch(r'sha256:[0-9a-f]{64}', artifact['digest']) or
            not 0 < artifact['size_in_bytes'] <= 128 << 20 or not isinstance(artifact['id'], int)):
        raise ValueError('Invalid artifact metadata')
    return dict(run=run, driver=item['head_sha'], tag=item['head_branch'],
                artifact=artifact['id'], sha256=artifact['digest'][7:])


def extract(folder, info):
    packed = folder / 'result.zip'
    if digest(packed) != info['sha256']:
        raise ValueError('Artifact checksum mismatch')
    if (folder / 'diagnostics').exists():
        raise FileExistsError('Existing diagnostic directory')
    path = folder / 'result.tar.gz'
    with ZipFile(packed) as archive:
        member, = archive.infolist()
        if member.filename != path.name or not 0 < member.file_size <= 128 << 20:
            raise ValueError('Unexpected result archive')
        path.write_bytes(archive.read(member))
    unpack(path, folder / 'diagnostics', info['driver'])
    atomic_json(folder / 'receipt.json', info)


def fetch(run):
    info = metadata(run)
    OUT.mkdir(mode=0o700, exist_ok=True)
    target = OUT / run
    if target.exists():
        raise FileExistsError('Already downloaded; no replacement')
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp) / 'download'
        folder.mkdir(mode=0o700)
        with (folder / 'result.zip').open('xb') as out:
            subprocess.run(['gh', 'api', 'repos/{owner}/{repo}/actions/artifacts/' +
                            str(info['artifact']) + '/zip'], check=True, stdout=out)
        extract(folder, info)
        folder.rename(target)
    print('Downloaded to cloud-v1/' + run + '; not yet verified by local replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    fetch(parser.parse_args().run)
