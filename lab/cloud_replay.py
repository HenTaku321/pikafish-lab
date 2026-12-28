"""Recreate screen selection from the original corpus and audit both caches without searches."""
from pathlib import Path
import re
import subprocess
import sys


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


def audit_screen(folder):
    # Invoked as a separate process to import the original, unmodified screen adapter.
    sys.path.insert(0, str(Path.cwd()))
    from lab import guard, screen
    from lab.paths import build
    from lab.state import fingerprint
    guard.verify()
    result = screen.run(folder, build(), replay=True)
    if screen.read(folder / 'verified.json') != dict(summary=fingerprint(result)):
        raise ValueError('Unverified screen')
    print('Local screen replay verified. Ranking:', result['ranking'])


def replay(run):
    from cloud.fetch import extract
    from cloud.pack import PINS
    from cloud.runner import BASE, PACKAGES
    from cloud.transfer import TAG, OUT, SCREEN
    from lab import guard, paired_pilot as pilot
    from lab.paths import ROOT, digest
    from lab.screen import read
    from lab.state import fingerprint
    from tempfile import TemporaryDirectory
    from shutil import copyfile

    guard.verify()
    if not re.fullmatch(r'[1-9][0-9]{0,19}', run):
        raise ValueError('Invalid run id')
    frozen = ROOT.parent / 'pikafish-lab'
    directory = OUT / run
    info = read(directory / 'receipt.json')
    tag = TAG.fullmatch(info['tag'])
    if (info['run'] != run or not tag or not re.fullmatch('[a-f0-9]{40}', info['driver'])
            or git(frozen, 'rev-parse', 'HEAD') != BASE or git(frozen, 'status', '--porcelain')
            or git(ROOT, 'status', '--porcelain')):
        raise ValueError('Require pinned clean checkouts and receipt')
    head = git(ROOT, 'rev-parse', 'HEAD')
    subprocess.run(['git', 'diff', '--exit-code', '--quiet', info['driver'], head, '--', 'lab',
                    ':(exclude)lab/cloud_replay.py', ':(exclude)lab/paired_v2.py',
                    'cloud/runner.py'], cwd=ROOT, check=True)
    # Check both the original artifact and the independently stored extracted records.
    with TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        copyfile(directory / 'result.zip', tmp / 'result.zip')
        extract(tmp, info)

        def inventory(root):
            return {p.relative_to(root): digest(p) for p in root.rglob('*') if p.is_file()}
        if inventory(tmp / 'diagnostics') != inventory(directory / 'diagnostics'):
            raise ValueError('Extracted records changed')
    root = directory / 'diagnostics'
    folder = root / 'practical-v1'
    if any(digest(SCREEN / name) != sha or read(SCREEN / name) != read(folder / name)
           for name, sha in PINS.items()):
        raise ValueError('Different frozen inputs')
    for game in SCREEN.glob('?-?-??.json'):
        if read(game) != read(folder / game.name):
            raise ValueError('Changed local game: ' + game.name)
    if tag[1] == 'screen':
        _, preflight, _, checksum = tag.groups()
        if digest(OUT / f'handoff-{preflight}.tar.gz') != checksum:
            raise ValueError('Not the local handoff')
    plan = read(folder / 'plan.json')
    version = fingerprint([plan, read(folder / 'samples.json')])
    expected = dict(plan['inputs'], fixtures=dict(plan['inputs']['fixtures'], packages=PACKAGES))
    if read(root / 'transport.json') != dict(driver=info['driver'], actual=expected, source_version=version,
            source_packages=plan['inputs']['fixtures']['packages'], starts=PINS['starts.json']):
        raise ValueError('Unexpected transport provenance')
    subprocess.run([sys.executable, '-Bu', str(Path(__file__).resolve()), '--screen', str(folder)],
                   cwd=frozen, check=True)
    if read(folder / 'summary.json')['ranking']:
        if (root / 'paired-pilot-v1').exists():
            raise ValueError('Unexpected pilot before local qualification')
        print('Local qualification required; not started')
        return
    if read(folder / 'verdict.json') != dict(verdict='screen_failed', ranking=[]):
        raise ValueError('Unexpected screening verdict')
    # Rebuild probes from the 804 original training rows. Only the known package mapping differs.
    local, *rest = pilot.inputs(head)
    portable = dict(local, driver=info['driver'], inputs=dict(local['inputs'],
                    fixtures=dict(local['inputs']['fixtures'], packages=PACKAGES)))
    pilot_dir = root / 'paired-pilot-v1'
    result, markdown = pilot.run(pilot_dir, (portable, *rest), True)
    report = pilot_dir / 'report.md'
    if (report.read_text() != markdown or read(pilot_dir / 'verified.json') !=
            dict(summary=fingerprint(result), report=digest(report))):
        raise ValueError('Pilot verification failed')
    print('Local paired replay verified')
    print(markdown)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--screen' and not __package__:
        audit_screen(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--paired-v2' and __package__:
        from cloud.paired_v2 import replay as replay_v2
        replay_v2(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == '--mid-v3' and __package__:
        from cloud.mid_v3 import replay as replay_v3
        replay_v3(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == '--tension-v4' and __package__:
        from cloud.tension_v4 import replay as replay_v4
        replay_v4(sys.argv[2])
    elif len(sys.argv) == 2:
        replay(sys.argv[1])
    else:
        raise SystemExit('Usage: ./run cloud-replay [--paired-v2|--mid-v3|--tension-v4] RUN_ID')
