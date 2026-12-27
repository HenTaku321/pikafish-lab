"""Private, relocatable output. Never publish corpus or weights to GitHub."""
import json
import shutil

from . import arena, uci
from .match import trace_pick
from .paths import NET, ROOT, STATE, digest
from .state import fingerprint, freeze


def package(binary, sample, policy, root, report, screen):
    campaign = json.loads((STATE / 'campaign.json').read_text())
    proof = STATE / 'campaigns' / fingerprint(campaign['plan']) / 'qualified.json'
    record = json.loads(proof.read_text())
    model = arena.checked_model(STATE / 'models' / sample['signature'] / 'policy.lab')
    config = json.loads((root / 'config.json').read_text())
    if (policy.group != 'B' or not record['trial']['passed'] or record['trial']['version'] != root.name
            or record['sample'] != sample or fingerprint(config) != root.name
            or config['weights'] != digest(model) or config['options'] != policy.options()
            or config['binary'] != digest(binary) or config['net'] != digest(NET)):
        raise ValueError('Missing verified B proof')
    dest = STATE / 'delivery' / root.name
    tmp = dest.with_name(root.name + '.partial')
    files = {'pikafish-lab': binary, 'pikafish.nnue': NET, 'policy.lab': model,
             'qualified.json': proof, 'config.json': root / 'config.json',
             'screen.json': screen / 'summary.json', 'run-b': ROOT / 'lab' / 'run_b.py'}
    for name in ('HEAD', 'SOURCE', 'BUILD', 'Copying.txt', 'AUTHORS', 'RUN', 'SHA256SUMS'):
        files[name] = binary.parent / name
    for split, size in (('main', 100), ('holdout', 16)):
        for i in range(1, size + 1):
            name = f'{split}/{i:03}.json'
            files[name] = root / name
    if dest.is_dir():
        checks = json.loads((dest / 'checksums.json').read_text())
        if (set(checks) != set(files) | {'report.txt'} or (dest / 'report.txt').read_text() != report
                or any(digest(dest / key) != checks[key] or digest(path) != checks[key]
                       for key, path in files.items())):
            raise ValueError('Existing delivery changed')
        return
    tmp.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        (tmp / name).parent.mkdir(exist_ok=True)
        shutil.copy2(path, tmp / name)
    (tmp / 'run-b').chmod(0o700)
    (tmp / 'report.txt').write_text(report)
    freeze(tmp / 'checksums.json', {name: digest(tmp / name) for name in [*files, 'report.txt']})
    with uci.Engine(tmp / 'pikafish-lab', tmp / 'pikafish.nnue') as engine:
        if 'info string LabPolicy ready' not in engine.configure(LabPolicyFile=tmp / 'policy.lab',
                                                                **policy.options()):
            raise ValueError('Delivery weights not loaded')
        trace_pick(uci.search(engine, [], 17), policy)
    tmp.rename(dest)
    print('Private verified B delivery:', dest, flush=True)
