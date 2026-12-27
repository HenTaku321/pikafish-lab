#!/usr/bin/env python3
"""Private frozen B preset. Only forward UCI commands after checks and model loading."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'config.json').read_text())
    proof = json.loads((root / 'qualified.json').read_text())['trial']
    version = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (version != proof['version'] or not proof['passed'] or cfg['group'] != 'B'
            or cfg['options']['LabPolicyWeight'] <= 0):
        raise SystemExit('Not a qualified B configuration')
    for file, key in [('pikafish-lab', 'binary'), ('pikafish.nnue', 'net'), ('policy.lab', 'weights')]:
        with (root / file).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != cfg[key]:
                raise SystemExit('B artifact mismatch: ' + file)
    with subprocess.Popen([str(root / 'pikafish-lab')], cwd=root, text=True, bufsize=1,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def send(s):
            print(s, file=proc.stdin, flush=True)

        try:
            send('uci')
            for line in proc.stdout:
                if line.strip() == 'uciok':
                    break
            opts = dict(Threads=1, Hash=16, EvalFile=str(root / 'pikafish.nnue'), MultiPV=2,
                        LabPolicyFile=str(root / 'policy.lab'), **cfg['options'])
            for k, v in opts.items():
                send(f'setoption name {k} value {v}')
            send('isready')
            loaded = False
            for line in proc.stdout:
                if 'ERROR' in line or 'No such option' in line:
                    raise SystemExit(line)
                loaded |= line.strip() == 'info string LabPolicy ready'
                if line.strip() == 'readyok':
                    break
            else:
                raise SystemExit('B engine not ready')
            if not loaded:
                raise SystemExit('Missing B model')

            def receive():
                for line in proc.stdout:
                    if not line.startswith('option name '):
                        print(line, end='', flush=True)

            stream = threading.Thread(target=receive)
            stream.start()
            for line in sys.stdin:
                cmd = line.strip()
                if cmd.lower().startswith('setoption'):
                    print('info string Frozen B options', flush=True)
                    continue
                send(cmd)
                if cmd == 'quit':
                    break
            else:
                send('quit')
            stream.join()
            raise SystemExit(proc.wait())
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == '__main__':
    main()
