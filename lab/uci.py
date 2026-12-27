"""Line-buffered UCI client. Never pass a remote string through as a command."""
import contextlib
from pathlib import Path
import re
import subprocess

ICCS = re.compile('[a-i][0-9][a-i][0-9]')


class Engine:
    def __init__(self, binary, net, **options):
        self.process = subprocess.Popen([str(Path(binary).resolve())], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            self.send('uci')
            self.options = {line.split(' type ')[0][12:] for line in self.until('uciok')
                            if line.startswith('option name ')}
            self.configure(Threads=1, Hash=16, EvalFile=str(Path(net).resolve()), **options)
        except BaseException:
            self.close()
            raise

    def send(self, command):
        if '\n' in command or '\r' in command:
            raise ValueError('Unexpected newline')
        print(command, file=self.process.stdin, flush=True)

    def until(self, prefix):
        for line in self.process.stdout:
            line = line.strip()
            if 'ERROR' in line or 'Unknown command' in line or 'No such option' in line:
                raise RuntimeError(line[:200])
            yield line
            if line == prefix or line.startswith(prefix + ' '):
                return
        raise RuntimeError('UCI EOF waiting for ' + prefix)

    def configure(self, **options):
        for name, value in options.items():
            if name not in self.options:
                raise ValueError('Missing UCI option ' + name)
            self.send(f'setoption name {name} value {value}')
        self.send('isready')
        return list(self.until('readyok'))

    def replay(self, moves):
        if not 0 < len(moves) <= 1024 or not all(ICCS.fullmatch(m) for m in moves):
            raise ValueError('coordinates')
        self.send('labreplay ' + ' '.join(moves))
        masks = list(self.until('labreplay'))[-1].split()[1:]
        if masks == ['invalid']:
            raise ValueError('illegal')
        if len(masks) != len(moves) or any(len(m) % 4 for m in masks):
            raise RuntimeError('Incomplete legal mask')
        return masks

    def close(self):
        p = self.process
        with contextlib.suppress(BrokenPipeError):
            if p.poll() is None:
                self.send('quit')
            p.stdin.close()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
