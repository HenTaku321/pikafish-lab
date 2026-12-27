"""Process boundary for the original 448 MiB address-space-limited opponent."""
from contextlib import redirect_stdout
import importlib.util
import json
from pathlib import Path
import sys

from .paths import digest
from .uci import ICCS


def serve(path, expected):
    if digest(path) != expected:
        raise RuntimeError('Opponent adapter changed')
    spec = importlib.util.spec_from_file_location('precise_engine', path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    with redirect_stdout(sys.stderr):
        engine.start()
    try:
        for raw in sys.stdin:
            history, width = json.loads(raw)
            if width not in (1, 2) or not all(ICCS.fullmatch(m) for m in history):
                raise ValueError('Invalid fixed-engine request')
            line = engine.search(history, 14, width)
            line.pop('prev', None)
            print(json.dumps(line, separators=(',', ':')), flush=True)
    finally:
        engine.send('quit')
        engine.thread.join(2)


if __name__ == '__main__':
    serve(Path(sys.argv[1]), sys.argv[2])
