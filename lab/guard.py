"""A single user service runs every stage. Restart from durable checkpoints, not swap."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

GIB = 1 << 30


def verify():
    cg = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
    quota, period = (cg / 'cpu.max').read_text().split()
    if (quota == 'max' or int(quota) > int(period) or
            int((cg / 'memory.max').read_text()) > 1536 << 20 or
            int((cg / 'memory.high').read_text()) > GIB or
            int((cg / 'memory.swap.max').read_text()) != 0):
        raise SystemExit('Resource controls not active')
    print('CPU <= 1 core; memory high/max 1/1.5 GiB; no swap; nice', os.nice(0))
    return cg


def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) * 1024


def stop(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main(args):
    verify()
    root = Path(os.environ['LAB_STATE'])
    if args == ['check']:
        print('Available MiB:', available() >> 20, 'disk GiB:', shutil.disk_usage(root).free >> 30)
        return 0
    command = [sys.executable, '-Bu', '-m', 'lab.' + args[0], *args[1:]]
    waiting_since = None
    child = None
    try:
        while True:
            if (root / 'STOP').exists():
                print('STOP present; remove it explicitly to resume')
                return 2
            if shutil.disk_usage(root).free < 30 * GIB:
                print('Disk reserve reached. Resume manually when space is available.')
                return 75
            if child is not None and child.poll() is not None:
                return child.returncode
            if available() < (3 if waiting_since is not None else 2) * GIB:
                if child is not None:
                    stop(child)
                    child = None
                if waiting_since is None:
                    print('Memory pressure: stopped workers; waiting for 3 GiB available')
                    waiting_since = time.monotonic_ns()
            elif child is None:
                # Only time the guard's own wait, not arbitrary downtime between manual runs.
                env = None
                if args[0] == 'paired_pilot':
                    delay = 0 if waiting_since is None else (time.monotonic_ns() - waiting_since) // 1_000_000
                    env = dict(os.environ, LAB_GUARD_WAIT_MS=str(delay))
                waiting_since = None
                child = subprocess.Popen(command, start_new_session=True, env=env)
            time.sleep(5 if waiting_since is not None else 2)
    finally:
        if child is not None:
            stop(child)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
