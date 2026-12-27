"""Small atomic markers; match and model state must always be outside the checkout."""
import hashlib
import json


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_text(path, data):
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(data)
    tmp.replace(path)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def freeze(path, data):
    if not path.exists():
        atomic_json(path, data)
    if json.loads(path.read_text()) != data:
        raise ValueError(f'Frozen input changed: {path.name}')
