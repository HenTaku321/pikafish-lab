"""Deterministic, single-stack NNUE output-head residual; no train/test mixing."""
import math
import numpy as np

from . import value_head as head


def ordinary(sample, record, config, part):
    if part not in ('train','valid') or sample['part'] != part:
        raise ValueError('Wrong partition')
    features = record['features']
    if features is None:
        return None
    score = record['line']['pv'][0].get('cp')
    if (features['bucket'] != config['bucket'] or type(score) is not int
            or max(abs(score), abs(features['cp'])) > config['max_cp']):
        return None
    return features, score


def quantize(design, target, baseline, config):
    """Solve once in cp, round to legal integers, then cyclic exact 1D minimizers."""
    ridge = config['ridge']
    bound = config['max_step']
    if (not 0 < ridge or not 0 < bound <= 127 or len(baseline) != design.shape[1]
            or not np.isfinite(design).all() or not np.isfinite(target).all()):
        raise ValueError('Invalid ridge problem')
    lower = np.maximum(-bound, [-bound]+[-128-w for w in baseline[1:]])
    upper = np.minimum(bound, [bound]+[127-w for w in baseline[1:]])
    gram = design.T @ design + ridge*np.eye(design.shape[1])
    rhs = design.T @ target
    delta = np.clip(np.rint(np.linalg.solve(gram, rhs)), lower, upper)
    for _ in range(config['sweeps']):
        before = delta.copy()
        for j in range(len(delta)):
            best = delta[j] + (rhs[j] - gram[j] @ delta) / gram[j,j]
            delta[j] = max(lower[j], min(upper[j], round(float(best))))
        if np.array_equal(before, delta):
            break
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite residual')
    return [int(v) for v in delta]


def fit(base, training, config):
    """No validation arguments. span converts 512 raw units to the engine's local cp scale."""
    samples = []
    for sample, record in training:
        item = ordinary(sample, record, config, 'train')
        if item:
            head.validate(item[0], base)
            samples.append(item)
    if len(samples) < config['min_train']:
        raise ValueError('Insufficient ordinary training positions')
    factor = 600 / (16384 * 512)
    unit = config['bias_unit']
    design = np.array([[unit] + f['x'] for f, _ in samples], dtype=np.float64)
    design *= np.array([f['span'] * factor for f, _ in samples])[:, None]
    clip = config['target_clip']
    target = np.clip([cp - f['cp'] for f,cp in samples], -clip, clip) * config['fraction']
    b = config['bucket']
    delta = quantize(design, target, base[b], config)
    delta[0] *= unit
    output = [row.copy() for row in base]
    output[b] = [w+d for w,d in zip(base[b], delta, strict=True)]
    return output, dict(used=len(samples), delta=delta, changed=sum(d != 0 for d in delta))


def metrics(pairs):
    if not pairs:
        raise ValueError('Empty evaluation')
    errors = [actual - teacher for actual, teacher in pairs]
    return dict(n=len(pairs), mae=sum(map(abs, errors))/len(errors),
                rmse=math.sqrt(sum(d*d for d in errors)/len(errors)), bias=sum(errors)/len(errors))
