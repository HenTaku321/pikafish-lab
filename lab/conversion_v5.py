"""Offline advantage/conversion review. Only digest-pinned, locally replayed v3/v4 ZIPs."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from cloud import mid_v3 as archive3, tension_v4 as archive4
from cloud.paired_v2 import no_reservation
from . import conversion_report, guard, mid_review, mid_v3, paired_v2, tension_v4
from .continuation import REF_DEPTH
from .match import DEPTH
from .paths import STATE, digest
from .screen import read
from .state import atomic_text, fingerprint, freeze

LIMIT = 272
SOURCES = {
    'v3': dict(run=archive4.PRIOR, artifact=18027786087, tag=archive3.TAG,
               driver=archive4.DRIVER, sha256=archive4.ZIP),
    'v4': dict(run='52245289000', artifact=18034186718, tag=archive4.TAG,
               driver='dfa1c5d5ca4d9fad278209c75aee5f3403e2b909',
               sha256='f70c4034b1c5b0f163ca26b29fd1d3d1c4d79d19abaf2f137d1ee18a858dfe31'),
}
SUMMARIES = {'v3': archive4.SUMMARY, 'v4': 'ce46d35b5bbb3c8eb5be6d212a24e1384a8a7337325033bb137a579adcd88d8d'}


def audit(text, marker, expected):
    # A previous stopped job can share the log. Never splice two incomplete runs.
    lines = text.rsplit('Running as unit:', 1)[-1].splitlines()
    if (marker not in lines or [s for s in lines[:lines.index(marker)] if s.startswith('Verified ')] != expected
            or not any('Finished with result: success' in s for s in lines[lines.index(marker)+1:])):
        raise ValueError('Incomplete local audit')


def timeline(record, row, searches, v4):
    """Reconstruct the complete lookup sequence (including safety expansions) without a referee."""
    game, arm, prefix = record['game'], record['arm'], row['history']
    hist = game['hist']
    if not searches.cache.replay or not len(prefix) < len(hist) <= LIMIT or hist[:len(prefix)] != prefix:
        raise ValueError('Expected a sealed continuation and read-only cache')
    searches.trace = sha256()
    lines, policies, expanded = {}, {}, {}
    limits = iter(record['limits'])
    entry = next(limits, None)

    def opponent(h):
        return searches.lookup('opponent', h, REF_DEPTH, 1, None)

    for ply in range(len(prefix), len(hist), 2):
        h = hist[:ply]
        state = tension_v4.roots(h)
        policy = policies[ply] = tension_v4.policy_for(arm, state)
        name = tension_v4.key(arm, policy)
        width = 0
        while entry and (entry['ply'] if v4 else entry[0]) == ply:
            w = entry['width'] if v4 else entry[1]
            expected = dict(state, width=w, gap=policy.gap, tension=policy.tension) if v4 else [ply, w, policy.gap]
            if entry != expected or (not width and w != 2) or w <= width:
                raise ValueError('Unverified root settings')
            width = w
            line = searches.lookup(name, h, DEPTH, w, None)
            mid_v3.validate_line(line, state['majors'], policy)
            if w == 2:
                lines[ply] = line
            else:
                expanded[ply] = line
            entry = next(limits, None)
        if ply not in lines:
            raise ValueError('Missing root')
        if ply + 1 < len(hist) and opponent(hist[:ply+1])['best'] != hist[ply+1]:
            raise ValueError('Opponent reply mismatch')
    if game['end_score_cp'] is not None:
        opponent(hist)  # terminal weak-material evaluation, not another played reply
    if entry is not None or searches.trace.hexdigest() != record['trace_sha']:
        raise ValueError('Search trace mismatch')
    turns = mid_review.timeline(game, prefix, lambda h: lines[len(h)], policy_at=policies.__getitem__)
    if any(record['observation'][k] != v for k, v in mid_review.describe(game, turns).items()):
        raise ValueError('Stage mismatch')
    for t in turns:
        n = t['ply']
        pv = lines[n]['pv']
        t['top'] = pv[0]['pv'][0]
        # Root score always describes PV1. The reply must come from the *played* line.
        chosen = next((v for v in expanded.get(n, lines[n])['pv'] if v['pv'][0] == t['move']), None)
        t['expected'] = chosen['pv'][1] if chosen and len(chosen['pv']) > 1 else None
        t['deviated'] = None if None in (t['expected'], t['reply']) else t['expected'] != t['reply']
        t['played_mate'] = chosen.get('mate') if chosen else None
    return turns


def load_source(label, tmp, prior):
    info = SOURCES[label]
    v4 = label == 'v4'
    archive, arms = (archive4, tension_v4.ARMS) if v4 else (archive3, mid_v3.ARMS)
    source = archive.OUT / info['run']
    if read(source / 'receipt.json') != info:
        raise ValueError('Wrong receipt')
    folder = tmp / label
    count = archive.unpack(archive.extract(source / 'result.zip', tmp, info), folder, info['driver'])
    plan, rows, summary = (read(folder / (k + '.json')) for k in ('plan', 'starts', 'summary'))
    version = fingerprint(plan)
    if (count != 16 * len(arms) or plan['limit'] != LIMIT or summary['version'] != version
            or fingerprint(summary) != SUMMARIES[label] or read(folder / 'verified.json') !=
            dict(summary=SUMMARIES[label], report=digest(folder / 'report.md'))):
        raise ValueError('Changed diagnostic inputs')
    if v4:
        tension_v4.check_starts(rows, prior)
    else:
        mid_v3.check_starts(rows)
    games, expected = [], []
    with ExitStack() as stack:
        searches = tension_v4.Searches(stack, folder, None, None, version, True, None)
        for i, row in enumerate(rows[:16], 1):
            for arm in arms:
                part = f'{i:02}-{arm}'
                rec = read(folder / (part + '.json'))
                if (rec.pop('checksum') != fingerprint(rec) or rec['version'] != version or rec['arm'] != arm
                        or rec['part'] != part or rec['opening'] != paired_v2.opening(row) or rec['side'] != row['side']):
                    raise ValueError('Foreign or changed game')
                game = rec['game']
                expected.append(f"Verified {part} {game['result']} {game['reason']}")
                turns = timeline(rec, row, searches, v4)
                games.append(dict(stage=label, part=part, arm=arm, start=f'{label}-{i:02}', side=row['side'],
                                  path=fingerprint(game['hist']), result=game['result'], reason=game['reason'],
                                  length=len(game['hist']), turns=turns, **metrics(turns, rec['observation'])))
        size = searches.cache.db.execute('SELECT count(*) FROM moves').fetchone()[0]
        if not len(searches.read_keys) == size == summary['cost']['searches']:
            raise ValueError('Incomplete cache coverage')
    audit((source / 'audit.log').read_text(), ('Tension-v4' if v4 else 'Mid-v3') + ' replay verified', expected)
    return games, rows


def mate_budget(turn):
    # UCI positive mate N is in moves by the reporting side. Include the current turn.
    ply, distance = turn['ply'], turn['mate']
    if not 0 <= ply < LIMIT or distance is None or distance <= 0:
        raise ValueError('Expected positive mate before the limit')
    left = (LIMIT - ply + 1) // 2
    return dict(ply=ply, distance=distance, left=left, slack=left-distance,
                chose_pv1=turn['move'] == turn['top'])


def band(turns):
    last = turns[-1]
    if last['mate'] is not None:
        return 'mate+' if last['mate'] > 0 else 'mate-'
    if len(turns) >= 2 and all(t['cp'] is not None and abs(t['cp']) <= 15 for t in turns[-2:]):
        return 'level'
    if abs(last['cp']) <= 15:
        return 'unstable'
    return 'ahead' if last['cp'] > 0 else 'behind'


def metrics(turns, obs):
    lead, drop = obs['established'], obs['dropped']
    positive = [mate_budget(t) for t in turns if t['mate'] is not None and t['mate'] > 0]
    first = positive[0] if positive else None
    after = next((m for m in positive if lead is not None and m['ply'] > lead), None)
    last_capture = max((t['ply'] + i for t in turns for i, p in enumerate(t['captures'], 1) if p), default=None)
    return dict(established=lead, dropped=drop, first_mate=first,
                lead_to_mate=None if not after else (after['ply'] - lead) // 2,
                ever_fits=any(m['slack'] >= 0 for m in positive), final_band=band(turns),
                last_capture=last_capture, late_capture=last_capture is not None and last_capture > LIMIT-100,
                replies=sum(t['deviated'] is not None for t in turns),
                deviations=sum(t['deviated'] is True for t in turns))


def collect(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    games, prior = [], []
    for label in SOURCES:
        with TemporaryDirectory(dir=folder) as tmp:
            records, prior = load_source(label, Path(tmp), prior)
        games.extend(records)
        print(label, 'verified games:', len(records), 'turns:', sum(len(g['turns']) for g in records))
    return dict(sources=SOURCES, summaries=SUMMARIES, limit=LIMIT, games=games)


def review(folder):
    result = collect(folder)
    summary = conversion_report.summary(result['games'])
    markdown = conversion_report.report(result, summary)
    report = folder / 'report.md'
    seal = folder / 'verified.json'
    if seal.exists() and not all((folder / name).is_file() for name in ('trajectories.json', 'summary.json', 'report.md')):
        raise ValueError('Incomplete frozen review')
    freeze(folder / 'trajectories.json', result)
    freeze(folder / 'summary.json', summary)
    if not report.exists():
        atomic_text(report, markdown)
    if report.read_text() != markdown:
        raise ValueError('Report drift')
    freeze(seal, {name: digest(folder / name) for name in ('trajectories.json', 'summary.json', 'report.md')})
    print('Conversion-v5 review verified:', summary['turns'], 'decisions; no new searches')


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Usage: ./run conversion-review')
    guard.verify()
    no_reservation()
    review(STATE / 'cloud-v5/review-v3-v4')
