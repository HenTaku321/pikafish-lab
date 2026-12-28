"""Read-only trajectory analysis for paired v2 and mid-v3. Never query a live engine."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import arena, guard, paired_v2 as v2
from .match import trace_pick
from .paths import STATE, digest
from .screen import BASE, read
from .state import atomic_text, fingerprint, freeze

PRIOR = '52217580268'
DRIVER = '64fda2e97beac3fee5e6d043945d76b5362a6e80'
ZIP = 'e27ceb43b0b045f4b3831e4f28fc399e8a8e99a3b5b341567decf6d031a7a925'
SUMMARY = '34640a04caf3c3ddb7bb0e01d20d139e2b9ac2abbeca2b25702ecf6b5f4904c3'
LABELS = dict(never='未建立', fell='优势回落', held='优势未兑现', won='获胜')


def stages(turns, result):
    """Classify by the first sustained advantage and first subsequent sustained drop."""
    high = low = 0
    established = dropped = None
    for i, t in enumerate(turns):
        cp = t['cp']
        # A mate evaluation is not a cp value or a continuation of either streak.
        high = high + 1 if cp is not None and cp >= 40 else 0
        low = low + 1 if cp is not None and cp <= 15 else 0
        if high == 2 and established is None:
            established = t['ply']
        if established is not None and low == 2 and dropped is None:
            dropped = i
    category = ('won' if result == 'W' else 'never' if established is None else
                'fell' if dropped is not None else 'held')
    # The two decisions preceding the first low score, not the reply after confirmation.
    window = turns[max(0, dropped - 3):dropped - 1] if dropped is not None else []
    return dict(category=category, established=established,
                dropped=None if dropped is None else turns[dropped]['ply'],
                before_drop=[dict(ply=t['ply'], mode=t['mode'], gap=t['gap'], move=t['move'],
                                  captures=t['captures'], reply=t['reply'], expected=t['expected'])
                             for t in window],
                mate_turns=sum(t['mate'] is not None for t in turns))


def timeline(game, prefix, lookup, *, policy_at=None):
    hist = game['hist']
    if hist[:len(prefix)] != prefix:
        raise ValueError('Changed trajectory prefix')
    choices = {p: (mode, top, move) for p, mode, top, move in game['decisions']}
    board, seen, events, turns = v2.initial(), set(), [], []
    for i, move in enumerate(hist):
        key = v2.position(board, i)
        hit = board.get(move[2:])
        events.append((key in seen, hit, sum(p.lower() in 'rcn' for p in board.values())))
        seen.add(key)
        v2.advance(board, move)
    for i in range(len(prefix), len(hist), 2):
        line = lookup(hist[:i])
        trace_pick(line, BASE if policy_at is None else policy_at(i))
        pv = line['pv']
        top = pv[0]['pv'][0]
        mode, recorded_top, actual = choices.get(i, ('pv1', top, top))
        if (actual != hist[i] or recorded_top != top or
                int(line['trace']['majors']) != events[i][2]):
            raise ValueError('Inconsistent trajectory')
        played = next((v for v in pv if v['pv'][0] == actual), None)
        gap = None
        if played and 'cp' in pv[0] and 'cp' in played:
            gap = pv[0]['cp'] - played['cp']
        expected = played['pv'][1] if played and len(played['pv']) > 1 else None
        turns.append(dict(ply=i, cp=pv[0].get('cp'), mate=pv[0].get('mate'), move=actual, mode=mode,
                          majors=events[i][2], clock=line['natural_clock']['count'],
                          repeats=sum(e[0] for e in events[i:i+2]), gap=gap,
                          captures=[e[1] for e in events[i:i+2]],
                          reply=hist[i+1] if i+1 < len(hist) else None, expected=expected))
    if len(turns) != game['turns'] or sum(t['mode'] == 'near_equal' for t in turns) != game['quiet_alt']:
        raise ValueError('Missing trajectory turn')
    return turns


def describe(game, turns):
    return dict(result=game['result'], reason=game['reason'], **stages(turns, game['result']),
                mid_paid=sum(t['majors'] > 4 and t['mode'] == 'near_equal' and 3 <= t['gap'] <= 6
                             for t in turns),
                ending=next((t['ply'] for t in turns if t['majors'] <= 4), None),
                repeats=sum(t['repeats'] for t in turns), final_clock=turns[-1]['clock'])


def review_v2(folder):
    from cloud import paired_v2 as prev
    source = prev.OUT / PRIOR
    info = read(source / 'receipt.json')
    log = (source / 'audit.log').read_text().splitlines()
    if (info != dict(run=PRIOR, driver=DRIVER, tag=prev.TAG, artifact=18023927129, sha256=ZIP)
            or 'Paired v2 replay verified' not in log or not any('Finished with result: success' in s for s in log)):
        raise ValueError('Missing verified v2 receipt')
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        prev.extract(source / 'result.zip', Path(tmp), info)
        data = Path(tmp) / 'paired-pilot-v2'
        v2.check_progress(data, True)
        if fingerprint(read(data / 'summary.json')) != SUMMARY:
            raise ValueError('Changed v2 summary')
        rows = read(data / 'starts.json')['starts']
        version = fingerprint(read(data / 'plan.json'))
        records = []
        with closing(arena.Cache(data / 'search.sqlite3', replay=True)) as cache:
            for i, row in enumerate(rows, 1):
                for pv in (1, 2):
                    arm = read(data / f'{i:02}-pv{pv}.json')
                    if (arm.pop('checksum') != fingerprint(arm) or arm['version'] != version
                            or arm['id'] != row['id'] or arm['forced_pv'] != pv):
                        raise ValueError('Wrong v2 branch')
                    game = arm['game']
                    turns = timeline(game, row['history'],
                                     lambda h: cache.lookup(version + ':trial', h, 17, 2, None))
                    records.append(dict(part=arm['part'], original=row['original_pv'] == pv,
                                        **describe(game, turns), turns=turns))
    counts = {k: dict(Counter(r['result'] for r in records if r['category'] == k)) for k in LABELS}
    result = dict(source=PRIOR, source_summary=SUMMARY, counts=counts, branches=records)
    freeze(folder / 'trajectories.json', result)
    md = ['# v2 逐局诊断（仅缓存）', '',
          '分支非独立。评分取己方深度 17 首选，半回合数为着前历史长度。连续两次 ≥40 cp 建立优势，之后连续两次 ≤15 cp 记首次回落。',
          '杀棋评分单列并中断连续计数。获胜单列；非胜按是否建立、是否回落分类。“优势未兑现”仅指建立后未观察到持续回落，不等于理论胜势。',
          '回落前列出首次低分之前至多两次己方决策及实际/预期应手。分差与偏离仅为描述，不是失误判定；首着干预不算主动次选。', '']
    md += [f"- {LABELS[k]}：" + ' / '.join(f"{s} {c.get(s,0)}" for s in 'WDLU') for k, c in counts.items()]
    md += ['', '| 分支 | 原 B | 结果 | 类别 | 建立 | 回落 | 中局主动 3–6 cp | 残局 | 重复 | 末次己方时钟 | 杀分次数 | 回落前：着法/模式/分差/吃子/实应/预期 |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in records:
        notes = '; '.join(f"{w['ply']}:{w['move']}/{w['mode']}/{w['gap']}/"
                          f"{''.join(p or '-' for p in w['captures'])}/{w['reply']}/{w['expected']}"
                          for w in r['before_drop'])
        fields = [r['part'], '是' if r['original'] else '否', r['result'], LABELS[r['category']],
                  r['established'], r['dropped'], r['mid_paid'], r['ending'], r['repeats'],
                  r['final_clock'], r['mate_turns'], notes]
        md.append('| ' + ' | '.join('-' if v is None else str(v) for v in fields) + ' |')
    report = folder / 'report.md'
    body = '\n'.join(md) + '\n'
    if not report.exists():
        atomic_text(report, body)
    if report.read_text() != body:
        raise ValueError('Review drift')
    freeze(folder / 'verified.json', dict(trajectories=fingerprint(result), report=digest(report)))
    print('Verified prior, no new searches:', len(records), counts,
          'original B with mid 3-6:', sum(r['original'] and r['mid_paid'] > 0 for r in records))


if __name__ == '__main__':
    from cloud.paired_v2 import no_reservation
    guard.verify()
    no_reservation()
    review_v2(STATE / 'cloud-v3/review-v2')
