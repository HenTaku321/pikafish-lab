"""One new 32-pair diagnostic. No fitting, qualification or extra search requests."""
from collections import Counter
from contextlib import ExitStack
from math import comb

from . import collect, fixtures, paired_pilot as pilot
from .continuation import persist
from .screen import BASE, read
from .state import atomic_text, fingerprint
from .paths import digest

PAIRS, WAVES, CHECKED = 32, 4, 86
PRIOR_DRIVER = 'b4de801d39294d568df94e7d87aca812d32ecbff'
PRIOR_PLAN = '4cb51160f0886dd1b0967073f1477bb53a4e0756b71d5e11da80692e279c910b'
PRIOR_SUMMARY = '3f942a86a84589a1e52df553d59715c307ecfea4b60c2c4b1d9a3b102e72e739'
PRIOR_PROBES = '9d3e39918b8100375cc3c395a28bbc158a773c65431b63dcbc3a3e5e3e1d0dfa'
RULE = 'palace-pressure-246-v1'


def initial():
    board = {}
    for y, rank in enumerate(reversed(collect.FEN.split()[0].split('/'))):
        x = 0
        for piece in rank:
            if piece.isdigit():
                x += int(piece)
            else:
                board[chr(97 + x) + str(y)] = piece
                x += 1
    return board


def advance(board, move):
    captured = move[2:] in board
    board[move[2:]] = board.pop(move[:2])
    return captured


def position(board, ply, *, mirror=False):
    layout = tuple(sorted(board.items()))
    if mirror:
        layout = min(layout, tuple(sorted((s.translate(collect.FILES), p) for s, p in layout)))
    return ply % 2, layout


def root_key(history):
    board = initial()
    for move in history:
        advance(board, move)
    return position(board, len(history), mirror=True)


def opening(row):
    return collect.game_hash(row['history'][:12])


def probes(games):
    """One source per opening, up to four fixed rounds per source, in waves."""
    old = pilot.probes(games)[:CHECKED]
    if fingerprint(old) != PRIOR_PROBES:
        raise ValueError('Original pilot sampling drift')
    seen = {opening(r) for r in old}
    boards = {root_key(r['history']) for r in old}
    waves = [[] for _ in range(WAVES)]
    for key, result, raw in sorted(games, key=lambda g: fingerprint([BASE.seed, 'order', g[0]])):
        if result == 'draw':
            continue
        moves = raw.split()
        group = collect.game_hash(moves[:12])
        if group in seen:
            continue
        seen.add(group)
        black = result == 'red_win'
        choices = list(range(12 + int(black), min(96, len(moves)), 2))
        # Same first draw as v1; a seeded ordering without replacement for reserves.
        first = choices.pop(int(fingerprint([BASE.seed, 'ply', key]), 16) % len(choices))
        order = [first] + sorted(choices, key=lambda n: fingerprint([BASE.seed, 'v2', key, n]))
        for wave, ply in enumerate(order[:WAVES]):
            history = moves[:ply]
            board = root_key(history)
            if board in boards:
                continue
            boards.add(board)
            waves[wave].append(dict(id=key, side='black' if black else 'red', history=history))
    return [r for wave in waves for r in wave]


def features(row, pv):
    """Pre-move data only. Count forward attackers near the opposing palace centre."""
    red = row['side'] == 'red'
    board = initial()
    seen = {position(board, 0)}
    for i, move in enumerate(row['history'], 1):
        advance(board, move)
        seen.add(position(board, i))
    counts, captures, repeats = [], 0, 0
    for j, move in enumerate(pv['pv'][:6], 1):
        captures += advance(board, move)
        state = position(board, len(row['history']) + j)
        repeats += state in seen
        seen.add(state)
        if j % 2 == 0:
            near = 0
            for square, piece in board.items():
                if piece.isupper() == red and piece.lower() in 'rcnp':
                    rank = int(square[1]) if red else 9 - int(square[1])
                    near += rank >= 5 and abs(ord(square[0]) - ord('e')) + abs(rank - 8) <= 4
            counts.append(near)
    return dict(pressure=counts, captures=captures, repeats=repeats)


def predict(row):
    a, b = (features(row, pv) for pv in row['pv'])
    pv = row['original_pv']
    if len(a['pressure']) == len(b['pressure']) == 3:
        delta = sum(b['pressure']) - sum(a['pressure'])
        if delta >= 2 and not b['repeats']:
            pv = 2
        elif delta <= -2 and not a['repeats']:
            pv = 1
    return dict(pv=pv, features=[a, b])


def select(rows, ask, search):
    starts, used, skipped = [], set(), Counter()
    for n, row in enumerate(rows, 1):
        key = opening(row)
        if key in used:
            skipped['opening_already_selected'] += 1
            continue
        # Reuse v1's unchanged joint policy/referee eligibility test, one prefix at a time.
        selection = pilot.select_starts([row], ask, search)
        skipped.update(selection['skipped'])
        if not selection['starts']:
            continue
        start, = selection['starts']
        starts.append(dict(start, opening=key, prediction=predict(start), fold=1 + len(starts) % 2))
        used.add(key)
        if len(starts) == PAIRS:
            return dict(starts=starts, checked=n, skipped=dict(skipped))
    raise ValueError(f'Insufficient eligible openings: {len(starts)}/{PAIRS}; no continuations')


def compare(data):
    gains = sum(r['original'] != 'W' and r['predicted'] == 'W' for r in data)
    risks = sum(r['original'] == 'W' and r['predicted'] != 'W' for r in data)
    n = gains + risks
    return dict(pairs=len(data), switches=sum(r['switch'] for r in data),
                gains=gains, risks=risks, net=gains - risks,
                new_bad=sum(r['predicted'] in 'LU' and r['predicted'] != r['original'] for r in data),
                sign_p=sum(comb(n, i) for i in range(gains, n + 1)) / 2**n)


def observe(row, arm, cache):
    """Outcome diagnostics. The fixed engine is never queried for extra evaluations."""
    history = arm['game']['hist']
    base = len(row['history'])
    pv = row['pv'][arm['forced_pv'] - 1]
    # The first reply is from depth 14, not a prerecorded game continuation.
    reply = history[base + 1]
    expected = pv['pv'][1] if len(pv['pv']) > 1 else None
    delta = None
    if len(history) > base + 2:
        follow = cache.lookup(arm['version'] + ':trial', history[:base + 2], 17, 2, None)
        cp = follow['pv'][0].get('cp')
        if cp is not None:
            delta = cp - pv['cp']
    board, seen = initial(), set()
    cycles, endgame_at, last_capture = 0, None, 0
    for i, move in enumerate(history):
        key = position(board, i)
        if i >= base:
            cycles += key in seen
            if endgame_at is None and sum(p.lower() in 'rcn' for p in board.values()) <= 4:
                endgame_at = i
        seen.add(key)
        if advance(board, move):
            last_capture = i + 1
    return dict(reply=reply, expected=expected, delta_cp=delta, repeated_plies=cycles,
                endgame_ply=endgame_at, final_quiet=len(history) - last_capture,
                result=arm['game']['result'], reason=arm['game']['reason'])


def summarize(selection, pairs, prior, cache):
    summary = pilot.summarize(selection, pairs)
    # The original pilot's shortfall and recommendation are specific to its eight-pair budget.
    del summary['shortfall'], summary['next_step']
    chosen, played = [], []
    for r, row, pair in zip(summary['pairs'], selection['starts'], pairs, strict=True):
        pv = row['prediction']['pv']
        chosen.append(pair[pv - 1])
        played.extend(pair)
        r.update(fold=row['fold'], predicted=r[f'pv{pv}'], switch=pv != row['original_pv'],
                 predicted_pv=pv, original_pv=row['original_pv'],
                 outcomes=[observe(row, arm, cache) for arm in pair])
    data = summary['pairs']
    summary['counts']['predicted'] = {k: sum(r['predicted'] == k for r in data) for k in 'WDLU'}
    summary['combined'] = {name: {k: prior['counts'][name][k] + summary['counts'][name][k]
                                 for k in 'WDLU'} for name in ('original', 'other')}
    folds = [compare([r for r in data if r['fold'] == fold]) for fold in (1, 2)]
    test = compare(data)
    style_turns = sum(a['style_turns'] for a in chosen)
    alt = sum(a['game']['quiet_alt'] for a in chosen)
    coverage = all(a['game']['policy']['inferences'] == a['game']['turns'] for a in played)
    test.update(coverage=coverage, quiet_alt=alt, style_turns=style_turns,
                violations=sum(a['violation'] for a in chosen))
    signal = (test['sign_p'] <= 0.05 and all(f['net'] > 0 for f in folds) and not test['new_bad']
              and not summary['counts']['predicted']['L'] and not test['violations']
              and coverage and 100 * alt >= 2 * style_turns > 0)
    return dict(summary, test=test, folds=folds, signal=signal)


def report(s):
    t = s['test']
    lines = ['# 配对续弈 v2（诊断，不晋级）', '',
             f"检查 {s['checked']} 个候选（含跳过），新增 {len(s['pairs'])} 对。v1 只作历史对照。",
             f"换着分歧 {s['differences']} 对，其中胜和分歧 {s['win_draw']} 对，涉及未决 {s['unresolved_pairs']} 对。",
             f"全量改选：非胜转胜 {s['potential_wins']} 对，胜转非胜 {s['reverse_risks']} 对。",
             f"两分支合计违规 {s['violations']} 盘，违规负 {s['violation_losses']} 盘。", '',
             '| 选择 | 胜 | 和 | 负 | 未决 |', '|---|---:|---:|---:|---:|']
    for group, prefix in [('counts', '新增'), ('combined', '含 v1')]:
        for name, c in s[group].items():
            lines.append(f"| {prefix} {name} | {c['W']} | {c['D']} | {c['L']} | {c['U']} |")
    lines += ['', f"预先冻结规则：改选 {t['switches']} 次，增胜 {t['gains']}，丢胜 {t['risks']}，净增 {t['net']:+d}，新增负/未决 {t['new_bad']}。",
              f"两组净增 {[f['net'] for f in s['folds']]}，胜/非胜单侧精确符号检验 p={t['sign_p']:.5f}。U 单列，不判和。",
              f"全部回合推理覆盖完整：{t['coverage']}；预测所选分支主动次选 {t['quiet_alt']}/{t['style_turns']}（排除干预首着）。",
              ('达到预设诊断阈值，需独立复核。' if s['signal'] else '未达到预设诊断阈值，不能确认净增胜。'),
              f"选点和续弈 CPU {s['cost']['cpu_us']/6e7:.2f} 分钟，新增搜索 {s['cost']['searches']} 次。", '',
              '## 分支分析', '', '应手偏离主变化不等于失误，后续分差只作事后观察。', '']
    outcomes = [o for r in s['pairs'] for o in r['outcomes']]
    for label, group in [('应手偏离', [o for o in outcomes if o['expected'] and o['reply'] != o['expected']]),
                         ('进入残局', [o for o in outcomes if o['endgame_ply'] is not None]),
                         ('出现重复', [o for o in outcomes if o['repeated_plies']])]:
        lines.append(f"- {label}：{len(group)} 盘，" + ' / '.join(f"{k} {sum(o['result']==k for o in group)}" for k in 'WDLU'))
    lines += ['', '| 对 | 原 B → 预测 | PV1：结果 / 应手 / 分差 | PV2：结果 / 应手 / 分差 |', '|---|---|---|---|']
    for r in s['pairs']:
        cells = [f"{o['result']} / {o['reply']} / {o['delta_cp']}" for o in r['outcomes']]
        lines.append(f"| {r['index']} | {r['original_pv']} → {r['predicted_pv']} | {cells[0]} | {cells[1]} |")
    return '\n'.join(lines) + '\n'


def check_progress(folder, replay):
    parts = sorted(p.name for p in folder.glob('*-pv*.json'))
    expected = [f'{n:02}-pv{pv}.json' for n in range(1, PAIRS + 1) for pv in (1, 2)]
    locked = (folder / 'starts.json').is_file()
    final = any((folder / f).exists() for f in ('summary.json', 'verified.json', 'report.md'))
    if (parts != expected[:len(parts)] or ((final or replay) and parts != expected)
            or (parts and not locked) or (locked and len(read(folder / 'starts.json')['starts']) != PAIRS)
            or (locked and not all((folder / name).is_file() for name in ('search.sqlite3', 'plan.json')))):
        raise ValueError('Missing or out-of-order v2 checkpoints')


def run(folder, config, prior, through, *, replay=False, cgroup=None):
    plan, binary, model, goal, rows = config
    if through not in (0, 8, 16, 24, PAIRS) or (replay and through != PAIRS):
        raise ValueError('Invalid diagnostic boundary')
    check_progress(folder, replay)
    if through and not (folder / 'starts.json').is_file():
        raise ValueError('Freeze all predictions before playing')
    version = fingerprint(plan)
    persist(folder / 'plan.json', plan, replay)
    meter = None if replay else pilot.Meter(folder / 'running.json', version, cgroup)
    with ExitStack() as stack:
        searches = pilot.Searches(stack, folder, binary, model, version, replay, meter)
        ask = stack.enter_context(fixtures.referee())
        selection = pilot.checkpoint(folder, 'starts', searches, lambda: select(rows, ask, searches.candidate))
        print('Frozen:', selection['checked'], 'checked,', len(selection['starts']), 'pairs,', fingerprint(selection))
        pairs = []
        for index, row in enumerate(selection['starts'][:through], 1):
            pair = []
            for pv in (1, 2):
                part = f'{index:02}-pv{pv}'
                arm = pilot.checkpoint(folder, part, searches, lambda: pilot.branch(row, pv, searches, ask, goal))
                print('Verified' if replay else 'Sealed', part, arm['game']['result'], arm['game']['reason'], flush=True)
                pair.append(arm)
            pairs.append(pair)
        if not replay:
            searches.cache.db.execute('PRAGMA journal_mode=DELETE')
        if through != PAIRS:
            return
        searches.cache.replay = True
        summary = summarize(selection, pairs, prior, searches.cache)
    persist(folder / 'summary.json', summary, replay)
    return summary, report(summary)


def verify(folder, config, prior, *, publish=False):
    summary, markdown = run(folder, config, prior, PAIRS, replay=True)
    path = folder / 'report.md'
    if publish and not path.exists():
        atomic_text(path, markdown)
    if path.read_text() != markdown:
        raise ValueError('Changed paired v2 report')
    persist(folder / 'verified.json', dict(summary=fingerprint(summary), report=digest(path)), not publish)
    print(markdown)
    print('Paired v2 replay verified')
