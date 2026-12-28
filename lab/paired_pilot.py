"""Eight paired first-move interventions on frozen B training games, never a promotion."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import os
import signal
import sqlite3
import subprocess
import time

from . import arena, collect, fixtures, guard, screen, uci
from .continuation import REF_DEPTH, persist
from .match import DEPTH, free_pair, play, trial_line
from .paths import NET, ROOT, STATE, build, digest
from .screen import BASE, read
from .state import atomic_json, atomic_text, fingerprint

# The pilot driver is pinned separately from the original, already installed Actions engine.
ENGINE_COMMIT = '34a81505a04cb4eaa33ebe0bf272b349bce67859'
ENGINE_SHA = '9030f467d7e2c2064a860e89e5d0f2d2ee14e162ef3cec97a482c1d4bf6dd8c5'
MODEL = 'dcb4e4ce680472b596659d35ab60125cc2eff2372352a0dd37cb0d5dce4b263a'
# Ordered [canonical game hash, result, ICCS text] for the 804 training rows only.
TRAIN_SHA = '17400ea46db27c361cc21d0b3600be6a6476a241f9f6360f6747c304479c8ca3'
PREFIX_SHA = 'e3bf11adc9df90278a6ce25cad9b4b2864380e231fdd55e863f2fe611dab9f0a'
PROBES, PAIRS = 128, 8


def training_rows(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        # Apply the 1000-game cutoff BEFORE filtering by split, even on an expanded DB.
        rows = db.execute('''SELECT hash,result,moves,source FROM games
            WHERE rowid IN (SELECT rowid FROM games ORDER BY rowid LIMIT 1000)
            AND part='train' ORDER BY rowid''').fetchall()
    games = []
    for key, outcome, raw, source in rows:
        moves = raw.split()
        if (source != 'Xiangqi.com' or outcome not in ('red_win', 'black_win', 'draw')
                or len(moves) < 20 or not all(uci.ICCS.fullmatch(m) for m in moves)
                or key != collect.game_hash(moves) or collect.split(key) != 'train'):
            raise ValueError('Invalid training game')
        games.append([key, outcome, raw])
    if len(games) != 804 or fingerprint(games) != TRAIN_SHA:
        raise ValueError('Original B training split changed')
    return games


def probes(games):
    """One deterministic pre-move prefix per decisive game. Never pass a future move on."""
    seen, rows = set(), []
    for key, outcome, raw in sorted(games, key=lambda g: fingerprint([BASE.seed, 'order', g[0]])):
        if outcome == 'draw':
            continue
        moves = raw.split()
        black = outcome == 'red_win'
        plies = range(12 + int(black), min(96, len(moves)), 2)
        ply = plies[int(fingerprint([BASE.seed, 'ply', key]), 16) % len(plies)]
        hist = moves[:ply]
        opening = collect.game_hash(hist)
        if opening in seen:
            continue
        seen.add(opening)
        rows.append(dict(id=key, side='black' if black else 'red', history=hist))
        if len(rows) == PROBES:
            break
    return rows


def select_starts(rows, ask, search):
    starts, skipped = [], Counter()
    for row in rows[:PROBES]:
        hist = row['history']
        state = ask(history=hist)
        if (state['terminal'] or state['warned']
                or any(ask(history=hist[:i])['terminal'] for i in range(1, len(hist)))):
            skipped['not_live_or_warned'] += 1
            continue
        line, info, picked = trial_line(hist, search, ask, BASE, 2)
        if not free_pair(line, info):
            skipped['policy_or_referee'] += 1
            continue
        moves = [v['pv'][0] for v in line['pv']]
        if any(ask(history=hist + [move])['terminal'] for move in moves):
            skipped['terminal_move'] += 1
            continue
        a, b = line['pv']
        starts.append(dict(row, pv=line['pv'], gap_cp=a['cp'] - b['cp'], trace=line['trace'],
                           original_pv=1 + int(picked), original_move=line['best'], root=fingerprint(line)))
        if len(starts) == PAIRS:
            break
    return dict(checked=len(starts) + skipped.total(), skipped=dict(skipped), starts=starts)


def ready(state):
    if (state / 'holdout-lock.json').exists() or any((state / 'arena/B').glob('*/blind.json')):
        raise ValueError('No new experiments after blind reservation')
    prior = state / 'diagnostics/practical-v1'
    verdict = prior / 'verdict.json'
    if (not (prior / 'verified.json').is_file() or not verdict.is_file()
            or read(verdict)['verdict'] not in ('screen_failed', 'main_failed')):
        raise ValueError('Wait for practical-v1 screening and promotion to finish')


def inputs(commit, *, frozen_prefixes=None):
    if (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != commit
            or subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()):
        raise ValueError('Require clean, pinned pilot checkout')
    binary = build(ENGINE_COMMIT)
    model = arena.checked_model(STATE / 'models' / MODEL / 'policy.lab')
    if (digest(binary) != ENGINE_SHA or digest(model) != screen.ORIGINAL or model.parent.name != MODEL
            or read(model.parent / 'metrics.json')['counts'] != dict(train=804, valid=107, test=89)):
        raise ValueError('Original B engine or weights changed')
    goal, kit = fixtures.verify_kit(rules_only=True)
    if frozen_prefixes is not None and fingerprint(frozen_prefixes) != PREFIX_SHA:
        raise ValueError('Not the original frozen training prefixes')
    rows = probes(training_rows(STATE / 'corpus.sqlite3')) if frozen_prefixes is None else frozen_prefixes
    plan = dict(driver=commit, inputs=arena.provenance(binary, kit), weights=screen.ORIGINAL,
                model=MODEL, train=TRAIN_SHA, options=BASE.options(), probes=fingerprint(rows),
                max_probes=PROBES, max_pairs=PAIRS, rounds=[7, 48], limit=goal.PLY_LIMIT)
    return plan, binary, model, goal, rows


class Meter:
    """Live costs only. Checkpoint across guard restarts; never time an audit as a new game."""
    def __init__(self, path, version, cgroup):
        self.path, self.version, self.cgroup = path, version, cgroup
        self.wait_ms = int(os.environ.get('LAB_GUARD_WAIT_MS', '0'))
        self.cost = None

    def clock(self):
        # Includes both engines and the Dart referee, unlike process_time().
        usage = dict(line.split() for line in (self.cgroup / 'cpu.stat').read_text().splitlines())
        return time.monotonic_ns() // 1000, int(usage['usage_usec'])

    def begin(self, part):
        self.part = part
        self.cost = Counter(searches=0, cache_hits=0, trial_ms=0, opponent_ms=0, restarts=0)
        if self.path.is_file():
            old = read(self.path)
            if old['version'] != self.version:
                raise ValueError('Foreign pilot progress')
            if old['part'] == part:
                self.cost.update(old['cost'])
                self.cost['restarts'] += 1
        self.cost['pause_ms'] += self.wait_ms
        self.wait_ms = 0
        self.previous = self.clock()
        self.save()

    def save(self):
        now = self.clock()
        self.cost['active_us'] += now[0] - self.previous[0]
        self.cost['cpu_us'] += now[1] - self.previous[1]
        self.previous = now
        atomic_json(self.path, dict(version=self.version, part=self.part, cost=self.cost))


class Searches:
    def __init__(self, stack, folder, binary, model, version, replay, meter):
        self.stack, self.binary, self.model = stack, binary, model
        self.version, self.meter = version, meter
        self.cache = stack.enter_context(closing(arena.Cache(folder / 'search.sqlite3', replay)))
        self.engine = self.ref = None
        self.trace = sha256()

    def lookup(self, name, hist, depth, width, compute):
        hit = True

        def miss():
            nonlocal hit
            hit = False
            return compute()

        line = self.cache.lookup(self.version + ':' + name, hist, depth, width, miss)
        self.trace.update(fingerprint([name, hist, line]).encode())
        if self.meter is not None and not self.cache.replay:
            cost = self.meter.cost
            if hit:
                cost['cache_hits'] += 1
            else:
                cost['searches'] += 1
                cost[name + '_ms'] += max(pv['t'] for pv in line['pv'])
                self.meter.save()
        return line

    def candidate(self, hist, width):
        def compute():
            if self.engine is None:
                self.engine = self.stack.enter_context(uci.Engine(self.binary, NET))
                screen.configure(self.engine, self.model, BASE)
            return uci.search(self.engine, hist, DEPTH, width)
        return self.lookup('trial', hist, DEPTH, width, compute)

    def fixed(self, hist, width):
        def compute():
            if self.ref is None:
                self.ref = self.stack.enter_context(fixtures.opponent())
            return self.ref([hist, width])
        return self.lookup('opponent', hist, REF_DEPTH, width, compute)


def branch(row, pv, searches, ask, goal):
    prefix = row['history']

    def candidate(hist, width):
        line = searches.candidate(hist, width)
        if hist == prefix and fingerprint(line) != row['root']:
            raise ValueError('Frozen paired root changed')
        return line

    game = play([], prefix, row['side'], searches.fixed, candidate, ask, goal, BASE, first_pv=pv)
    policy = game['policy']
    if (game['hist'][len(prefix)] != row['pv'][pv - 1]['pv'][0]
            or game['decisions'][0][1] != f'paired_pv{pv}'
            or policy.get('inferences') != game['turns']
            or not game['quiet_alt'] <= policy['picked'] <= policy['eligible'] <= game['turns']
            or game['quiet_alt'] != sum(n for k, n in policy.items() if k.startswith('gap_'))):
        raise ValueError('Invalid intervention or policy accounting')
    return dict(id=row['id'], root=row['root'], forced_pv=pv, game=game,
                plies=len(game['hist']) - len(prefix), style_turns=game['turns'] - 1,
                violation=game['reason'] in ('perpetualCheck', 'perpetualChase'))


def checkpoint(folder, part, searches, compute):
    """Recompute sealed parts only from cache, including when resuming an interrupted pair."""
    path = folder / (part + '.json')
    replay = searches.cache.replay
    existing = replay or path.is_file()
    searches.trace = sha256()
    if existing:
        saved = read(path)
        if saved['version'] != searches.version or saved['part'] != part:
            raise ValueError('Foreign paired checkpoint')
        cost = saved['cost']
        searches.cache.replay = True
        try:
            result = compute()
        finally:
            searches.cache.replay = replay
    else:
        searches.meter.begin(part)
        try:
            result = compute()
        finally:
            searches.meter.save()
        cost = dict(searches.meter.cost)
    record = dict(result, version=searches.version, part=part, trace_sha=searches.trace.hexdigest(), cost=cost)
    persist(path, dict(record, checksum=fingerprint(record)), existing)
    return record


def summarize(selection, pairs):
    starts = selection['starts']
    counts = {k: dict.fromkeys('WDLU', 0) for k in ('pv1', 'pv2', 'original', 'other')}
    totals = Counter(selection['cost'])
    data = []
    for index, (row, pair) in enumerate(zip(starts, pairs, strict=True), 1):
        a, b = (arm['game']['result'] for arm in pair)
        x, y = (a, b) if row['original_pv'] == 1 else (b, a)
        for name, result in zip(counts, (a, b, x, y), strict=True):
            counts[name][result] += 1
        cost = Counter(pair[0]['cost'])
        cost.update(pair[1]['cost'])
        totals.update(cost)
        data.append(dict(index=index, original=x, other=y, pv1=a, pv2=b, cost=dict(cost),
                         violations=sum(arm['violation'] for arm in pair),
                         violation_losses=sum(arm['violation'] and arm['game']['result'] == 'L' for arm in pair)))
    wd = sum({p['original'], p['other']} == {'W', 'D'} for p in data)
    unsafe = counts['pv1']['L'] or counts['pv2']['L'] or any(p['violations'] for p in data)
    return dict(version=selection['version'], checked=selection['checked'], skipped=selection['skipped'],
                pairs=data, shortfall=PAIRS - len(data), counts=counts, cost=dict(totals),
                selection_cost=selection['cost'], differences=sum(p['original'] != p['other'] for p in data),
                potential_wins=sum(p['original'] != 'W' and p['other'] == 'W' for p in data),
                reverse_risks=sum(p['original'] == 'W' and p['other'] != 'W' for p in data),
                win_draw=wd, unresolved_pairs=sum('U' in (p['original'], p['other']) for p in data),
                violations=sum(p['violations'] for p in data), violation_losses=sum(p['violation_losses'] for p in data),
                next_step='safety_review' if unsafe else 'discuss_sampling' if wd else 'inconclusive')


def report(summary, starts, pairs):
    def cost(c):
        return (f"CPU {c['cpu_us']/1e6:.2f} s，运行 {c['active_us']/1e6:.2f} s，暂停 {c['pause_ms']/1000:.2f} s，"
                f"新搜索 {c['searches']} 次（己方 {c['trial_ms']} / 对手 {c['opponent_ms']} ms），命中 {c['cache_hits']} 次")

    def outcome(arm):
        g = arm['game']
        return (f"{g['result']} / {g['reason']} / {arm['plies']}，"
                f"后续主动次选 {g['quiet_alt']}/{arm['style_turns']}")

    advice = {'safety_review': '出现负棋或违规，先复核安全性。',
              'discuss_sampling': '存在胜和分歧，可讨论扩大采样。',
              'inconclusive': '没有观察到胜和分歧，证据不足。'}
    n = len(starts)
    lines = ['# 配对续弈 v1（仅诊断）', '',
             f"检查 {summary['checked']}/{PROBES} 个起点，入选 {n}/{PAIRS} 对，续弈 {2*n} 盘。",
             f"结果分歧 {summary['differences']} 对，潜在增胜 {summary['potential_wins']} 对，反向风险 {summary['reverse_risks']} 对。",
             f"胜和分歧 {summary['win_draw']} 对，涉及未决 {summary['unresolved_pairs']} 对，违规 {summary['violations']} 盘（己方违规负 {summary['violation_losses']}）。",
             '潜在增胜 / 反向风险以原 B 实际选择为基准，分别指非胜换胜 / 胜换非胜。W 胜、D 和、L 负、U 未决；U 不当作和棋。', '',
             advice[summary['next_step']] + ' 缓存复盘只验证记录一致性，不证明棋力提升。不自动扩样、训练或晋级。', '',
             '| 选择 | 胜 | 和 | 负 | 未决 |', '|---|---:|---:|---:|---:|']
    for name, label in [('pv1', 'PV1'), ('pv2', 'PV2'), ('original', '原 B'), ('other', '另选')]:
        totals = summary['counts'][name]
        lines.append(f"| {label} | {totals['W']} | {totals['D']} | {totals['L']} | {totals['U']} |")
    lines += ['', '## 计算成本', '', '选点：' + cost(summary['selection_cost']), '',
              '合计：' + cost(summary['cost']), '']
    if n:
        lines.extend([f"含选点摊销平均每对 CPU {summary['cost']['cpu_us']/1e6/n:.2f} s。", ''])
    lines.extend(['## 各对结果（赛果 / 原因 / 新增半回合）', ''])
    for row, pair, detail in zip(starts, pairs, summary['pairs'], strict=True):
        trace = row['trace']
        a, b = row['pv']
        lines += [f"### {detail['index']:02} · 第 {len(row['history'])//2 + 1} 回合 · {row['side']}", '',
                  f"- PV1 {a['pv'][0]}（{a['cp']} cp）：{outcome(pair[0])}",
                  f"- PV2 {b['pv'][0]}（{b['cp']} cp）：{outcome(pair[1])}",
                  f"- 分差 {row['gap_cp']} cp，真人 logits {trace['a']} / {trace['b']}，抽样 P(PV2)={trace['p2']}，原 B 选 PV{row['original_pv']}。",
                  '- ' + cost(detail['cost']), '']
    return '\n'.join(lines)


def check_progress(folder, replay):
    # Do not reselect roots or refill a hole after seeing a later branch's outcome.
    results = sorted(p.name for p in folder.glob('??-pv?.json'))
    selection = folder / 'starts.json'
    summary = (folder / 'summary.json').exists()
    if not summary and (replay or (folder / 'verified.json').exists() or (folder / 'report.md').exists()):
        raise ValueError('Missing paired summary; cannot replay')
    if not selection.is_file():
        if results or summary:
            raise ValueError('Missing frozen starts')
        return
    n = len(read(selection)['starts'])
    expected = [f'{i:02}-pv{pv}.json' for i in range(1, n + 1) for pv in (1, 2)]
    if (n > PAIRS or results != expected[:len(results)] or (summary and results != expected)
            or not (folder / 'plan.json').is_file() or not (folder / 'search.sqlite3').is_file()):
        raise ValueError('Incomplete or non-contiguous pilot checkpoints')


def run(folder, config, replay, cgroup=None):
    plan, binary, model, goal, rows = config
    version = fingerprint(plan)
    check_progress(folder, replay)
    persist(folder / 'plan.json', plan, replay)
    meter = None if replay else Meter(folder / 'running.json', version, cgroup)
    with ExitStack() as stack:
        searches = Searches(stack, folder, binary, model, version, replay, meter)
        ask = stack.enter_context(fixtures.referee())
        selection = checkpoint(folder, 'starts', searches, lambda: select_starts(rows, ask, searches.candidate))
        starts = selection['starts']
        print('Pilot: checked', selection['checked'], 'selected', len(starts), '/', PAIRS, flush=True)
        pairs = []
        for index, row in enumerate(starts, 1):
            pair = []
            for pv in (1, 2):
                part = f'{index:02}-pv{pv}'
                saved = checkpoint(folder, part, searches, lambda: branch(row, pv, searches, ask, goal))
                pair.append(saved)
                print('Pilot', part, saved['game']['result'], saved['game']['reason'], flush=True)
            pairs.append(pair)
        if not replay:
            # Leave no WAL sidecars for a later read-only cache audit.
            searches.cache.db.execute('PRAGMA journal_mode=DELETE')
    summary = summarize(selection, pairs)
    persist(folder / 'summary.json', summary, replay)
    return summary, report(summary, starts, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['v1'])
    parser.add_argument('--expect-commit', required=True)
    parser.add_argument('--replay', action='store_true', help='verify the frozen pilot without new searches')
    args = parser.parse_args()
    cgroup = guard.verify()
    folder = STATE.resolve() / 'diagnostics/paired-pilot-v1'
    if folder != folder.resolve():
        parser.error('Linked diagnostic directory')
    if not args.replay:
        ready(STATE)
    config = inputs(args.expect_commit)
    if not args.replay and not (folder / 'summary.json').exists():
        folder.mkdir(parents=True, exist_ok=True)

        def interrupted(sig, frame):
            raise SystemExit(128 + sig)

        signal.signal(signal.SIGTERM, interrupted)
        run(folder, config, False, cgroup)
    summary, markdown = run(folder, config, True)
    output = folder / 'report.md'
    if not args.replay and not output.exists():
        atomic_text(output, markdown)
    if output.read_text() != markdown:
        raise ValueError('Pilot report mismatch')
    persist(folder / 'verified.json', dict(summary=fingerprint(summary), report=digest(output)), args.replay)
    print(markdown, flush=True)


if __name__ == '__main__':
    main()
