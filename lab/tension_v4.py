"""Tension v4: compare B, B3, and B3 with a one-way late tension switch."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

from . import collect, fixtures, mid_review, mid_v3 as mid, paired_pilot as pilot, paired_v2 as v2, screen, uci
from .continuation import persist
from .match import DEPTH, play
from .paths import NET, digest
from .screen import BASE, read
from .state import atomic_text, fingerprint

ARMS = ('B', 'B3', 'B4')
START = 96
QUIET = 24
VALUES = {'r': 1305, 'n': 720, 'c': 773}
PARTS = [f'{n:02}-{a}' for n in range(1, 33) for a in ARMS]
BATCH = 16 * len(ARMS)
CHUNK = 4 * len(ARMS)


def boards(hist):
    return {v2.root_key(hist[:n]) for n in (12, 13) if n <= len(hist)}


def candidates(rows, prior):
    # Reserve even the unplayed v3 batch. Block transpositions at both 12 and 13.
    seen = {v2.opening(r) for r in prior}
    blocked = set()
    for r in prior:
        blocked.update(boards(r['history']))
    for n, (_, raw, *_) in enumerate(rows):
        h = raw.split()[:13]
        group = collect.game_hash(h[:12])
        if n < 1000 or group in seen:
            seen.add(group)
            blocked.update(boards(h))
    colors = dict(red=[], black=[])
    for game, raw, result, part, _ in sorted(rows[1000:], key=lambda r: fingerprint([BASE.seed, 'tension-v4', r[0]])):
        if result == 'draw' or part != 'train':
            continue
        side = 'black' if result == 'red_win' else 'red'
        hist = raw.split()[:12 + int(side == 'black')]
        group = collect.game_hash(hist[:12])
        positions = boards(hist)
        if group in seen or positions & blocked:
            continue
        seen.add(group)
        blocked.update(positions)
        colors[side].append(dict(side=side, history=hist))
    return colors


def check_starts(rows, prior=()):
    mid.check_starts(rows)
    seen = {v2.opening(r) for r in prior}
    blocked = {b for r in prior for b in boards(r['history'])}
    for row in rows:
        positions = boards(row['history'])
        if v2.opening(row) in seen or positions & blocked:
            raise ValueError('Reused or transposed opening')
        blocked.update(positions)


def qualifies(ply, quiet, red, black):
    return ply >= START and quiet >= QUIET and min(red, black) > VALUES['r']


def roots(history):
    """Root states on our turns only. Reconstruct from history, not engine clocks or future PVs."""
    board = v2.initial()
    values = [sum(VALUES.values()) * 2] * 2
    majors, last, trigger = 12, 0, None
    for n, move in enumerate(history, 1):
        hit = board.get(move[2:])
        v2.advance(board, move)
        if hit:
            last = n
            if hit.lower() in VALUES:
                values[int(hit.islower())] -= VALUES[hit.lower()]
                majors -= 1
        if (len(history) - n) % 2:
            continue
        if trigger is None and qualifies(n, n - last, *values):
            trigger = n
    return dict(ply=len(history), majors=majors, last_capture=last, quiet=len(history) - last,
                red=values[0], black=values[1], trigger=trigger)


def policy_for(arm, state):
    if arm not in ARMS:
        raise ValueError('Bad v4 arm')
    p = mid.effective('B3' if arm == 'B4' else arm, state['majors'])
    return replace(p, tension=0) if arm == 'B4' and state['trigger'] is not None else p


def key(arm, policy):
    # The unchanged controls reuse the v3 key format (tension fixed to 1) in a new version.
    if arm in mid.ARMS and policy.tension == 1:
        return f'trial-{arm}-{policy.gap}'
    return f'trial-{arm}-{policy.gap}-t{policy.tension}'


def search(engine, hist, width, policy):
    engine.configure(LabTension=policy.tension, LabNearEqualCp=policy.gap)
    return dict(uci.search(engine, hist, DEPTH, width), limit_cp=policy.gap)


class Searches(pilot.Searches):
    def lookup(self, name, hist, depth, width, compute):
        line = super().lookup(name, hist, depth, width, compute)
        if self.cache.replay:
            # Distinct keys, not requests: all three arms share opponent results.
            self.read_keys.add(fingerprint([self.version + ':' + name, hist, depth, width]))
        return line

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_keys = set()

    def candidate_for(self, arm, hist, width, state, policy):
        def compute():
            if self.engine is None:
                self.engine = self.stack.enter_context(uci.Engine(self.binary, NET))
                screen.configure(self.engine, self.model, BASE)
            return search(self.engine, hist, width, policy)
        line = self.lookup(key(arm, policy), hist, DEPTH, width, compute)
        mid.validate_line(line, state['majors'], policy)
        return line


def branch(row, arm, searches, ask, goal):
    prefix = row['history']
    limits, lines, policies = [], {}, {}
    # The unchanged referee adapter reads the effective attributes after each search.
    current = SimpleNamespace(**vars(BASE))
    trigger = None

    def candidate(hist, width):
        nonlocal trigger
        state = roots(hist)
        p = policy_for(arm, state)
        current.gap, current.tension = p.gap, p.tension
        line = searches.candidate_for(arm, hist, width, state, p)
        limits.append(dict(**state, width=width, gap=p.gap, tension=p.tension))
        if width == 2:
            lines[len(hist)], policies[len(hist)] = line, p
            if arm == 'B4':
                trigger = state['trigger']
        return line

    g = play([], prefix, row['side'], searches.fixed, candidate, ask, goal, current)
    stats = g['policy']
    if (not g['turns'] or stats.get('inferences') != g['turns']
            or not g['quiet_alt'] <= stats['picked'] <= stats['eligible'] <= g['turns']
            or g['quiet_alt'] != sum(n for k, n in stats.items() if k.startswith('gap_'))):
        raise ValueError('Invalid coverage or alternative count')
    turns = mid_review.timeline(g, prefix, lambda h: lines[len(h)], policy_at=policies.__getitem__)
    obs = mid_review.describe(g, turns)
    if arm != 'B' and obs['mid_paid']:
        raise ValueError('Midgame gap exceeded')
    captures = [t['ply'] + k + 1 for t in turns for k, hit in enumerate(t['captures']) if hit]
    obs.update(trigger=trigger, length=len(g['hist']), last_capture=max(captures, default=limits[0]['last_capture']),
               last_cp=turns[-1]['cp'], last_majors=turns[-1]['majors'])
    return dict(arm=arm, opening=v2.opening(row), side=row['side'], game=g, limits=limits, observation=obs,
                violation=g['reason'] in ('perpetualCheck', 'perpetualChase'))


def compare(index, row, group, cache):
    a, b, c = (group[k] for k in ARMS)
    base = mid.compare_pair(index, row, a, b, cache)
    x, y = b['game'], c['game']
    trigger = c['observation']['trigger']
    fork = next((i for i, (u, v) in enumerate(zip(x['hist'], y['hist'])) if u != v), None)
    if fork is None:
        if x['hist'] != y['hist'] or (x['result'], x['reason']) != (y['result'], y['reason']):
            raise ValueError('Same trajectory, different outcome')
    elif trigger is None or fork < trigger or (fork - len(row['history'])) % 2:
        raise ValueError('Premature B4 or opponent divergence')

    def missing():
        raise ValueError('Missing common search')
    end = trigger if trigger is not None else len(x['hist'])
    left, right = ([q for q in record['limits'] if q['ply'] < end] for record in (b, c))
    if trigger is not None and not any(q['ply'] == trigger and q['tension'] == 0 for q in c['limits']):
        raise ValueError('Missing switch at trigger')
    if left != right:
        raise ValueError('Pre-trigger settings differ')
    for q in left:
        hist = x['hist'][:q['ply']]
        u, v = (cache.lookup(b['version'] + ':' + key(k, policy_for(k, q)), hist, DEPTH, q['width'], missing)
                for k in ('B3', 'B4'))
        mid.same_root(u, v)
    after = None if fork is None else dict(ply=fork, B3=x['hist'][fork], B4=y['hist'][fork])
    return dict(index=index, side=row['side'], control_fork=base['fork'], fork=after,
                changed_vs_B=a['game']['hist'] != y['hist'], **{k: group[k]['observation'] for k in ARMS})


def contrast(groups, control):
    rows, new_u, speed = [], [], []
    for group in groups:
        a, b = group[control]['game'], group['B4']['game']
        rows.append(dict(original=a['result'], predicted=b['result'], switch=a['hist'] != b['hist']))
        if b['result'] == 'U' and a['result'] != 'U':
            new_u.append(group['B4']['part'].split('-')[0])
        if a['result'] == b['result'] == 'W':
            speed.append(len(a['hist']) - len(b['hist']))
    return dict(**v2.compare(rows), new_u=new_u, common_wins=len(speed), plies_saved=sum(speed))


def score(groups):
    base = [g['B']['game'] for g in groups]
    stats = {}
    for k in ARMS:
        s = screen.score(base, [g[k]['game'] for g in groups])
        # screen.score has a single baseline; admission here needs both controls.
        for key in ('passed', 'extra_wins', 'new_bad'):
            del s[key]
        s['violations'] = sum(g[k]['violation'] for g in groups)
        s['mid_paid'] = sum(g[k]['observation']['mid_paid'] for g in groups)
        stats[k] = s
    tests = {k: contrast(groups, k) for k in mid.ARMS}
    trial = stats['B4']
    ahead = tests['B3']['net']
    checks = dict(beat_B=tests['B']['net'] >= 1,
                  beat_B3=ahead > 0 or (ahead == 0 and trial['counts']['U'] < stats['B3']['counts']['U']),
                  no_new_u=not any(t['new_u'] for t in tests.values()),
                  safe=not trial['counts']['L'] and not trial['violations'],
                  coverage=all(s['coverage'] for s in stats.values()),
                  style=100 * trial['quiet_alt'] >= 2 * trial['turns'] > 0)
    return dict(arms=stats, paired=tests, checks=checks, passed=all(checks.values()))


def summary(stages, comparisons, costs, version):
    totals = {}
    for arm in ARMS:
        games = [p[arm] for p in comparisons]
        leads = [g for g in games if g['established'] is not None]
        unresolved = [g for g in games if g['result'] == 'U']
        totals[arm] = dict(counts={s: sum(g['result'] == s for g in games) for s in 'WDLU'},
                           categories=dict(Counter(g['category'] for g in games)),
                           leads=len(leads), drops=sum(g['dropped'] is not None for g in leads),
                           converted=sum(g['result'] == 'W' for g in leads),
                           unresolved_endings=sum(g['ending'] is not None for g in unresolved),
                           unresolved_repeats=sum(g['repeats'] > 0 for g in unresolved),
                           **{k: sum(s['arms'][arm][k] for s in stages)
                              for k in ('quiet_alt', 'turns', 'inferences', 'violations', 'mid_paid', 'nodes')})
    tests = {}
    for k in mid.ARMS:
        rows = [dict(original=p[k]['result'], predicted=p['B4']['result'],
                     switch=p['changed_vs_B'] if k == 'B' else p['fork'] is not None) for p in comparisons]
        tests[k] = v2.compare(rows)
    return dict(version=version, batches=stages, groups=comparisons, cost=dict(costs), totals=totals,
                triggers=sum(p['B4']['trigger'] is not None for p in comparisons), paired=tests,
                candidate=len(stages) == 2 and all(s['passed'] for s in stages))


def ratio(n, d):
    return f'{n}/{d} ({100*n/d:.2f}%)' if d else '—'


def report(s):
    lines = ['# 阶段性撤掉保子偏好 v4 · 研发对照，非正式赛', '',
             '第 7 回合接管原负方。深度 17 双线对官方 14 单线。B 恒为 6 cp；B3、B4 中局 2 cp，残局 6 cp。',
             '第 49 回合起，连续 24 半回合无吃子且双方各自车马炮价值均超过一车，B4 关闭保子偏好至局末。',
             '各批独立门控。未决不计和。配对胜/非胜单侧精确符号检验只作描述，不校正序贯筛选。', '',
             '| 批次 | 组 | 胜 | 和 | 负 | 未决 | 违规 | 真人推理 | 主动次选 | 中局 3–6 cp 次选 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for i, stage in enumerate(s['batches'], 1):
        for k in ARMS:
            a = stage['arms'][k]
            c = a['counts']
            lines.append(f"| {i} | {k} | {c['W']} | {c['D']} | {c['L']} | {c['U']} | {a['violations']} | "
                         f"{ratio(a['inferences'], a['turns'])} | {ratio(a['quiet_alt'], a['turns'])} | {a['mid_paid']} |")
    for i, stage in enumerate(s['batches'], 1):
        failed = [k for k, ok in stage['checks'].items() if not ok]
        lines.extend(['', f"第 {i} 批：" + ('未通过：' + '、'.join(failed) if failed else '通过'), ''])
        for k in mid.ARMS:
            t = stage['paired'][k]
            lines.append(f"- B4 对 {k}：分叉 {t['switches']}，增胜 {t['gains']}，丢胜 {t['risks']}，"
                         f"净增 {t['net']:+d}，p={t['sign_p']:.5f}；新增未决编号：{', '.join(t['new_u']) or '无'}；"
                         f"共同获胜 {t['common_wins']} 局，合计节省 {t['plies_saved']:+d} 半回合。")
    n = len(s['groups'])
    lines.extend(['', f"触发率 {ratio(s['triggers'], n)}，触发后相对 B3 首次走法分叉率 "
                  f"{ratio(s['paired']['B3']['switches'], s['triggers'])}。",
                  '连续两次己方首选 ≥40 cp 记为建立优势，之后连续两次 ≤15 cp 记回落；兑现指建立后最终获胜。', '',
                  '| 组 | 建立优势 | 建立后回落 | 兑现 | 未决中进残局 | 未决中有盘面重复 |',
                  '|---|---|---|---|---|---|'])
    for k in ARMS:
        t = s['totals'][k]
        lines.append(f"| {k} | {ratio(t['leads'], n)} | {ratio(t['drops'], t['leads'])} | "
                     f"{ratio(t['converted'], t['leads'])} | {t['unresolved_endings']} | {t['unresolved_repeats']} |")
    lines.extend(['', '| 编号 | 接管 | B / B3 / B4 | 触发回合（着前半回合） | B3 → B4 首次分叉 |',
                  '|---|---|---|---|---|'])
    for p in s['groups']:
        f, at = p['fork'], p['B4']['trigger']
        trigger = '-' if at is None else f'{at//2+1} ({at})'
        fork = '-' if not f else f"{f['ply']}：{f['B3']} → {f['B4']}"
        lines.append(f"| {p['index']} | {p['side']} | {' / '.join(p[k]['result'] for k in ARMS)} | {trigger} | {fork} |")
    lines.extend(['', '未决明细。半回合按完整历史计；自然计数和估值取最后一次己方搜索，重复不等于违规。', '',
                  '| 编号 | 组 | 原因 | 总长 | 末次吃子 | 重复 | 自然计数 | 末次 cp |',
                  '|---|---|---|---|---|---|---|---|'])
    for p in s['groups']:
        for k in ARMS:
            g = p[k]
            if g['result'] == 'U':
                lines.append(f"| {p['index']} | {k} | {g['reason']} | {g['length']} | {g['last_capture']} | "
                             f"{g['repeats']} | {g['final_clock']} | {g['last_cp']} |")
    lines.extend(['', f"实战 CPU {s['cost']['cpu_us']/6e7:.2f} 分钟，实际搜索 {s['cost']['searches']} 次。",
                  '两批均通过，须本机独立复盘后才列为候选。' if s['candidate'] else '不晋级，保留原 B。'])
    return '\n'.join(lines) + '\n'


def progress(folder):
    done = sorted(p.stem for p in folder.glob('*-B*.json'))
    if done != PARTS[:len(done)]:
        raise ValueError('Missing or out-of-order tension-v4 game')
    if done and not all((folder / n).is_file() for n in ('plan.json', 'starts.json', 'search.sqlite3', 'running.json')):
        raise ValueError('Incomplete checkpoint')
    if (folder / 'running.json').exists():
        running = read(folder / 'running.json')
        if running['part'] not in PARTS[max(0, len(done)-1):len(done)+1]:
            raise ValueError('Checkpoint cursor drift')
    for i in (1, 2):
        batch = folder / f'batch-{i}.json'
        if batch.exists() and len(done) < i * BATCH:
            raise ValueError('Premature batch decision')
    if len(done) > BATCH and not read(folder / 'batch-1.json')['passed']:
        raise ValueError('Second batch not admitted')
    if any((folder / k).exists() for k in ('summary.json', 'report.md', 'verified.json')):
        if len(done) not in (BATCH, len(PARTS)) or read(folder / 'batch-1.json')['passed'] != (len(done) == len(PARTS)):
            raise ValueError('Inconsistent tension-v4 final size')
    return len(done)


def check_resume(folder, params):
    """Restore at any arm boundary, including one or two sealed games in a triple."""
    count = progress(folder)
    plan, binary, model, goal, rows = params
    version = fingerprint(plan)
    persist(folder / 'plan.json', plan, True)
    persist(folder / 'starts.json', rows, True)
    with ExitStack() as stack:
        searches = Searches(stack, folder, binary, model, version, True, None)
        ask = stack.enter_context(fixtures.referee())
        group, batch, misses = {}, [], 0
        for n, name in enumerate(PARTS[:count]):
            i, offset = divmod(n, len(ARMS))
            row, arm = rows[i], ARMS[offset]
            group[arm] = pilot.checkpoint(folder, name, searches, lambda: branch(row, arm, searches, ask, goal))
            misses += group[arm]['cost']['searches']
            if len(group) == len(ARMS):
                compare(i + 1, row, group, searches.cache)
                batch.append(group)
                group = {}
            if len(batch) == 16:
                decision = score(batch)
                path = folder / f'batch-{1+n//BATCH}.json'
                if path.exists() or count > n + 1:
                    persist(path, decision, True)
                if count > n + 1 and not decision['passed']:
                    raise ValueError('Second batch is locked')
                batch.clear()
        if len(group) == 2:
            mid.compare_pair(i + 1, row, group['B'], group['B3'], searches.cache)
        partial = False
        if (folder / 'running.json').exists():
            cursor = read(folder / 'running.json')
            if cursor['version'] != version:
                raise ValueError('Foreign tension-v4 cursor')
            if count < len(PARTS) and cursor['part'] == PARTS[count]:
                partial = True
                misses += cursor['cost']['searches']
        if searches.cache.db.execute('SELECT count(*) FROM moves').fetchone()[0] != misses:
            raise ValueError('Incomplete tension-v4 search cache')
        if partial:
            # Follow the unfinished arm up to the first uncached search, read-only.
            # A substituted row or a hole leaves at least one unreachable cache key.
            i, offset = divmod(count, len(ARMS))
            try:
                branch(rows[i], ARMS[offset], searches, ask, goal)
            except ValueError as exc:
                if not str(exc).startswith('Missing cached search at ply '):
                    raise
        if len(searches.read_keys) != misses:
            raise ValueError('Unreachable tension-v4 search row')


def run(folder, params, through, *, cgroup=None, replay=False):
    plan, binary, model, goal, rows = params
    check_starts(rows)
    if through not in range(0, 33, 4):
        raise ValueError('Invalid boundary')
    done = progress(folder)
    if (replay and done != through * len(ARMS)) or (not replay and through * len(ARMS) > done + CHUNK):
        raise ValueError('Missing tension-v4 checkpoints')
    if through and not (folder / 'starts.json').is_file():
        raise ValueError('Freeze all starts first')
    version = fingerprint(plan)
    for name, value in (('plan', plan), ('starts', rows)):
        persist(folder / (name + '.json'), value, replay)
    costs, stages, comparisons, batch = Counter(), [], [], []
    meter = None if replay else pilot.Meter(folder / 'running.json', version, cgroup)
    with ExitStack() as stack:
        searches = Searches(stack, folder, binary, model, version, replay, meter)
        ask = stack.enter_context(fixtures.referee())
        if through == 0 and mid.select({side: rows[i::2] for i, side in enumerate(('red', 'black'))}, ask) != rows:
            raise ValueError('Bad frozen positions')
        for i, row in enumerate(rows[:through], 1):
            if i == 17 and not stages[0]['passed']:
                raise ValueError('First batch failed; second batch locked')
            group = {}
            for arm in ARMS:
                name = f'{i:02}-{arm}'
                record = pilot.checkpoint(folder, name, searches, lambda: branch(row, arm, searches, ask, goal))
                group[arm] = record
                costs.update(record['cost'])
                print('Verified' if replay else 'Sealed', name, record['game']['result'], record['game']['reason'], flush=True)
            comparisons.append(compare(i, row, group, searches.cache))
            batch.append(group)
            if i % 16 == 0:
                decision = score(batch)
                persist(folder / f'batch-{i//16}.json', decision, replay)
                stages.append(decision)
                batch = []
        if replay and not (len(searches.read_keys) == costs['searches'] ==
                           searches.cache.db.execute('SELECT count(*) FROM moves').fetchone()[0]):
            raise ValueError('Unexpected search cache size')
        if not replay:
            searches.cache.db.execute('PRAGMA journal_mode=DELETE')
    if through == 32 or (through == 16 and not stages[0]['passed']):
        result = summary(stages, comparisons, costs, version)
        persist(folder / 'summary.json', result, replay)
        return result
    return None


def verify(folder, params, *, publish=False):
    n = progress(folder)
    if n not in (BATCH, len(PARTS)):
        raise ValueError('Not a completed diagnostic')
    result = run(folder, params, n // len(ARMS), replay=True)
    if not result:
        raise ValueError('Second batch required')
    path = folder / 'report.md'
    md = report(result)
    if publish and not path.exists():
        atomic_text(path, md)
    if path.read_text() != md:
        raise ValueError('Tension-v4 report drift')
    persist(folder / 'verified.json', dict(summary=fingerprint(result), report=digest(path)), not publish)
    print(md)
    print('Tension-v4 replay verified')
    return result


if __name__ == '__main__':
    from cloud.tension_v4 import prepare
    prepare()
