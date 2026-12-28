"""Mid-v3: paired whole-game diagnostic only. No access to competition games."""
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import replace
import sqlite3

from . import collect, fixtures, mid_review, paired_pilot as pilot, paired_v2 as v2, screen, uci
from .continuation import persist
from .match import DEPTH, play, trace_pick
from .paths import NET, digest
from .screen import BASE, read
from .state import atomic_text, fingerprint

CORPUS = '89639f8ba4a07ff11499a681390288b7d40e5717888dd049e3cdc96605ec9238'
ARMS = ('B', 'B3')


def candidates(rows):
    # A different move order can transpose into the original sample's opening.
    seen = {collect.game_hash(r[1].split()[:12]) for r in rows[:1000]}
    boards = {v2.root_key(r[1].split()[:n]) for r in rows[:1000] for n in (12, 13)}
    colors = dict(red=[], black=[])
    for key, raw, result, part, _ in sorted(rows[1000:], key=lambda r: fingerprint([BASE.seed, 'mid-v3', r[0]])):
        if result == 'draw' or part != 'train':
            continue
        side = 'black' if result == 'red_win' else 'red'
        history = raw.split()[:12 + int(side == 'black')]
        opening = collect.game_hash(history[:12])
        board = v2.root_key(history)
        if opening in seen or board in boards:
            continue
        seen.add(opening)
        boards.add(board)
        colors[side].append(dict(history=history, side=side))
    return colors


def snapshot(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT hash,moves,result,part,source FROM games ORDER BY rowid LIMIT 1800').fetchall()
    if len(rows) != 1800 or fingerprint(rows) != CORPUS or len({r[0] for r in rows}) != 1800:
        raise ValueError('Unexpected first 1800 games')
    for key, raw, result, part, source in rows:
        hist = raw.split()
        if (source != 'Xiangqi.com' or result not in ('red_win', 'black_win', 'draw')
                or part != collect.split(key) or len(hist) < 20 or key != collect.game_hash(hist)
                or not all(uci.ICCS.fullmatch(m) for m in hist)):
            raise ValueError('Invalid game snapshot')
    return rows


def sample(path):
    return candidates(snapshot(path))


def select(colors, ask):
    ordered = []
    for side in ('red', 'black'):
        picked = []
        for row in colors[side]:
            hist = row['history']
            if any(ask(history=hist[:n])['terminal'] for n in range(1, len(hist))):
                continue
            state = ask(history=hist)
            if not state['terminal'] and not state['warned']:
                picked.append(row)
            if len(picked) == 16:
                break
        if len(picked) != 16:
            raise ValueError('Insufficient distinct live openings')
        ordered.append(picked)
    return [r for pair in zip(*ordered, strict=True) for r in pair]


def check_starts(rows):
    if (len(rows) != 32 or any(r.keys() != {'history', 'side'} or r['side'] != ('red', 'black')[i % 2]
            or len(r['history']) != 12 + i % 2 or not all(uci.ICCS.fullmatch(m) for m in r['history'])
            for i, r in enumerate(rows)) or len({v2.opening(r) for r in rows}) != 32
            or len({v2.root_key(r['history']) for r in rows}) != 32):
        raise ValueError('Bad mid-v3 starts')


def effective(arm, majors):
    if arm not in ARMS or not 0 <= majors <= 12:
        raise ValueError('Invalid arm or material')
    return replace(BASE, gap=2) if arm == 'B3' and majors > 4 else BASE


def key(arm, majors):
    return f'trial-{arm}-{effective(arm, majors).gap}'


def search(engine, hist, width, policy):
    # Set even after an arm switch, and on a forced safety expansion. No new go command.
    engine.configure(LabNearEqualCp=policy.gap)
    return dict(uci.search(engine, hist, DEPTH, width), limit_cp=policy.gap)


def validate_line(line, majors, policy):
    if (type(line.get('limit_cp')) is not int or line['limit_cp'] != policy.gap
            or int((line.get('trace') or {}).get('majors', -1)) != majors):
        raise ValueError('Wrong material or gap setting')
    trace_pick(line, policy)


def same_root(a, b):
    """Same search at identical histories; only eligibility, probability and pick may change."""
    def stable(line):
        return dict(line, limit_cp=None, pv=[{k: v for k, v in p.items() if k != 't'} for p in line['pv']])
    expected = stable(a)
    top = a['pv'][0]
    if a['trace']['eligible'] == '1' and top['cp'] - a['pv'][1]['cp'] > b['limit_cp']:
        expected.update(best=top['pv'][0], trace=dict(a['trace'], eligible='0', p2='0', pick='0'))
    if expected != stable(b):
        raise ValueError('The midgame gate was not the only difference')


class Searches(pilot.Searches):
    def candidate_for(self, arm, hist, width):
        majors = screen.material(hist)[-1]
        policy = effective(arm, majors)

        def compute():
            if self.engine is None:
                self.engine = self.stack.enter_context(uci.Engine(self.binary, NET))
                screen.configure(self.engine, self.model, BASE)
            return search(self.engine, hist, width, policy)

        line = self.lookup(key(arm, majors), hist, DEPTH, width, compute)
        validate_line(line, majors, policy)
        return line


def branch(row, arm, searches, ask, goal):
    prefix = row['history']
    limits, lines = [], {}

    def candidate(hist, width):
        line = searches.candidate_for(arm, hist, width)
        limits.append([len(hist), width, line['limit_cp']])
        if width == 2:
            lines[len(hist)] = line
        return line

    # play() uses the unchanged referee selector. candidate_for checks the tighter bound first.
    g = play([], prefix, row['side'], searches.fixed, candidate, ask, goal, BASE)
    policy = g['policy']
    if (not g['turns'] or policy.get('inferences') != g['turns']
            or not g['quiet_alt'] <= policy['picked'] <= policy['eligible'] <= g['turns']
            or g['quiet_alt'] != sum(n for k, n in policy.items() if k.startswith('gap_'))):
        raise ValueError('Inconsistent model coverage or style')
    turns = mid_review.timeline(g, prefix, lambda hist: lines[len(hist)])
    obs = mid_review.describe(g, turns)
    if arm == 'B3' and obs['mid_paid']:
        raise ValueError('Midgame gap guard bypassed')
    return dict(arm=arm, opening=v2.opening(row), side=row['side'], game=g, limits=limits,
                observation=obs, violation=g['reason'] in ('perpetualCheck', 'perpetualChase'))


def compare_pair(index, row, a, b, cache):
    x, y = a['game'], b['game']
    head = len(row['history'])
    ply = next((i for i, (u, v) in enumerate(zip(x['hist'], y['hist'])) if u != v), None)
    if ply is None:
        if x['hist'] != y['hist'] or (x['reason'], x['result']) != (y['reason'], y['result']):
            raise ValueError('Same trajectory, different termination')
    elif (ply - head) % 2 or ply < head:
        raise ValueError('Unexpected opponent or prefix divergence')
    fork = None
    material = screen.material(x['hist'])
    for i in range(head, len(x['hist']) if ply is None else ply + 1, 2):
        # A missing common root must never cause a new game search.
        def missing():
            raise ValueError('Missing shared root')
        first, second = (cache.lookup(a['version'] + ':' + key(arm, material[i]), x['hist'][:i],
                                      DEPTH, 2, missing) for arm in ARMS)
        same_root(first, second)
        if i == ply:
            top, alt = first['pv']
            gap = top['cp'] - alt['cp']
            if (material[i] <= 4 or not 3 <= gap <= 6 or y['hist'][i] != top['pv'][0]
                    or [i, 'near_equal', top['pv'][0], alt['pv'][0]] not in x['decisions']):
                raise ValueError('Unexplained first fork')
            fork = dict(ply=i, gap=gap, majors=material[i], B=x['hist'][i], B3=y['hist'][i])
    return dict(index=index, side=row['side'], fork=fork, B=a['observation'], B3=b['observation'])


def score(pairs):
    base, trial = ([p[arm]['game'] for p in pairs] for arm in ARMS)
    stats = {a: screen.score(base, games) for a, games in zip(ARMS, (base, trial))}
    test = v2.compare([dict(original=x['result'], predicted=y['result'], switch=x['hist'] != y['hist'])
                       for x, y in zip(base, trial, strict=True)])
    for arm in ARMS:
        stats[arm].pop('passed')
        stats[arm]['violations'] = sum(p[arm]['violation'] for p in pairs)
        stats[arm]['mid_paid'] = sum(p[arm]['observation']['mid_paid'] for p in pairs)
    t = stats['B3']
    new_u = sum(y['result'] == 'U' and x['result'] != 'U' for x, y in zip(base, trial))
    passed = (test['net'] >= 1 and not t['counts']['L'] and not t['violations'] and new_u == 0
              and t['coverage'] and stats['B']['coverage'] and 100 * t['quiet_alt'] >= 2 * t['turns'] > 0)
    return dict(arms=stats, paired=test, new_u=new_u, passed=passed)


def summary(stages, comparisons, costs, version):
    totals = {}
    for arm in ARMS:
        games = [p[arm] for p in comparisons]
        totals[arm] = dict(counts={s: sum(g['result'] == s for g in games) for s in 'WDLU'},
                           categories=dict(Counter(g['category'] for g in games)),
                           unresolved_endings=sum(g['result'] == 'U' and g['ending'] is not None for g in games),
                           unresolved_repeats=sum(g['result'] == 'U' and g['repeats'] > 0 for g in games),
                           **{k: sum(s['arms'][arm][k] for s in stages)
                              for k in ('quiet_alt', 'turns', 'inferences', 'violations', 'mid_paid')})
    test = v2.compare([dict(original=p['B']['result'], predicted=p['B3']['result'],
                            switch=p['fork'] is not None) for p in comparisons])
    return dict(version=version, batches=stages, pairs=comparisons, cost=dict(costs), totals=totals,
                paired=test, candidate=len(stages) == 2 and all(s['passed'] for s in stages))


def report(s):
    lines = ['# 中局次选保护 v3 · 诊断，非正式验收', '',
             '每个起点从第 7 回合原负方接手。B3 仅在车马炮合计 >4 时将真人抽样分差从 6 降至 2 cp。',
             '未决不计和。各批独立门控，配对胜/非胜单侧精确符号检验仅作描述，不校正序贯筛选。', '',
             '| 批次 | 组 | 胜 | 和 | 负 | 未决 | 违规 | 推理/着数 | 主动次选 | 中局 3–6 cp 次选 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for i, stage in enumerate(s['batches'], 1):
        for k, a in stage['arms'].items():
            c = a['counts']
            lines.append(f"| {i} | {k} | {c['W']} | {c['D']} | {c['L']} | {c['U']} | {a['violations']} | "
                         f"{a['inferences']}/{a['turns']} | {a['quiet_alt']} ({100*a['quiet_alt']/a['turns']:.2f}%) "
                         f"| {a['mid_paid']} |")
    lines.append('')
    for i, stage in enumerate(s['batches'], 1):
        t = stage['paired']
        lines.append(f"- 第 {i} 批：分叉 {t['switches']} 对，增胜 {t['gains']}，丢胜 {t['risks']}，净增 {t['net']:+d}，"
                     f"逐局新增未决 {stage['new_u']}，p={t['sign_p']:.5f}，" + ('通过。' if stage['passed'] else '未通过。'))
    lines.extend(['', '下表仅对非胜局分类。连续两次己方首选 ≥40 cp 记为建立优势，之后连续两次 ≤15 cp 记为回落。',
                  '“重复”指历史上出现过相同盘面与行棋方，不等于裁判判定的违规。', '',
                  '| 组 | 未建立 | 优势回落 | 保持但未胜 | 未决中进入残局 | 未决中有重复 |',
                  '|---|---|---|---|---|---|'])
    for arm, totals in s['totals'].items():
        cats = Counter(totals['categories'])
        lines.append(f"| {arm} | {cats['never']} | {cats['fell']} | {cats['held']} | "
                     f"{totals['unresolved_endings']} | {totals['unresolved_repeats']} |")
    t = s['paired']
    lines.extend(['', f"共 {t['pairs']} 对，净增 {t['net']:+d}，p={t['sign_p']:.5f}。"
                f"对局 CPU {s['cost']['cpu_us']/6e7:.2f} 分钟，实际搜索 {s['cost']['searches']} 次。",
                  '两批均通过，仅列为候选，等待独立验收。' if s['candidate'] else '不晋级，保留原 B。', '',
                  '| 对 | 接管 | B → B3 | 首次分叉：着前半回合、分差、走法 |',
                  '|---|---|---|---|'])
    for p in s['pairs']:
        f = p['fork']
        desc = '-' if f is None else f"{f['ply']} / {f['gap']} cp / {f['B']} → {f['B3']}"
        lines.append(f"| {p['index']} | {p['side']} | {p['B']['result']} → {p['B3']['result']} | {desc} |")
    return '\n'.join(lines) + '\n'


PARTS = [f'{n:02}-{arm}' for n in range(1, 33) for arm in ARMS]


def progress(folder):
    done = sorted(p.stem for p in folder.glob('*-B*.json'))
    if done != PARTS[:len(done)]:
        raise ValueError('Missing or out-of-order mid-v3 game')
    if done and not all((folder / n).is_file() for n in ('plan.json', 'starts.json', 'search.sqlite3', 'running.json')):
        raise ValueError('Incomplete checkpoint')
    if (folder / 'running.json').exists():
        running = read(folder / 'running.json')
        if running['part'] not in PARTS[max(0, len(done)-1):len(done)+1]:
            raise ValueError('Checkpoint cursor drift')
    for i in (1, 2):
        batch = folder / f'batch-{i}.json'
        if batch.exists() and len(done) < i * 32:
            raise ValueError('Premature batch decision')
    if len(done) > 32 and not read(folder / 'batch-1.json')['passed']:
        raise ValueError('Second batch not admitted')
    if any((folder / k).exists() for k in ('summary.json', 'report.md', 'verified.json')):
        if len(done) not in (32, 64) or read(folder / 'batch-1.json')['passed'] != (len(done) == 64):
            raise ValueError('Inconsistent mid-v3 final size')
    return len(done)


def check_resume(folder, params):
    """Recompute all sealed games including a standalone B at a half-pair boundary."""
    count = progress(folder)
    plan, binary, model, goal, rows = params
    version = fingerprint(plan)
    persist(folder / 'plan.json', plan, True)
    persist(folder / 'starts.json', rows, True)
    with ExitStack() as stack:
        searches = Searches(stack, folder, binary, model, version, True, None)
        ask = stack.enter_context(fixtures.referee())
        saved, misses = [], 0
        for n, name in enumerate(PARTS[:count]):
            row, arm = rows[n // 2], ARMS[n % 2]
            saved.append(pilot.checkpoint(folder, name, searches, lambda: branch(row, arm, searches, ask, goal)))
            misses += saved[-1]['cost']['searches']
            if n % 2:
                compare_pair(n // 2 + 1, row, saved[-2], saved[-1], searches.cache)
            if len(saved) == 32:
                decision = score([dict(B=x, B3=y) for x, y in zip(saved[::2], saved[1::2])])
                path = folder / f'batch-{1+n//32}.json'
                if path.exists() or count > n + 1:
                    persist(path, decision, True)
                if count > n + 1 and not decision['passed']:
                    raise ValueError('Second batch is locked')
                saved.clear()
        # A partially played arm has no sealed record yet. Fail closed rather than
        # restarting its missing searches outside the diagnostic budget.
        if (folder / 'running.json').exists():
            cursor = read(folder / 'running.json')
            if cursor['version'] != version:
                raise ValueError('Foreign mid-v3 cursor')
            if count < len(PARTS) and cursor['part'] == PARTS[count]:
                misses += cursor['cost']['searches']
        if searches.cache.db.execute('SELECT count(*) FROM moves').fetchone()[0] != misses:
            raise ValueError('Incomplete mid-v3 search cache')


def run(folder, params, through, *, cgroup=None, replay=False):
    plan, binary, model, goal, rows = params
    check_starts(rows)
    if through not in range(0, 33, 4):
        raise ValueError('Invalid boundary')
    done = progress(folder)
    if (replay and done != through * 2) or (not replay and through * 2 > done + 8):
        raise ValueError('Missing mid-v3 checkpoints')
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
        if through == 0 and select({side: rows[i::2] for i, side in enumerate(('red', 'black'))}, ask) != rows:
            raise ValueError('Bad frozen positions')
        for i, row in enumerate(rows[:through], 1):
            if i == 17 and not stages[0]['passed']:
                raise ValueError('First batch failed; second batch locked')
            pair = {}
            for arm in ARMS:
                name = f'{i:02}-{arm}'
                record = pilot.checkpoint(folder, name, searches, lambda: branch(row, arm, searches, ask, goal))
                pair[arm] = record
                costs.update(record['cost'])
                print('Verified' if replay else 'Sealed', name, record['game']['result'], record['game']['reason'], flush=True)
            comparisons.append(compare_pair(i, row, pair['B'], pair['B3'], searches.cache))
            batch.append(pair)
            if i % 16 == 0:
                decision = score(batch)
                persist(folder / f'batch-{i//16}.json', decision, replay)
                stages.append(decision)
                batch = []
        if not replay:
            searches.cache.db.execute('PRAGMA journal_mode=DELETE')
    if through == 32 or (through == 16 and not stages[0]['passed']):
        result = summary(stages, comparisons, costs, version)
        persist(folder / 'summary.json', result, replay)
        return result
    return None


def verify(folder, params, *, publish=False):
    n = progress(folder)
    if n not in (32, 64):
        raise ValueError('Not a completed diagnostic')
    result = run(folder, params, n // 2, replay=True)
    if not result:
        raise ValueError('Second batch required')
    path = folder / 'report.md'
    md = report(result)
    if publish and not path.exists():
        atomic_text(path, md)
    if path.read_text() != md:
        raise ValueError('Mid-v3 report drift')
    persist(folder / 'verified.json', dict(summary=fingerprint(result), report=digest(path)), not publish)
    print(md)
    print('Mid-v3 replay verified')
    return result


if __name__ == '__main__':
    from cloud.mid_v3 import prepare
    prepare()
