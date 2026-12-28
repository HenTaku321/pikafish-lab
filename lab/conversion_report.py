"""Descriptive statistics for the two frozen diagnostics. No candidate games are simulated."""
from collections import Counter, defaultdict
from statistics import median


def first_window(turns):
    """First possible change only: the observed path is counterfactual after that point."""
    level = high = 0
    for t in turns:
        if t['majors'] > 4 and level >= 2:
            return t['ply']
        cp = t['cp']  # not known until after the decision above
        level = level + 1 if cp is not None and abs(cp) <= 15 else 0
        high = high + 1 if cp is not None and cp >= 40 else 0
        if high == 2:
            break  # permanent return to the baseline after establishing a lead
    return None


def before_ply(g, event):
    """Reply just before the FIRST qualifying root, not the second (confirmation)."""
    at = g[event]
    if at is None:
        return None
    return at['ply'] - 2 if event == 'first_mate' else at - 4


def replies(games, event=None):
    total = compared = off = 0
    distinct = {}
    for g in games:
        at = before_ply(g, event) if event else None
        total += int(at is not None) if event else len(g['turns'])
        history = []
        for t in g['turns']:
            history.extend((t['move'], t['reply']))
            if (event and t['ply'] != at) or t['deviated'] is None:
                continue
            compared += 1
            off += t['deviated']
            # Shared control prefixes count once when history, forecast and reply agree.
            distinct[g['start'], tuple(history), t['expected']] = t['deviated']
    return dict(total=total, compared=compared, off=off, distinct=len(distinct), distinct_off=sum(distinct.values()))


def counts(games):
    leads = [g for g in games if g['established'] is not None]
    drops = [g for g in games if g['dropped'] is not None]
    mates = [g for g in games if g['first_mate']]
    wins = [g for g in games if g['result'] == 'W']
    intervals = [g['lead_to_mate'] for g in wins if g['lead_to_mate'] is not None]
    return dict(n=len(games), outcomes=dict(Counter(g['result'] for g in games)),
                leads=len(leads), converted=sum(g['result'] == 'W' for g in leads),
                drops=len(drops), drop_u=sum(g['result'] == 'U' for g in drops),
                mates=len(mates), late=sum(g['first_mate']['slack'] < 0 for g in mates),
                win_median=median(intervals) if intervals else None)


def summary(games):
    groups, starts = defaultdict(list), defaultdict(list)
    for g in games:
        groups[g['stage'] + '/' + g['arm']].append(g)
        starts[g['start']].append(g)
    base = [g for g in games if g['arm'] == 'B']
    windows = {g['start']: first_window(g['turns']) for g in base}
    exposed = [g for g in base if windows[g['start']] is not None]
    unresolved = [g for g in games if g['result'] == 'U']
    stages = {'从未建立': [], '建立后回落': [], '建立且未持续回落': []}
    for g in unresolved:
        stage = '从未建立' if g['established'] is None else '建立后回落' if g['dropped'] is not None else '建立且未持续回落'
        stages[stage].append(g['final_band'])
    wins = [g for g in games if g['result'] == 'W' and g['first_mate']]
    return dict(total=counts(games), groups={k: counts(v) for k, v in groups.items()},
                turns=sum(len(g['turns']) for g in games), paths=len({g['path'] for g in games}),
                starts=len(starts), no_lead_starts=sum(all(g['established'] is None for g in v)
                                                      for v in starts.values()),
                won_starts=sum(any(g['result'] == 'W' for g in v) for v in starts.values()),
                no_lead=dict(Counter(g['result'] for g in games if g['established'] is None)),
                win_min_slack=min((g['first_mate']['slack'] for g in wins), default=None),
                u_bands=dict(Counter(g['final_band'] for g in unresolved)),
                u_stages={k: dict(Counter(v)) for k, v in stages.items()},
                u_late_capture=sum(g['late_capture'] for g in unresolved),
                u_no_fit=[g['stage']+'-'+g['part'] for g in unresolved if g['first_mate'] and not g['ever_fits']],
                replies={k: replies(games, k) for k in ('established', 'dropped', 'first_mate')},
                all_replies=replies(games), by_result={r: replies([g for g in games if g['result'] == r])
                                                       for r in ('W', 'D', 'U')},
                baseline=counts(base), exposed=counts(exposed), first_windows=windows)


def show(x):
    return '—' if x is None else str(x)


def row(*values):
    return '| ' + ' | '.join(map(show, values)) + ' |'


def report(data, s):
    n, u = s['total'], s['u_bands']
    base, hit = s['baseline'], s['exposed']
    lines = ['# Pikafish Lab v5：优势在哪里消失？', '',
             '**下一步优先检验如何从中局均势取得优势。** 旧记录只做诊断，不计入新实验。', '',
             f"- {s['starts']} 个不同起点中，{s['no_lead_starts']} 个在所有参赛版本下都没建立持续优势，"
             f"{s['won_starts']} 个至少有一个版本获胜。{n['n']} 盘中只有 {s['paths']} 条不同完整走法，不能当成独立样本。",
             f"- 未建立持续优势的 {n['n']-n['leads']} 盘：{s['no_lead'].get('D',0)} 和、{s['no_lead'].get('U',0)} 未决。"
             f"建立优势的 {n['leads']} 盘有 {n['converted']} 胜；发生回落的 {n['drops']} 盘中 {n['drop_u']} 盘未决。",
             f"- {n['mates']} 盘的首选线曾预报己方可以杀棋。胜局首次出现该评分时至少有 {s['win_min_slack']} 手余量。"
             f"曾预报杀棋、但每次都超出剩余步数的未决：{', '.join(s['u_no_fit']) or '无'}。", '',
             '## 1. 逐组结果', '',
             '连续两次己方首选 ≥40 cp 记建立；其后连续两次 ≤15 cp 记第一次回落。杀棋分单列，中断两个连续计数。',
             '“兑现”指建立后实战获胜，包括先回落再赢。中位间隔只统计建立后出现己方杀棋评分的胜局，单位为己方手。', '',
             '| 组 | 胜/和/负/未决 | 建立 | 回落 | 兑现 | 出现杀棋 | 首次超预算 | 建立→杀棋中位间隔 |',
             '|---|---|---|---|---|---|---|---|']
    for label, a in [*s['groups'].items(), ('全部', n)]:
        lines.append(row(label, '/'.join(str(a['outcomes'].get(k, 0)) for k in 'WDLU'),
                         a['leads'], a['drops'], a['converted'], a['mates'], a['late'], a['win_median']))
    lines += ['', '## 2. 未决与步数上限', '',
              f"{n['outcomes']['U']} 盘未决中，{u.get('level',0)} 盘末两次己方首选均在 ±15 cp 内；"
              f"末次 >15 cp 有 {u.get('ahead',0)} 盘，<−15 cp 有 {u.get('behind',0)} 盘，"
              f"有杀棋评分的 {u.get('mate+',0)} 盘。此处是着前估值，不是改判和棋。",
              f"其中 {s['u_late_capture']} 盘最后吃子晚于第 172 半回合，至 272 上限已不足 100 个半回合重新累积自然和棋计数。"
              '这是规则造成的时间约束，不能反推吃子有错或应该避吃。', '',
              '| 未决轨迹 | 合计 | 末两次近均势 | 末次 >15 cp | 末次 <−15 cp | 末次预报杀棋 |', '|---|---|---|---|---|---|']
    for stage, bands in s['u_stages'].items():
        lines.append(row(stage, sum(bands.values()), *(bands.get(k, 0) for k in ('level', 'ahead', 'behind', 'mate+'))))
    lines += ['', '只看首选的正值 mate +N，对应己方 N 手。着前已走 p 个半回合，己方最多还可走 ⌈(272−p)/2⌉ 手，含当前手。'
              '余量为剩余手数减 N；预测可变化，不代表必胜或必然超时。', '']
    for g in data['games']:
        if g['result'] == 'U' and g['first_mate'] and not g['ever_fits']:
            m = g['first_mate']
            lines += [f"{g['stage']}-{g['part']}：已走 {m['ply']} 个半回合时首次预报 mate +{m['distance']}，"
                      f"仅余 {m['left']} 手。此后也没有一次杀棋评分落在剩余手数内。", '']
    lines += [
              '## 3. 实际应手与所走搜索线', '',
              '比较对手实走与己方实际所走候选线的第二着；缺预测或无实应均剔出分母。建立/回落取第一次达标前的应手，不是确认前。'
              '相同起点、截至实应的完整历史与预测均相同才合并。去重后仍非独立，偏离不等于失误。', '',
              '| 窗口 | 偏离/可比较 | 偏离率 | 缺少对照 | 去重后偏离/可比较 |', '|---|---|---|---|---|']
    for label, a in [('全部', s['all_replies']), *s['by_result'].items(),
                     ('建立前', s['replies']['established']), ('回落前', s['replies']['dropped']),
                     ('首次预报杀棋前', s['replies']['first_mate'])]:
        rate = f"{a['off']/a['compared']:.2%}" if a['compared'] else None
        lines.append(row(label, f"{a['off']}/{a['compared']}", rate, a['total']-a['compared'],
                         f"{a['distinct_off']}/{a['distinct']}"))
    lines += ['', '## 4. 下一轮单变量假设（未开赛）', '',
              '假设：让原 B 在持续均势的中局更积极，能把一部分非胜局变成胜局。只改 LabPressure。'
              'B5 在己方搜索前检查：若双方车马炮合计 >4、从未建立持续优势、前两次己方首选均为 ±15 cp 内的普通分，'
              '本手压力取 72，否则 48；同一手的避禁扩线沿用该值。新局清空历史。分差门槛仍为 6 cp，LabTension 始终开启。', '',
              f"原 B 的 {base['n']} 条轨迹有 {hit['n']} 条会首次触发，覆盖 {hit['n']-hit['leads']}/{base['n']-base['leads']} 条未建立优势的轨迹，"
              f"也涉及 {hit['outcomes'].get('W',0)}/{base['outcomes'].get('W',0)} 条胜局。只估算首次介入，分叉后的棋局不可从旧缓存推断。", '',
              '48→72 是预选的一档试验值，不是拟合出的最佳值。该参数影响近均势搜索的乐观项，并非直接给走法加 24 cp；'
              '它也可能抬高评分却没有多赢，因此只用实战胜局作主要指标。', '',
              '建议另行批准后，从冻结快照第 1001–1800 局 train 非和棋中按 fingerprint([166, "pressure-v5", 整谱哈希]) 排序，'
              '排除前 1000 局、v3 和 v4 全部冻结起点（含未赛、镜像和转置），不足即停。每批 8 红 8 黑，按序选合法且无警告起点，不按分数或触发机会选。', '',
              '两批各 16 对，最多 64 盘。第 7 回合接管原负方；相同起点、原模型和种子，己方 17 双线对官方 14 单线，原裁判及上限不变，不加搜索。'
              '每批独立要求 B5 净增 ≥1 胜，零负、零违规、逐局不新增未决，推理覆盖 100%、主动次选 ≥2%。'
              '逐手验证压力值与首次介入前的一致性；首批任一要求失败即停。配对增胜、丢胜和单侧精确符号检验仅作描述。'
              '两批均过且本机复盘一致也仅列研究候选。', '',
              '## 5. 逐盘核对', '',
              'W/D/L/U = 胜/和/负/未决。建立、回落、首杀、首次介入均为着前半回合数；末吃为已走半回合序号。'
              '末次为己方最后一次搜索，时钟取该着前。介入仅表示在原 B 历史上满足条件，不是实战。', '',
              '| 局 | 结果 | 建立 | 回落 | 首杀 | 需/余手 | 建立→首杀 | 偏离/可比 | 末次 | 时钟 | 末吃 | 首次介入 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g in data['games']:
        m, t = g['first_mate'], g['turns'][-1]
        lines.append(row(g['stage']+'-'+g['part'], g['result'], g['established'], g['dropped'],
                         m and m['ply'], m and f"{m['distance']}/{m['left']}", g['lead_to_mate'],
                         f"{g['deviations']}/{g['replies']}", t['cp'] if t['cp'] is not None else f"mate {t['mate']:+}",
                         t['clock'], g['last_capture'], s['first_windows'][g['start']] if g['arm']=='B' else None))
    lines += ['', f"原始 ZIP 共还原 {s['turns']} 次己方决策。逐盘核对双方缓存与搜索轨迹摘要，未做新搜索。", '']
    lines.extend(f"- {k}：{v['run']}，ZIP SHA-256：{v['sha256']}" for k, v in data['sources'].items())
    return '\n'.join(lines) + '\n'
