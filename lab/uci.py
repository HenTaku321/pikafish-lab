"""Line-buffered UCI client. Never pass a remote string through as a command."""
import contextlib
from pathlib import Path
import re
import subprocess

ICCS = re.compile('[a-i][0-9][a-i][0-9]')
ROOT_DEPTH_FIELDS = {'target', 'min', 'lines', 'attempts', 'full'}
ROOT_LMR_FIELDS = {'reduced', 'low', 'near', 'maxcut', 'nodes'}
ROOT_RECHECK_FIELDS = {'enabled', 'first', 'second', 'raised', 'nodes'}
NATURAL_CLOCK_FIELDS = {'enabled', 'count', 'other'}
TENSION_FIELDS = {'enabled'}
PRACTICAL_FIELDS = {'mode', 'restored'}
PLAN_FIELDS = {'pressure', 'focus', 'defenses', 'order_nodes', 'progress'}
OPPORTUNITY_FIELDS = {'ring', 'escort'}
RIVAL_FIELDS = {'eligible', 'tested'}
AGREEMENT_FIELDS = {'base', 'limit', 'prior', 'blocked'}
THREAT_FIELDS = {'eligible', 'restored', 'forks'}
CONTACT_FIELDS = {'eligible', 'restored'}
RESERVE_FIELDS = {'ply', 'majors', 'active', 'hits', 'units'}
TRADE_FIELDS = {'red', 'black', 'active', 'hits', 'saturated', 'units'}
BREACH_FIELDS = {'red', 'black', 'majors', 'attackers', 'active', 'hits', 'units'}
MANEUVER_FIELDS = {'majors', 'first', 'second', 'switched'}
MAJOR_COUNTS = {1305*r + 720*n + 773*c: r+n+c
                for r in range(3) for n in range(3) for c in range(3)}
QUIET_CHECKS_FIELDS = {'enabled', 'searched', 'cutoffs'}


class Engine:
    def __init__(self, binary, net, **options):
        self.process = subprocess.Popen([str(Path(binary).resolve())], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            self.send('uci')
            self.options = {line.split(' type ')[0][12:] for line in self.until('uciok')
                            if line.startswith('option name ')}
            self.configure(Threads=1, Hash=16, EvalFile=str(Path(net).resolve()), **options)
        except BaseException:
            self.close()
            raise

    def send(self, command):
        if '\n' in command or '\r' in command:
            raise ValueError('Unexpected newline')
        print(command, file=self.process.stdin, flush=True)

    def until(self, prefix):
        for line in self.process.stdout:
            line = line.strip()
            if 'ERROR' in line or 'Unknown command' in line or 'No such option' in line:
                raise RuntimeError(line[:200])
            yield line
            if line == prefix or line.startswith(prefix + ' '):
                return
        raise RuntimeError('UCI EOF waiting for ' + prefix)

    def configure(self, **options):
        for name, value in options.items():
            if name not in self.options:
                raise ValueError('Missing UCI option ' + name)
            self.send(f'setoption name {name} value {value}')
        self.send('isready')
        return list(self.until('readyok'))

    def replay(self, moves):
        if not 0 < len(moves) <= 1024 or not all(ICCS.fullmatch(m) for m in moves):
            raise ValueError('coordinates')
        self.send('labreplay ' + ' '.join(moves))
        masks = list(self.until('labreplay'))[-1].split()[1:]
        if masks == ['invalid']:
            raise ValueError('illegal')
        if len(masks) != len(moves) or any(len(m) % 4 for m in masks):
            raise RuntimeError('Incomplete legal mask')
        return masks

    def close(self):
        p = self.process
        with contextlib.suppress(BrokenPipeError):
            if p.poll() is None:
                self.send('quit')
            p.stdin.close()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _integer_trace(line, previous, fields, name):
    try:
        items = line.split()[3:]
        parsed = dict(item.split('=', 1) for item in items)
        if previous is None and len(items) == len(fields) and parsed.keys() == fields:
            return {key: int(value) for key, value in parsed.items()}
    except ValueError:
        pass
    raise ValueError(f'Malformed or duplicate {name} trace')


def _prior_variations(messages, count):
    """Read one complete broadcast or leave the dependent check without evidence."""
    if len(messages) < count:
        return []
    nodes, pair = None, []
    try:
        for i, words in enumerate(messages[-count:], 1):
            if (any(words.count(k) != 1 for k in ('multipv', 'nodes', 'score', 'pv'))
                    or 'lowerbound' in words or 'upperbound' in words
                    or words[words.index('multipv') + 1] != str(i)):
                return []
            mark = int(words[words.index('nodes') + 1])
            pos = words.index('score') + 1
            kind, value = words[pos], int(words[pos + 1])
            start = words.index('pv') + 1
            moves = words[start:start + 2]
            if (mark <= 0 or nodes not in (None, mark) or kind not in ('cp', 'mate')
                    or not moves or not ICCS.fullmatch(moves[0])):
                return []
            nodes = mark
            pair.append(dict(cp=value if kind == 'cp' else None, pv=moves))
    except (ValueError, IndexError):
        return []
    return pair


def parse_search(lines, depth, multi):
    rows = {}
    previous = []
    final_started = False
    maneuver = None
    agreement = None
    threat = None
    contact = None
    reserve = None
    trade = None
    breach = None
    plan = None
    opportunity = None
    rival = None
    trace = None
    root_depth = root_lmr = root_recheck = natural_clock = tension = quiet_checks = practical = None
    best = None
    for line in lines:
        if line.startswith('info string lab-maneuver '):
            if final_started:
                raise ValueError('Late maneuver trace')
            maneuver = _integer_trace(line, maneuver, MANEUVER_FIELDS, 'maneuver')
            final_started = True
            continue
        if line.startswith('info string lab-breach '):
            breach = _integer_trace(line, breach, BREACH_FIELDS, 'breach')
            continue
        if line.startswith('info string lab-trade '):
            trade = _integer_trace(line, trade, TRADE_FIELDS, 'trade')
            continue
        if line.startswith('info string lab-reserve '):
            reserve = _integer_trace(line, reserve, RESERVE_FIELDS, 'reserve')
            continue
        if line.startswith('info string lab-threat '):
            threat = _integer_trace(line, threat, THREAT_FIELDS, 'threat')
            continue
        if line.startswith('info string lab-open-contact '):
            contact = _integer_trace(line, contact, CONTACT_FIELDS, 'open contact')
            continue
        if line.startswith('info string lab-agreement '):
            agreement = _integer_trace(line, agreement, AGREEMENT_FIELDS, 'agreement')
            continue
        if line.startswith('info string lab-rival '):
            rival = _integer_trace(line, rival, RIVAL_FIELDS, 'rival')
            continue
        if line.startswith('info string lab-opportunity '):
            opportunity = _integer_trace(line, opportunity, OPPORTUNITY_FIELDS, 'opportunity')
            continue
        if line.startswith('info string lab-plan '):
            plan = _integer_trace(line, plan, PLAN_FIELDS, 'plan')
            continue
        if line.startswith('info string lab-practical '):
            practical = _integer_trace(line, practical, PRACTICAL_FIELDS, 'practical')
            continue
        if line.startswith('info string lab '):
            fields = line.split()[3:]
            if trace is not None:
                raise ValueError('Duplicate policy trace')
            trace = dict(item.split('=', 1) for item in fields)
            if len(trace) != len(fields):
                raise ValueError('Duplicate policy field')
            continue
        if line.startswith('info string lab-root-depth '):
            root_depth = _integer_trace(line, root_depth, ROOT_DEPTH_FIELDS, 'root depth')
            continue
        if line.startswith('info string lab-root-lmr '):
            root_lmr = _integer_trace(line, root_lmr, ROOT_LMR_FIELDS, 'root LMR')
            continue
        if line.startswith('info string lab-root-recheck '):
            root_recheck = _integer_trace(line, root_recheck, ROOT_RECHECK_FIELDS, 'root recheck')
            continue
        if line.startswith('info string lab-natural-clock '):
            natural_clock = _integer_trace(line, natural_clock, NATURAL_CLOCK_FIELDS, 'natural clock')
            continue
        if line.startswith('info string lab-tension '):
            tension = _integer_trace(line, tension, TENSION_FIELDS, 'tension')
            continue
        if line.startswith('info string lab-quiet-checks '):
            quiet_checks = _integer_trace(line, quiet_checks, QUIET_CHECKS_FIELDS, 'quiet checks')
            continue
        if line.startswith('bestmove '):
            best = line.split()[1]
            continue
        if not line.startswith('info depth '):
            continue
        words = line.split()
        def num(name, default):
            return int(words[words.index(name) + 1]) if name in words else default
        iteration = num('depth', -1)
        if iteration != depth:
            # Keep bounds and incomplete rows too: they must not be silently
            # replaced by a matching rank from an older broadcast.
            if multi == 2 and not final_started and iteration == depth-1 and 'currmove' not in words:
                previous.append(words)
            continue
        # Even a currmove or bound can mark the start of the last iteration.
        # Its partial PV update may print the old score of a *different* PV2.
        final_started = True
        if 'score' not in words or 'pv' not in words or 'lowerbound' in words or 'upperbound' in words:
            continue
        i = num('multipv', 1)
        pos = words.index('score') + 1
        kind = words[pos]
        moves = words[words.index('pv') + 1:][:8]
        if kind not in ('cp', 'mate') or not moves or not all(ICCS.fullmatch(m) for m in moves):
            raise ValueError('Bad UCI variation')
        rows[i] = dict(d=depth, i=i, n=num('nodes', 0), t=num('time', 0), pv=moves,
                       **{kind: int(words[pos + 1])})
    pv = [rows[i] for i in sorted(rows)]
    if (not pv or list(sorted(rows)) != list(range(1, len(pv) + 1)) or len(pv) > multi
            or len(set(v['pv'][0] for v in pv)) != len(pv) or best not in {v['pv'][0] for v in pv}):
        raise ValueError('Missing or inconsistent UCI lines')
    result = dict(best=best, dep=depth, multi=multi, pv=pv, trace=trace)
    if plan is not None:
        result['plan'] = plan
    if opportunity is not None:
        result['opportunity'] = opportunity
    if rival is not None:
        result['rival'] = rival
    if threat is not None:
        result['threat'] = threat
    if contact is not None:
        result['contact'] = contact
    if reserve is not None:
        result['reserve'] = reserve
    if trade is not None:
        result['trade'] = trade
    if breach is not None:
        result['breach'] = breach
    if maneuver is not None or agreement is not None:
        prior = _prior_variations(previous, len(pv))
    if maneuver is not None:
        maneuver['prior'] = prior
        result['maneuver'] = maneuver
    if agreement is not None:
        result['agreement'] = agreement
        result['previous'] = [[row['pv'][0], row['cp']] for row in prior]
    if practical is not None:
        result['practical'] = practical
    if root_depth is not None:
        result['root_depth'] = root_depth
    if root_lmr is not None:
        result['root_lmr'] = root_lmr
    if root_recheck is not None:
        result['root_recheck'] = root_recheck
    if natural_clock is not None:
        result['natural_clock'] = natural_clock
    if tension is not None:
        result['tension'] = tension
    if quiet_checks is not None:
        result['quiet_checks'] = quiet_checks
    return result


def check_agreement(line):
    """Recompute the veto from the penultimate UCI moves, not a rank flag."""
    data, trace, pair = line.get('agreement'), line.get('trace'), line.get('previous')
    err = 'Inconsistent agreement trace'
    if (not isinstance(data, dict) or data.keys() != AGREEMENT_FIELDS
            or any(type(x) is not int for x in data.values())
            or data['base'] not in (0, 1) or not 0 <= data['limit'] <= 20
            or not isinstance(trace, dict) or not isinstance(pair, list) or len(pair) > 2):
        raise ValueError(err)
    prior = -1
    majors, rows = int(trace['majors']), line['pv']
    if data['base']:
        if (majors <= 2 or len(rows) < 2 or any('cp' not in v for v in rows[:2])
                or not 0 <= rows[0]['cp'] - rows[1]['cp'] <= data['limit']):
            raise ValueError(err)
    test = data['base'] and majors > 4 and line['multi'] == 2
    if test and line['dep'] > 1:
        if (len(pair) != 2 or any(not isinstance(p, list) or len(p) != 2
                or not isinstance(p[0], str) or not ICCS.fullmatch(p[0])
                or p[1] is not None and type(p[1]) is not int for p in pair)
                or pair[0][0] == pair[1][0]):
            raise ValueError(err)
        old = dict(pair)
        alt = rows[1]['pv'][0]
        if alt in old and None not in old.values():
            prior = max(old.values()) - old[alt]
    blocked = test and not 0 <= prior <= data['limit']
    if (data['prior'] != prior or data['blocked'] != int(blocked)
            or trace['eligible'] != str(int(data['base'] and not blocked))
            or blocked and (trace['pick'] != '0' or float(trace['p2']) != 0
                            or line['best'] != rows[0]['pv'][0])):
        raise ValueError(err)


def check_reserve(line):
    data = line.get('reserve')
    clock, tension = line.get('natural_clock'), line.get('tension')
    if (not isinstance(data, dict) or data.keys() != RESERVE_FIELDS
            or any(type(n) is not int or n < 0 for n in data.values())
            or data['majors'] > 12 or line.get('trace') and str(data['majors']) != line['trace'].get('majors')
            or not isinstance(clock, dict) or clock.get('enabled') not in (0, 1)
            or not isinstance(tension, dict) or tension.get('enabled') not in (0, 1)):
        raise ValueError('Missing or inconsistent reserve trace')
    check_natural_clock(line, clock.get('enabled'))
    check_tension(line, tension.get('enabled'))
    active = (line['multi'] == len(line['pv']) == 2 and data['ply'] >= 160 and data['majors'] <= 4
              and clock['enabled'] == tension['enabled'] == 1 and min(clock['count'], clock['other']) >= 24)
    if (data['active'] != int(active) or not active and data['hits']
            or not data['hits'] <= data['units'] <= 24 * data['hits']):
        raise ValueError('Unexpected reserve activation or cost')


def check_trade(line):
    data = line.get('trade')
    tension = line.get('tension')
    if (not isinstance(data, dict) or data.keys() != TRADE_FIELDS
            or any(type(n) is not int or n < 0 for n in data.values())
            or data['red'] not in MAJOR_COUNTS or data['black'] not in MAJOR_COUNTS
            or not isinstance(tension, dict) or tension.get('enabled') not in (0, 1)):
        raise ValueError('Missing or inconsistent trade trace')
    check_tension(line, tension['enabled'])
    count = MAJOR_COUNTS[data['red']] + MAJOR_COUNTS[data['black']]
    active = (line['multi'] == len(line['pv']) == 2 and tension['enabled'] == 1
              and min(data['red'], data['black']) >= 1305 + 3 * 720)
    if (line.get('trace') and line['trace'].get('majors') != str(count)
            or data['active'] != int(active) or not active and data['hits']
            or data['saturated'] > data['hits'] or not data['hits'] <= data['units'] <= 32 * data['hits']):
        raise ValueError('Unexpected trade gate or cost')


def check_breach(line):
    data = line.get('breach')
    tension = line.get('tension')
    if (not isinstance(data, dict) or data.keys() != BREACH_FIELDS
            or any(type(n) is not int or n < 0 for n in data.values())
            or max(data['red'], data['black']) > 4 or data['attackers'] > 6
            or not 0 <= data['majors'] - data['attackers'] <= 6
            or not isinstance(tension, dict) or tension.get('enabled') not in (0, 1)):
        raise ValueError('Missing or inconsistent breach trace')
    check_tension(line, tension['enabled'])
    active = (line['multi'] == len(line['pv']) == 2 and tension['enabled'] == 1
              and data['red'] == data['black'] == 4 and data['majors'] > 4 and data['attackers'] >= 3)
    if (line.get('trace') and line['trace'].get('majors') != str(data['majors'])
            or data['active'] != int(active) or not active and data['hits']
            or not data['hits'] <= data['units'] <= 32 * data['hits']):
        raise ValueError('Unexpected breach gate or reward')


def check_maneuver(line):
    data = line.get('maneuver')
    depth = line.get('root_depth')
    if (not isinstance(data, dict) or data.keys() != MANEUVER_FIELDS | {'prior'}
            or any(type(data[k]) is not int for k in MANEUVER_FIELDS)
            or not isinstance(depth, dict) or depth.get('full') not in (0, 1)
            or not 0 <= data['majors'] <= 12 or not isinstance(data['prior'], list)
            or line.get('trace') and line['trace'].get('majors') != str(data['majors'])):
        raise ValueError('Missing or inconsistent maneuver trace')
    pair = data['prior']
    expected = len(line['pv']) if line['multi'] == 2 and line['dep'] > 1 else 0
    if (len(pair) != expected or any(not isinstance(r, dict) or r.keys() != {'pv', 'cp'}
            or r['cp'] is not None and type(r['cp']) is not int
            or not isinstance(r['pv'], list) or not 1 <= len(r['pv']) <= 2
            or not all(isinstance(m, str) and ICCS.fullmatch(m) for m in r['pv']) for r in pair)
            or len({r['pv'][0] for r in pair}) != expected):
        raise ValueError('Invalid maneuver prior lines')
    active = (line['dep'] >= 8 and depth['full'] == 1 and data['majors'] >= 9
              and len(pair) == 2 and all(r['cp'] is not None and len(r['pv']) == 2 for r in pair)
              and -15 <= pair[0]['cp'] < 40 and 0 <= pair[0]['cp'] - pair[1]['cp'] <= 6)
    flags = data['first'], data['second']
    if (any(v not in ((0, 1) if active else (-1,)) for v in flags)
            or data['switched'] != int(flags == (1, 0))):
        raise ValueError('Wrong maneuver window or order')


def check_plan(line, pressure, focus, *, open_contact=False, in_check=False):
    record = line.get('plan')
    if (type(focus) is not int or not 0 <= focus <= 4095 or not isinstance(record, dict) or record.keys() != PLAN_FIELDS
            or not all(type(v) is int and v >= 0 for v in record.values())
            or record['pressure'] != pressure or record['focus'] != focus
            or any(record[k] and not (focus & bit)
                   for bit, k in ((1, 'defenses'), (2, 'order_nodes'), (4, 'progress')))):
        raise ValueError('Unexpected engine pressure or search focus')
    if focus & 24:
        hits = line.get('opportunity')
        if (not isinstance(hits, dict) or hits.keys() != OPPORTUNITY_FIELDS
                or any(type(v) is not int or v < 0 for v in hits.values())
                or hits['ring'] and not focus & 8 or hits['escort'] and not focus & 16):
            raise ValueError('Unexpected opportunity evaluation')
    elif 'opportunity' in line:
        raise ValueError('Inactive opportunity evaluation')
    if focus & 32:
        counts = line.get('rival')
        limit = max(0, line['dep'] - 7) if line['multi'] == len(line['pv']) == 2 else 0
        if line.get('trace') and int(line['trace']['majors']) <= 4:
            limit = 0
        if (not isinstance(counts, dict) or counts.keys() != RIVAL_FIELDS
                or any(type(v) is not int for v in counts.values())
                or not 0 <= counts['tested'] <= counts['eligible'] <= limit):
            raise ValueError('Unexpected rival iteration counts')
    elif 'rival' in line:
        raise ValueError('Inactive rival ordering')
    if focus & 128:
        data = line.get('threat')
        limit = max(v['n'] for v in line['pv'])
        if (line['dep'] < 5 or line['multi'] != 2 or len(line['pv']) != 2
                or line.get('trace') and int(line['trace']['majors']) <= 4):
            limit = 0
        if (not isinstance(data, dict) or data.keys() != THREAT_FIELDS
                or any(type(n) is not int for n in data.values())
                or not 0 <= data['forks'] <= data['restored'] <= data['eligible'] <= limit):
            raise ValueError('Unexpected quiet threat restoration')
    elif 'threat' in line:
        raise ValueError('Inactive quiet threat restoration')
    if open_contact:
        data = line.get('contact')
        limit = max(v['n'] for v in line['pv'])
        if (focus or in_check or line['dep'] < 5 or line['multi'] != 2 or len(line['pv']) != 2
                or line.get('trace') and int(line['trace']['majors']) <= 4):
            limit = 0
        if (not isinstance(data, dict) or data.keys() != CONTACT_FIELDS
                or any(type(n) is not int for n in data.values())
                or not 0 <= data['restored'] <= data['eligible'] <= limit):
            raise ValueError('Unexpected open contact restoration')
    elif 'contact' in line:
        raise ValueError('Inactive open contact restoration')
    if focus & 256:
        check_reserve(line)
    elif 'reserve' in line:
        raise ValueError('Inactive reserve')
    if focus & 512:
        check_trade(line)
    elif 'trade' in line:
        raise ValueError('Inactive trade')
    if focus & 1024:
        check_breach(line)
    elif 'breach' in line:
        raise ValueError('Inactive breach')
    if focus & 2048:
        check_maneuver(line)
    elif 'maneuver' in line:
        raise ValueError('Inactive maneuver ordering')
    if focus & 64 and line.get('trace') is not None:
        check_agreement(line)
    elif 'agreement' in line or 'previous' in line:
        raise ValueError('Inactive agreement filter')


def check_root_depth(line, full):
    """Validate the trial engine's last root iteration, including cached searches."""
    record = line.get('root_depth')
    if (not isinstance(record, dict) or record.keys() != ROOT_DEPTH_FIELDS
            or any(type(v) is not int for v in record.values())
            or record['target'] != line['dep'] or record['lines'] != len(line['pv'])
            or not 1 <= record['min'] <= record['target'] or record['attempts'] < record['lines']
            or record['full'] != full or (full and record['min'] != record['target'])):
        raise ValueError('Missing or inconsistent root depth trace')


def check_natural_clock(line, enabled):
    record = line.get('natural_clock')
    if (not isinstance(record, dict) or record.keys() != NATURAL_CLOCK_FIELDS
            or any(type(v) is not int for v in record.values()) or record['enabled'] != enabled
            or min(record['count'], record['other']) < 0):
        raise ValueError('Missing or inconsistent natural clock trace')
    return record


def check_root_lmr(line):
    record = line.get('root_lmr')
    if (not isinstance(record, dict) or record.keys() != ROOT_LMR_FIELDS
            or any(type(v) is not int for v in record.values())
            or not 0 <= record['near'] <= record['low'] <= record['reduced'] <= record['nodes']
            or record['nodes'] > max(v['n'] for v in line['pv'])
            or not 0 <= record['maxcut'] < line['dep']
            or bool(record['maxcut']) != bool(record['reduced'])
            or bool(record['nodes']) != bool(record['reduced'])):
        raise ValueError('Missing or inconsistent root LMR trace')
    return record


def check_root_recheck(line, enabled):
    lmr = check_root_lmr(line)
    record = line.get('root_recheck')
    error = 'Missing or inconsistent root recheck trace'
    if (not isinstance(record, dict) or record.keys() != ROOT_RECHECK_FIELDS
            or any(type(v) is not int for v in record.values()) or record['enabled'] != enabled):
        raise ValueError(error)
    first, second = record['first'], record['second']
    total = first + second
    if (not 0 <= first <= 2 or not 0 <= second <= (2 if len(line['pv']) >= 2 else 0)
            or total > lmr['near'] or not 0 <= record['raised'] <= total
            or not 0 <= record['nodes'] <= max(v['n'] for v in line['pv']) - lmr['nodes']
            or (not total and record['nodes']) or (not enabled and total)):
        raise ValueError(error)
    return record


def check_tension(line, enabled):
    record = line.get('tension')
    if (not isinstance(record, dict) or record.keys() != TENSION_FIELDS
            or type(record['enabled']) is not int or record['enabled'] != enabled):
        raise ValueError('Missing or inconsistent tension trace')


def check_quiet_checks(line, enabled):
    record = line.get('quiet_checks')
    if (not isinstance(record, dict) or record.keys() != QUIET_CHECKS_FIELDS
            or any(type(v) is not int for v in record.values()) or record['enabled'] != enabled
            or not 0 <= record['cutoffs'] <= record['searched'] <= max(v['n'] for v in line['pv'])
            or (not enabled and record['searched'])):
        raise ValueError('Missing or inconsistent quiet checks trace')
    return record


def search(engine, history, depth, multi=2, *, capture=None):
    if not all(ICCS.fullmatch(m) for m in history):
        raise ValueError('Invalid history')
    engine.configure(MultiPV=multi)
    engine.send('ucinewgame')
    engine.send('isready')
    list(engine.until('readyok'))
    engine.send('position startpos' + (' moves ' + ' '.join(history) if history else ''))
    engine.send(f'go depth {int(depth)}')
    lines = engine.until('bestmove')
    if capture is not None:
        capture.extend(lines)
        lines = capture
    return parse_search(lines, depth, multi)
