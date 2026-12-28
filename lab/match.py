"""Deterministic paired play. Only the fixed opponent has access to the continuation."""
from collections import Counter
from dataclasses import dataclass
import math

from .paths import DEFAULT_SEED
from .uci import (ICCS, check_natural_clock, check_quiet_checks, check_root_depth,
                  check_root_recheck, check_tension)

DEPTH = 17


@dataclass(frozen=True)
class Policy:
    group: str
    pressure: int = 24
    weight: int = 100
    seed: int = DEFAULT_SEED
    gap: int = 6
    top: int = 40
    tau: int = 8
    initiative: int = 0
    full_root_depth: int = 0
    natural_clock: int = 0
    tension: int = 0
    root_recheck: int = 0
    quiet_checks: int = 0
    practical: int = 0

    def __post_init__(self):
        if self.group not in ('A', 'B') or not (1 <= self.pressure <= 96 and 1 <= self.weight <= 400
                and 0 <= self.seed <= 2147483647 and 0 <= self.gap <= 6 and 0 <= self.top <= 40
                and 1 <= self.tau <= 64 and 0 <= self.initiative <= 2
                and self.full_root_depth in (0, 1) and self.natural_clock in (0, 1)
                and self.tension in (0, 1) and self.root_recheck in (0, 1)
                and self.root_recheck <= self.full_root_depth and self.quiet_checks in (0, 1)
                and type(self.practical) is int and 0 <= self.practical <= 3):
            raise ValueError('Invalid experiment parameters')

    def options(self):
        return dict(LabPressure=self.pressure, LabSeed=self.seed, LabNearEqualCp=self.gap,
                    LabMaxTopCp=self.top, LabTau=self.tau, LabInitiative=self.initiative,
                    LabFullRootDepth=self.full_root_depth, LabNaturalClock=self.natural_clock,
                    LabTension=self.tension, LabRootRecheck=self.root_recheck,
                    LabQuietChecks=self.quiet_checks, LabPractical=self.practical,
                    LabPolicyWeight=self.weight if self.group == 'B' else 0)


def check_line(line, depth, width):
    pv = line['pv']
    if (line['dep'] != depth or line['multi'] != width or not 1 <= len(pv) <= width
            or len({v['pv'][0] for v in pv}) != len(pv)
            or any(v['d'] != depth or v['i'] != i or not ICCS.fullmatch(v['pv'][0])
                   for i, v in enumerate(pv, 1)) or line['best'] not in [v['pv'][0] for v in pv]):
        raise ValueError('Inconsistent search result')


def check_practical(line, mode):
    info = line.get('practical')
    if (not isinstance(info, dict) or info.keys() != {'mode', 'restored'}
            or any(type(x) is not int for x in info.values()) or info['mode'] != mode
            or not 0 <= info['restored'] <= max(v['n'] for v in line['pv'])
            or (mode != 3 and info['restored'])):
        raise ValueError('Missing or inconsistent practical trace')


def check_bias(trace, mode, eligible):
    try:
        bias, x, y, u, v = (int(trace[k]) for k in ('bias', 'x1', 'y1', 'x2', 'y2'))
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError('Invalid practical policy trace') from err
    active = eligible and mode in (1, 2)
    for a, b in ((x, y), (u, v)):
        if (a, b) == (-1, -1):
            continue
        if not active or not (0 <= b <= a <= 256 if mode == 1 else 0 <= a <= 6 and 0 <= b <= 11):
            raise ValueError('Invalid practical features')
    expected = 0
    if active and min(x, u) >= 0:
        if mode == 1 and min(x, u) >= 2 and abs(y - v) >= 3:
            expected = 1 if y > v else -1
        if mode == 2:
            expected = int(u >= x and v > y) - int(x >= u and y > v)
    if bias != expected:
        raise ValueError('Inconsistent practical bias')
    return bias


def trace_pick(line, policy):
    check_root_depth(line, policy.full_root_depth)
    check_root_recheck(line, policy.root_recheck)
    check_tension(line, policy.tension)
    check_quiet_checks(line, policy.quiet_checks)
    clock = check_natural_clock(line, policy.natural_clock)
    if clock['count'] >= 100 or clock['other'] > 100:
        raise ValueError('Natural clock disagrees with the live referee position')
    check_practical(line, policy.practical)
    trace = line.get('trace')
    if policy.group == 'A':
        if trace is not None or line['best'] != line['pv'][0]['pv'][0]:
            raise ValueError('Non-principal pick in control')
        return False
    if not trace or trace.get('policy') != '1':
        raise ValueError('Missing human policy trace')
    majors = int(trace.get('majors', -1))
    if not 0 <= majors <= 12 or (majors <= 2 and trace['eligible'] != '0'):
        raise ValueError('Invalid policy material gate')
    pick, eligible, p2 = int(trace['pick']), int(trace['eligible']), float(trace['p2'])
    if (not 0 <= pick <= eligible <= 1 or not 0 <= p2 <= 1 or (not eligible and p2 != 0)
            or not all(math.isfinite(float(trace[k])) for k in ('a', 'b'))
            or pick >= len(line['pv']) or line['best'] != line['pv'][pick]['pv'][0]):
        raise ValueError('Inconsistent human policy trace')
    bias = check_bias(trace, policy.practical, eligible)
    if majors > 4 and line['practical']['restored']:
        raise ValueError('Endgame reduction outside material gate')
    if eligible:
        if len(line['pv']) < 2 or any('cp' not in pv for pv in line['pv'][:2]):
            raise ValueError('Policy needs two non-mating lines')
        top, second = line['pv'][:2]
        if (not 0 <= top['cp'] <= policy.top or not 0 <= top['cp'] - second['cp'] <= policy.gap
                or not 0 <= int(trace['i']) < 2086 or not 0 <= int(trace['j']) < 2086):
            raise ValueError('Policy exceeded near-equality bounds')
        if policy.practical in (1, 2):
            delta = ((float(trace['b']) - float(trace['a'])) * policy.weight / 100
                     - (top['cp'] - second['cp']) / policy.tau + 0.5 * bias)
            if abs(p2 - 1 / (1 + math.exp(-max(-60, min(60, delta))))) > 0.0005:
                raise ValueError('Practical probability mismatch')
    return bool(pick)


def select(line, info, picked):
    """Never credit anti-repetition, drawn or forced alternatives as style."""
    moves = [v['pv'][0] for v in line['pv']]
    safe = [m for m in moves if m not in info['forbidden']]
    if not safe:
        return None
    top = moves[0]
    if top not in safe:
        return safe[0], 'vary'
    if info['forcePv1'] or info['forced']:
        return top, 'forced'
    if info['adjudicatedDraw'] and info['move'] in safe:
        return info['move'], 'adjudicated_draw'
    if (info['move'] in safe and info['move'] != top
            and info['tiers'][moves.index(info['move'])] < info['tiers'][0]):
        return info['move'], 'vary'
    if (picked and not info['warned'] and info['tiers'] == [0, 0]
            and moves[1] in safe and moves[1] not in info['adjudicatedDrawMoves']):
        return moves[1], 'near_equal'
    return top, 'guard' if picked else 'pv1'


def trial_line(history, search, ask, policy, width):
    line = search(history, width)
    check_line(line, DEPTH, width)
    picked = trace_pick(line, policy)
    info = ask(history=history, pv=line['pv'], depth=DEPTH, multiPv=width,
               avoidRepetition=True, forcePv1=True, preferAdjudicatedDraw=True)
    return line, info, picked


def free_pair(line, info):
    """Both policy outcomes must survive the ordinary referee selector unchanged."""
    return (len(line['pv']) == 2 and line['trace']['eligible'] == '1'
            and not info['adjudicatedDrawMoves'] and not info['adjudicatedDraw']
            and select(line, info, False) == (line['pv'][0]['pv'][0], 'pv1')
            and select(line, info, True) == (line['pv'][1]['pv'][0], 'near_equal'))


def trial_move(history, search, ask, policy, stats, *, force_pv=None):
    def analyze(width):
        line, info, picked = trial_line(history, search, ask, policy, width)
        stats['nodes'] += max(v['n'] for v in line['pv'])
        stats['restored'] += line['practical']['restored']
        stats['ms'] += max(v['t'] for v in line['pv'])
        return line, info, picked

    line, info, picked = analyze(2)
    if policy.group == 'B':
        stats['inferences'] += 1
        stats['sparse_turns'] += int(line['trace']['majors']) <= 2
        stats['eligible'] += int(line['trace']['eligible'])
        stats['picked'] += picked
        stats['biased'] += int(line['trace']['bias']) != 0
    if force_pv is not None:
        if (policy.group != 'B' or type(force_pv) is not int or force_pv not in (1, 2)
                or not free_pair(line, info)):
            raise ValueError('Invalid paired intervention')
        # Preserve the actual inference/pick, but never credit an intervention as style.
        return line['pv'][force_pv - 1]['pv'][0], f'paired_pv{force_pv}', line
    choice = select(line, info, picked)
    if choice is None:
        count = info['legalCount']
        for width in sorted({min(count, n) for n in (4, 8, count)}):
            if width <= 2:
                continue
            wide, state, _ = analyze(width)
            safe = next((v['pv'][0] for v in wide['pv'] if v['pv'][0] not in state['forbidden']), None)
            if safe:
                choice = safe, 'vary'
                break
    move, mode = choice or (line['pv'][0]['pv'][0], 'unavoidable')
    if mode == 'near_equal':
        stats['quiet_alt'] += 1
        stats['gap_' + str(line['pv'][0]['cp'] - line['pv'][1]['cp'])] += 1
    return move, mode, line


def play(game, prefix, side, fixed, search, ask, goal, policy=None, tick=None, *, first_pv=None):
    if first_pv is not None and (game or policy is None or policy.group != 'B'):
        raise ValueError('Paired interventions require independent B continuations')
    history = prefix.copy()
    stats = Counter()
    decisions = []
    trial = policy is not None
    end_score = None
    while True:
        ply = len(history)
        state = ask(history=history)
        our_turn = (ply - len(prefix)) % 2 == 0
        if state['terminal'] or ply == goal.PLY_LIMIT:
            winner = state['winner']
            if state['terminal']:
                reason = state['reason']
                result = 'W' if winner == side else 'L' if winner else 'D'
            else:
                reason, result = 'plyLimit', 'U'
                if trial and goal.weak_material_kind(history, side):
                    final = fixed(history, 1)['pv'][0]
                    stats['ms'] += final['t']
                    if 'cp' in final:
                        end_score = final['cp'] if our_turn else -final['cp']
                    if goal.accepted_weak_material(history, side, end_score):
                        reason, result = 'acceptedWeakMaterial', 'D'
            out = dict(hist=history, winner=winner, reason=reason, result=result, decisions=decisions,
                       end_score_cp=end_score, turns=stats['turns'], ms=stats['ms'], alt=stats['alt'],
                       quiet_alt=stats['quiet_alt'], policy={k: v for k, v in stats.items()
                       if k in ('inferences', 'eligible', 'picked', 'sparse_turns', 'nodes', 'restored', 'biased')
                       or k.startswith('gap_')})
            goal.validate(out, side, prefix)
            return out
        if not our_turn:
            if ply < len(game) and history == game[:ply]:
                history.append(game[ply])
            else:
                history.append(fixed(history, 1)['best'])
            continue
        if tick and stats['turns'] % 10 == 0:
            tick(ply)
        if trial:
            move, mode, line = trial_move(history, search, ask, policy, stats,
                                          force_pv=first_pv if not stats['turns'] else None)
            if mode != 'pv1':
                decisions.append([ply, mode, line['pv'][0]['pv'][0], move])
        else:
            line = fixed(history, 2)
            stats['ms'] += max(v['t'] for v in line['pv'])
            move = ask(history=history, pv=line['pv'])['move']
        stats['turns'] += 1
        stats['alt'] += len(line['pv']) > 1 and line['pv'][1]['pv'][0] == move
        history.append(move)
