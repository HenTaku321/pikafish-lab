"""Run against the actual Actions artifact, without any private data."""
import sys
from .uci import Engine, ICCS


def check(binary, net):
    with Engine(binary, net) as engine:
        masks = engine.replay(['b2e2', 'b9c7'])
        assert len(masks[0]) == 44 * 4 and 'b2e2' in masks[0]
        try:
            engine.replay(['a0a9'])
        except ValueError as e:
            assert str(e) == 'illegal'
        else:
            raise AssertionError('Illegal move accepted')
        engine.send('position startpos')
        engine.send('go depth 4')
        move = list(engine.until('bestmove'))[-1].split()[1]
        assert ICCS.fullmatch(move) and move in masks[0]
        print('UCI, legal masks and search OK')


if __name__ == '__main__':
    check(*sys.argv[1:])
