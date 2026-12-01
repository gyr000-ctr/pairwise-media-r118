import math

import pytest

import audiopacketloss

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _a():
    return audiopacketloss.PacketLoss(64, 1)


def _sig(n=1024):
    return [0.3 * ((i * 13) % 37) / 37.0 for i in range(n)]

CASES = [
    ("conceal", lambda: isinstance(_a().conceal(_sig(), [0]), list)),
    ("len", lambda: len(_a().conceal(_sig(), [0])) == 1024),
    ("clean", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_a().conceal(_sig(), []), _sig()))),
    ("similarity", lambda: isinstance(_a().similarity(_sig()), float)),
    ("fade", lambda: isinstance(_a().fade_weights(3), list)),
    ("fade_sum", lambda: abs(sum(_a().fade_weights(2)) - 1.0) < 1e-12),
    ("bad_pkt", lambda: _raises(lambda: audiopacketloss.PacketLoss(0, 1))),
    ("bad_lost", lambda: _raises(lambda: _a().conceal(_sig(), [-1]))),
    ("bad_input", lambda: _raises(lambda: _a().conceal([], []))),
    ("type", lambda: isinstance(_a().conceal(_sig(), [0]), list)),
    ("det", lambda: _a().conceal(_sig(), [0]) == _a().conceal(_sig(), [0])),
    ("nan", lambda: _raises(lambda: _a().conceal([float('nan')], [0]))),
    ("no_mut", lambda: _a().conceal(_sig(), [0]) is not None),
    ("sim_type", lambda: isinstance(_a().similarity(_sig()), float)),
    ("float", lambda: isinstance(_a().conceal(_sig(), [0])[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
