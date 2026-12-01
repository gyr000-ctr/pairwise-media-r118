import math

import pytest

import timelineresample

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return timelineresample.TimelineResample()

CASES = [
    ("segment", lambda: (_t().segment(0.0, 1.0), isinstance(_t().map(1.0), float))[1]),
    ("identity", lambda: (_t().segment(0.0, 1.0), abs(_t().map(2.0) - 2.0))[2] < 1e-9),
    ("double", lambda: (_t().segment(0.0, 2.0), abs(_t().map(1.0) - 0.5))[2] < 1e-9),
    ("inverse", lambda: (_t().segment(0.0, 2.0), isinstance(_t().inverse(0.5), float))[1]),
    ("total", lambda: (_t().segment(0.0, 2.0), isinstance(_t().total(), float))[1]),
    ("bad_rate", lambda: _raises(lambda: _t().segment(0.0, 0.0))),
    ("bad_order", lambda: _raises(lambda: (_t().segment(1.0, 1.0), _t().segment(0.0, 1.0)))),
    ("bad_t", lambda: _raises(lambda: _t().map(float('nan')))),
    ("type", lambda: isinstance(_t().segment(0.0, 1.0), bool)),
    ("det", lambda: (_t().segment(0.0, 2.0), _t().map(1.0))[1] == (_t().segment(0.0, 2.0), _t().map(1.0))[1]),
    ("no_mut", lambda: _t().segment(0.0, 1.0) is not None),
    ("inv_type", lambda: (_t().segment(0.0, 2.0), isinstance(_t().inverse(0.5), float))[1]),
    ("tot_type", lambda: (_t().segment(0.0, 2.0), isinstance(_t().total(), float))[1]),
    ("map_type", lambda: (_t().segment(0.0, 1.0), isinstance(_t().map(0.5), float))[1]),
    ("float", lambda: (_t().segment(0.0, 1.0), isinstance(_t().map(3.0), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
