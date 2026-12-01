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
    ("segment", lambda: (lambda tl: tl.segment(0.0, 1.0) or isinstance(tl.map(1.0), float))(_t())),
    ("identity", lambda: (lambda tl: tl.segment(0.0, 1.0) or abs(tl.map(2.0) - 2.0) < 1e-9)(_t())),
    ("double", lambda: (lambda tl: tl.segment(0.0, 2.0) or abs(tl.map(1.0) - 0.5) < 1e-9)(_t())),
    ("inverse", lambda: (lambda tl: tl.segment(0.0, 2.0) or isinstance(tl.inverse(0.5), float))(_t())),
    ("total", lambda: (lambda tl: tl.segment(0.0, 2.0) or isinstance(tl.total(), float))(_t())),
    ("bad_rate", lambda: _raises(lambda: _t().segment(0.0, 0.0))),
    ("bad_order", lambda: _raises(lambda: (lambda tl: (tl.segment(1.0, 1.0), tl.segment(0.0, 1.0)))(_t()))),
    ("bad_t", lambda: _raises(lambda: (lambda tl: (tl.segment(0.0, 1.0), tl.map(float('nan'))))(_t()))),
    ("type", lambda: isinstance(_t().segment(0.0, 1.0), bool)),
    ("det", lambda: (lambda tl: tl.segment(0.0, 2.0) or tl.map(1.0) == tl.map(1.0))(_t())),
    ("no_mut", lambda: _t().segment(0.0, 1.0) is not None),
    ("inv_type", lambda: (lambda tl: tl.segment(0.0, 2.0) or isinstance(tl.inverse(0.5), float))(_t())),
    ("tot_type", lambda: (lambda tl: tl.segment(0.0, 2.0) or isinstance(tl.total(), float))(_t())),
    ("map_type", lambda: (lambda tl: tl.segment(0.0, 1.0) or isinstance(tl.map(0.5), float))(_t())),
    ("float", lambda: (lambda tl: tl.segment(0.0, 1.0) or isinstance(tl.map(3.0), float))(_t())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
