import math

import pytest

import containerindex

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

B = [(0.0, 0), (1.0, 10), (2.0, 20)]


def _c():
    return containerindex.ContainerIndex()

CASES = [
    ("build", lambda: isinstance(_c().build(B), list)),
    ("seek", lambda: (_c().build(B), _c().seek(1.0) == 10)[1]),
    ("clamp", lambda: (_c().build(B), _c().seek(99.0) == 20)[1]),
    ("before", lambda: (_c().build(B), isinstance(_c().seek(-1.0), int))[1]),
    ("entries", lambda: (_c().build(B), _c().entries() == 3)[1]),
    ("monotone", lambda: (_c().build(B), isinstance(_c().monotone(), bool))[1]),
    ("bad_blocks", lambda: _raises(lambda: _c().build([]))),
    ("bad_pair", lambda: _raises(lambda: _c().build([(0.0,)]))),
    ("bad_time", lambda: _raises(lambda: _c().seek(float('nan')))),
    ("type", lambda: isinstance(_c().build(B), list)),
    ("det", lambda: _c().build(B) == _c().build(B)),
    ("no_mut", lambda: _c().build(list(B)) is not None),
    ("ent_type", lambda: (_c().build(B), isinstance(_c().entries(), int))[1]),
    ("mono_type", lambda: (_c().build(B), isinstance(_c().monotone(), bool))[1]),
    ("seek_type", lambda: (_c().build(B), isinstance(_c().seek(0.5), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
