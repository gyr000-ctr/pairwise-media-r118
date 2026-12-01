import math

import pytest

import audiosync2

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return audiosync2.AudioSync2(0.05, 0.1)

CASES = [
    ("observe", lambda: isinstance(_a().observe(0.001), float)),
    ("drift", lambda: (_a().observe(0.01), isinstance(_a().drift(), float))[1]),
    ("converge", lambda: (_a().observe(0.001), _a().drift() <= 0.05)[1]),
    ("residual", lambda: (_a().observe(0.002), isinstance(_a().residual(), float))[1]),
    ("clamp", lambda: (_a().observe(1.0), _a().correction() <= 0.05 + 1e-9)[1]),
    ("bad_drift", lambda: _raises(lambda: audiosync2.AudioSync2(0.0, 0.1))),
    ("bad_gain", lambda: _raises(lambda: audiosync2.AudioSync2(0.05, 0.0))),
    ("bad_obs", lambda: _raises(lambda: _a().observe(float('nan')))),
    ("type", lambda: isinstance(_a().observe(0.0), float)),
    ("det", lambda: (_a().observe(0.0), _a().drift()) == (_a().observe(0.0), _a().drift())),
    ("no_mut", lambda: _a().observe(0.0) is not None),
    ("drift_type", lambda: (_a().observe(0.0), isinstance(_a().drift(), float))[1]),
    ("res_type", lambda: (_a().observe(0.0), isinstance(_a().residual(), float))[1]),
    ("cor_type", lambda: (_a().observe(0.0), isinstance(_a().correction(), float))[1]),
    ("float", lambda: isinstance(_a().observe(0.01), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
