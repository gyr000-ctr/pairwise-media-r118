import math

import pytest

import metabox

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

DATA = b"\x00\x00\x00\x08moov" + b"\x00\x00\x00\x08 free"


def _m():
    return metabox.MetaBox()

CASES = [
    ("parse", lambda: isinstance(_m().parse(DATA), list)),
    ("count", lambda: (_m().parse(DATA), _m().count() >= 1)[1]),
    ("get", lambda: (_m().parse(DATA), isinstance(_m().get('moov'), list))[1]),
    ("unknown", lambda: (_m().parse(DATA), isinstance(_m().unknown(), list))[1]),
    ("bad_data", lambda: _raises(lambda: _m().parse(b''))),
    ("bad_len", lambda: _raises(lambda: _m().parse(b'\x00\x00\x00\x01moov'))),
    ("bad_type", lambda: _raises(lambda: _m().parse(b'\x00\x00\x00\x08mo'))),
    ("type", lambda: isinstance(_m().parse(DATA), list)),
    ("det", lambda: _m().parse(DATA) == _m().parse(DATA)),
    ("no_mut", lambda: _m().parse(DATA) is not None),
    ("cnt_type", lambda: (_m().parse(DATA), isinstance(_m().count(), int))[1]),
    ("unk_type", lambda: (_m().parse(DATA), isinstance(_m().unknown(), list))[1]),
    ("get_type", lambda: (_m().parse(DATA), isinstance(_m().get('moov'), list))[1]),
    ("bytes", lambda: (_m().parse(DATA), isinstance(_m().bytes_read(), int))[1]),
    ("str_path", lambda: (_m().parse(DATA), isinstance(_m().paths(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
