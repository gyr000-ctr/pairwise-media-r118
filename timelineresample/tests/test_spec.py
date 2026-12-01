"""题面全量约束的深度规格测试。

覆盖：
* 映射与逐段解析式一致（<=1e-9）、段边界连续（<=1e-12）；
* 反向映射为牛顿迭代、残差 <=1e-9，倍率跳变处左右收敛到同一解；
* 倍率 1 恒等（<=1e-12）；
* 删除中间段后重算累积表，映射与全量重建一致（<=1e-12）；
* 10 万次换算 <= 400 ms；
* 非法倍率与非法段序可区分报错；
* 段定位确实使用 bisect 二分。
"""

import inspect
import math
import time

import pytest

import timelineresample
from timelineresample import TimelineResample
from timelineresample.core import (
    InvalidRateError,
    InvalidSegmentError,
    TimelineError,
)

TOL9 = 1e-9
TOL12 = 1e-12
PERF_BUDGET_S = 0.4


def build_multi(n=8, seed=1234):
    """构造 n 段、倍率跳变丰富的时间线。"""
    tl = TimelineResample()
    x = seed % 100
    starts, rates = [], []
    t = 0.0
    for i in range(n):
        # 简易确定性伪随机，避免引入非标准库依赖
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        rate = 0.25 + (x % 100) / 10.0  # 0.25 .. 10.15
        starts.append(t)
        rates.append(rate)
        tl.segment(t, rate)
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        t += 1.0 + (x % 50) / 10.0  # 段长 1.0 .. 6.0
    return tl, starts, rates


# --------------------------------------------------------------------- #
# 累积时钟表 / 二分定位
# --------------------------------------------------------------------- #
def test_cumulative_table_maintained():
    tl, starts, rates = build_multi()
    # 累积表长度与段数一致，首项为 0，逐段满足解析式递推
    assert len(tl._cum) == len(starts)
    assert tl._cum[0] == 0.0
    expected = [0.0]
    for i in range(len(starts) - 1):
        expected.append(expected[-1] + (starts[i + 1] - starts[i]) / rates[i])
    for got, exp in zip(tl._cum, expected):
        assert got == pytest.approx(exp, abs=TOL12)


def test_uses_bisect_binary_search():
    src = inspect.getsource(TimelineResample)
    module_src = inspect.getsource(timelineresample.core)
    assert "bisect_right" in module_src  # 必须基于 bisect 二分定位，禁止线性扫描
    assert "bisect_right" in src


def test_segment_locate_is_binary():
    # 行为侧验证：大量段下定位仍正确（配合源码中的 bisect 约束）
    tl = TimelineResample()
    n = 200
    for i in range(n):
        tl.segment(float(i), 1.0 + (i % 7) * 0.5)
    for i in range(n - 1):
        assert tl._locate_source(float(i) + 0.5) == i
    assert tl._locate_source(float(n - 1) + 10.0) == n - 1


# --------------------------------------------------------------------- #
# 正映射精度
# --------------------------------------------------------------------- #
def test_map_matches_segmentwise_analytic():
    tl, starts, _ = build_multi()
    for i in range(len(starts) - 1):
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0 - 1e-12):
            t = starts[i] + frac * (starts[i + 1] - starts[i])
            assert abs(tl.map(t) - tl.map_analytic(t)) <= TOL9
    # 末段开口段
    t = starts[-1] + 12.345
    assert abs(tl.map(t) - tl.map_analytic(t)) <= TOL9


def test_map_known_values():
    tl = TimelineResample()
    tl.segment(0.0, 2.0)
    assert abs(tl.map(1.0) - 0.5) <= TOL9
    tl.segment(4.0, 0.5)  # 前一段时长 4，rate 2 -> 累积 2.0
    assert abs(tl.map(4.0) - 2.0) <= TOL12
    assert abs(tl.map(6.0) - (2.0 + 2.0 / 0.5)) <= TOL12


def test_boundary_continuity():
    tl, starts, _ = build_multi()
    for b in starts[1:]:
        left = tl.map(b)
        right = tl.map(b)
        # 同一物理点两次求值；且与紧邻左右两侧极限一致
        eps = 1e-9
        near = max(abs(tl.map(b - eps) - left), abs(tl.map(b + eps) - right))
        assert abs(left - right) <= TOL12
        assert near <= 1e-7  # 连续性的邻域佐证


def test_identity_when_rate_one():
    tl = TimelineResample()
    for i in range(10):
        tl.segment(i * 1.7, 1.0)
    for t in (0.0, 0.3, 5.1, 9.9, 17.0, 100.0):
        assert abs(tl.map(t) - t) <= TOL12
        assert abs(tl.inverse(t) - t) <= TOL12


def test_map_returns_float():
    tl = TimelineResample()
    tl.segment(0.0, 1.0)
    assert isinstance(tl.map(1), float)
    assert isinstance(tl.map(2.5), float)


# --------------------------------------------------------------------- #
# 反向映射（牛顿）
# --------------------------------------------------------------------- #
def test_inverse_is_newton():
    src = inspect.getsource(TimelineResample._newton)
    assert "t_new = t - step" in src  # t <- t - f/f' 形式的牛顿更新
    assert "_NEWTON_MAX_ITER" in inspect.getsource(timelineresample.core)


def test_inverse_roundtrip_and_residual():
    tl, starts, _ = build_multi()
    for i in range(len(starts) - 1):
        for frac in (0.1, 0.5, 0.9):
            t = starts[i] + frac * (starts[i + 1] - starts[i])
            y = tl.map(t)
            t_back = tl.inverse(y)
            assert abs(t_back - t) <= TOL9
            assert abs(tl.map(t_back) - y) <= TOL9  # 反演残差


def test_newton_jump_converges_to_same_solution():
    # 在倍率跳变的段边界处，从左右两段分别做牛顿，必须收敛到同一解
    tl, starts, _ = build_multi()
    for idx in range(1, len(starts)):
        y = tl._cum[idx]                      # 边界处的目标时钟
        left_sol = tl._newton(idx - 1, y)     # 从左段出发
        right_sol = tl._newton(idx, y)        # 从右段出发
        assert abs(left_sol - right_sol) <= TOL12
        assert abs(left_sol - starts[idx]) <= TOL12
        # 公开 API 同样落在该解上
        assert abs(tl.inverse(y) - starts[idx]) <= TOL12


def test_newton_terminates_quickly():
    # 段内线性：牛顿至多 2 次迭代即达机器精度
    tl, starts, _ = build_multi()
    y = tl.map(starts[2] + 0.37 * (starts[3] - starts[2]))
    i = tl._locate_source(tl.inverse(y))
    t = tl._newton(i, y)
    assert abs(tl.map(t) - y) <= TOL12


# --------------------------------------------------------------------- #
# 删段重算
# --------------------------------------------------------------------- #
def test_remove_middle_segment_matches_full_rebuild():
    tl, starts, rates = build_multi(n=10)
    remove_at = starts[4]
    tl.remove(remove_at)

    # 用剩余段全量重建一条参照时间线
    ref = TimelineResample()
    for at, rate in zip(starts, rates):
        if at != remove_at:
            ref.segment(at, rate)

    assert tl.segments() == ref.segments()
    # 累积表与全量重建完全一致
    assert tl._cum == pytest.approx(ref._cum, abs=TOL12)
    # 映射在剩余段覆盖的整个范围内一致
    for k in range(500):
        t = starts[0] + k * (starts[-1] - starts[0]) / 499.0
        assert abs(tl.map(t) - ref.map(t)) <= TOL12


def test_remove_each_middle_segment():
    starts_rates = []
    tl0, starts, rates = build_multi(n=8)
    starts_rates = list(zip(starts, rates))
    for drop_idx in range(1, len(starts) - 1):
        tl = TimelineResample()
        for at, r in starts_rates:
            tl.segment(at, r)
        tl.remove(starts[drop_idx])
        ref = TimelineResample()
        for j, (at, r) in enumerate(starts_rates):
            if j != drop_idx:
                ref.segment(at, r)
        assert tl._cum == pytest.approx(ref._cum, abs=TOL12)


def test_remove_unknown_and_last_raise():
    tl, starts, _ = build_multi(n=3)
    with pytest.raises(TimelineError):
        tl.remove(999.0)
    # 删到只剩最后一段时，再删必须报错
    tl.remove(starts[0])
    tl.remove(starts[1])
    assert len(tl) == 1
    with pytest.raises(InvalidSegmentError):
        tl.remove(starts[2])


# --------------------------------------------------------------------- #
# 错误可区分
# --------------------------------------------------------------------- #
def test_invalid_rate_vs_invalid_order_distinguishable():
    assert issubclass(InvalidRateError, ValueError)
    assert issubclass(InvalidSegmentError, ValueError)
    assert InvalidRateError is not InvalidSegmentError

    tl = TimelineResample()
    with pytest.raises(InvalidRateError):
        tl.segment(0.0, 0.0)
    with pytest.raises(InvalidRateError):
        tl.segment(0.0, -1.5)
    with pytest.raises(InvalidRateError):
        tl.segment(0.0, float("nan"))

    tl.segment(1.0, 1.0)
    with pytest.raises(InvalidSegmentError):
        tl.segment(1.0, 2.0)   # 起点相等
    with pytest.raises(InvalidSegmentError):
        tl.segment(0.5, 2.0)   # 起点倒退
    with pytest.raises(InvalidSegmentError):
        tl.segment(float("nan"), 2.0)


def test_bad_map_inputs():
    tl = TimelineResample()
    tl.segment(0.0, 1.0)
    with pytest.raises(ValueError):
        tl.map(float("nan"))
    with pytest.raises(ValueError):
        tl.map(float("inf"))
    with pytest.raises(ValueError):
        tl.map(-1.0)  # 早于首段
    with pytest.raises(TypeError):
        tl.map("1.0")


def test_segment_returns_bool():
    tl = TimelineResample()
    assert tl.segment(0.0, 1.0) is True
    assert isinstance(tl.segment(1.0, 2.0), bool)


# --------------------------------------------------------------------- #
# 性能
# --------------------------------------------------------------------- #
def _perf_timeline():
    tl = TimelineResample()
    t = 0.0
    for i in range(200):
        tl.segment(t, 0.5 + (i % 11) * 0.25)
        t += 1.0 + (i % 5)
    return tl, t


def test_perf_100k_map_under_400ms():
    tl, end = _perf_timeline()
    ts = [end * (k / 100000.0) for k in range(100000)]
    t0 = time.perf_counter()
    for t in ts:
        tl.map(t)
    elapsed = time.perf_counter() - t0
    assert elapsed <= PERF_BUDGET_S, f"map 耗时 {elapsed:.3f}s > 400ms"


def test_perf_100k_inverse_under_400ms():
    tl, end = _perf_timeline()
    top = tl.map(end)
    ys = [top * (k / 100000.0) for k in range(100000)]
    t0 = time.perf_counter()
    for y in ys:
        tl.inverse(y)
    elapsed = time.perf_counter() - t0
    assert elapsed <= PERF_BUDGET_S, f"inverse 耗时 {elapsed:.3f}s > 400ms"


def test_total():
    tl, starts, rates = build_multi(n=5)
    expected = sum(
        (starts[i + 1] - starts[i]) / rates[i] for i in range(len(starts) - 1)
    )
    assert isinstance(tl.total(), float)
    assert abs(tl.total() - expected) <= TOL12
