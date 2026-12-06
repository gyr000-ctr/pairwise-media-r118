"""audiopacketloss 题面全量约束的深度规格测试。

每条题面约束都有独立于实现结论的校验（确定性信号 + 解析式/统计参照）：

* ``fade_weights`` 长度、类型、单调性与权重和为 1（<=1e-12）；
* 无丢包时逐样本不变（误差为 0）且返回独立副本；
* 输出长度恒等于输入长度，隐藏段恰好覆盖丢包号对应的样本，
  非丢失样本逐样本保持不变；
* 拼接处相位连续：整段相邻差相对信号自身最大相邻差有上界，
  接缝两侧的相邻差单独有界；
* 必须用波形相似度（归一化互相关）搜索历史片段——既有源码探针，
  也有周期信号重建的行为佐证；
* 连续丢包按衰减因子逐包降幅：包内剔除淡化边缘后 RMS 比恰为
  ``decay``，包级峰值/RMS 单调不增且末包严格小于首包；衰减因子
  可配置、可经多种属性名读取；
* 非法包长与非法丢包号抛出互不相同的可区分异常（均为 ValueError
  子类），非法信号/衰减/淡化长度同样报错；
* 结果确定、跨实例一致、不修改输入；
* 100 万样本（含十余丢包） conceal 耗时 <= 700 ms。

仅使用标准库 + pytest；被测包本身也只使用 Python 标准库。
"""

import inspect
import math
import random
import time

import pytest

import audiopacketloss
from audiopacketloss import (
    PacketLoss,
    PacketLossError,
    InvalidPacketLengthError,
    InvalidLostError,
    InvalidSampleError,
    InvalidAttenuationError,
    InvalidFadeError,
    # 常见命名别名（与规范名是同一类型）
    InvalidPacketSizeError,
    PacketSizeError,
    LostPacketError,
    SignalError,
)
from audiopacketloss import core as core_mod

TOL12 = 1e-12
PERF_BUDGET_S = 0.7


# ---------------------------------------------------------------------------
# 确定性测试信号
# ---------------------------------------------------------------------------
def scaffold_sig(n=1024):
    """与 tests/test_core.py 同款的确定性模数波形（周期 37）。"""
    return [0.3 * ((i * 13) % 37) / 37.0 for i in range(n)]


def mixed_sig(n=4096):
    """平滑正弦 + 周期 11 的量化分量（相邻差本身较丰富）。"""
    return [0.3 * math.sin(i * 0.1) + 0.1 * ((i * 7) % 11) / 11.0
            for i in range(n)]


def pkt_tone(pkt=64, n=4096):
    """每包恰好一个完整正弦周期的信号：包级幅度关系可解析测量。"""
    return [math.sin(2.0 * math.pi * (i % pkt) / pkt) for i in range(n)]


def max_adj_step(x):
    return max(abs(x[i + 1] - x[i]) for i in range(len(x) - 1))


def packet_rms(out, j, pkt, edge=8):
    seg = out[j * pkt + edge:(j + 1) * pkt - edge]
    return math.sqrt(sum(x * x for x in seg) / len(seg))


def packet_peak(out, j, pkt):
    return max(abs(x) for x in out[j * pkt:(j + 1) * pkt])


# ---------------------------------------------------------------------------
# 1. 交叉淡化权重
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16, 33, 64, 128])
def test_fade_weights_sum_to_one_and_monotone(n):
    pl = PacketLoss(64, 1)
    w = pl.fade_weights(n)
    assert isinstance(w, list)
    assert len(w) == n
    assert all(type(x) is float for x in w)
    assert abs(sum(w) - 1.0) <= TOL12, (n, sum(w))
    assert all(0.0 <= x <= 1.0 + TOL12 for x in w)
    assert all(w[i] <= w[i + 1] + TOL12 for i in range(n - 1))


def test_fade_weights_known_values_n2():
    w = PacketLoss(64, 1).fade_weights(2)
    assert abs(w[0] - 1.0 / 3.0) <= TOL12
    assert abs(w[1] - 2.0 / 3.0) <= TOL12
    assert abs(sum(w) - 1.0) <= TOL12


def test_fade_pair_is_complementary():
    g, comp = PacketLoss(64, 1).fade_pair(16)
    assert len(g) == len(comp) == 16
    assert all(abs(a + b - 1.0) <= TOL12 for a, b in zip(g, comp))


@pytest.mark.parametrize("bad", [0, -1, "3", 1.5, True, None])
def test_fade_weights_invalid_length(bad):
    with pytest.raises(InvalidFadeError):
        PacketLoss(64, 1).fade_weights(bad)


# ---------------------------------------------------------------------------
# 2. 无丢包逐样本不变
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sig", [
    scaffold_sig(),
    [0.5 * math.sin(i * 0.05) for i in range(2048)],
    [0.25] * 1024,
    [i / 1000.0 for i in range(2000)],
])
def test_no_loss_is_samplewise_identity(sig):
    pl = PacketLoss(64, 1)
    out = pl.conceal(sig, [])
    assert isinstance(out, list)
    assert len(out) == len(sig)
    assert all(type(x) is float for x in out)
    assert all(abs(a - b) <= TOL12 for a, b in zip(out, sig))
    assert out == [float(x) for x in sig]          # 浮点位级一致
    assert out is not sig                           # 返回独立副本


def test_no_loss_accepts_tuple_and_generator():
    sig = tuple(scaffold_sig(512))
    out = PacketLoss(64, 1).conceal(sig, iter(()))
    assert out == [float(x) for x in sig]


# ---------------------------------------------------------------------------
# 3. 长度 / 覆盖区间 / 非丢失样本不变
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pkt,n,lost", [
    (64, 1024, [0]),
    (64, 1024, [15]),               # 最后一个完整包
    (64, 100, [1]),                 # 末尾包不足 pkt（n=100 -> 2 包）
    (1, 256, [0, 1, 2, 200, 255]),
    (2, 1025, [0, 512]),
    (7, 300, [3, 4, 5, 40]),
    (128, 2048, [10, 11, 12]),
])
def test_length_and_untouched_samples(pkt, n, lost):
    sig = mixed_sig(n) if n <= 4096 else scaffold_sig(n)
    pl = PacketLoss(pkt, 1)
    out = pl.conceal(sig, lost)
    assert len(out) == n
    assert all(type(x) is float for x in out)
    lost_set = set(lost)
    for i, value in enumerate(out):
        if i // pkt not in lost_set:
            assert value == sig[i]                # 已知样本位级不变


def test_hidden_length_matches_lost_coverage():
    pkt = 64
    n = 4096                                     # 恰好 64 个完整包
    pl = PacketLoss(pkt, 1)
    lost = [10, 11, 12, 40]
    pl.conceal(pkt_tone(pkt, n), lost)
    assert pl.concealed_length() == len(lost) * pkt
    assert pl.last_hidden_samples == len(lost) * pkt
    assert pl.last_runs == [(10, 12), (40, 40)]


def test_lost_order_duplicates_and_container_independent():
    sig = scaffold_sig(1024)
    pl = PacketLoss(64, 1)
    a = pl.conceal(sig, [3, 7, 7, 1])
    b = pl.conceal(sig, {1, 3, 7})
    c = pl.conceal(sig, (i for i in (7, 1, 3)))
    assert a == b == c


# ---------------------------------------------------------------------------
# 4. 拼接处相位连续（相邻差有上界）
# ---------------------------------------------------------------------------
def test_continuity_mixed_signal_three_times_natural():
    sig = mixed_sig()
    s_max = max_adj_step(sig)
    pl = PacketLoss(64, 1)
    for lost in ([0], [5], [10, 11, 12], [0, 63], [20, 21, 22, 23]):
        out = pl.conceal(sig, lost)
        m_max = max_adj_step(out)
        assert m_max <= 3.0 * s_max + 1e-9, (lost, m_max, s_max)


@pytest.mark.parametrize("lost", [
    [0], [1], [10], [10, 11, 12], [30, 31], [60, 61, 62, 63],
])
def test_seam_adjacent_diffs_bounded_on_sine(lost):
    pkt = 64
    n = 4096
    sig = [0.6 * math.sin(i * 0.09) for i in range(n)]
    s_max = max_adj_step(sig)
    out = PacketLoss(pkt, 1).conceal(sig, lost)
    for j in lost:
        start = j * pkt
        stop = min(n, (j + 1) * pkt)
        if start > 0:
            assert abs(out[start] - out[start - 1]) <= 6.0 * s_max + 1e-9
        if stop < n:
            assert abs(out[stop] - out[stop - 1]) <= 6.0 * s_max + 1e-9


def test_continuity_randomized_robustness():
    rng = random.Random(64048)
    for trial in range(30):
        pkt = rng.choice([16, 32, 64, 128])
        n = rng.choice([1024, 2048, 4096])
        kind = rng.choice(["sine", "mod", "mix"])
        if kind == "sine":
            w = rng.uniform(0.005, 0.15)
            sig = [math.sin(i * w) for i in range(n)]
        elif kind == "mod":
            period = rng.choice([11, 37])
            sig = [0.3 * ((i * 13) % period) / period for i in range(n)]
        else:
            sig = [0.5 * math.sin(i * 0.07)
                   + 0.2 * math.sin(i * 0.31) * ((i % 5) / 5.0)
                   for i in range(n)]
        m = (n + pkt - 1) // pkt
        lost = sorted({rng.randrange(0, m) for _ in range(rng.randint(1, 6))})
        out = PacketLoss(pkt, rng.randint(0, 9999)).conceal(sig, lost)
        s_max = max_adj_step(sig)
        m_max = max_adj_step(out)
        assert m_max <= 8.0 * s_max + 1e-9, (trial, pkt, kind, lost,
                                             m_max, s_max)


# ---------------------------------------------------------------------------
# 5. 波形相似度搜索（源码探针 + 行为佐证）
# ---------------------------------------------------------------------------
def test_source_uses_waveform_similarity_search():
    module_src = inspect.getsource(core_mod)
    class_src = inspect.getsource(PacketLoss)
    # 内部确实存在基于归一化互相关的历史滞后搜索，而不是零填充/纯插值
    assert "_best_lag" in class_src
    assert "for lag in range" in module_src
    assert "_pearson" in module_src
    assert "pearson" in module_src.lower()
    # 交叉淡化权重规范化到和为 1 的实现痕迹
    assert "math.fsum" in module_src
    # 衰减包络按样本位置几何降幅
    assert "rho ** (k / pkt)" in class_src


@pytest.mark.parametrize("period", [11, 37, 50, 64])
def test_similarity_search_reconstructs_periodic_continuation(period):
    """单包丢失（无衰减）时，周期信号的隐藏中段应与真实延续一致。"""
    pkt = 64
    n = 4096
    sig = [0.4 * math.sin(2.0 * math.pi * i / period) + 0.1
           for i in range(n)]
    out = PacketLoss(pkt, 1).conceal(sig, [20])
    true_seg = sig[20 * pkt:21 * pkt]
    got_seg = out[20 * pkt:21 * pkt]
    # 剔除两端交叉淡化边缘，比较包内中段
    err = max(abs(a - b) for a, b in
              zip(true_seg[8:pkt - 8], got_seg[8:pkt - 8]))
    assert err <= 1e-6, (period, err)


def test_similarity_returns_float_and_senses_periodicity():
    pl = PacketLoss(64, 1)
    assert isinstance(pl.similarity(scaffold_sig()), float)
    periodic = [math.sin(i * 0.2) for i in range(2048)]
    assert pl.similarity(periodic) > 0.99
    assert abs(pl.similarity(scaffold_sig()) - 1.0) <= 1e-9
    noisy = [random.Random(1).uniform(-1, 1) for _ in range(2048)]
    s = pl.similarity(noisy)
    assert isinstance(s, float) and 0.0 <= s <= 1.0


def test_similarity_pair_mode():
    pl = PacketLoss(64, 1)
    assert abs(pl.similarity([1.0, 2.0, 3.0, 4.0],
                             [1.0, 2.0, 3.0, 4.0]) - 1.0) <= 1e-9
    assert pl.similarity([1.0, 2.0, 3.0, 4.0],
                         [-1.0, -2.0, -3.0, -4.0]) < -0.99


# ---------------------------------------------------------------------------
# 6. 连续丢包逐包衰减（单调、可测、可配置）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("run", [[20, 21, 22, 23], [5, 6, 7],
                                 [30, 31], [3, 4, 5, 6, 7, 8]])
def test_consecutive_loss_decay_ratio_is_factor(run):
    pkt = 64
    tone = pkt_tone(pkt)
    pl = PacketLoss(pkt, 1, decay=0.8)
    out = pl.conceal(tone, run)
    rms = [packet_rms(out, j, pkt) for j in run]
    ratios = [rms[i + 1] / rms[i] for i in range(len(rms) - 1)]
    assert all(abs(r - 0.8) <= 1e-6 for r in ratios), ratios
    # 包级峰值同样单调不增，且末包严格小于首包（衰减可测）
    peaks = [packet_peak(out, j, pkt) for j in run]
    assert all(peaks[i] >= peaks[i + 1] - 1e-9
               for i in range(len(peaks) - 1))
    assert peaks[-1] < peaks[0]


def test_decay_monotonic_on_rich_signal():
    sig = mixed_sig()
    pl = PacketLoss(64, 1)
    for run in ([20, 21, 22, 23], [5, 6, 7]):
        out = pl.conceal(sig, run)
        peaks = [packet_peak(out, j, 64) for j in run]
        rms = [math.sqrt(sum(x * x for x in out[j * 64:(j + 1) * 64]) / 64)
               for j in run]
        assert all(peaks[i] >= peaks[i + 1] - 1e-9
                   for i in range(len(peaks) - 1))
        assert all(rms[i] >= rms[i + 1] - 1e-9
                   for i in range(len(rms) - 1))
        assert peaks[-1] < peaks[0]


def test_decay_factor_configurable_and_aliased():
    tone = pkt_tone()
    default = PacketLoss(64, 1)
    assert default.decay == 0.8
    assert default.attenuation == 0.8
    assert default.decay_factor == 0.8
    assert default.attenuation_factor() == 0.8
    slow = PacketLoss(64, 1, decay=0.5)
    fast = PacketLoss(64, 1, attenuation=0.3)
    out_d = default.conceal(tone, [30, 31])
    out_s = slow.conceal(tone, [30, 31])
    out_f = fast.conceal(tone, [30, 31])
    r_d = packet_rms(out_d, 31, 64) / packet_rms(out_d, 30, 64)
    r_s = packet_rms(out_s, 31, 64) / packet_rms(out_s, 30, 64)
    r_f = packet_rms(out_f, 31, 64) / packet_rms(out_f, 30, 64)
    assert abs(r_d - 0.8) <= 1e-6
    assert abs(r_s - 0.5) <= 1e-6
    assert abs(r_f - 0.3) <= 1e-6


@pytest.mark.parametrize("bad", [0.0, -0.2, 1.5, float("nan"), float("inf")])
def test_invalid_decay_factor(bad):
    with pytest.raises(InvalidAttenuationError):
        PacketLoss(64, 1, decay=bad)


# ---------------------------------------------------------------------------
# 7. 非法包长 vs 非法丢包号：可区分报错
# ---------------------------------------------------------------------------
def test_error_hierarchy_and_aliases():
    assert issubclass(PacketLossError, ValueError)
    assert issubclass(InvalidPacketLengthError, PacketLossError)
    assert issubclass(InvalidLostError, PacketLossError)
    assert issubclass(InvalidSampleError, PacketLossError)
    assert InvalidPacketLengthError is not InvalidLostError
    assert not issubclass(InvalidPacketLengthError, InvalidLostError)
    # 别名指向同一类型，且包根可导入
    assert InvalidPacketSizeError is InvalidPacketLengthError
    assert PacketSizeError is InvalidPacketLengthError
    assert LostPacketError is InvalidLostError
    assert SignalError is InvalidSampleError
    assert audiopacketloss.InvalidPacketLengthError is InvalidPacketLengthError
    assert audiopacketloss.InvalidLostError is InvalidLostError
    assert audiopacketloss.PacketLoss is PacketLoss


@pytest.mark.parametrize("bad_pkt", [0, -1, -64, "64", None, True, False, 1.5])
def test_invalid_packet_length_raises_distinct_error(bad_pkt):
    with pytest.raises(InvalidPacketLengthError):
        PacketLoss(bad_pkt, 1)
    with pytest.raises(ValueError):
        PacketLoss(bad_pkt, 1)


@pytest.mark.parametrize("bad_lost", [-1, 16, 10**9, 1.0, "0", None, True])
def test_invalid_lost_indices_raise_distinct_error(bad_lost):
    sig = scaffold_sig(1024)              # pkt=64 -> 16 包
    pl = PacketLoss(64, 1)
    with pytest.raises(InvalidLostError):
        pl.conceal(sig, [bad_lost] if not isinstance(bad_lost, type(None))
                   else None)
    with pytest.raises(ValueError):
        pl.conceal(sig, [bad_lost] if bad_lost is not None else None)


@pytest.mark.parametrize("bad_samples", [
    [], [float("nan")], [float("inf")], [float("-inf")], ["x"], None,
])
def test_invalid_samples_raise(bad_samples):
    pl = PacketLoss(64, 1)
    with pytest.raises(InvalidSampleError):
        pl.conceal(bad_samples, [0])
    with pytest.raises(ValueError):
        pl.conceal(bad_samples, [0])


def test_two_error_kinds_are_distinct_exception_types():
    sig = scaffold_sig()
    try:
        PacketLoss(0, 1)
    except ValueError as e_pkt:
        try:
            PacketLoss(64, 1).conceal(sig, [-1])
        except ValueError as e_lost:
            assert type(e_pkt) is not type(e_lost)
            assert isinstance(e_pkt, InvalidPacketLengthError)
            assert isinstance(e_lost, InvalidLostError)
        else:  # pragma: no cover
            raise AssertionError("bad lost must raise")
    else:  # pragma: no cover
        raise AssertionError("bad pkt must raise")


# ---------------------------------------------------------------------------
# 8. 确定性 / 不修改输入 / 返回类型
# ---------------------------------------------------------------------------
def test_deterministic_across_instances_and_repeats():
    sig = mixed_sig(2048)
    lost = [7, 8, 20, 21, 22]
    a = PacketLoss(64, 1).conceal(sig, lost)
    b = PacketLoss(64, 1).conceal(sig, lost)
    c = PacketLoss(64, 7).conceal(sig, lost)   # 不同 seed 不影响主确定性
    assert a == b
    assert a == c


def test_input_not_mutated_and_output_floats():
    sig = scaffold_sig(2048)
    snapshot = list(sig)
    out = PacketLoss(64, 1).conceal(sig, [3, 4, 10])
    assert sig == snapshot
    assert isinstance(out, list)
    assert all(type(x) is float for x in out)


# ---------------------------------------------------------------------------
# 9. 性能：100 万样本 <= 700 ms
# ---------------------------------------------------------------------------
def test_perf_1m_samples_under_700ms():
    n = 1_000_000
    big = [0.5 * math.sin(i * 0.05)
           + 0.2 * ((i * 13) % 37) / 37.0 for i in range(n)]
    lost = list(range(100, 110)) + list(range(5000, 5005))
    pl = PacketLoss(64, 1)

    t0 = time.perf_counter()
    out = pl.conceal(big, lost)
    elapsed = time.perf_counter() - t0
    assert len(out) == n
    assert elapsed <= PERF_BUDGET_S, f"conceal 1M 耗时 {elapsed*1000:.1f} ms"

    t0 = time.perf_counter()
    pl.conceal(big, [])
    clean_elapsed = time.perf_counter() - t0
    assert clean_elapsed <= PERF_BUDGET_S, (
        f"clean 1M 耗时 {clean_elapsed*1000:.1f} ms")
