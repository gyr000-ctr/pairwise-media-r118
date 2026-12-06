"""硬化回归测试：多 run 真实历史锚定、早期大包边界、回绕去点击与
大信号 similarity 预算。这些场景来自 4000-trial 随机战役中旧实现的
真实缺陷（合成历史污染、2~3 点相关退化、起始包重复回绕跳变）。

仅使用标准库 + pytest。
"""

import math
import random
import time

import pytest

from audiopacketloss import PacketLoss

TOL = 1e-6


def _max_step(x):
    return max(abs(x[i + 1] - x[i]) for i in range(len(x) - 1))


def _interior_rms(out, j, pkt, edge):
    seg = out[j * pkt + edge:(j + 1) * pkt - edge]
    return math.sqrt(sum(x * x for x in seg) / len(seg))


def _pkt_tone(pkt, n):
    return [math.sin(2.0 * math.pi * (i % pkt) / pkt) for i in range(n)]


def test_interleaved_runs_use_clean_history_decay_exact():
    """多个连续 run 交错时，后续 run 不得把先前合成段当历史源；
    包对齐周期音上每个 run 的包内 RMS 比必须严格等于衰减因子。"""
    pkt = 32
    n = 1024
    sig = _pkt_tone(pkt, n)
    pl = PacketLoss(pkt, 1, decay=0.9)
    out = pl.conceal(sig, [1, 2, 4, 5, 10, 11])
    assert pl.last_runs == [(1, 2), (4, 5), (10, 11)]
    edge = pkt // 8
    for first, last in pl.last_runs:
        rms = [_interior_rms(out, j, pkt, edge)
               for j in range(first, last + 1)]
        ratios = [rms[i + 1] / rms[i] for i in range(len(rms) - 1)]
        assert ratios, (first, last)
        assert all(abs(r - 0.9) <= TOL for r in ratios), (first, last, ratios)


def test_early_large_packet_run_decay_exact():
    """pkt 大于上下文上限且首个丢失 run 从包 1 开始时，包长重复源
    仍应给出逐包严格衰减（旧实现会选到短窗口虚高相关的滞后）。"""
    pkt = 128
    n = 1024
    sig = _pkt_tone(pkt, n)
    pl = PacketLoss(pkt, 1, decay=0.8)
    out = pl.conceal(sig, [1, 2, 3, 4, 7])
    edge = pkt // 8
    rms = [_interior_rms(out, j, pkt, edge) for j in range(1, 5)]
    ratios = [rms[i + 1] / rms[i] for i in range(3)]
    assert all(abs(r - 0.8) <= TOL for r in ratios), ratios


def test_jittery_slow_sine_early_packet_continuity():
    """极低频正弦叠加逐样本相位抖动、且包 1 即丢（历史仅 64 样本）时，
    输出最大相邻差不得超过信号自身最大步长的 3 倍。"""
    rng = random.Random(113)
    w = 0.01709101947129617
    sig = [math.sin(i * w + rng.uniform(0.0, 0.1)) for i in range(1024)]
    s_max = _max_step(sig)
    out = PacketLoss(64, 1).conceal(sig, [1, 4, 6])
    m_max = _max_step(out)
    assert m_max <= 3.0 * s_max + 1e-9, (m_max, s_max, m_max / s_max)


def test_start_of_signal_repeat_wrap_is_smoothed():
    """信号开头两个包丢失、后续已知包是全局线性趋势段时，重复源窗口
    的循环回绕必须被摊开，最大相邻差保持在绝对小量级。"""
    sig = [i / 512.0 * 2.0 - 1.0 for i in range(512)]
    out = PacketLoss(128, 1, decay=1.0).conceal(sig, [0, 1])
    assert _max_step(out) < 0.05, _max_step(out)


def test_similarity_one_million_samples_under_budget():
    """公开 similarity API 在 100 万样本上也必须远低于 700 ms 预算，
    且返回 [0,1] 内的 float。"""
    n = 1_000_000
    big = [0.5 * math.sin(i * 0.05)
           + 0.2 * ((i * 13) % 37) / 37.0 for i in range(n)]
    pl = PacketLoss(64, 1)
    t0 = time.perf_counter()
    score = pl.similarity(big)
    elapsed = time.perf_counter() - t0
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    assert elapsed <= 0.7, f"similarity 1M 耗时 {elapsed*1000:.1f} ms"


@pytest.mark.parametrize("pkt,lost", [
    (1, [0, 1, 2, 200, 255]),
    (2, [0, 512]),
    (3, [1, 2, 7]),
])
def test_tiny_packet_sizes_remain_valid(pkt, lost):
    """极小包长下长度、非丢失样本不变与确定性仍然成立。"""
    n = 1025 if pkt == 2 else 512
    sig = [0.3 * math.sin(i * 0.11) for i in range(n)]
    pl = PacketLoss(pkt, 1)
    a = pl.conceal(sig, lost)
    b = pl.conceal(sig, lost)
    assert len(a) == n and a == b
    lost_set = set(lost)
    for i, value in enumerate(a):
        if i // pkt not in lost_set:
            assert value == sig[i]
