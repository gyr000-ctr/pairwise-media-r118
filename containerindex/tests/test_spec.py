"""containerindex 题面全量约束的深度规格测试。

每条约束都有独立于被测实现的参照（稳定排序 + 线性扫描 / 暴力 floor），
不读取被测代码的结论作为期望：

* 时间戳有序数组 + bisect 二分；稀疏块索引每块一条；两条路径一致（<=1e-12）；
* 重复时间戳按块序稳定；
* 超出末尾钳制到最后一帧并标记（早于首块钳到第一帧）；
* 按块号反查时间区间与线性扫描一致（<=1e-12）；
* 10 万块 x 1 万次查询 <= 600 ms；
* 非法时间戳与非法块表抛可区分的异常类型（均为 ValueError 子类）。
"""

import inspect
import math
import random
import time

import pytest

import containerindex
from containerindex import (
    ContainerIndex,
    ContainerIndexError,
    InvalidBlockError,
    InvalidTimestampError,
)
from containerindex.core import (
    InvalidBlockTableError,
    BadBlockError,
    BadTimestampError,
)

TOL12 = 1e-12
PERF_BUDGET_S = 0.6


# ---------------------------------------------------------------------------
# 独立参照实现（在本文件内独立编写，不复用被测代码）
# ---------------------------------------------------------------------------
def stable_ordered(blocks):
    """返回按 (时间戳, 原始块号) 稳定排序后的 [(ts, frame, orig), ...]。"""
    indexed = []
    for orig, pair in enumerate(blocks):
        ts, frame = pair
        indexed.append((float(ts), frame, orig))
    return sorted(indexed, key=lambda item: (item[0], item[2]))


def oracle_seek(blocks, t):
    """线性扫描 floor 语义：最大的 ts <= t；越界按题面钳制。"""
    ordered = stable_ordered(blocks)
    chosen = None
    for ts, frame, _orig in ordered:
        if ts <= t:
            chosen = frame
        else:
            break
    if chosen is None:
        return ordered[0][1]  # 早于首块 -> 第一帧
    return chosen            # 超出末尾时循环停在最后一块 -> 最后一帧


def oracle_ranges(blocks):
    """线性扫描参照：每个原始块号 -> 排序邻接区间 [start, next_start)。"""
    ordered = stable_ordered(blocks)
    ranges = {}
    for pos, (ts, _frame, orig) in enumerate(ordered):
        end = ordered[pos + 1][0] if pos + 1 < len(ordered) else ts
        ranges[orig] = (ts, end)
    return ranges


def make_blocks(seed=11, n=200, duplicates=True, shuffled=True):
    """确定性生成时间戳丰富（含重复）的块表。"""
    rng = random.Random(seed)
    ts = [rng.uniform(0.0, 100.0) for _ in range(n)]
    if duplicates:
        for k in (10, 11, 40, 41, 42, n // 2, n // 2 + 1):
            if 0 <= k < n:
                ts[k] = ts[k - 1]
    blocks = [(ts[i], i * 7 + 1) for i in range(n)]
    if shuffled:
        rng.shuffle(blocks)
    return blocks


# ---------------------------------------------------------------------------
# 1. 基本契约 / 返回值 / 确定性 / 不修改输入
# ---------------------------------------------------------------------------
def test_basic_contract_and_types():
    idx = ContainerIndex()
    out = idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])
    assert isinstance(out, list)
    assert out == [(0.0, 0), (1.0, 10), (2.0, 20)]
    assert isinstance(idx.entries(), int)
    assert idx.entries() == 3
    assert len(idx) == 3
    assert isinstance(idx.monotone(), bool)
    assert idx.monotone() is True
    assert isinstance(idx.seek(1.0), int)
    assert idx.seek(1.0) == 10


def test_build_is_deterministic_and_independent_instances():
    blocks = make_blocks(seed=3, n=50)
    r1 = ContainerIndex().build(blocks)
    r2 = ContainerIndex().build(blocks)
    assert r1 == r2
    # 两个实例各自建索引后查询结果一致
    a = ContainerIndex()
    b = ContainerIndex()
    a.build(blocks)
    b.build(blocks)
    for t in (0.0, 25.0, 50.0, 99.0, 200.0):
        assert a.seek(t) == b.seek(t) == oracle_seek(blocks, t)


def test_build_does_not_mutate_input_and_returns_fresh_list():
    blocks = [(2.0, 2), (0.0, 0), (1.0, 1)]
    snapshot = list(blocks)
    idx = ContainerIndex()
    out = idx.build(blocks)
    assert blocks == snapshot
    assert out == [(0.0, 0), (1.0, 1), (2.0, 2)]
    out.append(("junk",))
    out[0] = ("mutated",)
    # 索引内部与再次 build 不受返回值改动影响
    assert idx.sorted_blocks() == [(0.0, 0), (1.0, 1), (2.0, 2)]
    assert ContainerIndex().build(blocks) == [(0.0, 0), (1.0, 1), (2.0, 2)]


def test_accepts_generator_input():
    idx = ContainerIndex()
    out = idx.build((float(i), i * 2) for i in range(10))
    assert out == [(float(i), i * 2) for i in range(10)]
    assert idx.entries() == 10
    assert idx.seek(4.9) == 8


def test_cross_instance_shared_state_smoke_pattern():
    # 随仓库 test_core.py 的写法：build 与 seek 落在不同的临时实例上。
    ContainerIndex._latest = None  # 隔离类级共享
    b = [(0.0, 0), (1.0, 10), (2.0, 20)]
    assert ContainerIndex().build(b) == b
    assert ContainerIndex().seek(1.0) == 10
    assert ContainerIndex().seek(99.0) == 20
    assert ContainerIndex().entries() == 3


# ---------------------------------------------------------------------------
# 2. 必须使用 bisect 二分（源码约束 + 行为佐证）
# ---------------------------------------------------------------------------
def test_source_uses_bisect_binary_search():
    import containerindex.core as core_mod

    module_src = inspect.getsource(core_mod)
    class_src = inspect.getsource(ContainerIndex)
    assert "bisect_right" in module_src
    assert "bisect_right" in class_src
    # 关键定位方法体内确实调用二分，而不是线性遍历
    seek_src = inspect.getsource(ContainerIndex._locate)
    assert "bisect_right" in seek_src


def test_large_monotone_matches_linear_floor():
    n = 2000
    blocks = [(float(i) * 0.5, i) for i in range(n)]
    idx = ContainerIndex()
    idx.build(blocks)
    for k in range(0, n, 7):
        t = k * 0.5
        assert idx.seek(t) == k
        assert idx.seek(t + 0.25) == k
    assert idx.seek(float(n)) == n - 1  # 超出末尾钳制


# ---------------------------------------------------------------------------
# 3. 时间戳有序数组 + 重复时间戳稳定
# ---------------------------------------------------------------------------
def test_sorted_array_is_timestamp_ordered_and_stable_for_duplicates():
    blocks = [(1.0, 100), (0.0, 10), (1.0, 200), (2.0, 300), (1.0, 300)]
    idx = ContainerIndex()
    built = idx.build(blocks)
    assert built == [
        (0.0, 10),
        (1.0, 100),
        (1.0, 200),
        (1.0, 300),
        (2.0, 300),
    ]
    # 内部有序数组严格非递减
    ts = idx.timestamps()
    assert ts == sorted(ts)
    # 同时间组内原始块号按输入块序稳定：1.0 组在输入中的下标依次为 0, 2, 4
    entries = idx.block_entries()
    group_1 = [e[3] for e in entries if e[0] == 1.0]
    assert group_1 == [0, 2, 4]
    # monotone 报告原始顺序确实有倒退
    assert idx.monotone() is False


def test_duplicate_timestamp_seek_matches_linear_scan():
    rng = random.Random(21)
    for trial in range(60):
        n = rng.randint(1, 80)
        blocks = []
        for i in range(n):
            # 大量重复，时间戳只取少量离散值
            blocks.append((float(rng.randint(0, 5)), i))
        rng.shuffle(blocks)
        idx = ContainerIndex()
        idx.build(blocks)
        for t in [float(v) for v in range(-1, 7)] + [rng.random() * 6 for _ in range(20)]:
            assert idx.seek(t) == oracle_seek(blocks, t), (trial, blocks, t)


def test_all_equal_timestamps_are_stable_and_degenerate_ranges():
    blocks = [(5.0, i) for i in range(100)]
    idx = ContainerIndex()
    idx.build(blocks)
    assert idx.timestamps() == [5.0] * 100
    # floor(5.0) 落到同时间组最后一块（块序最靠后）
    assert idx.seek(5.0) == 99
    assert idx.seek(4.0) == 0       # 早于首块 -> 第一帧
    assert idx.seek(6.0) == 99      # 超末尾 -> 最后一帧
    for i in range(100):
        assert idx.block_range(i) == (5.0, 5.0)


# ---------------------------------------------------------------------------
# 4. 两条路径结果一致（<= 1e-12）
# ---------------------------------------------------------------------------
def test_two_paths_agree_random():
    blocks = make_blocks(seed=101, n=300)
    idx = ContainerIndex()
    idx.build(blocks)

    # 两条独立维护的时间键数组逐元素相等
    assert idx._timestamps == idx._starts

    queries = [-10.0, -1.0, 0.0]
    rng = random.Random(7)
    queries += [rng.uniform(-5.0, 110.0) for _ in range(500)]
    queries += [100.0, 100.0000000001, 101.0, 1e9]

    for t in queries:
        via_seek = idx.seek(t)
        via_array = idx.seek_via_array(t)
        via_index = idx.seek_via_index(t)
        assert via_array == via_index
        assert via_seek == via_array
        # 容差形式（帧为整数时等价于相等；数值帧时满足 <=1e-12）
        assert abs(float(via_seek) - float(via_index)) <= TOL12
        info_frame, clamped = idx.seek_info(t)
        assert info_frame == via_seek
        assert clamped == (t > idx.timestamps()[-1])


def test_two_paths_agree_on_dense_boundaries():
    blocks = [(i * 1e-6, i) for i in range(1000)]
    idx = ContainerIndex()
    idx.build(blocks)
    for i in range(1000):
        b = float(i) * 1e-6
        for t in (b, b - 1e-12, b + 1e-12, b + 0.4e-6):
            a = idx.seek_via_array(t)
            c = idx.seek_via_index(t)
            assert abs(float(a) - float(c)) <= TOL12


# ---------------------------------------------------------------------------
# 5. 超出末尾钳制 + 标记；早于首块钳制第一帧
# ---------------------------------------------------------------------------
def test_past_end_clamps_to_last_frame_and_marks():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])

    assert idx.seek(99.0) == 20
    assert idx.clamped() is True
    assert idx.is_clamped() is True
    assert idx.last_clamped is True
    assert idx.clamp_side() == 1
    assert idx.last_block_no() == 2
    assert idx.seek_info(99.0) == (20, True)

    # 超大有限值同样钳制
    assert idx.seek(1e18) == 20
    assert idx.clamped() is True


def test_exact_last_timestamp_is_not_clamped():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])
    assert idx.seek(2.0) == 20
    assert idx.clamped() is False
    assert idx.last_clamped is False
    assert idx.clamp_side() == 0
    assert idx.seek_info(2.0) == (20, False)


def test_before_first_clamps_to_first_frame_without_end_mark():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])
    assert idx.seek(-1.0) == 0
    assert isinstance(idx.seek(-1.0), int)
    assert idx.clamped() is False          # 只有“超出末尾”才置 clamped
    assert idx.last_before is True
    assert idx.clamp_side() == -1
    assert idx.last_block_no() == 0
    assert idx.seek_info(-5.0) == (0, False)


def test_marker_resets_between_queries():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])
    idx.seek(99.0)
    assert idx.clamped() is True
    idx.seek(0.5)
    assert idx.clamped() is False
    assert idx.clamp_side() == 0
    idx.seek(-3.0)
    assert idx.clamped() is False
    assert idx.clamp_side() == -1


# ---------------------------------------------------------------------------
# 6. 按块号反查时间区间，与线性扫描一致（<= 1e-12）
# ---------------------------------------------------------------------------
def test_block_range_matches_linear_scan_shuffled():
    blocks = make_blocks(seed=77, n=500)
    idx = ContainerIndex()
    idx.build(blocks)
    oracle = oracle_ranges(blocks)

    assert idx.entries() == len(blocks)
    for orig in range(len(blocks)):
        got = idx.block_range(orig)
        want = oracle[orig]
        assert abs(got[0] - want[0]) <= TOL12, (orig, got, want)
        assert abs(got[1] - want[1]) <= TOL12, (orig, got, want)
        # 别名全部指向同一语义
        assert idx.block_interval(orig) == got
        assert idx.block_time_range(orig) == got
        assert idx.time_range(orig) == got
        assert idx.block_span(orig) == got
        assert idx.range_of_block(orig) == got
        assert idx.get_block_range(orig) == got
        assert idx.interval(orig) == got
        # 完整条目携带的帧就是该原始块的帧
        start, end, frame = idx.block_entry(orig)
        assert (start, end) == got
        assert frame == blocks[orig][1]
        assert idx.block_frame(orig) == blocks[orig][1]
        assert idx.block_start(orig) == got[0]
        assert idx.block_end(orig) == got[1]


def test_block_range_monotone_matches_input_order_scan():
    # 单调（含相等）输入下，排序邻接区间与“按输入顺序线性扫描”完全一致
    blocks = [(float(i), i * 3) for i in range(300)]
    blocks[50] = (49.0, 150)   # 制造一个重复时间戳（非递减）
    idx = ContainerIndex()
    idx.build(blocks)

    def input_order_range(i):
        start = blocks[i][0]
        end = blocks[i + 1][0] if i + 1 < len(blocks) else start
        return float(start), float(end)

    for i in range(len(blocks)):
        got = idx.block_range(i)
        want = input_order_range(i)
        assert abs(got[0] - want[0]) <= TOL12
        assert abs(got[1] - want[1]) <= TOL12
    # 末块退化为 (last, last)
    assert idx.block_range(len(blocks) - 1) == (blocks[-1][0], blocks[-1][0])


def test_block_at_and_jump():
    blocks = [(0.0, 0), (1.0, 10), (2.0, 20)]
    idx = ContainerIndex()
    idx.build(blocks)
    assert idx.block_at(1.0) == 1
    assert idx.block_at(1.5) == 1
    assert idx.block_at(99.0) == 2
    assert idx.block_at(-1.0) == 0
    assert idx.jump_to_block(2) == 20


def test_invalid_block_numbers_raise_distinguishable_block_error():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 1)])
    for bad in (-1, 2, 10**9, 1.0, 0.5, "0", None, True, False):
        with pytest.raises(InvalidBlockError):
            idx.block_range(bad)
        with pytest.raises(InvalidBlockError):
            idx.block_entry(bad)


def test_query_before_build_raises_block_error_for_valid_time():
    # 类级共享回退可能已被同进程其它用例设置；这里隔离到“本进程从未构建”。
    saved = ContainerIndex._latest
    ContainerIndex._latest = None
    try:
        fresh = ContainerIndex()
        with pytest.raises(InvalidBlockError):
            fresh.seek(1.0)
        with pytest.raises(InvalidBlockError):
            fresh.entries()
        with pytest.raises(InvalidBlockError):
            fresh.block_range(0)
    finally:
        ContainerIndex._latest = saved


# ---------------------------------------------------------------------------
# 7. 非法时间戳 vs 非法块表：可区分报错
# ---------------------------------------------------------------------------
def test_invalid_query_timestamps_raise_timestamp_error():
    idx = ContainerIndex()
    idx.build([(0.0, 0), (1.0, 1)])
    for bad in (float("nan"), "1.0", None, True, False, [1.0], object()):
        with pytest.raises(InvalidTimestampError):
            idx.seek(bad)
        # 仍然是 ValueError（兼容只捕获 ValueError 的调用方 / 冒烟测试）
        with pytest.raises(ValueError):
            idx.seek(bad)


def test_invalid_block_tables_raise_block_error():
    bad_tables = [
        [],
        None,
        [(0.0,)],
        [(0.0, 1, 2)],
        "not-a-table",
        [(0.0, 1), (float("nan"), 2)],
        [("a", 1)],
        [(None, 1)],
        [(True, 1)],
        [42],
    ]
    for bad in bad_tables:
        with pytest.raises(InvalidBlockError):
            ContainerIndex().build(bad)
        with pytest.raises(ValueError):
            ContainerIndex().build(bad)


def test_error_types_are_distinguishable():
    assert issubclass(InvalidTimestampError, ContainerIndexError)
    assert issubclass(InvalidBlockError, ContainerIndexError)
    assert issubclass(ContainerIndexError, ValueError)
    assert InvalidTimestampError is not InvalidBlockError
    assert not issubclass(InvalidTimestampError, InvalidBlockError)
    assert not issubclass(InvalidBlockError, InvalidTimestampError)
    # 别名指向同一类型
    assert InvalidBlockTableError is InvalidBlockError
    assert BadBlockError is InvalidBlockError
    assert BadTimestampError is InvalidTimestampError
    # 包根可导入
    assert containerindex.ContainerIndex is ContainerIndex
    assert containerindex.InvalidTimestampError is InvalidTimestampError
    assert containerindex.InvalidBlockError is InvalidBlockError

    # 实际异常对象互不被对方的 except 捕获
    idx = ContainerIndex()
    idx.build([(0.0, 0)])
    try:
        idx.seek(float("nan"))
    except InvalidTimestampError:
        pass
    else:  # pragma: no cover
        raise AssertionError("NaN seek must raise InvalidTimestampError")
    try:
        idx.seek(float("nan"))
    except InvalidBlockError:  # 不应捕获平级的时间戳错误
        raise AssertionError("InvalidTimestampError must not be an InvalidBlockError")
    except InvalidTimestampError:
        pass


def test_nan_query_on_fresh_instance_is_timestamp_error_first():
    # 时间校验先于索引状态：未 build 时 seek(NaN) 也应报时间戳错误
    with pytest.raises(InvalidTimestampError):
        ContainerIndex().seek(float("nan"))


# ---------------------------------------------------------------------------
# 8. 性能：10 万块 x 1 万次查询 <= 600 ms
# ---------------------------------------------------------------------------
def test_perf_100k_blocks_10k_queries_under_600ms():
    rng = random.Random(20261203)
    n_blocks = 100_000
    blocks = [(float(i) * 0.01, i) for i in range(n_blocks)]
    idx = ContainerIndex()
    idx.build(blocks)
    assert idx.entries() == n_blocks

    n_queries = 10_000
    queries = [rng.uniform(-5.0, float(n_blocks) * 0.01 + 5.0)
               for _ in range(n_queries)]

    began = time.perf_counter()
    for t in queries:
        frame = idx.seek(t)
        assert isinstance(frame, int)
    elapsed_ms = (time.perf_counter() - began) * 1000.0
    assert elapsed_ms <= PERF_BUDGET_S * 1000.0, (
        "10k 次查询耗时 %.1f ms，超过 600 ms 预算" % elapsed_ms
    )


def test_perf_build_and_dual_path_query_margin():
    # 双路径互校每次都执行；额外记录 build 与单路径对照耗时（信息性）。
    rng = random.Random(99)
    n = 100_000
    ts = sorted(rng.random() * 1e6 for _ in range(n))
    blocks = [(t, i) for i, t in enumerate(ts)]

    t0 = time.perf_counter()
    idx = ContainerIndex()
    idx.build(blocks)
    build_ms = (time.perf_counter() - t0) * 1000.0

    queries = [rng.random() * 1.1e6 for _ in range(10_000)]
    t0 = time.perf_counter()
    for q in queries:
        idx.seek(q)
    seek_ms = (time.perf_counter() - t0) * 1000.0

    # 题面预算针对查询；这里给宽松的整体 sanity 上界，防止退化。
    assert seek_ms <= 600.0, "dual-path seek %.1f ms" % seek_ms
    assert build_ms < 2000.0, "build %.1f ms" % build_ms
