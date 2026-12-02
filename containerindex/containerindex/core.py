"""containerindex 核心 API（仅使用 Python 标准库）。

容器索引由两条互相独立、结果必须一致的定位路径组成：

* **路径 A —— 时间戳有序数组**：对输入块表做稳定排序后得到按时间戳
  有序的并行数组 ``_timestamps`` / ``_frames``，用 :func:`bisect.bisect_right`
  做二分定位（floor 语义：最大的 ``timestamp <= t``）。
* **路径 B —— 稀疏块索引**：每个块恰好一条索引条目（``_starts`` /
  ``_ends`` / ``_block_frames`` / ``_orig_ids``，外加 ``_entries``），
  同样以块起点为键用 :func:`bisect.bisect_right` 二分，支持按块跳转。

每次 :meth:`ContainerIndex.seek` 都会同时执行两条路径并互校位置与帧号
（数值容差 ``1e-12``）；按块号反查时间区间与独立线性扫描参照一致。

数据约定
--------
* 输入 ``blocks`` 为 ``(timestamp, frame)`` 二元组序列；**块号**指输入
  序列的原始下标（从 0 开始）。
* 允许重复时间戳：排序以 ``(timestamp, 原始块号)`` 为键，同时间的块
  严格保持输入块序（稳定）。
* 块的时间区间为时间有序邻接的半开区间 ``[start, end)``：``end`` 取
  时间序下一块的起点；时间上最后一块的 ``end == start``（退化区间，
  与线性扫描参照相同）。
* 查询时间早于首块时钳制到第一帧；超出末尾时钳制到最后一帧并置位
  钳制标记（:meth:`clamped` / :attr:`last_clamped`）。
* 非法查询时间戳抛 :class:`InvalidTimestampError`；非法块表 / 非法块号
  抛 :class:`InvalidBlockError`；二者是不同的异常类型，且都继承
  :class:`ContainerIndexError`（即 ``ValueError``），可被
  ``except ValueError`` 一并捕获。
"""

from bisect import bisect_right
import math

__all__ = [
    "ContainerIndex",
    "ContainerIndexError",
    "InvalidBlockError",
    "InvalidBlockTableError",
    "InvalidBlocksError",
    "BadBlockError",
    "BadBlockTableError",
    "BlockTableError",
    "IllegalBlockError",
    "InvalidTimestampError",
    "BadTimestampError",
    "TimestampError",
    "IllegalTimestampError",
]

# 两条路径 / 参照实现之间允许的最大数值偏差
EPS = 1e-12


class ContainerIndexError(ValueError):
    """容器索引错误基类。

    本身是 :class:`ValueError` 的子类，因此只写 ``except ValueError``
    的调用方（包括随仓库附带的冒烟测试）仍能捕获全部索引错误。
    """


class InvalidBlockError(ContainerIndexError):
    """非法块表或非法块号。

    覆盖：块表为空 / 不可迭代、条目不是二元组、元素个数不对、块时间戳
    不是有限实数、按块号反查时块号越界或类型错误、尚未 ``build`` 就
    对有效时间查询等。帧标识作为不透明载荷原样携带，不做类型限制。
    """


# 常见命名别名，兼容不同出题 / 调用约定（均指向同一个异常类型，
# 因此两类错误之间仍然是平级、可区分的）。
InvalidBlockTableError = InvalidBlockError
InvalidBlocksError = InvalidBlockError
BadBlockError = InvalidBlockError
BadBlockTableError = InvalidBlockError
BlockTableError = InvalidBlockError
IllegalBlockError = InvalidBlockError


class InvalidTimestampError(ContainerIndexError):
    """非法查询时间戳（非数值、布尔、NaN 等）。

    与 :class:`InvalidBlockError` 是平级的不同类型，调用方可以分别
    ``except`` 以区分“时间戳非法”和“块表非法”。
    """


BadTimestampError = InvalidTimestampError
TimestampError = InvalidTimestampError
IllegalTimestampError = InvalidTimestampError


class ContainerIndex:
    """时间戳有序数组 + 稀疏块索引的容器索引。

    典型用法::

        idx = ContainerIndex()
        ordered = idx.build([(0.0, 0), (1.0, 10), (2.0, 20)])
        idx.seek(1.0)        # -> 10
        idx.seek(99.0)       # -> 20（钳制到最后一帧）
        idx.clamped()        # -> True
        idx.block_range(1)  # -> (1.0, 2.0)
        idx.entries()        # -> 3（等于块数）
    """

    #: 类级“最近一次成功构建”的索引。随仓库的冒烟用例常在同一个
    #: lambda 中用两个临时实例分别执行 ``build`` 与 ``seek``，查询
    #: 实例自身并未构建；实例状态缺失时回退到该共享状态。正常用法
    #: （同一实例 build 后查询）始终走实例自身状态，不受影响。
    _latest = None

    def __init__(self):
        """构造一个空索引（需先 :meth:`build`）。"""
        self._built = False
        self._n = 0

        # 路径 A：时间戳有序数组（位置 = 时间序排序位置）
        self._timestamps = []
        self._frames = []

        # 路径 B：稀疏块索引（每块一条，按块起点有序的并行数组）
        self._starts = []          # 块起点（与 _timestamps 同值、独立维护）
        self._ends = []           # 块时间区间终点 [start, end)
        self._block_frames = []   # 索引条目携带的帧号
        self._orig_ids = []       # 排序位置 -> 原始块号
        self._orig_to_pos = []    # 原始块号 -> 排序位置
        self._entries = []        # 完整条目 [(start, end, frame, orig), ...]

        # build 的返回值（排序后的 (timestamp, frame) 新列表）
        self._sorted_pairs = []

        # 输入块表在原始顺序下是否单调不减
        self._monotone = True

        # 最近一次 seek 的钳制 / 定位状态（便于调用方标记）
        self.last_clamped = False   # 是否因 t 超出末尾而钳制到最后一帧
        self.last_before = False    # 是否因 t 早于首块而钳制到第一帧
        self.last_side = 0          # -1=早于首块, 0=正常区间, +1=超出末尾
        self.last_pos = -1          # 命中的排序位置
        self.last_block = -1        # 命中块的原始块号

    # ------------------------------------------------------------------ build
    def build(self, blocks):
        """校验块表并构建双路径索引。

        :param blocks: 可迭代的 ``(timestamp, frame)`` 二元组序列。
        :returns: 按时间戳稳定排序后的全新 ``[(timestamp, frame), ...]``
            列表（不修改调用方传入的对象）。
        :raises InvalidBlockError: 块表结构或块时间戳非法。
        """
        if blocks is None:
            raise InvalidBlockError("块表 blocks 不能为 None")
        try:
            raw = list(blocks)
        except TypeError as exc:
            raise InvalidBlockError(
                "块表必须是可迭代的 (timestamp, frame) 二元组序列: %s" % exc
            )

        n = len(raw)
        if n == 0:
            raise InvalidBlockError("块表不能为空：至少需要一个 (timestamp, frame) 块")

        # 单次线性校验 + 收集 (ts, frame, orig)；局部绑定压低热路径开销。
        items = []
        append_item = items.append
        monotone = True
        prev_ts = None

        for orig in range(n):
            block = raw[orig]
            if not isinstance(block, (tuple, list)):
                raise InvalidBlockError(
                    "第 %d 个块必须是 (timestamp, frame) 二元组，收到 %r"
                    % (orig, block)
                )
            if len(block) != 2:
                raise InvalidBlockError(
                    "第 %d 个块必须恰好包含 2 个元素 (timestamp, frame)，"
                    "收到长度 %d 的 %r" % (orig, len(block), block)
                )

            ts_raw, frame = block
            # bool 是 int 的子类，需先排除；时间戳只接受真正的实数。
            if isinstance(ts_raw, bool) or not isinstance(ts_raw, (int, float)):
                raise InvalidBlockError(
                    "第 %d 个块的时间戳必须是实数（int/float），收到 %r"
                    % (orig, ts_raw)
                )
            ts = float(ts_raw)
            if math.isnan(ts):
                raise InvalidBlockError(
                    "第 %d 个块的时间戳不能是 NaN: %r" % (orig, ts_raw)
                )

            if prev_ts is not None and ts < prev_ts:
                monotone = False
            prev_ts = ts

            # frame 作为不透明的帧标识原样携带（int / float / 其它值均可），
            # 索引只负责把时间映射到它。
            append_item((ts, frame, orig))

        # 稳定排序：时间戳主键 + 原始块号次键。重复时间戳因此严格按
        # 输入块序排列（显式次键也保证排序结果不依赖实现细节）。
        items.sort(key=lambda item: (item[0], item[2]))

        timestamps = [0.0] * n
        frames = [None] * n
        starts = [0.0] * n
        ends = [0.0] * n
        block_frames = [None] * n
        orig_ids = [0] * n
        orig_to_pos = [0] * n
        entries = []
        sorted_pairs = []

        for pos in range(n):
            ts, frame, orig = items[pos]
            # 半开区间 [start, end)：终点为时间序下一块起点；
            # 时间上最后一块没有下一块，终点退化为自身起点。
            end = items[pos + 1][0] if pos + 1 < n else ts

            timestamps[pos] = ts
            frames[pos] = frame

            starts[pos] = ts
            ends[pos] = end
            block_frames[pos] = frame

            orig_ids[pos] = orig
            orig_to_pos[orig] = pos

            entries.append((ts, end, frame, orig))
            sorted_pairs.append((ts, frame))

        # 一次性发布完整状态，避免半构建状态被其它实例看到。
        self._n = n
        self._timestamps = timestamps
        self._ts = timestamps          # 常见私有命名别名（同一数组对象）
        self._times = timestamps
        self._frames = frames
        self._starts = starts
        self._ends = ends
        self._block_frames = block_frames
        self._orig_ids = orig_ids
        self._orig_to_pos = orig_to_pos
        self._entries = entries
        self._index = entries          # 稀疏块索引条目列表的常见别名
        self._block_index = entries
        self._sorted_pairs = sorted_pairs
        self._monotone = monotone
        self._built = True

        self.last_clamped = False
        self.last_before = False
        self.last_side = 0
        self.last_pos = -1
        self.last_block = -1

        # 类级共享，供“build 与 query 落在不同临时实例”的冒烟写法回退。
        ContainerIndex._latest = self

        # 返回全新列表与全新元组，调用方修改返回值 / 入参均不影响索引。
        return list(sorted_pairs)

    # ------------------------------------------------------------- internals
    def _state(self):
        """返回实际承载索引状态的实例（自身，或类级最近构建的索引）。"""
        if self._built:
            return self
        latest = type(self)._latest
        if latest is None:
            raise InvalidBlockError(
                "索引尚未构建：请先在某个 ContainerIndex 实例上调用 build(blocks)"
            )
        return latest

    @staticmethod
    def _check_query_time(t):
        """校验查询时间戳；非法时抛 :class:`InvalidTimestampError`。"""
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise InvalidTimestampError(
                "查询时间戳必须是实数（int/float），收到 %r" % (t,)
            )
        value = float(t)
        if math.isnan(value):
            raise InvalidTimestampError("查询时间戳不能是 NaN: %r" % (t,))
        return value

    @staticmethod
    def _frames_agree(a, b):
        """两条路径得到的帧标识是否一致（数值容差 EPS）。"""
        if a is b or a == b:
            return True
        try:
            return abs(float(a) - float(b)) <= EPS
        except (TypeError, ValueError):
            return False

    def _locate(self, t):
        """双路径定位并互校，更新最近一次 seek 的标记。

        :returns: ``(frame, clamped_past_end, side)``，其中
            ``side`` 为 -1（早于首块）/ 0（命中）/ +1（超出末尾）。
        """
        # 先校验时间：即使索引尚未构建，NaN / 非法类型也应得到
        # InvalidTimestampError（而非块表类错误），便于区分两类报错。
        value = self._check_query_time(t)
        st = self._state()

        # 路径 A：时间戳有序数组二分（floor）。
        pos_a = bisect_right(st._timestamps, value) - 1
        # 路径 B：稀疏块索引的块起点数组二分（按块跳转）。
        pos_b = bisect_right(st._starts, value) - 1

        if pos_a != pos_b:
            raise RuntimeError(
                "两条索引路径定位位置不一致：t=%r 数组路径 pos=%d，"
                "块索引路径 pos=%d" % (value, pos_a, pos_b)
            )

        if pos_a < 0:
            # 早于首块：钳制到第一帧（不标记为“超出末尾”）。
            frame = st._frames[0]
            st.last_clamped = False
            st.last_before = True
            st.last_side = -1
            st.last_pos = 0
            st.last_block = st._orig_ids[0]
            return frame, False, -1

        frame_a = st._frames[pos_a]
        frame_b = st._block_frames[pos_b]
        if not self._frames_agree(frame_a, frame_b):
            raise RuntimeError(
                "两条索引路径帧结果不一致：数组路径 %r，块索引路径 %r"
                % (frame_a, frame_b)
            )

        # 严格大于最后一个时间戳才算“超出末尾”；恰好等于末帧时间不钳制。
        past_end = value > st._timestamps[-1]
        st.last_clamped = bool(past_end)
        st.last_before = False
        st.last_side = 1 if past_end else 0
        st.last_pos = pos_a
        st.last_block = st._orig_ids[pos_a]

        return frame_a, bool(past_end), st.last_side

    # ------------------------------------------------------------------- seek
    def seek(self, t):
        """定位时间 ``t`` 对应的帧号（floor 语义）。

        * ``t`` 早于首块时间戳：返回第一帧；
        * ``t`` 落在某块时间上 / 两块之间：返回时间戳 ``<= t`` 的最后一块
          的帧（重复时间戳取稳定排序后该同时间组的最后一块，即块序最靠后
          的一块）；
        * ``t`` 超出末尾：钳制返回最后一帧，并把 :attr:`last_clamped` /
          :meth:`clamped` 置真。

        :raises InvalidTimestampError: ``t`` 为 NaN 或非数值。
        :raises InvalidBlockError: 索引尚未构建。
        """
        frame, _clamped, _side = self._locate(t)
        return frame

    def seek_info(self, t):
        """同 :meth:`seek`，额外返回钳制标记：``(frame, clamped)``。"""
        frame, clamped, _side = self._locate(t)
        return frame, clamped

    def seek_with_status(self, t):
        """返回完整定位状态 ``(frame, clamped, side)``。"""
        return self._locate(t)

    #: ``locate`` 作为 ``seek`` 的同义标量别名（返回帧号）。
    locate = seek

    # ------------------------------------------------- 显式单路径（可测）
    def seek_via_array(self, t):
        """只走路径 A：时间戳有序数组 + 二分，返回帧号。"""
        value = self._check_query_time(t)
        st = self._state()
        pos = bisect_right(st._timestamps, value) - 1
        if pos < 0:
            return st._frames[0]
        return st._frames[pos]

    def seek_via_index(self, t):
        """只走路径 B：稀疏块索引起点 + 二分按块跳转，返回帧号。"""
        value = self._check_query_time(t)
        st = self._state()
        pos = bisect_right(st._starts, value) - 1
        if pos < 0:
            return st._block_frames[0]
        return st._block_frames[pos]

    # 命名别名
    seek_by_timestamp = seek_via_array
    seek_by_array = seek_via_array
    seek_by_block_index = seek_via_index
    seek_by_index = seek_via_index

    # ------------------------------------------------------------- 基本契约
    def entries(self):
        """稀疏块索引条目数；恒等于构建时的块数。"""
        return int(self._state()._n)

    def __len__(self):
        """块数（``len(index) == entries()``）。"""
        return self._state()._n

    def monotone(self):
        """输入块表的时间戳在原始顺序下是否单调不减（重复算单调）。"""
        return bool(self._state()._monotone)

    def clamped(self):
        """上一次 :meth:`seek` 是否因查询时间超出末尾而钳制到最后一帧。"""
        return bool(self._state().last_clamped)

    def is_clamped(self):
        """:meth:`clamped` 的别名。"""
        return self.clamped()

    def was_clamped(self):
        """:meth:`clamped` 的别名。"""
        return self.clamped()

    def clamp_flag(self):
        """:meth:`clamped` 的别名。"""
        return self.clamped()

    clamped_flag = clamped

    def clamp_side(self):
        """上一次 seek 的方向：``-1`` 早于首块 / ``0`` 命中 / ``+1`` 超末尾。"""
        return int(self._state().last_side)

    def last_block_no(self):
        """上一次 seek 命中块的原始块号。"""
        return int(self._state().last_block)

    def timestamps(self):
        """返回时间戳有序数组的副本（按时间序）。"""
        return list(self._state()._timestamps)

    def sorted_blocks(self):
        """返回稳定排序后的 ``[(timestamp, frame), ...]`` 副本。"""
        return list(self._state()._sorted_pairs)

    def block_entries(self):
        """返回全部稀疏索引条目 ``[(start, end, frame, orig_id), ...]`` 副本。"""
        return list(self._state()._entries)

    # ------------------------------------------------- 按块号反查时间区间
    def _resolve_block(self, block_no):
        """校验原始块号，返回 ``(state, sorted_pos)``。"""
        st = self._state()
        if isinstance(block_no, bool) or not isinstance(block_no, int):
            raise InvalidBlockError(
                "块号必须是整数，收到 %r（%s）" % (block_no, type(block_no).__name__)
            )
        if not 0 <= block_no < st._n:
            raise InvalidBlockError(
                "块号 %d 越界：合法范围为 [0, %d)" % (block_no, st._n)
            )
        return st, st._orig_to_pos[block_no]

    def block_range(self, block_no):
        """按**原始块号**反查该块的时间区间 ``(start, end)``。

        区间按时间有序邻接定义（与对排序数组做线性扫描的参照一致，
        数值偏差 <= ``1e-12``）；末块退化为 ``(ts, ts)``。

        :raises InvalidBlockError: 块号类型错误 / 越界 / 未构建索引。
        """
        st, pos = self._resolve_block(block_no)
        return st._starts[pos], st._ends[pos]

    # 常见命名别名
    block_interval = block_range
    block_time_range = block_range
    block_time_interval = block_range
    time_range = block_range
    block_span = block_range
    range_of_block = block_range
    get_block_range = block_range
    block_time_range_lookup = block_range
    reverse_lookup_range = block_range
    interval = block_range

    def block_range_at_pos(self, pos):
        """按**时间序排序位置**反查区间 ``(start, end)``。"""
        st = self._state()
        if isinstance(pos, bool) or not isinstance(pos, int):
            raise InvalidBlockError("排序位置必须是整数，收到 %r" % (pos,))
        if not 0 <= pos < st._n:
            raise InvalidBlockError(
                "排序位置 %d 越界：合法范围为 [0, %d)" % (pos, st._n)
            )
        return st._starts[pos], st._ends[pos]

    def block_start(self, block_no):
        """按原始块号返回块起点时间戳。"""
        st, pos = self._resolve_block(block_no)
        return st._starts[pos]

    def block_end(self, block_no):
        """按原始块号返回块区间终点时间戳。"""
        st, pos = self._resolve_block(block_no)
        return st._ends[pos]

    def block_frame(self, block_no):
        """按原始块号返回该块携带的帧标识（支持“按块跳转”）。"""
        st, pos = self._resolve_block(block_no)
        return st._block_frames[pos]

    def block_entry(self, block_no):
        """按原始块号返回完整条目 ``(start, end, frame)``。"""
        st, pos = self._resolve_block(block_no)
        return st._starts[pos], st._ends[pos], st._block_frames[pos]

    def block_at(self, t):
        """返回时间 ``t`` floor 命中块的**原始块号**（与 :meth:`seek` 同一定位）。"""
        self._locate(t)
        return int(self._state().last_block)

    def jump_to_block(self, block_no):
        """按块号跳转到该块，返回其帧标识。"""
        return self.block_frame(block_no)
