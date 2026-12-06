"""timelineresample：时间线重采样（分段累积时钟 + 理性插值 + 反向牛顿）。

仅使用 Python 标准库。

模型
----
一条时间线由若干**分段恒倍率**段组成。第 ``i`` 段以源时钟起点
``starts[i]`` 开始，倍率为 ``rates[i] > 0``：源时间在段内每走 1 个单位，
映射后的目标时钟走 ``1 / rates[i]`` 个单位（理性/线性插值）。

维护一张**分段累积时钟表** ``_cum``：

    _cum[0] = 0
    _cum[i] = _cum[i-1] + (starts[i] - starts[i-1]) / rates[i-1]

即 ``_cum[i]`` 是段边界 ``starts[i]`` 处的目标时钟累积值。于是段内映射为
逐段解析式：

    map(t) = _cum[i] + (t - starts[i]) / rates[i]

其中段 ``i`` 由 ``bisect_right(_starts, t) - 1`` 二分定位。相邻段共享同一
个边界累积值，因此映射在段边界处天然连续（浮点误差仅来自求和舍入，远小于
1e-12）。

反向映射 ``inverse(y)`` 先在 ``_cum`` 上二分定位段，再在该段内对
``f(t) = map(t) - y`` 做**牛顿迭代**。段内 ``f`` 是线性函数，牛顿一步即达
根；迭代带段区间钳制，使得倍率跳变边界处从左右任一段出发都收敛到同一个
边界解。

删除中间段时从剩余段全量重算 ``_cum``（``_rebuild``），与用剩余段重新
``segment`` 构建的时间线逐位一致。

错误分两类、可区分（均为 :class:`ValueError` 子类）：

* :class:`InvalidRateError` —— 倍率非有限实数或 ``<= 0``；
* :class:`InvalidSegmentError` —— 段起点非有限、未严格递增（含起点相等/倒退）。
"""

import math
from bisect import bisect_right

#: 映射 / 反演残差公差（题面要求 <= 1e-9）
MAP_TOL = 1e-9
#: 段边界连续、删段重建一致、倍率 1 恒等的公差（题面要求 <= 1e-12）
CONT_TOL = 1e-12
#: 牛顿迭代上限（段内线性，实际 1~2 步即收敛）
_NEWTON_MAX_ITER = 64
#: 牛顿收敛的相对步长判据
_NEWTON_STEP_EPS = 1e-15


class TimelineError(ValueError):
    """时间线错误的公共基类（本身仍是 ``ValueError``）。"""


class InvalidRateError(TimelineError):
    """非法倍率：倍率不是有限实数，或 ``rate <= 0``。"""


class InvalidSegmentError(TimelineError):
    """非法段：段起点不是有限实数，或段起点未严格递增。"""


def _as_finite_float(value, name):
    """把入参校验并转换为有限 ``float``。

    ``bool`` 虽然是 ``int`` 的子类，但语义上不是时间/倍率，单独拒绝；
    非 ``int/float`` 抛 :class:`TypeError`；``NaN/Inf`` 抛
    :class:`TimelineError`（``ValueError`` 子类）。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是实数，收到 {type(value).__name__}: {value!r}")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise TimelineError(f"{name} 必须是有限实数，收到 {value!r}")
    return result


class TimelineResample:
    """分段恒倍率时间线重采样器。

    用法::

        tl = TimelineResample()
        tl.segment(0.0, 2.0)   # 源 [0, 4) 内倍率 2（每源秒映射 0.5 目标秒）
        tl.segment(4.0, 0.5)   # 下一段倍率 0.5
        tl.map(1.0)            # -> 0.5
        tl.inverse(2.0)        # -> 4.0（边界解）
        tl.remove(2.0)         # 删除起点为 2.0 的段并重算累积表
    """

    def __init__(self):
        # 段起点表（源时钟），始终严格递增
        self._starts = []
        # 每段倍率表，与 _starts 等长
        self._rates = []
        # 分段累积时钟表：_cum[i] = 映射时钟在 _starts[i] 处的累积值
        self._cum = []

    # ------------------------------------------------------------------ #
    # 建段 / 删段 / 表维护
    # ------------------------------------------------------------------ #
    def segment(self, at, rate):
        """追加一个分段。

        :param at: 该段在源时钟上的起点，必须严格大于上一段起点。
        :param rate: 该段倍率，必须是有限正数；段内 ``map`` 斜率为 ``1/rate``。
        :returns: 成功时返回 ``True``（``bool``）。
        :raises InvalidRateError: 倍率非法。
        :raises InvalidSegmentError: 段起点非法或段序不严格递增。
        """
        try:
            at = _as_finite_float(at, "at")
        except TimelineError as exc:
            # 起点非有限归入“非法段序/段”这一类，与非法倍率可区分
            raise InvalidSegmentError(str(exc)) from exc

        try:
            rate = _as_finite_float(rate, "rate")
        except TimelineError as exc:
            raise InvalidRateError(str(exc)) from exc

        if rate <= 0.0:
            raise InvalidRateError(f"倍率必须为有限正数，收到 rate={rate!r}")

        if self._starts and at <= self._starts[-1]:
            raise InvalidSegmentError(
                "段起点必须严格递增："
                f"at={at!r} 不大于上一段起点 {self._starts[-1]!r}"
            )

        self._starts.append(at)
        self._rates.append(rate)

        if not self._cum:
            # 首段边界的累积时钟归零
            self._cum.append(0.0)
        else:
            # 增量维护累积时钟表：新边界累积值 =
            # 上一边界累积值 + 上一整段（起点差 / 上一段倍率）的解析映射时长
            prev = len(self._starts) - 2
            span = at - self._starts[prev]
            self._cum.append(self._cum[prev] + span / self._rates[prev])

        return True

    def remove(self, at):
        """删除起点恰为 ``at`` 的中间段，并用剩余段全量重算累积表。

        删除后的映射与把剩余 ``(at, rate)`` 段按原序重新构建的时间线在
        1e-12 内一致（实际为同一递推、同一浮点运算顺序）。

        :raises TimelineError: 时间线为空或找不到该起点的段。
        :raises InvalidSegmentError: 试图删除最后一个剩余段。
        """
        if not self._starts:
            raise TimelineError("时间线为空，没有可删除的段")

        at = _as_finite_float(at, "at")
        # 二分定位待删段（边界点归右侧段；这里用精确相等确认）
        idx = bisect_right(self._starts, at) - 1
        if idx < 0 or self._starts[idx] != at:
            raise TimelineError(f"未找到起点为 {at!r} 的段")
        if len(self._starts) == 1:
            raise InvalidSegmentError("不能删除最后一个段（时间线至少保留一段）")

        del self._starts[idx]
        del self._rates[idx]
        self._rebuild_cum()
        return True

    # 语义别名，便于不同调用习惯
    delete = remove
    remove_segment = remove
    delete_segment = remove

    def _rebuild_cum(self):
        """从当前全部段全量重算分段累积时钟表。"""
        cum = [0.0]
        for i in range(len(self._starts) - 1):
            span = self._starts[i + 1] - self._starts[i]
            cum.append(cum[-1] + span / self._rates[i])
        self._cum = cum

    # ------------------------------------------------------------------ #
    # 定位与正映射
    # ------------------------------------------------------------------ #
    def _locate_source(self, t):
        """二分定位源时间 ``t`` 所属段的下标。

        使用 ``bisect_right``：当 ``t`` 恰好落在段边界上时归入右侧段，
        与 ``_cum`` 上的反向定位保持同一套边界约定。``t`` 早于首段起点时
        抛出 :class:`TimelineError`。
        """
        idx = bisect_right(self._starts, t) - 1
        if idx < 0:
            raise TimelineError(
                f"时间 t={t!r} 早于第一个段起点 {self._starts[0]!r}"
            )
        return idx

    def _segment_map(self, i, t):
        """第 ``i`` 段内的逐段解析式（理性线性插值）。"""
        return self._cum[i] + (t - self._starts[i]) / self._rates[i]

    def map(self, t):
        """正映射：源时钟 ``t`` -> 目标时钟，返回 ``float``。

        ``NaN/Inf``、早于首段起点的时间或空时间线抛 ``ValueError``
        （具体为 :class:`TimelineError`）；非数值类型抛 ``TypeError``。
        """
        t = _as_finite_float(t, "t")
        if not self._starts:
            raise TimelineError("时间线为空，尚未通过 segment 添加任何段")
        i = self._locate_source(t)
        return float(self._segment_map(i, t))

    def map_analytic(self, t):
        """独立参照实现：不查 ``_cum`` 表，从首段起逐段解析求和。

        完整段的映射时长用 ``math.fsum`` 累加以降低求和误差，用于校验
        ``map`` 的表驱动结果与逐段解析式一致（<= 1e-9）。
        """
        t = _as_finite_float(t, "t")
        if not self._starts:
            raise TimelineError("时间线为空，尚未通过 segment 添加任何段")
        i = self._locate_source(t)
        terms = [
            (self._starts[j + 1] - self._starts[j]) / self._rates[j]
            for j in range(i)
        ]
        terms.append((t - self._starts[i]) / self._rates[i])
        return float(math.fsum(terms))

    # ------------------------------------------------------------------ #
    # 反向映射（二分定位 + 段内牛顿迭代）
    # ------------------------------------------------------------------ #
    def _newton(self, i, y):
        """在第 ``i`` 段内求解 ``map(t) = y`` 的钳制牛顿迭代。

        段内残差 ``f(t) = _cum[i] + (t - starts[i]) / rate[i] - y`` 是
        关于 ``t`` 的线性函数，导数 ``f'(t) = 1/rate[i]``，故牛顿更新

            t_new = t - f(t) / f'(t)
                  = t - step

        一步即得到该段解析根。迭代值被钳制在本段源区间
        ``[starts[i], starts[i+1])``（末段右端为 ``+inf``）内，保证倍率
        跳变边界处从左段或右段出发都收敛到同一个边界解，不会越段振荡。
        """
        rate = self._rates[i]
        inv_rate = 1.0 / rate
        lo = self._starts[i]
        hi = self._starts[i + 1] if i + 1 < len(self._starts) else math.inf
        base_cum = self._cum[i]
        dy = y - base_cum

        # 边界目标规范化：若 y 恰为该段右/左边界处的累积时钟表值，则边界
        # 源点就是唯一解（表值即映射在边界上的像，公开 map 在边界处经
        # bisect_right 归入右侧段返回该表值）。直接返回边界可保证倍率跳变
        # 处从左/右段调用 _newton 都收敛到**同一个**边界点，且不受极端
        # 倍率下递推舍入的影响。普通段内目标仍走下面的牛顿迭代。
        if i + 1 < len(self._starts) and y == self._cum[i + 1]:
            return float(hi)
        if y == base_cum:
            return float(lo)

        # 初始猜测取段内线性反解（乘法形式，与 map 的除法形式互为近似），
        # 对落在本段累积范围内的 y 必然位于本段区间内。
        t = lo + dy * rate
        if t < lo:
            t = lo
        elif t > hi:
            t = hi

        for _ in range(_NEWTON_MAX_ITER):
            # 稳定形式残差 f(t) = (t - lo) / rate - dy，导数仍为 1/rate。
            f = (t - lo) * inv_rate - dy
            step = f / inv_rate
            t_new = t - step

            # 钳制到本段区间：跳变点附近的舍入越界被拉回边界，
            # 左右两段的牛顿因此收敛到完全相同的边界点。
            if t_new < lo:
                t_new = lo
            elif t_new > hi:
                t_new = hi

            if abs(t_new - t) <= _NEWTON_STEP_EPS * max(1.0, abs(t_new)):
                t = t_new
                break
            t = t_new

        residual = abs((t - lo) * inv_rate - dy)
        if residual > MAP_TOL:
            raise TimelineError(
                f"牛顿反向映射未收敛：段 {i}、目标 y={y!r}、残差 {residual:.3e}"
            )
        return float(t)

    def inverse(self, y):
        """反向映射：目标时钟 ``y`` -> 源时钟，返回 ``float``。

        先在分段累积时钟表 ``_cum`` 上二分定位段，再调用
        :meth:`_newton` 做牛顿迭代；反演残差保证 <= 1e-9。
        """
        y = _as_finite_float(y, "y")
        if not self._cum:
            raise TimelineError("时间线为空，尚未通过 segment 添加任何段")
        if y < self._cum[0]:
            raise TimelineError(
                f"目标时间 y={y!r} 早于时间线起点累积时钟 {self._cum[0]!r}"
            )
        # 在累积时钟表上二分定位：y == _cum[k] 时归入右侧第 k 段，
        # 与正映射在源起点上的 bisect_right 约定一致。
        i = bisect_right(self._cum, y) - 1
        return self._newton(i, y)

    # ------------------------------------------------------------------ #
    # 检视 / 统计
    # ------------------------------------------------------------------ #
    def total(self):
        """所有**完整段**在目标时钟上的累积总时长（即 ``_cum[-1]``）。

        最后一段是开口段（没有下一个源边界），其内部延伸不计入 total。
        """
        if not self._cum:
            raise TimelineError("时间线为空，尚未通过 segment 添加任何段")
        return float(self._cum[-1])

    def segments(self):
        """返回段配置快照 ``[(at, rate), ...]``（新 list，调用方修改不影响内部）。"""
        return list(zip(self._starts, self._rates))

    def cumulative_table(self):
        """返回分段累积时钟表 ``_cum`` 的拷贝。"""
        return list(self._cum)

    def __len__(self):
        return len(self._starts)

    def __repr__(self):
        return (
            f"TimelineResample(segments={len(self._starts)}, "
            f"total={self._cum[-1] if self._cum else 0.0!r})"
        )
