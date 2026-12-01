"""timelineresample 核心 API（仅使用 Python 标准库）。

模型
----
时间线由若干**分段恒倍率**段组成，每段给出源时间起点 ``at`` 与倍率
``rate``（>0）。映射后的时钟（目标时钟）在段内按 ``1/rate`` 行走：

    map(t) = cum[i] + (t - starts[i]) / rates[i]            （starts[i] <= t）

其中 ``cum`` 是**分段累积时钟表**，记录每个段边界处的目标时钟累积值，
相邻段在边界处天然连续（后一段的累积量由前一段解析式累加而来）。

实现要点（对应题面约束）
------------------------
* 累积时钟表 ``_cum`` 随 ``segment`` 增量维护，删段后由 ``_rebuild`` 重算；
* 正/反向定位段均使用 ``bisect`` 二分查找；
* 段内映射即逐段解析式（理性/线性插值），另提供 ``map_analytic`` 做独立
  参照（``math.fsum`` 独立求和）供 ≤1e-9 一致性校验；
* 反向映射在二分定位出的段内做**牛顿迭代**，并钳制在段区间内：段内
  f(t)=map(t)-y 为线性，至多一步即收敛；倍率跳变处从左右两段出发都会
  收敛到同一个边界解；
* 非法倍率与非法段序抛出可区分的异常类型（均为 ``ValueError`` 子类）。
"""

import math
from bisect import bisect_right

# 题面给定公差
_MAP_TOL = 1e-9        # 映射 / 反演残差
_CONT_TOL = 1e-12      # 边界连续、删段重建一致、倍率 1 恒等
_NEWTON_MAX_ITER = 64


class TimelineError(ValueError):
    """时间线相关错误的公共基类（仍是 ValueError）。"""


class InvalidRateError(TimelineError):
    """非法倍率（非有限实数或 <= 0）。"""


class InvalidSegmentError(TimelineError):
    """非法段（段起点非有限、未严格递增等）。"""


def _as_real(x, name):
    """把入参校验为有限 float；bool 不被当作数值接受。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} 必须是实数，收到 {type(x).__name__}")
    xf = float(x)
    if math.isnan(xf) or math.isinf(xf):
        raise TimelineError(f"{name} 必须是有限实数，收到 {x!r}")
    return xf


class TimelineResample:
    """分段恒倍率时间线重采样器。"""

    def __init__(self):
        # 段起点（源时钟），严格递增
        self._starts = []
        # 每段倍率，与 _starts 等长
        self._rates = []
        # 分段累积时钟表：_cum[i] = 映射后时钟在 _starts[i] 处的累积值
        self._cum = []

    # ------------------------------------------------------------------ #
    # 建段 / 删段
    # ------------------------------------------------------------------ #
    def segment(self, at, rate):
        """追加一段：源时间 ``at`` 起倍率为 ``rate``。

        非法倍率抛 :class:`InvalidRateError`，非法段序抛
        :class:`InvalidSegmentError`，二者可区分且都是 ``ValueError``。
        成功返回 ``True``（bool）。
        """
        try:
            at = _as_real(at, "at")
        except TimelineError as exc:
            raise InvalidSegmentError(str(exc))
        try:
            rate = _as_real(rate, "rate")
        except TimelineError as exc:
            raise InvalidRateError(str(exc))
        if rate <= 0.0:
            raise InvalidRateError(f"倍率必须 > 0，收到 {rate!r}")
        if self._starts and at <= self._starts[-1]:
            raise InvalidSegmentError(
                f"段起点必须严格递增：{at!r} <= 上一段起点 {self._starts[-1]!r}"
            )

        self._starts.append(at)
        self._rates.append(rate)
        if not self._cum:
            # 首段边界：累积时钟归零
            self._cum.append(0.0)
        else:
            # 增量维护累积时钟表：新边界处的累积值 =
            # 上一边界累积值 + 上一整段的解析映射时长
            prev = len(self._starts) - 2
            span = at - self._starts[prev]
            self._cum.append(self._cum[prev] + span / self._rates[prev])
        return True

    def remove(self, at):
        """删除起点为 ``at`` 的段并重算累积时钟表。

        删除后任意时刻的映射结果与用剩余段**全量重建**的时间线完全一致。
        """
        if not self._starts:
            raise TimelineError("时间线为空，无可删除段")
        at = _as_real(at, "at")
        # 二分定位待删段
        idx = bisect_right(self._starts, at) - 1
        if idx < 0 or self._starts[idx] != at:
            raise TimelineError(f"未找到起点为 {at!r} 的段")
        if len(self._starts) == 1:
            raise InvalidSegmentError("不能删除最后一个段")

        del self._starts[idx]
        del self._rates[idx]
        self._rebuild()
        return True

    def _rebuild(self):
        """从现存段全量重算累积时钟表。"""
        cum = [0.0]
        for i in range(len(self._starts) - 1):
            span = self._starts[i + 1] - self._starts[i]
            cum.append(cum[-1] + span / self._rates[i])
        self._cum = cum

    # ------------------------------------------------------------------ #
    # 正映射
    # ------------------------------------------------------------------ #
    def _locate_source(self, t):
        """二分定位 t 所在段（bisect_right 保证边界点归入右侧段）。"""
        i = bisect_right(self._starts, t) - 1
        if i < 0:
            raise TimelineError(
                f"时间 {t!r} 早于第一个段起点 {self._starts[0]!r}"
            )
        return i

    def _map_in(self, i, t):
        """段 i 内的逐段解析式（理性/线性插值）。"""
        return self._cum[i] + (t - self._starts[i]) / self._rates[i]

    def map(self, t):
        """源时钟 t -> 目标时钟。NaN/越界抛 ValueError，返回 float。"""
        t = _as_real(t, "t")
        if not self._starts:
            raise TimelineError("时间线为空，尚未添加任何段")
        i = self._locate_source(t)
        return float(self._map_in(i, t))

    def map_analytic(self, t):
        """不查累积表、从首段出发的独立解析式参照（math.fsum 求和）。"""
        t = _as_real(t, "t")
        if not self._starts:
            raise TimelineError("时间线为空，尚未添加任何段")
        i = self._locate_source(t)
        terms = [
            (self._starts[j + 1] - self._starts[j]) / self._rates[j]
            for j in range(i)
        ]
        terms.append((t - self._starts[i]) / self._rates[i])
        return float(math.fsum(terms))

    # ------------------------------------------------------------------ #
    # 反向映射（牛顿迭代）
    # ------------------------------------------------------------------ #
    def _newton(self, i, y):
        """在段 i 内对 f(t) = map(t) - y = 0 做钳制牛顿迭代。"""
        rate = self._rates[i]
        a = self._starts[i]
        lo = a
        hi = self._starts[i + 1] if i + 1 < len(self._starts) else math.inf
        inv_rate = 1.0 / rate

        # 初始点取段内线性解（必然落在本段区间内）
        t = a + (y - self._cum[i]) * rate
        if t < lo:
            t = lo
        elif t > hi:
            t = hi

        for _ in range(_NEWTON_MAX_ITER):
            f = self._cum[i] + (t - a) * inv_rate - y
            step = f / inv_rate
            t_new = t - step
            # 钳制在本段区间内：跳变点处牛顿也不会越段振荡
            if t_new < lo:
                t_new = lo
            elif t_new > hi:
                t_new = hi
            if abs(t_new - t) <= 1e-15 * max(1.0, abs(t_new)):
                t = t_new
                break
            t = t_new

        residual = abs(self._cum[i] + (t - a) * inv_rate - y)
        if residual > _MAP_TOL:
            raise TimelineError(f"牛顿迭代未收敛，残差 {residual:.3e}")
        return float(t)

    def inverse(self, y):
        """目标时钟 y -> 源时钟（二分定位段 + 段内牛顿迭代）。"""
        y = _as_real(y, "y")
        if not self._cum:
            raise TimelineError("时间线为空，尚未添加任何段")
        if y < self._cum[0]:
            raise TimelineError(
                f"目标时间 {y!r} 早于时间线起点 {self._cum[0]!r}"
            )
        # 在累积时钟表上二分定位段
        i = bisect_right(self._cum, y) - 1
        return self._newton(i, y)

    # ------------------------------------------------------------------ #
    # 杂项
    # ------------------------------------------------------------------ #
    def total(self):
        """所有完整段在目标时钟上的总累积时长（最后一段开口，不计入）。"""
        if not self._cum:
            raise TimelineError("时间线为空，尚未添加任何段")
        return float(self._cum[-1])

    def segments(self):
        """返回段配置的只读快照（list[(at, rate), ...]）。"""
        return list(zip(self._starts, self._rates))

    def __len__(self):
        return len(self._starts)
