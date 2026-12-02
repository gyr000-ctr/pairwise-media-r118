"""audiosync2 核心实现：带符号最小二乘漂移估计 + 一阶锁相环时钟驯服。

仅使用 Python 标准库。

模型
----
- ``observe(av_delta)`` 输入一次音画偏差观测（秒，带符号）。
- 一阶锁相环：残差 = 观测 - 累计时钟调整量；本次调整量 = gain * 残差，
  并限幅到 [-max_drift, max_drift] 后累加进时钟偏移。
- 漂移估计：对残差序列关于观测序号做带符号最小二乘（在线 Welford
  协方差更新，O(1) 每次观测），斜率即当前漂移，与逐点（批式）回归一致。
"""

import math

__all__ = [
    "AudioSync2",
    "AudioSyncError",
    "DriftLimitError",
    "LoopGainError",
]


class AudioSyncError(ValueError):
    """audiosync2 非法参数/输入的基类（ValueError 的子类）。"""


class DriftLimitError(AudioSyncError):
    """漂移上限 max_drift 非法。"""


class LoopGainError(AudioSyncError):
    """锁相环增益 gain 非法。"""


def _require_real(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            "%s must be a real number, got %s" % (name, type(value).__name__)
        )
    return float(value)


class AudioSync2:
    """音画同步器：最小二乘漂移估计 + 一阶锁相环时钟驯服。"""

    def __init__(self, max_drift, gain):
        md = _require_real(max_drift, "max_drift")
        if not math.isfinite(md) or md <= 0.0:
            raise DriftLimitError(
                "max_drift must be a positive finite number, got %r" % (max_drift,)
            )
        g = _require_real(gain, "gain")
        if not math.isfinite(g) or g <= 0.0 or g > 1.0:
            raise LoopGainError(
                "gain must be a finite number in (0, 1], got %r" % (gain,)
            )
        self._max_drift = md
        self._gain = g
        self._offset = 0.0      # 累计时钟调整量（驯服后的时钟偏移）
        self._correction = 0.0  # 最近一次时钟调整量（已限幅）
        self._residual = 0.0    # 最近一次残差（观测 - 调整前累计偏移）
        # 在线最小二乘状态（x 为观测序号 0..n-1，y 为残差）
        self._n = 0
        self._mean_y = 0.0
        self._sxy = 0.0

    def observe(self, av_delta):
        """观测一次音画偏差，返回本次（已限幅的）时钟调整量。"""
        e = _require_real(av_delta, "av_delta")
        if not math.isfinite(e):
            raise ValueError("av_delta must be finite, got %r" % (av_delta,))
        # 一阶锁相环：相位检测 -> 比例增益 -> 限幅 -> 累加驯服
        residual = e - self._offset
        step = self._gain * residual
        md = self._max_drift
        if step > md:
            step = md
        elif step < -md:
            step = -md
        self._offset += step
        self._correction = step
        self._residual = residual
        # 带符号最小二乘（Welford 在线协方差；x̄ = n/2 精确已知）
        n = self._n
        dy = residual - self._mean_y
        self._mean_y += dy / (n + 1)
        self._sxy += (n * 0.5) * dy
        self._n = n + 1
        return step

    def drift(self):
        """当前漂移估计：残差序列对观测序号的最小二乘斜率（带符号）。"""
        n = self._n
        if n < 2:
            return 0.0
        sxx = n * (n * n - 1) / 12.0  # sum((i - (n-1)/2)^2), i = 0..n-1
        return self._sxy / sxx

    def residual(self):
        """最近一次残差（观测值减去驯服后的累计时钟偏移）。"""
        return self._residual

    def correction(self):
        """最近一次时钟调整量（已限幅，|correction| <= max_drift）。"""
        return self._correction
