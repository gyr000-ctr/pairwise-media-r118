"""timelineresample：时间线重采样（分段累积时钟 + 理性插值 + 反向牛顿）。"""

from .core import (
    TimelineError,
    InvalidRateError,
    InvalidSegmentError,
    TimelineResample,
)

__all__ = [
    "TimelineResample",
    "TimelineError",
    "InvalidRateError",
    "InvalidSegmentError",
]
