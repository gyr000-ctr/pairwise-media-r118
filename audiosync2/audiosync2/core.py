"""audiosync2 核心 API（初始未实现，仅标准库）。"""


class AudioSync2:
    def __init__(self, max_drift, gain):
        """构造"""
        raise NotImplementedError

    def observe(self, av_delta):
        """观测"""
        raise NotImplementedError

    def drift(self):
        """当前漂移"""
        raise NotImplementedError
