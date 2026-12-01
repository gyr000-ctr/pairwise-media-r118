"""timelineresample 核心 API（初始未实现，仅标准库）。"""


class TimelineResample:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def segment(self, at, rate):
        """加段"""
        raise NotImplementedError

    def map(self, t):
        """正映射"""
        raise NotImplementedError
