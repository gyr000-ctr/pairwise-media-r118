"""containerindex 核心 API（初始未实现，仅标准库）。"""


class ContainerIndex:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def build(self, blocks):
        """建索引"""
        raise NotImplementedError

    def seek(self, t):
        """定位"""
        raise NotImplementedError
