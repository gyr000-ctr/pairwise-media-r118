"""audiopacketloss 核心 API（初始未实现，仅标准库）。"""


class PacketLoss:
    def __init__(self, pkt, seed):
        """构造"""
        raise NotImplementedError

    def conceal(self, samples, lost):
        """隐藏"""
        raise NotImplementedError

    def similarity(self, samples):
        """相似度"""
        raise NotImplementedError
