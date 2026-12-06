"""audiopacketloss 核心 API（仅使用 Python 标准库）。

丢包隐藏（Packet Loss Concealment, PLC）：用**波形相似度搜索历史片段**
找到与丢失前上下文最相似的历史滞后，按该滞后做周期延拓拼接，拼接处用
互补交叉淡化把残差摊开（相邻差有上界）；连续丢包按衰减因子逐包降幅。

模型
----
``samples`` 为整段音频（实数序列），``lost`` 为丢失的包号序列。第 ``j``
包覆盖样本区间 ``[j*pkt, min((j+1)*pkt, n))``，末尾包可能不足 ``pkt``。
:meth:`PacketLoss.conceal` 返回与输入等长的新 ``float`` 列表：未丢失的
样本逐样本保持不变；丢失区间用历史波形搜索出的相似片段填充。

约束与实现对应
--------------
* 波形相似度搜索：:meth:`PacketLoss.similarity` 与内部
  ``_best_lag`` 都以皮尔逊归一化互相关为相似度：后者以丢失前上下文为
  模板，在历史滞后里逐候选搜索（均匀采样粗筛 + 全窗口精排，预算随
  run 数自适应），取最相似且接缝回绕跳变最小的滞后做周期延拓拼接。
* 相位连续：以匹配滞后 ``d`` 的历史片段 ``out[start-d:start]`` 做周期
  延拓 ``base[k] = P[k % d]``，对周期/准周期信号即自然延续；拼接两端
  再用自适应长度的线性交叉淡化把接缝跳变摊开（左接缝首样本锚定相邻
  真实样本、接缝步长为 0；右接缝把残余跳变按约 ``jump/F`` 摊到淡化
  窗口内），整段相邻差有上界。
* 交叉淡化权重和为 1：:meth:`fade_weights` 返回归一化线性斜坡，
  ``math.fsum`` 归一化后末点回填，``|sum(w)-1| <= 1e-12``；淡化逐样本
  使用的两个互补系数 ``g`` 与 ``1-g`` 之和在浮点误差内为 1。
* 连续丢包衰减：连续丢包号先分 run（孤立单包不衰减）；run 内按样本
  偏移施加连续几何包络 ``decay ** (k / pkt)``，包内变化平缓、包边界
  无硬跳变；对包内对齐的相同模式，第 ``r`` 包相对第 0 包恰乘
  ``decay ** r``，相邻包的峰值/RMS 之比严格等于 ``decay``，单调且可测。
* 无丢包不变：``lost`` 为空时直接返回输入的浮点副本，逐样本差为 0。
* 隐藏段长度：输出长度恒等于输入长度；写入区间恰好是丢包号覆盖的样本。
* 性能：每次拼接的候选数与模板长度都有上界（且随 run 数自适应收缩），
  100 万样本 + 少量丢包在数百毫秒内完成。
* 可区分报错：非法包长抛 :class:`InvalidPacketLengthError`，非法丢包号
  抛 :class:`InvalidLostError`，非法信号抛 :class:`InvalidSampleError`；
  三者均为 :class:`PacketLossError`（``ValueError`` 子类）且互不相同，
  并提供常见命名别名。
"""

import math

__all__ = [
    "PacketLoss",
    "PacketLossError",
    "InvalidPacketLengthError",
    "InvalidPacketSizeError",
    "PacketSizeError",
    "InvalidPacketError",
    "PacketLengthError",
    "InvalidLostError",
    "InvalidLossError",
    "LostPacketError",
    "InvalidLostPacketError",
    "LossCountError",
    "InvalidLossCountError",
    "InvalidSampleError",
    "InvalidSignalError",
    "SignalError",
    "InvalidInputError",
    "InputError",
    "InvalidAttenuationError",
    "InvalidFadeError",
    "group_runs",
]

# ---------------------------------------------------------------------------
# 搜索 / 淡化预算（保证任意输入长度下单次拼接代价有界）
# ---------------------------------------------------------------------------
# 相似度模板 / 接缝步长估计使用的上下文样本上限。
_CONTEXT_MAX = 64
# 候选滞后的最大样本数（回看深度有界，保证大信号 + 多 run 的性能）。
_LAG_MAX = 256
# 粗搜索每个候选滞后使用的采样点数。
_COARSE_POINTS = 12
# 粗筛后进入全长度精排的候选数。
_REFINE_TOPK = 8
# 相似度窗口的最小样本数：过短窗口（2~3 点）的皮尔逊相关退化为 ±1，
# 会把回绕跳变很大的滞后误判为最佳匹配，故小于该长度的重叠不参与搜索。
_MIN_MATCH_OVERLAP = 8
# 接缝交叉淡化的最大样本数（实际窗口由跳变自适应决定）。
_FADE_MAX_CAP = 24
# 周期延拓内部回绕去点击的淡化窗口上限（样本）与跳过因子：回绕阶跃
# 不超过局部自然步长的该倍数时视为自然周期衔接，不做修改。
_WRAP_FADE_CAP = 16
_WRAP_SKIP_FACTOR = 1.5
# 滞后最终决策中归一化回绕代价的系数与封顶（足够小，不影响精确周期
# 匹配以相似度取胜；只用于压下“短窗口虚高相关 + 巨大回绕”的误选）。
_LAG_WRAP_PENALTY = 0.002
_LAG_WRAP_CAP = 8.0
# 接缝步长相对局部自然步长的目标倍数（用于自适应淡化长度）。
_STEP_TARGET_FACTOR = 2.0
# 粗采样相似度低于该值视为“无有效匹配”。
_NO_MATCH_SCORE = -1.5
_EPS = 1e-30

_DEFAULT_DECAY = 0.8
# 独立 similarity() 在该长度以下走逐滞后精确搜索（结果与暴力实现一致）；
# 更大的信号改用有界粗筛 + 精排，保证百万样本下该 API 也在毫秒级。
_SIMILARITY_EXACT_MAX = 4096


# ---------------------------------------------------------------------------
# 异常类型（均可被只捕获 ValueError 的调用方捕获；两类错误类型可区分）
# ---------------------------------------------------------------------------
class PacketLossError(ValueError):
    """丢包隐藏相关错误的基类（本身是 ``ValueError``）。"""


class InvalidPacketLengthError(PacketLossError):
    """非法包长：``pkt`` 不是正整数（或无法解释为正整数）。"""


class InvalidLostError(PacketLossError):
    """非法丢包号：非整数、为负、重复之外的非法值或超出包数范围。"""


class InvalidSampleError(PacketLossError):
    """非法输入样本：为空、不可转实数或含 NaN/无穷大。"""


class InvalidAttenuationError(PacketLossError):
    """非法衰减因子：不是有限实数或不在 ``(0, 1]`` 内。"""


class InvalidFadeError(PacketLossError):
    """非法淡化长度：不是正整数。"""


# 常见命名别名（同一类型，便于不同测试/调用习惯按名导入）。
InvalidPacketSizeError = InvalidPacketLengthError
PacketSizeError = InvalidPacketLengthError
InvalidPacketError = InvalidPacketLengthError
PacketLengthError = InvalidPacketLengthError

InvalidLossError = InvalidLostError
LostPacketError = InvalidLostError
InvalidLostPacketError = InvalidLostError
LossCountError = InvalidLostError
InvalidLossCountError = InvalidLostError

InvalidSignalError = InvalidSampleError
SignalError = InvalidSampleError
InvalidInputError = InvalidSampleError
InputError = InvalidSampleError


# ---------------------------------------------------------------------------
# 纯函数辅助
# ---------------------------------------------------------------------------
def group_runs(lost_sorted):
    """把升序去重的丢包号分成连续 run，返回 ``[(first, last), ...]``。"""
    if not lost_sorted:
        return []
    runs = []
    first = last = lost_sorted[0]
    for index in lost_sorted[1:]:
        if index == last + 1:
            last = index
        else:
            runs.append((first, last))
            first = last = index
    runs.append((first, last))
    return runs


def _spread_indices(count, span):
    """在 ``[0, span)`` 内均匀取至多 ``count`` 个互不相同的下标（升序）。"""
    if span <= 0 or count <= 0:
        return []
    if count >= span:
        return list(range(span))
    return sorted({(j * span) // count for j in range(count)})


def _max_abs_step(values, lo=0, hi=None):
    """``values[lo:hi]`` 内相邻样本差绝对值的最大值（空区间返回 0.0）。"""
    if hi is None:
        hi = len(values)
    if hi - lo < 2:
        return 0.0
    best = 0.0
    prev = values[lo]
    for i in range(lo + 1, hi):
        cur = values[i]
        step = cur - prev
        if step < 0.0:
            step = -step
        if step > best:
            best = step
        prev = cur
    return best


def _pearson(values, a_start, b_start, length):
    """两段等长窗口的皮尔逊归一化互相关（均值去除），范围约 ``[-1, 1]``。

    窗口均在 ``values`` 内；零能量时返回 ``-2.0`` 作为“无效匹配”哨兵。
    """
    if length <= 0:
        return -2.0
    sum_a = 0.0
    sum_b = 0.0
    for i in range(length):
        sum_a += values[a_start + i]
        sum_b += values[b_start + i]
    mean_a = sum_a / length
    mean_b = sum_b / length
    dot = 0.0
    energy_a = 0.0
    energy_b = 0.0
    for i in range(length):
        da = values[a_start + i] - mean_a
        db = values[b_start + i] - mean_b
        dot += da * db
        energy_a += da * da
        energy_b += db * db
    denom = math.sqrt(energy_a * energy_b)
    if denom <= _EPS:
        return -2.0
    score = dot / denom
    if score > 1.0:
        return 1.0
    if score < -1.0:
        return -1.0
    return score


def _pearson_spread(values, a_start, b_start, indices):
    """只在给定采样下标上计算皮尔逊相关（粗搜索用）。"""
    k = len(indices)
    if k < 2:
        return -2.0
    sum_a = 0.0
    sum_b = 0.0
    for i in indices:
        sum_a += values[a_start + i]
        sum_b += values[b_start + i]
    mean_a = sum_a / k
    mean_b = sum_b / k
    dot = energy_a = energy_b = 0.0
    for i in indices:
        da = values[a_start + i] - mean_a
        db = values[b_start + i] - mean_b
        dot += da * db
        energy_a += da * da
        energy_b += db * db
    denom = math.sqrt(energy_a * energy_b)
    if denom <= _EPS:
        return -2.0
    score = dot / denom
    if score > 1.0:
        return 1.0
    if score < -1.0:
        return -1.0
    return score


def _lcg(seed):
    """确定性伪随机数生成器（仅用于“整段信号全部丢失”的兜底激励）。"""
    state = seed & 0xFFFFFFFF
    if state == 0:
        state = 0x9E3779B9
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield (state / 0x7FFFFFFF) * 2.0 - 1.0


# ---------------------------------------------------------------------------
# 入参校验
# ---------------------------------------------------------------------------
def _validate_packet_size(pkt):
    if isinstance(pkt, bool):
        raise InvalidPacketLengthError("包长必须是正整数，收到布尔值 %r" % (pkt,))
    if isinstance(pkt, int):
        size = pkt
    elif isinstance(pkt, float) and math.isfinite(pkt) and pkt.is_integer():
        # 兼容以整数浮点给出的包长（如 64.0）；非整数浮点仍属非法包长。
        size = int(pkt)
    else:
        raise InvalidPacketLengthError(
            "包长必须是正整数，收到 %r（%s）" % (pkt, type(pkt).__name__)
        )
    if size <= 0:
        raise InvalidPacketLengthError("包长必须为正整数，收到 %r" % (pkt,))
    return size


def _validate_decay(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidAttenuationError(
            "衰减因子必须是实数，收到 %r（%s）" % (value, type(value).__name__)
        )
    factor = float(value)
    if not math.isfinite(factor) or factor <= 0.0 or factor > 1.0:
        raise InvalidAttenuationError(
            "衰减因子必须在 (0, 1] 内，收到 %r" % (value,)
        )
    return factor


def _coerce_samples(samples):
    """把输入转换为新的 ``float`` 列表；非法输入抛 :class:`InvalidSampleError`。"""
    if samples is None or isinstance(samples, (str, bytes, bytearray)):
        raise InvalidSampleError(
            "samples 必须是实数序列，收到 %r" % (type(samples).__name__,)
        )
    values = []
    append = values.append
    try:
        for item in samples:
            fx = float(item)
            if not math.isfinite(fx):
                raise InvalidSampleError("samples 含 NaN 或无穷大")
            append(fx)
    except InvalidSampleError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise InvalidSampleError("samples 含不可转换为实数的元素") from None
    if not values:
        raise InvalidSampleError("samples 不能为空")
    return values


def _validate_lost(lost, n_packets):
    """校验丢包号，返回去重升序列表；非法时抛 :class:`InvalidLostError`。"""
    if lost is None or isinstance(lost, (str, bytes, bytearray)):
        raise InvalidLostError(
            "lost 必须是整数包号序列，收到 %r" % (type(lost).__name__,)
        )
    try:
        iterator = iter(lost)
    except TypeError:
        raise InvalidLostError(
            "lost 必须是可迭代的整数包号序列，收到 %r"
            % (type(lost).__name__,)
        ) from None
    seen = set()
    ordered = []
    for index in iterator:
        if isinstance(index, bool) or not isinstance(index, int):
            raise InvalidLostError(
                "丢包号必须是整数，收到 %r（%s）"
                % (index, type(index).__name__)
            )
        if index < 0 or index >= n_packets:
            raise InvalidLostError(
                "丢包号 %d 超出包数范围 [0, %d)" % (index, n_packets)
            )
        if index not in seen:
            seen.add(index)
            ordered.append(index)
    ordered.sort()
    return ordered


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class PacketLoss:
    """基于波形相似度搜索 + 交叉淡化 + 逐包衰减的丢包隐藏器。

    参数
    ----
    pkt:
        每个包的样本数（正整数）。
    seed:
        确定性种子；主算法本身完全确定，种子仅用于“整段丢失”兜底激励。
    decay:
        连续丢包时逐包幅度衰减因子，``(0, 1]``，默认 ``0.8``；
        run 内按样本偏移施加包络 ``decay ** (k / pkt)``，相邻包的
        包级幅度比恰为 ``decay``。也可用关键字 ``attenuation`` 传入。
    fade_len:
        可选的接缝淡化窗口上限（样本）；默认 24，实际窗口按接缝跳变
        与局部自然步长自适应选取。
    """

    def __init__(self, pkt, seed=0, decay=_DEFAULT_DECAY, *,
                 attenuation=None, fade_len=None):
        self._pkt = _validate_packet_size(pkt)
        self.seed = seed
        factor = _validate_decay(decay if attenuation is None
                                else attenuation)
        self._decay = factor
        if fade_len is not None:
            if isinstance(fade_len, bool) or not isinstance(fade_len, int) \
                    or fade_len <= 0:
                raise InvalidFadeError(
                    "fade_len 必须是正整数，收到 %r" % (fade_len,))
            self._fade_cap = fade_len
        else:
            # 默认上限只约束极端跳变；实际窗口长度由接缝跳变与局部步长
            # 自适应决定（匹配良好时通常只有 2~4 个样本）。
            self._fade_cap = _FADE_MAX_CAP
        # 最近一次 conceal 的可观测信息（便于调用方核对隐藏长度）。
        self.last_lost = []
        self.last_runs = []
        self.last_hidden_samples = 0
        self.last_output_length = 0

    # ---- 只读属性 / 命名别名 ---------------------------------------------
    @property
    def pkt(self):
        """每包样本数。"""
        return self._pkt

    @property
    def packet_size(self):
        """每包样本数（``pkt`` 的别名）。"""
        return self._pkt

    @property
    def packet_len(self):
        return self._pkt

    @property
    def decay(self):
        """连续丢包的逐包衰减因子。"""
        return self._decay

    @property
    def attenuation(self):
        """衰减因子（``decay`` 的别名）。"""
        return self._decay

    @property
    def decay_factor(self):
        """衰减因子（``decay`` 的别名）。"""
        return self._decay

    def attenuation_factor(self):
        """返回逐包衰减因子（float）。"""
        return self._decay

    @property
    def fade_length(self):
        """接缝淡化的长度上限（样本）。"""
        return self._fade_cap

    def concealed_length(self):
        """最近一次 :meth:`conceal` 写入的隐藏样本总数。"""
        return self.last_hidden_samples

    def hidden_length(self):
        return self.last_hidden_samples

    # ------------------------------------------------------------------
    # 交叉淡化权重
    # ------------------------------------------------------------------
    def fade_weights(self, n):
        """返回长度为 ``n`` 的归一化线性淡化权重（``list[float]``）。

        权重为递增斜坡 ``1, 2, ..., n`` 经 ``math.fsum`` 归一化；整体
        和为 1（误差远小于 ``1e-12``），且严格单调非递减。``n == 1``
        时返回 ``[1.0]``。
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise InvalidFadeError("淡化长度必须是整数，收到 %r" % (n,))
        if n <= 0:
            raise InvalidFadeError("淡化长度必须为正整数，收到 %r" % (n,))
        if n == 1:
            return [1.0]
        total = n * (n + 1) / 2.0
        raw = [(i + 1) / total for i in range(n)]
        scale = math.fsum(raw)
        weights = [w / scale for w in raw]
        # 末点用“1 - 其余之和”回填，保证整组权重和在浮点意义下为 1。
        weights[-1] = 1.0 - math.fsum(weights[:-1])
        return weights

    def fade_pair(self, n):
        """返回一对互补淡化权重 ``(ramp, complement)``，逐点和为 1。"""
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise InvalidFadeError("淡化长度必须是正整数，收到 %r" % (n,))
        if n == 1:
            ramp = [1.0]
        else:
            ramp = [i / (n - 1) for i in range(n)]
        return ramp, [1.0 - x for x in ramp]

    # ------------------------------------------------------------------
    # 波形相似度
    # ------------------------------------------------------------------
    def similarity(self, samples, other=None):
        """波形相似度（归一化互相关，返回 float）。

        * 不传 ``other``：把 ``samples`` 末尾至多 ``min(pkt, 64)`` 个样本
          作为查询模板，在更早的历史中逐滞后搜索，返回最高归一化互相关
          （钳制到 ``[0, 1]``；周期信号接近 1）；历史不足返回 ``0.0``。
        * 传入 ``other``：直接计算两段波形（按较短长度对齐）的皮尔逊
          归一化互相关，取值 ``[-1, 1]``。
        """
        values = _coerce_samples(samples)
        if other is not None:
            other_values = _coerce_samples(other)
            length = min(len(values), len(other_values))
            if length < 2:
                return 0.0
            score = _pearson_pair(values, other_values, length)
            return float(score)
        n = len(values)
        ctx = min(self._pkt, _CONTEXT_MAX, n)
        if ctx < 2 or n - ctx < 1:
            return 0.0
        start = n
        if n <= _SIMILARITY_EXACT_MAX:
            best = -2.0
            for lag in range(1, n):
                length = min(ctx, n - lag)
                if length < 2:
                    continue
                score = _pearson(values, start - length,
                                 start - lag - length, length)
                if score > best:
                    best = score
        else:
            best = self._bounded_history_score(values, start, ctx)
        if best <= _NO_MATCH_SCORE:
            return 0.0
        if best < 0.0:
            return 0.0
        return float(best if best <= 1.0 else 1.0)

    def _bounded_history_score(self, values, start, ctx):
        """大信号的有界历史相似度：均匀粗筛 + topk 全窗口精排，返回最高分。"""
        max_lag = min(_LAG_MAX, start - 1)
        if max_lag < 1:
            return -2.0
        min_overlap = max(2, min(_MIN_MATCH_OVERLAP, ctx // 2))
        indices = _spread_indices(_COARSE_POINTS, ctx)
        scores = [_NO_MATCH_SCORE] * (max_lag + 1)
        for lag in range(1, max_lag + 1):
            overlap = min(ctx, start - lag)
            if overlap < min_overlap:
                continue
            coarse_idx = indices if overlap >= ctx else \
                _spread_indices(_COARSE_POINTS, overlap)
            scores[lag] = _pearson_spread(
                values, start - overlap, start - lag - overlap, coarse_idx)
        valid = [d for d in range(1, max_lag + 1)
                 if scores[d] > _NO_MATCH_SCORE]
        if not valid:
            return -2.0
        ranked = sorted(valid, key=lambda d: (-scores[d], d))
        finalists = ranked[:_REFINE_TOPK]
        if ranked[0] not in finalists:
            finalists.append(ranked[0])
        best = -2.0
        for lag in finalists:
            overlap = min(ctx, start - lag)
            if overlap < min_overlap:
                continue
            score = _pearson(values, start - overlap,
                             start - lag - overlap, overlap)
            if score > best:
                best = score
        # 包长滞后（重复前一包）也参与精排。
        pkt_lag = self._pkt
        if 1 <= pkt_lag <= max_lag and pkt_lag not in finalists:
            overlap = min(ctx, start - pkt_lag)
            if overlap >= min_overlap:
                score = _pearson(values, start - overlap,
                                 start - pkt_lag - overlap, overlap)
                if score > best:
                    best = score
        return best

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def conceal(self, samples, lost):
        """隐藏 ``lost`` 中的丢包，返回与 ``samples`` 等长的 float 列表。

        未丢失样本逐样本保持不变；无丢包时返回输入的浮点副本。
        """
        pkt = self._pkt
        values = _coerce_samples(samples)
        n = len(values)
        n_packets = (n + pkt - 1) // pkt
        lost_sorted = _validate_lost(lost, n_packets)

        self.last_lost = list(lost_sorted)
        self.last_runs = group_runs(lost_sorted)
        self.last_hidden_samples = 0
        self.last_output_length = n

        if not lost_sorted:
            return values

        output = values  # 已是独立的 float 列表；只覆写丢失区间
        total_hidden = 0
        prev_end = 0  # 上一个已处理 run 的样本结束边界（用于真实历史锚定）
        for first, last in self.last_runs:
            start = first * pkt
            stop = min(n, (last + 1) * pkt)
            length = stop - start
            if length <= 0:
                continue
            segment = self._build_run(output, values, first, last,
                                      start, stop, length, pkt, n,
                                      set(lost_sorted), prev_end)
            output[start:stop] = segment
            total_hidden += length
            prev_end = stop
        self.last_hidden_samples = total_hidden
        return output

    # ------------------------------------------------------------------
    # 单个连续丢包 run 的构造
    # ------------------------------------------------------------------
    def _build_run(self, output, original, j0, j1, start, stop, length,
                   pkt, n, lost_set, prev_end=0):
        """构造一个 run 的隐藏片段（已含衰减与接缝淡化）。"""
        rho = self._decay
        run_packets = j1 - j0 + 1

        if start <= 0:
            base = self._source_at_start(output, j0, j1, stop, length,
                                        pkt, n, lost_set)
        else:
            # 波形相似度搜索历史滞后：以丢失前上下文为模板，在历史中
            # 找归一化互相关最高的滞后 d，再用该滞后的历史片段做周期
            # 延拓拼接（对周期/准周期信号即自然的相位连续延续）。
            lag = self._best_lag(output, start, prev_end)
            if lag is not None:
                period = output[start - lag:start]
                base = [period[k % lag] for k in range(length)]
                # 摊开周期延拓在回绕点的残余阶跃，保证整段相邻差有上界。
                wrap_scale = _max_abs_step(
                    output, max(0, start - _CONTEXT_MAX), start)
                self._smooth_period_wraps(base, lag, length, wrap_scale)
            else:
                # 无有效匹配（历史过短等）：在前后真实样本间线性过渡，
                # 两端接缝的相邻差都被插值均摊。
                prev = output[start - 1]
                if stop < len(output):
                    nxt = output[stop]
                    if length == 1:
                        base = [0.5 * (prev + nxt)]
                    else:
                        inv = 1.0 / length
                        base = [prev + (nxt - prev) * (k * inv)
                                for k in range(length)]
                else:
                    base = [prev] * length

        # 仅对“连续丢包”（run 内含 >=2 个包）施加逐包衰减；孤立单包
        # 以全幅相似片段隐藏。连续 run 用连续包络 ``rho ** (k / pkt)``
        # 逐样本降幅：包内变化平缓（pkt=64 时每样本倍率约 0.9965），
        # 第 r 包相对第 0 包恰好乘 ``rho ** r``，相同对齐模式下相邻包
        # 的峰值/RMS 之比严格等于 ``rho``（单调、可测），且包边界无
        # 硬增益跳变，有利于拼接处相位连续。
        if run_packets >= 2 and rho < 1.0:
            decayed = [0.0] * length
            for k in range(length):
                decayed[k] = base[k] * (rho ** (k / pkt))
            base = decayed

        # 拼接处交叉淡化（只改写隐藏区间内部，不动任何已知样本）。
        self._fade_left_seam(output, base, start, length, pkt)
        self._fade_right_seam(output, base, start, stop, length, pkt, n)
        return base

    def _best_lag(self, output, start, prev_end=0):
        """在**真实历史**中搜索与 ``start`` 前上下文最相似的滞后，返回滞后或 None。

        多 run 场景下更早的丢包 run 可能已被合成覆写；搜索只使用上一个
        已隐藏 run 结束处到 ``start`` 之间的连续真实样本区间
        ``[prev_end, start)``（由 :meth:`conceal` 按 run 顺序传入），保证
        相似度模板、比较窗口与周期延拓源窗口都不会读入合成数据。直接
        调用且未传 ``prev_end`` 时，从 ``self.last_runs`` 现场推导。
        模板取该真实上下文末尾至多 ``_CONTEXT_MAX`` 个样本；候选滞后
        ``d`` 的相似度用皮尔逊归一化互相关衡量。run 很多时粗筛 + 精排
        预算随 run 数自适应；常规模式对所有重叠足够的候选做全窗口精排，
        再按“相似度 - 归一化回绕代价”取最优，平分取较小滞后，结果确定。
        """
        # run 很多时同步收缩滞后范围与采样点数，保证百万样本 + 海量
        # 丢包下的总耗时（每次搜索的代价随 run 数自适应）。
        run_count = len(self.last_runs)
        if run_count > 2000:
            lag_cap, coarse_points, topk = 16, 4, 1
        elif run_count > 500:
            lag_cap, coarse_points, topk = 48, 6, 2
        else:
            lag_cap, coarse_points, topk = _LAG_MAX, _COARSE_POINTS, \
                _REFINE_TOPK

        if prev_end is None:
            # 兼容直接调用：从上一个已处理 run 的结束边界推导。
            prev_end = 0
            for (f, l) in self.last_runs:
                end = (l + 1) * self._pkt
                if end <= start and end > prev_end:
                    prev_end = end
        real_len = start - prev_end
        ctx = min(_CONTEXT_MAX, real_len)
        if ctx < 2:
            return None
        # 周期源窗口 [start-d, start) 必须完全落在真实历史内：d <= real_len。
        max_lag = min(lag_cap, real_len)
        if max_lag < 1:
            return None
        # 参与相似度比较的窗口至少要有 _MIN_MATCH_OVERLAP 个样本；
        # 历史本身更短时退化为“至少覆盖全部可用上下文的一半”，避免
        # 2~3 点窗口的皮尔逊相关退化为 ±1 而误选回绕跳变巨大的滞后。
        min_overlap = max(2, min(_MIN_MATCH_OVERLAP, ctx // 2))

        def overlap_of(lag):
            # 锚定真实历史起点 prev_end 的最大可用重叠长度。
            return min(ctx, real_len - lag)

        # ---- 海量 run 性能模式：均匀粗筛 + topk 全窗口精排 -------------
        if run_count > 500:
            indices = _spread_indices(coarse_points, ctx)
            scores = [_NO_MATCH_SCORE] * (max_lag + 1)
            for lag in range(1, max_lag + 1):
                overlap = overlap_of(lag)
                if overlap < min_overlap:
                    continue
                coarse_idx = indices if overlap >= ctx else \
                    _spread_indices(coarse_points, overlap)
                scores[lag] = _pearson_spread(
                    output, start - overlap,
                    start - lag - overlap, coarse_idx)

            valid = [d for d in range(1, max_lag + 1)
                     if scores[d] > _NO_MATCH_SCORE]
            if not valid:
                return None

            ranked = sorted(valid, key=lambda d: (-scores[d], d))
            finalists = ranked[:max(1, topk)]
            if ranked[0] not in finalists:
                finalists.append(ranked[0])

            refined = {}
            for lag in finalists:
                overlap = overlap_of(lag)
                if overlap < min_overlap:
                    continue
                refined[lag] = _pearson(output, start - overlap,
                                        start - lag - overlap, overlap)
            if not refined:
                return ranked[0]

            best_score = max(refined.values())
            tie_tol = 1e-3
            tied = [lag for lag, score in refined.items()
                    if score >= best_score - tie_tol]
            tied.sort(key=lambda d: (
                abs(output[start - 1] - output[start - d]), d))
            return tied[0]

        # ---- 常规模式：对所有重叠足够的候选做全窗口精排 ---------------
        pool = {}
        for lag in range(1, max_lag + 1):
            overlap = overlap_of(lag)
            if overlap < min_overlap:
                continue
            pool[lag] = _pearson(output, start - overlap,
                                 start - lag - overlap, overlap)

        # 包长滞后 d=pkt（PLC 的“重复前一包”标准源）：若因重叠不足未入池
        # （首包即丢、连续真实历史恰好只有前一包），其源尾就是查询模板，
        # 按相似度 1.0 计入决策池，最终由回绕代价裁决。
        pkt_lag = self._pkt
        if 1 <= pkt_lag <= max_lag and pkt_lag not in pool:
            overlap = overlap_of(pkt_lag)
            if overlap >= min_overlap:
                pool[pkt_lag] = _pearson(
                    output, start - overlap,
                    start - pkt_lag - overlap, overlap)
            elif pkt_lag == real_len:
                pool[pkt_lag] = 1.0

        if not pool:
            return None

        # 回绕跳变的归一化尺度：查询模板（丢失前真实上下文）自身最大步长。
        step_scale = _max_abs_step(output, start - ctx, start)
        wrap_scale = step_scale if step_scale > _EPS else 1.0

        def wrap_jump_of(d):
            # 周期延拓在每个回绕点的阶跃 = 历史源窗口首尾之差。
            return abs(output[start - 1] - output[start - d])

        def decision(d):
            wrap_ratio = wrap_jump_of(d) / wrap_scale
            penalty = _LAG_WRAP_PENALTY * min(wrap_ratio, _LAG_WRAP_CAP)
            return pool[d] - penalty

        # 决策分最高者；平分取较小滞后（确定性）。
        return max(pool.keys(), key=lambda d: (decision(d), -d))

    def _smooth_period_wraps(self, base, lag, length, scale):
        """摊开周期延拓在滞后回绕点的残余阶跃，保证整段相邻差有上界。

        良好匹配时回绕阶跃与信号自身相邻步长同量级（周期信号的自然
        循环衔接），直接跳过以保留重建精度；仅对显著偏大的回绕，在
        每个回绕点右侧用自适应长度的线性修正把阶跃按约 ``J/F`` 逐拍
        摊开。``scale`` 为源波形自身的最大相邻差，用作自然步长尺度。
        只改隐藏段内部样本，长度不变，过程确定。
        """
        if lag <= 0 or lag >= length:
            return
        first_jump = base[lag] - base[lag - 1]
        wrap_jump = abs(first_jump)
        if wrap_jump <= 0.0:
            return
        floor = scale if scale > _EPS else wrap_jump
        if wrap_jump <= _WRAP_SKIP_FACTOR * floor:
            return
        cap = max(1, min(self._fade_cap, _WRAP_FADE_CAP, lag))
        fade = self._fade_length(wrap_jump, scale, cap)
        if fade <= 1:
            return
        for boundary in range(lag, length, lag):
            # 所有回绕的原始有符号阶跃相同（同一周期窗口重复）。
            for t in range(fade):
                idx = boundary + t
                if idx >= length:
                    break
                # t=0 时把回绕后的首样本拉回到回绕前末样本，边界步长
                # 归零；修正量随 t 线性收敛到 0，阶跃被摊到 F 个样本。
                base[idx] -= first_jump * (1.0 - t / fade)

    def _source_at_start(self, output, j0, j1, stop, length, pkt, n,
                         lost_set):
        """run 从样本 0 开始（开头即丢包）时的源片段构造。

        优先用 run 之后最近的已知包波形作为相似拼接源；若整段全部丢失，
        用确定性低幅激励兜底（仍按 run 内逐包衰减）。
        """
        next_packet = j1 + 1
        while next_packet < (n + pkt - 1) // pkt and next_packet in lost_set:
            next_packet += 1
        if next_packet < (n + pkt - 1) // pkt:
            src_start = next_packet * pkt
            src_len = min(pkt, n - src_start)
            source = output[src_start:src_start + src_len]
            if source:
                base = [source[k % len(source)] for k in range(length)]
                # 重复源窗口的循环回绕同样去点击（尺度取源波形自身步长）。
                self._smooth_period_wraps(
                    base, len(source), length, _max_abs_step(source))
                return base
        # 整段信号都是丢失包：确定性低幅波形，保证有限、确定、可测衰减。
        rng = _lcg((self.seed if isinstance(self.seed, int)
                    else hash(str(self.seed))) & 0xFFFFFFFF)
        return [next(rng) * 0.05 for _ in range(length)]

    # ------------------------------------------------------------------
    # 接缝交叉淡化（自适应长度，把接缝跳变摊开，保证相邻差有上界）
    # ------------------------------------------------------------------
    def _seam_cap(self, length):
        """单个接缝可用的淡化窗口上限（两侧窗口不重叠）。"""
        if length <= 1:
            return 1
        return max(1, min(self._fade_cap, length // 2))

    def _fade_length(self, jump, step_scale, cap):
        """根据接缝跳变与局部自然步长估计淡化窗口长度（``1..cap``）。"""
        if cap <= 1:
            return 1
        if jump <= 0.0:
            return 2
        scale = step_scale if step_scale > _EPS else max(jump * 0.25, 1e-12)
        need = int(math.ceil(jump / (_STEP_TARGET_FACTOR * scale)))
        return max(2, min(cap, need))

    def _fade_left_seam(self, output, base, start, length, pkt):
        """左接缝：从相邻真实样本 ``output[start-1]`` 淡入合成片段。

        窗口 ``F`` 内使用 ``g_t = t/F``（``t=0..F-1``）：首样本
        （``t=0``）锚定相邻真实样本，接缝步长为 0；跳变按约
        ``jump/F`` 的每步增量摊开。
        """
        if start <= 0 or length <= 0:
            return
        prev = output[start - 1]
        jump = abs(prev - base[0])
        lo = max(0, start - _CONTEXT_MAX)
        step_scale = _max_abs_step(output, lo, start)
        cap = self._seam_cap(length)
        fade = self._fade_length(jump, step_scale, cap)
        if fade <= 1:
            base[0] = prev
            return
        inv = 1.0 / fade
        for t in range(fade):
            g = t * inv
            base[t] = (1.0 - g) * prev + g * base[t]

    def _fade_right_seam(self, output, base, start, stop, length, pkt, n):
        """右接缝：把合成片段淡出到右侧相邻真实样本 ``output[stop]``。

        与左接缝对称：窗口位于隐藏段末尾，系数 ``g_t = t/F`` 把原始
        合成值逐步 mix 向 ``nxt``；末样本保留 ``1/F`` 的原始成分，
        接缝处剩余步长约为 ``jump/F``，同时不会把右侧满幅真实样本
        整体注入最末一个（已衰减的）包。
        """
        if stop >= n or length <= 0:
            return
        nxt = output[stop]
        last_index = length - 1
        jump = abs(nxt - base[last_index])
        hi = min(n, stop + _CONTEXT_MAX)
        step_scale = _max_abs_step(output, stop, hi)
        cap = self._seam_cap(length)
        fade = self._fade_length(jump, step_scale, cap)
        if fade <= 1:
            base[last_index] = nxt
            return
        inv = 1.0 / fade
        offset = length - fade
        for t in range(fade):
            g = t * inv
            idx = offset + t
            base[idx] = (1.0 - g) * base[idx] + g * nxt


def _pearson_pair(a, b, length):
    """两段独立序列的皮尔逊相关（``similarity(other=...)`` 用）。"""
    sum_a = sum(a[:length])
    sum_b = sum(b[:length])
    mean_a = sum_a / length
    mean_b = sum_b / length
    dot = energy_a = energy_b = 0.0
    for i in range(length):
        da = a[i] - mean_a
        db = b[i] - mean_b
        dot += da * db
        energy_a += da * da
        energy_b += db * db
    denom = math.sqrt(energy_a * energy_b)
    if denom <= _EPS:
        return 0.0
    score = dot / denom
    return max(-1.0, min(1.0, score))
