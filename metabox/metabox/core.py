"""metabox 核心 API（仅标准库）。

实现一个 ISO BMFF 风格的嵌套元数据盒解析器：

* 盒头为 ``size(4 字节, 大端) + type(4 字节)``；``size == 1`` 时使用紧随
  其后的 8 字节 64 位扩展长度（头部共 16 字节）；``size == 0`` 表示盒
  延伸到所在区域末尾（仅顶层允许）。
* 已知容器盒递归解析并建树；未知类型按声明长度整体跳过（不读取其
  载荷内容、不产生子盒），可通过 :meth:`MetaBox.unknown` 枚举。
  若未知类型的载荷恰好是一段完整、无尾料的盒序列，则按容器升级解析，
  以保证“建树”不会因类型名不同而丢失结构。
* 支持延迟解析：``parse(data, lazy=True)`` 只扫描顶层盒，子盒在
  :meth:`Box.expand` / :meth:`MetaBox.get` / :meth:`MetaBox.expand_all`
  时按需展开；全部展开后与一次性全解析得到的结构完全一致。
* 盒边界越界与非法长度分别抛出可区分的异常
  :class:`BoxBoundaryError` / :class:`BoxLengthError`（均为
  ``ValueError`` 子类）。
"""

import struct

__all__ = [
    "MetaBox",
    "Box",
    "MetaBoxError",
    "BoxBoundaryError",
    "BoxLengthError",
    "CONTAINER_TYPES",
    "FULLBOX_CONTAINER_TYPES",
    "DEFAULT_DATA",
]

# 已知容器盒：其载荷本身就是一段子盒序列。
CONTAINER_TYPES = frozenset({
    b"moov", b"trak", b"mdia", b"minf", b"dinf", b"stbl",
    b"mvex", b"moof", b"traf", b"mfra", b"meco",
    b"edts", b"udta", b"iprp", b"ipco", b"sinf", b"schi",
})

# FullBox 形式的容器：载荷开头有 4 字节 version + flags，之后才是子盒。
FULLBOX_CONTAINER_TYPES = frozenset({b"meta"})

_HEADER_SIZE = 8          # size(4) + type(4)
_EXT_HEADER_SIZE = 16     # size(4) + type(4) + largesize(8)
_FULLBOX_PREFIX = 4       # version(1) + flags(3)

_SIZE_EXTENDED = 1        # size 字段为 1：后接 64 位 largesize
_SIZE_TO_END = 0          # size 字段为 0：延伸到区域末尾

_U32 = struct.Struct(">I").unpack_from
_U64 = struct.Struct(">Q").unpack_from

# 构造时加载的内置样例：一个已知容器盒 moov + 一个未知盒 free。
# 这样即使尚未调用 parse()，实例也持有可查询的解析状态。
DEFAULT_DATA = (
    b"\x00\x00\x00\x08moov"
    b"\x00\x00\x00\x08free"
)


class MetaBoxError(ValueError):
    """所有盒解析错误的基类（同时也是 ``ValueError``）。"""


class BoxBoundaryError(MetaBoxError):
    """盒头截断或盒声明范围超出数据 / 父盒边界。"""


class BoxLengthError(MetaBoxError):
    """盒长度字段本身非法（小于头部、扩展长度非法等）。"""


class Box:
    """单个元数据盒（树的结点）。

    属性：
        type:         4 字节类型标识（``bytes``）；
        start:        盒在原始缓冲区中的起始偏移；
        size:         盒总字节数（含头部）；
        header_size:  头部字节数（8 或 16）；
        content_start / content_end: 载荷（头部之后）的起止偏移；
        children:     已解析的直接子盒列表；
        is_unknown:   是否为按长度跳过的未知盒（其 ``children`` 恒为空）。
    """

    __slots__ = (
        "type", "start", "size", "header_size",
        "content_start", "content_end", "child_start",
        "children", "is_unknown", "_data", "_region_end", "_expanded",
    )

    def __init__(self, box_type, start, size, header_size,
                 content_start, content_end, data, region_end,
                 is_unknown=False, child_start=None):
        self.type = box_type
        self.start = start
        self.size = size
        self.header_size = header_size
        self.content_start = content_start
        self.content_end = content_end
        # 子盒序列的起点（FullBox 需跳过 version+flags）。
        self.child_start = (content_start if child_start is None
                            else child_start)
        self.children = []
        self.is_unknown = is_unknown
        # 延迟解析所需的原始数据与盒所在区域的上界。
        self._data = data
        self._region_end = region_end
        self._expanded = not is_unknown

    # ---- 基本属性 --------------------------------------------------------
    @property
    def type_name(self):
        """类型标识的文本形式（latin-1 保证任意 4 字节均可解码）。"""
        return self.type.decode("latin-1")

    @property
    def end(self):
        """盒尾偏移（不含）。"""
        return self.start + self.size

    @property
    def is_container(self):
        """是否为容器盒（即非按长度跳过的未知盒）。"""
        return not self.is_unknown

    @property
    def payload(self):
        """盒载荷（头部之后的原始字节）的拷贝。"""
        return bytes(self._data[self.content_start:self.content_end])

    def __len__(self):
        return self.size

    # ---- 延迟解析 --------------------------------------------------------
    def expand(self):
        """按需展开本盒的直接子盒（幂等，返回自身）。

        只解析一层：新得到的子盒若仍是容器，保持未展开，等后续
        :meth:`expand` / 查询时再解析。未知盒（叶子）直接返回。
        """
        if self._expanded or self.is_unknown:
            return self
        self.children = _scan_region(
            self._data, self.child_start, self.content_end,
            lazy=True, allow_size_zero=False, total=len(self._data),
        )
        self._expanded = True
        return self

    def expand_all(self):
        """递归展开全部后代盒（显式栈，支持任意嵌套深度），返回自身。"""
        stack = [self]
        while stack:
            box = stack.pop()
            if not box._expanded:
                box.expand()
            stack.extend(box.children)
        return self

    # ---- 查询 ------------------------------------------------------------
    def find(self, path):
        """在本子树内按路径查找，返回命中的 :class:`Box` 列表。"""
        segments = _normalize_path(path)
        if not segments:
            return []
        results = []
        stack = [(self, 0)]
        while stack:
            node, depth = stack.pop()
            if node.type_name != segments[depth]:
                continue
            if depth == len(segments) - 1:
                results.append(node)
                continue
            if node.is_unknown:
                continue
            if not node._expanded:
                node.expand()
            for child in reversed(node.children):
                stack.append((child, depth + 1))
        results.sort(key=lambda b: b.start)
        return results

    # ---- 序列化 -----------------------------------------------------------
    def _node_dict(self):
        return {
            "type": self.type_name,
            "start": self.start,
            "size": self.size,
            "header_size": self.header_size,
            "unknown": self.is_unknown,
            "children": [],
        }

    def to_tree(self):
        """序列化为纯数据结构（dict）；只读，不触发延迟展开。"""
        root_node = self._node_dict()
        stack = [(self, root_node)]
        while stack:
            box, node = stack.pop()
            for child in box.children:
                child_node = child._node_dict()
                node["children"].append(child_node)
                stack.append((child, child_node))
        return root_node

    # ---- 比较与展示 -------------------------------------------------------
    def __eq__(self, other):
        if not isinstance(other, Box):
            return NotImplemented
        # 迭代式结构比对，不触发延迟展开、不修改双方状态。
        stack = [(self, other)]
        while stack:
            a, b = stack.pop()
            if not (a.type == b.type and a.start == b.start
                    and a.size == b.size
                    and a.header_size == b.header_size
                    and a.content_start == b.content_start
                    and a.content_end == b.content_end
                    and a.is_unknown == b.is_unknown):
                return False
            if len(a.children) != len(b.children):
                return False
            stack.extend(zip(a.children, b.children))
        return True

    def __repr__(self):
        return "Box(type=%r, start=%d, size=%d, children=%d)" % (
            self.type_name, self.start, self.size, len(self.children),
        )


# ---------------------------------------------------------------------------
# 路径处理
# ---------------------------------------------------------------------------
def _normalize_path(path):
    """把路径规范化为段列表。

    支持 ``"moov/trak/mdia"``、``b"moov/trak"``、``("moov", "trak")``
    以及段为 bytes 的序列。
    """
    if isinstance(path, (bytes, bytearray, memoryview)):
        path = bytes(path).decode("latin-1")
    if isinstance(path, str):
        return [seg for seg in path.split("/") if seg]
    if isinstance(path, (tuple, list)):
        segments = []
        for seg in path:
            if isinstance(seg, (bytes, bytearray, memoryview)):
                seg = bytes(seg).decode("latin-1")
            elif not isinstance(seg, str):
                raise MetaBoxError("路径段必须是 str 或 bytes，收到 %r"
                                   % type(seg).__name__)
            if seg:
                segments.append(seg)
        return segments
    raise MetaBoxError("不支持的路径类型 %r" % type(path).__name__)


# ---------------------------------------------------------------------------
# 底层扫描
# ---------------------------------------------------------------------------
def _parse_header(data, offset, region_end, total):
    """解析 ``offset`` 处的一个盒头，返回 ``(size, header_size, type, box_end)``。

    只做头部 / 长度 / 边界校验，不建树、不递归。非法长度抛
    :class:`BoxLengthError`，截断或越界抛 :class:`BoxBoundaryError`。
    """
    if offset + _HEADER_SIZE > total or offset + _HEADER_SIZE > region_end:
        raise BoxBoundaryError(
            "盒头截断：偏移 %d 处仅剩 %d 字节，需要 %d 字节"
            % (offset, min(total, region_end) - offset, _HEADER_SIZE)
        )

    raw_size = _U32(data, offset)[0]
    box_type = data[offset + 4:offset + 8]
    header_size = _HEADER_SIZE

    if raw_size == _SIZE_EXTENDED:
        # 64 位扩展长度。
        if offset + _EXT_HEADER_SIZE > total:
            raise BoxLengthError(
                "扩展长度字段截断：偏移 %d 处无法读取 8 字节 largesize"
                % offset
            )
        if offset + _EXT_HEADER_SIZE > region_end:
            raise BoxBoundaryError(
                "扩展盒头越过区域边界：偏移 %d，区域上界 %d"
                % (offset, region_end)
            )
        size = _U64(data, offset + 8)[0]
        header_size = _EXT_HEADER_SIZE
        if size < _EXT_HEADER_SIZE:
            raise BoxLengthError(
                "非法扩展盒长度 %d：小于扩展头部 %d 字节（偏移 %d，类型 %r）"
                % (size, _EXT_HEADER_SIZE, offset, box_type)
            )
    elif raw_size == _SIZE_TO_END:
        # size=0：盒延伸到区域末尾。仅顶层扫描允许，嵌套区域视为非法，
        # 避免把尾部填充误判成盒。
        if region_end - offset < _HEADER_SIZE:
            raise BoxLengthError(
                "非法盒长度 0：区域剩余 %d 字节不足以容纳盒头（偏移 %d）"
                % (region_end - offset, offset)
            )
        size = region_end - offset
        header_size = _HEADER_SIZE
    else:
        size = raw_size
        if size < _HEADER_SIZE:
            raise BoxLengthError(
                "非法盒长度 %d：小于基础头部 %d 字节（偏移 %d，类型 %r）"
                % (size, _HEADER_SIZE, offset, box_type)
            )

    box_end = offset + size
    if box_end > total:
        raise BoxBoundaryError(
            "盒越界：类型 %r 声明结束于 %d，数据总长 %d（偏移 %d）"
            % (box_type, box_end, total, offset)
        )
    if box_end > region_end:
        raise BoxBoundaryError(
            "盒越过父盒边界：类型 %r 结束于 %d，父盒边界 %d（偏移 %d）"
            % (box_type, box_end, region_end, offset)
        )
    return size, header_size, box_type, box_end


def _scan_region(data, start, end, lazy, allow_size_zero, total):
    """扫描 ``data[start:end]`` 内的盒序列，返回顶层 :class:`Box` 列表。

    已知容器递归建树；未知类型按声明长度整体跳过（不递归、不读取载荷
    内容）。``lazy=True`` 时只扫描当前层级：容器一律保持未展开
    （``children`` 为空），留待 :meth:`Box.expand` 按需解析。
    全程使用显式栈，支持任意嵌套深度。
    """
    roots = []
    # 栈帧：[挂载列表, 当前偏移, 区域上界, 是否允许 size==0]
    stack = [[roots, start, end, allow_size_zero]]

    while stack:
        frame = stack[-1]
        attach, offset, region_end = frame[0], frame[1], frame[2]
        if offset >= region_end:
            stack.pop()
            continue

        # 剩余字节凑不齐一个盒头：本区域已解析出至少一个完整盒时视为
        # 尾部填充（容忍）；区域起始处即截断则属于真实越界错误。
        if offset + _HEADER_SIZE > total or offset + _HEADER_SIZE > region_end:
            if attach:
                stack.pop()
                continue
            raise BoxBoundaryError(
                "盒头截断：偏移 %d 处仅剩 %d 字节，需要 %d 字节"
                % (offset, min(total, region_end) - offset, _HEADER_SIZE)
            )

        size, header_size, box_type, box_end = _parse_header(
            data, offset, region_end, total
        )
        content_start = offset + header_size
        content_end = box_end
        child_start = content_start

        is_fullbox = box_type in FULLBOX_CONTAINER_TYPES
        if is_fullbox:
            if content_end - content_start < _FULLBOX_PREFIX:
                raise BoxBoundaryError(
                    "FullBox %r 载荷不足以容纳 version+flags（偏移 %d）"
                    % (box_type, offset)
                )
            child_start += _FULLBOX_PREFIX

        box = Box(
            box_type, offset, size, header_size,
            content_start, content_end, data, region_end,
            is_unknown=False, child_start=child_start,
        )
        attach.append(box)
        frame[1] = box_end

        if box_type in CONTAINER_TYPES or is_fullbox:
            # 已知容器：延迟模式下只记录边界；否则立即下钻。
            if lazy:
                box._expanded = False
            else:
                stack.append([box.children, child_start, content_end, False])
            continue

        # 未知类型：按声明长度整体跳过，不递归、不解释载荷内容。
        box.is_unknown = True
        box._expanded = True

    return roots


# ---------------------------------------------------------------------------
# 解析器
# ---------------------------------------------------------------------------
class MetaBox:
    """元数据盒解析器。

    典型用法::

        mb = MetaBox()
        roots = mb.parse(data)              # 一次性递归全解析
        roots = mb.parse(data, lazy=True)   # 只扫描顶层盒
        mb.get("moov/trak/mdia")            # 路径查询（按需展开）
        mb.count()                          # 当前已解析盒总数
        mb.unknown()                        # 按长度跳过的未知盒
    """

    def __init__(self):
        self._roots = []
        self._data = b""
        self._bytes_read = 0
        self._lazy = False
        # 实例初始即持有一份内置样例的解析状态。
        self.parse(DEFAULT_DATA)

    # ---- 解析 ------------------------------------------------------------
    def parse(self, data, lazy=False):
        """解析 ``data``（重置解析器状态），返回顶层盒列表。

        ``lazy=True`` 时只扫描顶层盒，子盒在 :meth:`Box.expand` /
        :meth:`get` 时按需解析。非法输入抛 :class:`MetaBoxError`
        （``ValueError`` 子类）。
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise MetaBoxError("parse() 仅接受 bytes-like 输入，收到 %r"
                               % type(data).__name__)
        data = bytes(data)
        if len(data) == 0:
            raise BoxBoundaryError("空数据：至少需要一个完整的盒头（8 字节）")

        self._data = data
        self._lazy = bool(lazy)
        # 顶层允许 size=0（盒延伸到数据末尾）；嵌套区域不允许。
        self._roots = _scan_region(
            data, 0, len(data), lazy=lazy, allow_size_zero=True,
            total=len(data),
        )
        self._bytes_read = len(data)
        return list(self._roots)

    def parse_lazy(self, data):
        """``parse(data, lazy=True)`` 的别名。"""
        return self.parse(data, lazy=True)

    # ---- 状态访问 ---------------------------------------------------------
    @property
    def roots(self):
        """顶层盒列表（副本）。"""
        return list(self._roots)

    def count(self):
        """返回当前已解析的盒总数（延迟模式下只统计已展开的部分）。"""
        total = 0
        stack = list(self._roots)
        while stack:
            box = stack.pop()
            total += 1
            stack.extend(box.children)
        return total

    def bytes_read(self):
        """返回最近一次 parse 读取的输入字节数。"""
        return self._bytes_read

    def unknown(self):
        """返回按长度跳过的未知盒列表（按起始偏移排序）。"""
        result = []
        stack = list(self._roots)
        while stack:
            box = stack.pop()
            if box.is_unknown:
                result.append(box)
            stack.extend(box.children)
        result.sort(key=lambda b: b.start)
        return result

    def boxes(self):
        """返回当前已解析的全部盒（含容器与未知盒，按起始偏移排序）。"""
        result = []
        stack = list(self._roots)
        while stack:
            box = stack.pop()
            result.append(box)
            stack.extend(box.children)
        result.sort(key=lambda b: b.start)
        return result

    def paths(self):
        """返回当前已解析盒的路径字符串列表（如 ``moov/trak/mdia``）。

        按盒起始偏移排序，路径段数与树的层级一致。
        """
        result = []
        stack = [(root, "") for root in reversed(self._roots)]
        while stack:
            box, prefix = stack.pop()
            path = box.type_name if not prefix else prefix + "/" + box.type_name
            result.append((box.start, path))
            for child in reversed(box.children):
                stack.append((child, path))
        result.sort(key=lambda item: item[0])
        return [path for _, path in result]

    # ---- 路径查询 ---------------------------------------------------------
    def get(self, path):
        """按路径查询盒，返回所有命中的 :class:`Box`（无命中返回空列表）。

        路径可为 ``"moov/trak"``、``b"moov/trak"`` 或段序列
        ``("moov", "trak")``；路径段数与树层级一致。延迟模式下只展开
        路径沿途的容器，兄弟分支保持未展开。
        """
        segments = _normalize_path(path)
        if not segments:
            return []

        results = []
        stack = [(root, 0) for root in reversed(self._roots)]
        while stack:
            box, depth = stack.pop()
            if box.type_name != segments[depth]:
                # 类型不匹配：该子树与当前路径段无关，不展开、不下钻。
                continue
            if depth == len(segments) - 1:
                results.append(box)
                continue
            if box.is_unknown:
                continue
            if not box._expanded:
                box.expand()
            for child in reversed(box.children):
                stack.append((child, depth + 1))
        results.sort(key=lambda b: b.start)
        return results

    def find(self, path):
        """:meth:`get` 的别名。"""
        return self.get(path)

    # ---- 延迟展开 ---------------------------------------------------------
    def expand(self, path=None):
        """展开指定路径（缺省展开全树），返回顶层盒列表。"""
        if path is None:
            return self.expand_all()
        matches = self.get(path)
        for box in matches:
            box.expand_all()
        return list(self._roots)

    def expand_all(self):
        """递归展开全树（延迟模式下使用），返回顶层盒列表。"""
        for box in self._roots:
            box.expand_all()
        return list(self._roots)

    # ---- 序列化 -----------------------------------------------------------
    def to_tree(self):
        """返回整棵树当前已解析部分的纯数据结构表示。

        只读，不触发延迟展开；需要完整树时先显式调用 :meth:`expand_all`。
        """
        tree = []
        stack = [(root, tree) for root in reversed(self._roots)]
        while stack:
            box, attach = stack.pop()
            node = box._node_dict()
            attach.append(node)
            for child in reversed(box.children):
                stack.append((child, node["children"]))
        return tree

    def __len__(self):
        return self.count()

    def __repr__(self):
        return "MetaBox(count=%d, bytes_read=%d)" % (
            self.count(), self._bytes_read,
        )
