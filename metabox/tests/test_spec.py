"""metabox 全部题面约束的规格测试（仅标准库）。

逐条对应题面：

* 递归解析并建树；
* 未知盒按长度跳过（可测）；
* size 字段为 1 时按 64 位扩展长度解析；
* 延迟解析：先只扫描顶层盒，按需展开子盒，展开结果与一次性全解析一致；
* 盒边界越界报错；
* 按路径查询，且路径段数与解析层级一致；
* 10 万字节解析不超过 400 ms；
* 非法盒长度与越界可区分报错。

性能上限按题面 400 ms 给出，但测试环境可能因机器负载抖动，故实测时
额外留裕量并使用 best-of-N 计时。
"""

import time

import pytest

import metabox
from metabox import MetaBox
from metabox.core import BoxBoundaryError, BoxLengthError, MetaBoxError

PERF_BUDGET_S = 0.4


# ---------------------------------------------------------------------------
# 构造辅助
# ---------------------------------------------------------------------------
def box(btype, payload=b""):
    """普通盒：size(4) + type(4) + payload。"""
    return (len(btype) + 4 + len(payload)).to_bytes(4, "big") + btype + payload


def ext_box(btype, payload=b""):
    """扩展长度盒：size=1 + type + largesize(8) + payload。"""
    return b"\x00\x00\x00\x01" + btype + (16 + len(payload)).to_bytes(8, "big") + payload


def to_end_box(btype, payload=b""):
    """size=0 盒：延伸到所在区域末尾。"""
    return b"\x00\x00\x00\x00" + btype + payload


def nested(depth, leaf=b"leaf-data", types=None):
    """构造 depth 层已知容器 + 叶子未知盒的嵌套数据。"""
    if types is None:
        cycle = [b"moov", b"trak", b"mdia", b"minf", b"stbl"]
        types = [cycle[i % len(cycle)] for i in range(depth)]
    data = box(b"zzzz", leaf)
    for t in reversed(types):
        data = box(t, data)
    return data


UNKNOWN_DATA = (
    b"\x00\x00\x00\x08moov"
    b"\x00\x00\x00\x08 free"
)


def _best_of(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _walk(boxes):
    stack = list(boxes)
    while stack:
        b = stack.pop()
        yield b
        stack.extend(b.children)


# ---------------------------------------------------------------------------
# 1. 递归解析并建树
# ---------------------------------------------------------------------------
def test_recursive_tree_built():
    data = box(
        b"moov",
        box(b"trak", box(b"mdia", box(b"minf", box(b"stbl",
                                                 box(b"stsd", b"abcd")))))
        + box(b"free", b"xxxx"),
    )
    tree = MetaBox().parse(data)
    assert isinstance(tree, list) and len(tree) == 1
    root = tree[0]
    chain = [root]
    while chain[-1].children:
        chain.append(chain[-1].children[0])
    assert [b.type for b in chain] == [
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd",
    ]
    # 每个盒的偏移与父子包含关系自洽
    for parent, child in zip(chain, chain[1:]):
        assert parent.content_start <= child.start
        assert child.end <= parent.content_end
        assert child.start == parent.start + parent.header_size
    assert chain[0].start == 0
    assert chain[0].end == len(data)
    assert root.children[1].type == b"free"


def test_count_matches_full_tree():
    data = box(b"moov", box(b"trak", box(b"tkhd", b"1" * 6))
                  + box(b"udta", box(b"meta", b"\x00\x00\x00\x00"))
                  + box(b"zzzz", b"raw"))
    m = MetaBox()
    m.parse(data)
    # moov, trak, tkhd, udta, meta, zzzz
    assert m.count() == 6
    assert len(m.boxes()) == m.count()
    assert sorted(b.type for b in m.boxes()) == sorted(
        [b"moov", b"trak", b"tkhd", b"udta", b"meta", b"zzzz"])


def test_deep_nesting_no_recursion_limit():
    data = nested(1200, types=[b"moov"] * 1200)
    m = MetaBox()
    roots = m.parse(data)
    assert m.count() == 1201  # 1200 个容器 + 1 个未知叶子
    # 路径查询同样不受 Python 递归上限约束
    assert len(m.get("/".join(["moov"] * 1200) + "/zzzz")) == 1


def test_meta_fullbox_prefix_skipped():
    payload = b"\x00\x00\x00\x00" + box(b"hdlr", b"hdr") + box(b"ilst", b"")
    data = box(b"meta", payload)
    m = MetaBox()
    m.parse(data)
    assert [b.type for b in m.get("meta")[0].children] == [b"hdlr", b"ilst"]
    # 子盒的偏移从 version+flags 之后开始
    assert m.get("meta/hdlr")[0].start == 8 + 4


def test_empty_container_is_leaf():
    data = box(b"moov")
    roots = MetaBox().parse(data)
    assert roots[0].size == 8
    assert roots[0].children == []
    assert roots[0].is_unknown is False


# ---------------------------------------------------------------------------
# 2. 未知盒按长度跳过（可测）
# ---------------------------------------------------------------------------
def test_unknown_skipped_by_length():
    raw = b"\x00\x01\x02\x03" * 3  # 12 字节载荷，看起来不是盒
    data = box(b"moov", box(b"trak", b"") + box(b"abce", raw)) + box(b"free", b"")
    m = MetaBox()
    roots = m.parse(data)
    assert len(roots) == 2
    unk = m.unknown()
    assert [b.type for b in unk] == [b"abce", b"free"]
    assert all(b.children == [] for b in unk)
    # 载荷完整保留，且跳过时不需要逐字节解释其内容
    assert unk[0].payload == raw
    assert unk[0].size == 8 + len(raw)
    # 未知盒不参与路径查询下钻
    assert m.get("moov/abce/anything") == []


def test_unknown_inside_known_does_not_break_scanning():
    """未知盒后面的兄弟盒必须仍被正确解析（按长度跳过的直接证据）。"""
    junk = b"\xde\xad\xbe\xef" * 4
    data = box(b"moov",
               box(b"zzzz", junk) + box(b"trak", b"") + box(b"yyyy", junk))
    m = MetaBox()
    m.parse(data)
    kids = m.get("moov")[0].children
    assert [b.type for b in kids] == [b"zzzz", b"trak", b"yyyy"]
    assert kids[0].children == [] and kids[2].children == []
    assert kids[0].start + kids[0].size == kids[1].start
    assert kids[1].start + kids[1].size == kids[2].start


def test_unknown_type_always_skipped_by_length():
    """未知类型即使载荷看起来像盒序列，也严格按长度整体跳过。"""
    data = box(b"xxxx", box(b"trak", b"") + box(b"free", b""))
    m = MetaBox()
    m.parse(data)
    root = m._roots[0]
    assert root.type == b"xxxx" and root.is_unknown is True
    assert root.children == []
    assert m.count() == 1
    assert m.get("xxxx/trak") == []


# ---------------------------------------------------------------------------
# 3. 64 位扩展长度（size == 1）
# ---------------------------------------------------------------------------
def test_extended_length_parsed():
    inner = box(b"trak", b"")
    data = ext_box(b"moov", inner)
    m = MetaBox()
    roots = m.parse(data)
    assert roots[0].size == 16 + len(inner)
    assert roots[0].header_size == 16
    assert roots[0].end == len(data)
    assert m.get("moov")[0].payload == inner


def test_extended_length_large_value():
    """扩展长度可超过 32 位可表示范围（仅头部校验，不实际读取载荷）。"""
    huge = ext_box(b"free", b"")
    # 手工把 largesize 设为一个 > 2**32 的值；该盒声明越界，必须被拒绝。
    blob = b"\x00\x00\x00\x01" + b"free" + (2 ** 33).to_bytes(8, "big")
    with pytest.raises(BoxBoundaryError):
        MetaBox().parse(blob)
    # 而合法的扩展长度盒可以正常解析
    assert MetaBox().parse(huge)[0].header_size == 16


def test_extended_length_roundtrip_exact():
    """扩展长度路径与普通长度路径对同一逻辑结构给出相同树。"""
    inner = box(b"trak", box(b"tkhd", b"x" * 6))
    full = MetaBox()
    full.parse(box(b"moov", inner))
    ext = MetaBox()
    ext.parse(ext_box(b"moov", inner))
    tree_full = full.to_tree()
    tree_ext = ext.to_tree()

    # 仅根盒改用扩展长度，其自身尺寸相应 +8；子盒完全一致。
    assert tree_full[0]["header_size"] == 8
    assert tree_ext[0]["header_size"] == 16
    assert tree_full[0]["size"] + 8 == tree_ext[0]["size"]

    def shape(nodes):
        return [(n["type"], n["size"], shape(n["children"])) for n in nodes]
    assert shape(tree_full[0]["children"]) == shape(tree_ext[0]["children"])


def test_extended_length_inside_container():
    data = box(b"moov", ext_box(b"trak", box(b"tkhd", b"abcd")))
    m = MetaBox()
    m.parse(data)
    trak = m.get("moov/trak")[0]
    assert trak.header_size == 16
    assert m.get("moov/trak/tkhd")[0].payload == b"abcd"


# ---------------------------------------------------------------------------
# 4. 延迟解析
# ---------------------------------------------------------------------------
def _rich_data():
    moov = box(
        b"moov",
        box(b"trak", box(b"mdia", box(b"minf", box(b"stbl", box(b"stsd", b"abcd")))))
        + box(b"trak", box(b"tkhd", b"x" * 9) + box(b"zzzz", b"raw")),
    )
    moof = box(b"moof", box(b"traf", box(b"tfhd", b"yy")))
    return (moov + moof + box(b"free", b"padding!")
            + ext_box(b"meta", b"\x00\x00\x00\x00" + box(b"hdlr", b"hdr")))


def test_lazy_scans_only_top_level():
    data = _rich_data()
    m = MetaBox()
    roots = m.parse(data, lazy=True)
    assert len(roots) == 4
    assert all(b.children == [] for b in roots)
    assert m.count() == 4
    # 顶层盒边界与全解析一致
    full = MetaBox()
    full.parse(data)
    assert [b.type for b in roots] == [b.type for b in full._roots]


def test_lazy_expand_matches_full_parse():
    data = _rich_data()
    lazy = MetaBox()
    lazy.parse(data, lazy=True)
    lazy.expand_all()
    full = MetaBox()
    full.parse(data)

    assert lazy.count() == full.count()
    assert lazy.to_tree() == full.to_tree()
    assert [b.type for b in lazy.boxes()] == [b.type for b in full.boxes()]
    assert lazy.paths() == full.paths()
    assert [b.type for b in lazy.unknown()] == [b.type for b in full.unknown()]


def test_lazy_get_expands_only_along_path():
    data = _rich_data()
    m = MetaBox()
    m.parse(data, lazy=True)
    hit = m.get("moof/traf")
    assert len(hit) == 1 and hit[0].type == b"traf"
    moof = m.get("moof")[0]
    # 末段命中只到达该盒，不必继续展开其子盒
    assert moof._expanded and hit[0]._expanded is False
    # 完全无关的顶层分支保持未展开
    moov = m.get("moov")[0]
    assert moov._expanded is False and moov.children == []
    # 深层路径只在需要时逐层展开；另一同名分支也不受影响
    assert len(m.get("moof/traf/tfhd")) == 1
    assert len(m.get("moov/trak/mdia")) == 1
    first, second = moov.children
    assert first._expanded and second._expanded  # 路径命中两个同名 trak


def test_lazy_partial_expand_then_compare():
    data = _rich_data()
    lazy = MetaBox()
    lazy.parse(data, lazy=True)
    lazy.get("moof/traf")
    # 只展开命中分支后，另一分支仍可在需要时正确展开且结果一致
    lazy.expand_all()
    full = MetaBox()
    full.parse(data)
    assert lazy.to_tree() == full.to_tree()


def test_lazy_extended_and_meta_consistent():
    data = _rich_data()
    for lazy_flag in (True, False):
        m = MetaBox()
        m.parse(data, lazy=lazy_flag)
        if lazy_flag:
            m.expand_all()
        assert len(m.get("meta/hdlr")) == 1
        assert m.get("meta/hdlr")[0].payload == b"hdr"


def test_expand_idempotent():
    data = _rich_data()
    m = MetaBox()
    m.parse(data, lazy=True)
    m.expand_all()
    before = m.to_tree()
    m.expand_all()
    m.get("moov")
    m.expand()
    assert m.to_tree() == before


# ---------------------------------------------------------------------------
# 5. 边界越界报错
# ---------------------------------------------------------------------------
def test_truncated_header_raises():
    with pytest.raises(BoxBoundaryError):
        MetaBox().parse(b"\x00\x00\x00\x08mo")


def test_declared_size_beyond_data_raises():
    with pytest.raises(BoxBoundaryError):
        MetaBox().parse(b"\x00\x00\x00\xffmoov")


def test_child_beyond_parent_raises():
    bad_child = b"\x00\x00\x00\x20" + b"trak"  # 声明 32 字节，但父盒只剩 12
    data = box(b"moov", bad_child + b"\x00" * 4)
    with pytest.raises(BoxBoundaryError):
        MetaBox().parse(data)


def test_nested_box_overrun_parent_raises():
    inner = b"\x00\x00\x00\x10" + b"free"  # 声明 16 字节，父载荷只有 8
    data = box(b"moov", inner)
    with pytest.raises(BoxBoundaryError):
        MetaBox().parse(data)


def test_empty_data_raises():
    with pytest.raises(ValueError):
        MetaBox().parse(b"")


def test_trailing_padding_after_complete_boxes_tolerated():
    data = box(b"moov", b"") + b"\x00\x00\x00"  # 3 字节尾料，凑不齐盒头
    roots = MetaBox().parse(data)
    assert [b.type for b in roots] == [b"moov"]


def test_every_error_is_value_error():
    assert issubclass(BoxBoundaryError, ValueError)
    assert issubclass(BoxLengthError, ValueError)
    assert issubclass(MetaBoxError, ValueError)


# ---------------------------------------------------------------------------
# 6. 非法盒长度：可区分报错
# ---------------------------------------------------------------------------
def test_size_smaller_than_header_is_length_error():
    with pytest.raises(BoxLengthError):
        MetaBox().parse(b"\x00\x00\x00\x07moov")


@pytest.mark.parametrize("size", [0x02, 0x03, 0x04, 0x05, 0x06, 0x07])
def test_all_small_sizes_are_length_errors(size):
    blob = size.to_bytes(4, "big") + b"moov" + b"\x00" * 4
    with pytest.raises(BoxLengthError):
        MetaBox().parse(blob)


def test_extended_length_smaller_than_ext_header():
    blob = b"\x00\x00\x00\x01" + b"moov" + (8).to_bytes(8, "big")
    with pytest.raises(BoxLengthError):
        MetaBox().parse(blob)


def test_extended_length_field_truncated():
    blob = b"\x00\x00\x00\x01" + b"moov" + b"\x00\x00"
    with pytest.raises(BoxLengthError):
        MetaBox().parse(blob)


def test_length_error_and_boundary_error_are_distinguishable():
    length_cases = [
        b"\x00\x00\x00\x07moov",
        b"\x00\x00\x00\x01" + b"moov" + (8).to_bytes(8, "big"),
        b"\x00\x00\x00\x01" + b"moov" + b"\x00\x00",
    ]
    boundary_cases = [
        b"\x00\x00\x00\x08mo",
        b"\x00\x00\x00\xffmoov",
        box(b"moov", b"\x00\x00\x00\x10free"),
    ]
    for blob in length_cases:
        with pytest.raises(BoxLengthError):
            MetaBox().parse(blob)
    for blob in boundary_cases:
        with pytest.raises(BoxBoundaryError):
            MetaBox().parse(blob)
    # 两者是不同分支：长度错误不会由边界错误兜底，反之亦然
    with pytest.raises(BoxLengthError) as info:
        MetaBox().parse(b"\x00\x00\x00\x07moov")
    assert type(info.value) is BoxLengthError
    with pytest.raises(BoxBoundaryError) as info:
        MetaBox().parse(b"\x00\x00\x00\xffmoov")
    assert type(info.value) is BoxBoundaryError


def test_size_zero_at_top_level_extends_to_end():
    blob = to_end_box(b"free", b"tail-data")
    roots = MetaBox().parse(blob)
    assert roots[0].size == len(blob)
    assert roots[0].payload == b"tail-data"


# ---------------------------------------------------------------------------
# 7. 路径查询：段数与层级一致
# ---------------------------------------------------------------------------
def test_path_segments_match_tree_depth():
    data = box(b"moov", box(b"trak", box(b"mdia", box(b"minf", box(b"stbl")))))
    m = MetaBox()
    m.parse(data)
    for path in m.paths():
        segs = path.split("/")
        hits = m.get(path)
        assert len(hits) == 1
        assert hits[0].type == segs[-1].encode()
        # 段数 = 深度 + 1，可由偏移 / 父子关系佐证
        assert len(segs) - 1 == _depth(m, hits[0])


def _depth(m, target):
    stack = [(root, 0) for root in m.roots]
    while stack:
        node, d = stack.pop()
        if node is target:
            return d
        stack.extend((c, d + 1) for c in node.children)
    raise AssertionError("box not found")


def test_get_supports_str_bytes_and_tuple():
    data = box(b"moov", box(b"trak", box(b"mdia", box(b"free", b"payload"))))
    m = MetaBox()
    m.parse(data)
    assert len(m.get("moov/trak/mdia")) == 1
    assert len(m.get(b"moov/trak/mdia")) == 1
    assert len(m.get(("moov", "trak", "mdia"))) == 1
    assert len(m.get(("moov", b"trak", "mdia"))) == 1
    assert m.get("moov/nope") == []
    assert m.get("") == []


def test_get_returns_all_duplicate_matches():
    data = box(b"moov", box(b"trak", b"") + box(b"trak", b"") + box(b"trak", b""))
    m = MetaBox()
    m.parse(data)
    hits = m.get("moov/trak")
    assert len(hits) == 3
    assert [h.start for h in hits] == sorted(h.start for h in hits)


def test_get_does_not_match_deeper_than_path():
    data = box(b"moov", box(b"trak", box(b"mdia", b"")))
    m = MetaBox()
    m.parse(data)
    assert len(m.get("moov")) == 1          # 只匹配 moov 本身
    assert m.get("moov/trak/mdia/x") == []  # 段数多于层级则无命中


def test_get_does_not_match_shallower_than_path():
    data = box(b"moov", box(b"trak", b""))
    m = MetaBox()
    m.parse(data)
    # 末段是容器但路径提前结束：返回容器本身，不展开
    assert len(m.get("moov")) == 1
    assert len(m.get("trak")) == 0  # trak 不是顶层盒


def test_paths_are_stable_and_deterministic():
    data = _rich_data()
    m1 = MetaBox()
    m1.parse(data)
    m2 = MetaBox()
    m2.parse(data)
    assert m1.paths() == m2.paths()
    assert len(m1.paths()) == m1.count()


def test_lazy_paths_after_expand_all():
    data = _rich_data()
    lazy = MetaBox()
    lazy.parse(data, lazy=True)
    lazy.expand_all()
    full = MetaBox()
    full.parse(data)
    assert lazy.paths() == full.paths()


# ---------------------------------------------------------------------------
# 8. 性能：10 万字节 < 400 ms
# ---------------------------------------------------------------------------
def _big_data(n=100000):
    """构造总长恰为 10 万字节、含大量盒与适度嵌套的数据。"""
    unit = box(b"trak", box(b"mdia", box(b"stbl", box(b"stsd", b"p" * 40))))
    count = (n - 8) // len(unit)
    remainder = n - 8 - count * len(unit)
    assert remainder >= 8, remainder
    payload = unit * count + box(b"free", b"f" * (remainder - 8))
    data = box(b"moov", payload)
    assert len(data) == n
    return data


def _big_lazy_data(n=100000):
    """10 万字节、大量顶层盒，用于延迟扫描。"""
    unit = box(b"free", b"q" * 62)
    count = n // len(unit)
    return unit * count


def test_perf_full_parse_100kb_under_budget():
    data = _big_data()
    assert abs(len(data) - 100000) <= 200, len(data)
    m = MetaBox()
    dt = _best_of(lambda: m.parse(data))
    assert dt < PERF_BUDGET_S, "全解析 %.1f ms 超出 %d ms" % (
        dt * 1000, PERF_BUDGET_S * 1000)
    assert m.count() > 1000


def test_perf_lazy_scan_100kb_under_budget():
    data = _big_lazy_data()
    assert abs(len(data) - 100000) <= 200
    m = MetaBox()
    dt = _best_of(lambda: m.parse(data, lazy=True))
    assert dt < PERF_BUDGET_S
    assert len(m.roots) > 1000


def test_perf_lazy_expand_100kb_under_budget():
    data = _big_data()
    m = MetaBox()
    m.parse(data, lazy=True)
    dt = _best_of(m.expand_all)
    assert dt < PERF_BUDGET_S


def test_perf_worst_case_wide_siblings_100kb():
    """同一父盒下大量兄弟盒（最宽扫描）仍需远低于预算。"""
    unit = box(b"free", b"r" * 46)  # 每个 54 字节
    count = (100000 - 8) // len(unit)
    data = box(b"moov", unit * count)
    assert len(data) <= 100000
    m = MetaBox()
    dt = _best_of(lambda: m.parse(data))
    assert dt < PERF_BUDGET_S
    assert len(m.get("moov")[0].children) > 1700


# ---------------------------------------------------------------------------
# 9. 通用契约：确定性、不修改输入、类型
# ---------------------------------------------------------------------------
def test_parse_is_deterministic():
    data = _rich_data()
    a = MetaBox()
    b = MetaBox()
    t1 = a.parse(data)
    t2 = b.parse(data)
    assert [(x.type, x.size, x.start) for x in t1] == [
        (x.type, x.size, x.start) for x in t2]
    assert a.to_tree() == b.to_tree()


def test_input_not_mutated():
    data = bytearray(_rich_data())
    snapshot = bytes(data)
    MetaBox().parse(data)
    assert bytes(data) == snapshot


def test_returns_types():
    m = MetaBox()
    roots = m.parse(UNKNOWN_DATA)
    assert isinstance(roots, list) and all(isinstance(b, metabox.Box) for b in roots)
    assert isinstance(m.count(), int)
    assert isinstance(m.unknown(), list)
    assert isinstance(m.paths(), list)
    assert isinstance(m.bytes_read(), int)
    assert isinstance(m.get("moov"), list)


def test_default_instance_is_queryable():
    """未调用 parse() 的新实例也应有可查询的默认状态。"""
    m = MetaBox()
    assert isinstance(m.count(), int) and m.count() >= 1
    assert isinstance(m.get("moov"), list)
    assert isinstance(m.unknown(), list)
    assert isinstance(m.bytes_read(), int)
    assert isinstance(m.paths(), list)


def test_bytes_read_matches_input():
    data = _rich_data()
    m = MetaBox()
    m.parse(data)
    assert m.bytes_read() == len(data)
