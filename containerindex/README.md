# containerindex

## 题面（可直接粘贴）

容器索引（时间戳有序数组 + 稀疏块索引）。约束：必须构建时间戳有序数组并用二分定位，同时维护稀疏块索引以支持按块跳转，两条路径结果必须一致（≤1e-12）；允许重复时间戳且同时间按块序稳定；索引条目数等于块数（≤1e-12）；超出末尾必须钳制到最后一帧并标记；必须支持按块号反查时间区间（与线性扫描一致，≤1e-12）；10 万块 × 1 万次查询不超过 600 ms；非法时间戳与非法块表可区分报错。 工作目录为仓库内的 containerindex/。 验收：cd containerindex && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd containerindex && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
