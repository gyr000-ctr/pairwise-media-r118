# timelineresample

## 题面（可直接粘贴）

时间线重采样（分段累积时钟 + 理性插值 + 反向牛顿）。约束：必须维护分段累积时钟表并用二分定位段，映射与逐段解析式 ≤1e-9，段边界连续 ≤1e-12；反向映射用牛顿迭代且残差 ≤1e-9，在倍率跳变处必须收敛到同一解（可测）；倍率 1 时恒等（≤1e-12）；必须支持删除中间段后重算累积表（删除后映射与全量重建一致，≤1e-12）；10 万次换算不超过 400 ms；非法倍率与非法段序可区分报错。 工作目录为仓库内的 timelineresample/。 验收：cd timelineresample && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd timelineresample && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
