# audiopacketloss

## 题面（可直接粘贴）

丢包隐藏（波形相似度拼接 + 交叉淡化）。约束：必须用波形相似度搜索历史片段做拼接，拼接处相位连续（相邻差有上界）且交叉淡化权重和为 1（≤1e-12）；连续丢包时按衰减因子逐包降幅（单调，可测）；无丢包时逐样本不变（≤1e-12）；隐藏段长度与丢包数一致（≤1e-12）；100 万样本不超过 700 ms；非法丢包数与非法包长可区分报错。 工作目录为仓库内的 audiopacketloss/。 验收：cd audiopacketloss && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiopacketloss && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
