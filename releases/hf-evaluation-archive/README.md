---
pretty_name: LLM Learning Record Evaluation Archive
language:
- zh
tags:
- evaluation
- reproducibility
configs:
- config_name: default
  data_files:
  - split: test
    path: evaluation-summaries.jsonl
---

# 大模型学习项目评估归档

本归档保存三个已完成阶段复核的项目摘要，共三条记录。每条提供实测范围、指标分子与分母、发布判断、适用条件和固定版本的原始证据入口。

| 项目 | 归档的工程判断 |
| --- | --- |
| 工业维修问答与工单抽取 | 手册问答终轮 15/15 项门槛通过。工单权重仅通过 2/4 项门槛，权重继续保存在本地。[结项报告](https://github.com/YueranCao2001/learning-record/blob/fe3d241c09bde51c0169972e5ddd1e574eac9673/practice/industrial-maintenance/stage-report.md) |
| 本地推理服务 | 第二阶段新实例通过 5/5 项回归检查。88 次提交中，75 次完成、5 次在发出 HTTP 请求前超时、8 次因队列满被拒绝。[阶段报告](https://github.com/YueranCao2001/learning-record/blob/fe3d241c09bde51c0169972e5ddd1e574eac9673/practice/local-inference/stage-report.md) |
| RAG 引用与日期回归 | 固定 A-B-B-A 的同一已知合成题中，原提示正确选版 2/2，候选提示 0/2。保留原提示用于本地复现。[固定重复记录](https://github.com/YueranCao2001/learning-record/blob/fe3d241c09bde51c0169972e5ddd1e574eac9673/practice/rag-baseline/results/2026-10-21-repeat-review.json) |

## 文件与字段

`evaluation-summaries.jsonl` 是 UTF-8 JSON Lines 文件，每行一条项目级摘要。`metrics` 中的 `value` 是计数，`denominator` 是对应的比较分母或绝对门槛，`null` 表示独立计数。告警正例的分母 3 是门槛，其他计数的分母是同一观察的总数。Hugging Face 预览将三条摘要载入 `test` 分区。

`references` 指向 GitHub 的固定提交。原始手册、工单、测例、服务日志、模型回复和权重按各项目既有记录管理。发布包内容为本页说明和项目级评估摘要。
