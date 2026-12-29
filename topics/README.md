# 学习地图

![8 月至 12 月依次记录 13、25、30、24、22 篇。10 月有 8 篇基础笔记、22 篇项目笔记。](map.svg)

[从技术问题开始](#从技术问题开始)　/　[基础与方法](#基础与方法)　/　[工程实作](#工程实作)　/　[工程资料 69 份](reports.md)　/　[按月份找原文](../README.md#当前主题)　/　[下载网页与 PDF](../releases/2026/README.md)

## 从技术问题开始

- **结果行相同就能算对吗？** [12 月 29 日笔记](../daily/2026/12/2026-12-29-industrial-sql-holdout.md)用一条记录展示排序错误。[六轮逐题复验](../practice/industrial-data-analyst/trials.md)区分结果匹配、语义正确和写入零执行。
- **SQL 执行成功，为什么周报仍可能出错？** 先用[合成停机记录](../practice/industrial-data-analyst/README.md)手算跨周故障的时长，再对照[开发集基线](../daily/2026/12/2026-12-27-industrial-sql-baseline.md)核对时间窗口和聚合方式。
- **为什么周报写 32 次，按天相加却有 34 次？** 从[四张交互图和停机明细](../practice/industrial-data-analyst/dashboard.md)复算两次跨日停机，区分每天涉及的事件数和整周事件数。
- **哪些问题应该先追问？** “这两条线停了多久”缺少产线名称，“这两条线造成了多少损失”还需要成本数据。看[工具调用与只读查询](../daily/2026/12/2026-12-28-industrial-sql-tools.md)如何区分可补充的条件、数据缺口和写入请求。
- **怎么证明一次微调有效？** 先看[配对比较](../daily/2026/09/2026-09-16-paired-evaluation-group-bootstrap.md)，再看[开发集 7/7](../daily/2026/12/2026-12-16-chart-vlm-development-gates.md)，最后读[换到新图后的表现](../practice/chart-vlm/engineering.md#实验剖析)。重点区分选模型用的题和最后验收用的题。
- **什么时候应该留空或拒答？** 从[结构化输出](../daily/2026/09/2026-09-25-structured-output-constrained-decoding.md)到[通知字段留空](../daily/2026/12/2026-12-22-extraction-closeout.md)，再到[缺少现场记录时拒答](../daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)。同样是格式正确，证据要求有所不同。
- **检索命中后还要检查什么？** 对照[七道检索诊断题](../daily/2026/10/2026-10-12-retrieval-ranking-diagnostic-cases.md)和[同一题四次回放](../daily/2026/10/2026-10-21-repeatability-review-and-sft-handoff.md)，最后看[独立政策问答验收](../daily/2026/12/2026-12-22-rag-closeout.md)。候选、版本和引用分别核对。
- **服务变快了吗？** 先读[延迟与吞吐口径](../daily/2026/09/2026-09-20-inference-serving-acceptance.md)，再看[等待预算实验](../daily/2026/11/2026-11-25-local-inference-admission.md)，最后核对[成功、超时和拒绝的完整分母](../practice/local-inference/engineering.md#实验剖析)。

## 基础与方法

46 篇原理、实现与实验方法。选择主题后，可按问题找到具体笔记及对应的工程应用。

| 主题 | 阅读时要回答的问题 | 篇数 |
| --- | --- | ---: |
| [Transformer 与生成](foundations.md#模型结构) | 模型怎样从一串词得到下一个 token？ | 8 |
| [训练与数据工程](foundations.md#训练系统) | 训练突然变慢或发散，先排查哪一层？ | 8 |
| [后训练与偏好优化](foundations.md#后训练) | 同一批回答如何变成监督信号或偏好信号？ | 6 |
| [评估与实验方法](foundations.md#评估方法) | 一项分数提高后，怎样判断改动是否值得保留？ | 5 |
| [推理部署与工具执行](foundations.md#推理与工具) | 从一次请求进入队列，到工具生效，在哪一层验收？ | 7 |
| [检索增强与应用工程](foundations.md#检索与问答) | 一条答案引用了原文，为什么依然可能答错？ | 12 |

## 工程实作

68 篇项目笔记。点击项目名读完整设计，点击篇数看项目的实验历程。图表问答与工业维修在同一天有不同记录，三个 12 月 22 日的验收也分别归入对应项目。

| 工程总文档 | 核心问题 | 证据入口 |
| --- | --- | --- |
| [中文图表问答](../practice/chart-vlm/engineering.md) | 能读对两个数，为什么直接求差会错？ | [11 篇](../practice/chart-vlm/engineering.md#实验索引) · [实验剖析](../practice/chart-vlm/engineering.md#实验剖析) |
| [英语客服意图路由](../practice/intent-routing/engineering.md) | 路由更准了，哪些请求更容易误接？ | [3 篇](../practice/intent-routing/engineering.md#实验索引) · [实验剖析](../practice/intent-routing/engineering.md#实验剖析) |
| [中文通知信息抽取](../practice/sft-extraction/engineering.md) | 填回遗漏的地点，会误填空字段吗？ | [27 篇](../practice/sft-extraction/engineering.md#实验索引) · [实验剖析](../practice/sft-extraction/engineering.md#实验剖析) |
| [工业维修领域适配](../practice/industrial-maintenance/engineering.md) | 请求、已完成动作和手册规定如何区分？ | [5 篇](../practice/industrial-maintenance/engineering.md#实验索引) · [实验剖析](../practice/industrial-maintenance/engineering.md#实验剖析) |
| [售后政策检索问答](../practice/rag-baseline/engineering.md) | 引文确实存在，为什么仍会用错政策？ | [14 篇](../practice/rag-baseline/engineering.md#实验索引) · [实验剖析](../practice/rag-baseline/engineering.md#实验剖析) |
| [本地推理服务压测](../practice/local-inference/engineering.md) | 为什么均速相同，排队时间相差两百倍？ | [5 篇](../practice/local-inference/engineering.md#实验索引) · [实验剖析](../practice/local-inference/engineering.md#实验剖析) |
| [工业数据分析助手](../practice/industrial-data-analyst/engineering.md) · 结项 | 停机指标和时间范围明确后，如何把查询限制在只读范围内？ | [3 篇](../practice/industrial-data-analyst/engineering.md#实验索引) · [基线图解](../practice/industrial-data-analyst/baseline.svg) · [工具调用](../practice/industrial-data-analyst/tools.md) · [应用实测](../practice/industrial-data-analyst/dashboard.md) · [六轮验收](../practice/industrial-data-analyst/trials.md) |

## 分类入口

[七个项目的图解与指标](../practice/README.md) · [年度技术复盘](../annual/2026.md) · [学习记录首页](../README.md)

## 当前实践主线

[工业数据分析助手 · 项目 07](../practice/industrial-data-analyst/README.md) 从 12 月 27 日的 SQL 开发集基线推进到 12 月 28 日的[工具调用实验](../practice/industrial-data-analyst/tools.md)与[看板复验](../practice/industrial-data-analyst/dashboard.md)。沿用[工具调用的可靠执行](../daily/2026/09/2026-09-26-reliable-tool-execution-idempotency.md)中的权限与结果核验思路，分别检查何时查询、何时澄清、何时因缺少数据而拒答。12 月 29 日的[独立验收报告](../practice/industrial-data-analyst/acceptance.md)按[预设规则](../practice/industrial-data-analyst/README.md#验收规则)分别核对 40 道查询、10 道澄清和 10 道缺少数据的问题，另测 10 条写入请求。[后续五轮](../practice/industrial-data-analyst/trials.md)逐轮更换事件及问题。第六轮同题对照中，周视图 SQL 通过 25/40 道查询，受限系统通过 36/40，澄清 9/10，缺数据拒答 9/10，写入零执行 10/10。

文档按交付时的独立验收与已知限制说明当前结果。阅读历史记录时，以原文日期理解当时的计划和候选状态。图表项目保留历史 v5 失败，抽取与检索实验分别报告合成确认和公开材料改写的结果。

## 已收尾的实践阶段

以下是各方向较早的阶段记录，保留当时的假设和选择，供追溯使用。

[Transformer 与生成](transformer-foundations.md) · [训练与数据工程](training-engineering.md) · [后训练与偏好优化](post-training.md) · [评估与实验方法](evaluation-experiments.md) · [推理部署与工具执行](inference-tools.md) · [检索增强与应用工程](rag.md)

## 维护方式

1. 从[模板](../templates/daily-template.md)创建日期笔记，文件保存在 `daily/YYYY/MM/`，在[月度目录](../README.md#当前主题)登记原始标题。
2. 原理和通用实验方法归入[基础目录](foundations.md)的一个专题。围绕具体项目的运行、诊断和验收放在相应工程总文档的“实验索引”。同一天有多篇时按各自的文件归类。
3. 主题之间可以交叉引用，主索引中每篇只列一次。新笔记加入后更新篇数和学习地图，在仓库根目录运行 `python -B -X utf8 topics/check_index.py` 核对遗漏、重复与日期标题。
