# 大模型工程项目集

![2026 年六个项目 · 模型微调、检索问答与推理服务](portfolio.svg)

我用六个项目研究同一个问题。**模型或系统改动之后，怎样证明它在目标任务上真的有用？** 每个项目从一个能复现的错误或瓶颈出发，保留对照组、逐条结果和最终选择。这里汇总的是个人离线实验。

[离线复核](#离线复核)　/　[年度技术复盘](../annual/2026.md)　/　[按知识主题阅读](../topics/README.md)　/　[学习记录](../README.md)

## 项目导航

| 项目导览 | 我解决的问题 | 设计与证据 |
| --- | --- | --- |
| 01　[中文图表问答](chart-vlm/overview.md) | 把读数、求差和输出格式拆开评，追踪 新增的 9 道正确答案。 | [工程文档](chart-vlm/engineering.md) · [独立验收](chart-vlm/closeout-v68.md) |
| 02　[英语客服路由](intent-routing/overview.md) | 用 160 条难负例改善识别，单独跟踪域外误接。 | [工程文档](intent-routing/engineering.md) · [确认集报告](intent-routing/model-card-rejection-v2.md) |
| 03　[中文通知抽取](sft-extraction/overview.md) | 按活动配对，检查两种写法是否给出同一个正确结果。 | [工程文档](sft-extraction/engineering.md) · [逐字段评估](sft-extraction/closeout-20261222.md) |
| 04　[工业维修适配](industrial-maintenance/overview.md) | 同一套规则下对比两版权重，单独验收双版手册。 | [工程文档](industrial-maintenance/engineering.md) · [手册验收](industrial-maintenance/stage-report.md) |
| 05　[售后政策问答](rag-baseline/overview.md) | 让模型选条款，让程序计算适用区间并逐字校验引文。 | [工程文档](rag-baseline/engineering.md) · [分组验收](rag-baseline/closeout-20261222.md) |
| 06　[本地推理压测](local-inference/overview.md) | 从 1,432 次提交中追踪排队、超时、拒绝和过载恢复。 | [工程文档](local-inference/engineering.md) · [阶段报告](local-inference/stage-report.md) |

**推荐从一个反例读起。** [模型分别读出 55 和 45，却把差值答成 9](chart-vlm/overview.md#一次读对两端却答错差值的实测)。[售后回答四次都有出处，却两次选错政策](rag-baseline/overview.md#引用可追溯仍可能选错版本)。[排队保护降低响应时间，也让成功回复少了一半](local-inference/overview.md#限制排队究竟牺牲了多少完成量)。

## 多模态模型与中文图表

我用 Qwen3-VL-2B-Instruct 做柱状图和折线图问答，通过换色、换值以及分别询问两个端点，区分输出格式、读数与计算错误。独立合成图上，统一格式后主问题从底模 35/48 提高到 LoRA 版本 44/48。剩下的 4 道错题都是求差，其中 3 道能分别读对两个数。历史 v5 的直答回归仍未通过。

[图解与案例](chart-vlm/overview.md) · [工程总文档](chart-vlm/engineering.md) · [独立验收](chart-vlm/closeout-v68.md)

## 英语客服意图路由

我用 CLINC150 中的银行和信用卡查询训练 Qwen3-4B，让它在 11 个意图间分发请求，并拒绝超出范围的查询。第一版拒识退化后，我增加 160 条容易混淆的负例，在 570 条新查询上做配对确认。域内宏 F1 从 95.60% 上升到 98.34%，有效请求少拒 5 条，同时多误接 2 条官方域外请求。

[图解与案例](intent-routing/overview.md) · [工程总文档](intent-routing/engineering.md) · [模型卡与确认集](intent-routing/model-card-rejection-v2.md)

## 中文通知信息抽取

我将通知转为活动名、时间和地点三个字段，用报名地点、待定信息等样本检验模型会不会自行补全。相同的 64 条合成通知中，补训版相对旧 DPO 从 40 条全对提高到 59 条，28 个应空字段均留空。把 12 场高校公开讲座的事实改写成 24 条通知后，仅有 14 条全对，长标题和地点后缀仍会被截断。

[图解与案例](sft-extraction/overview.md) · [工程总文档](sft-extraction/engineering.md) · [字段规则与错误分析](sft-extraction/closeout-20261222.md)

## 工业维修领域适配

我按设备划分英文维修工单，区分待办事项和已执行的动作。原 QLoRA 权重配合原文边界处理后，留出设备的五字段全对从 38/64 提高到 41/64。新动作确认组里，续训没有带来额外命中，因此保留首轮权重。另一项手册实验按版本和章节选择证据，22 道新题通过。两类数据没有共用已确认的设备映射。

[图解与案例](industrial-maintenance/overview.md) · [工程总文档](industrial-maintenance/engineering.md) · [工单评估](industrial-maintenance/work-order-release-report.md) · [手册验收](industrial-maintenance/stage-report.md)

## 带引用的售后政策问答

我用 BM25 和本地 Qwen3:8B 检索政策并提取适用条件，由程序核对购买日期、政策版本、定制例外和引用原文。最终 24 道合成新题中，答案与引文同时合格的数量从自由生成的 13 条提高到 24 条，其中 10 道缺证问题都正确拒答。这个项目测的是整套问答流程，未微调模型。

[图解与案例](rag-baseline/overview.md) · [工程总文档](rag-baseline/engineering.md) · [检索与引用验收](rag-baseline/closeout-20261222.md)

## 单机推理服务与过载恢复

我在 RTX 5070 上搭建流式推理压测，区分客户端排队、服务响应、超时和拒绝。平均每秒同为 1.25 条请求时，均匀到达与突发到达的排队 P90 分别为 7.24 毫秒和 1,482.70 毫秒。通过 1,432 次提交的终态复核和 88 次新实例测试，我比较了限制等待带来的延迟改善和完成量损失。

[图解与案例](local-inference/overview.md) · [工程总文档](local-inference/engineering.md) · [负载实验与回归验收](local-inference/stage-report.md)

## 离线复核

在仓库根目录用 Python 3.10 或更高版本运行[核验脚本](verify_portfolio.py)。脚本只用标准库，读取仓库中已有的评测文件，不联网、不加载模型。追加目录名可以只查一项，例如 `chart-vlm`。

```sh
python -B -X utf8 practice/verify_portfolio.py
```

| 核对对象 | 脚本实际检查的内容 | 解释结果时的限制 |
| --- | --- | --- |
| 图表问答 | 历史 v5 主问题得分与三次独立问答 | 37/48 是历史直答回归，独立集 44/48 另见报告 |
| 客服路由 | 逐条预测、域内宏 F1 和域外召回 | 宏 F1 取 330 条，200 条域外和 40 条近邻另算 |
| 中文抽取 | 11 月 DPO 训练前后及重载后的逐题结果 | 11 条历史回归与 12 月的 64 条确认集分开 |
| 工业维修 | 工单整条正确数、动作与告警正负例 | 从匿名评分复算，不含原始工单全文 |
| 售后问答 | 四次回答的来源与版本，购买日边界 | 四次回答出自同一道题，另有 24 道合成新题 |
| 本地推理 | 提交终态、恢复期排队时间 | 历史 1,432 次与新实例 88 次分开，拒绝请求无 HTTP 耗时 |

六项检查通过只说明上述记录与报告一致。复训、重新生成答案或重测吞吐所需的数据、权重和环境见各工程文档。

## 文档参考

交付边界和评测条件的写法参考 [Hugging Face 模型卡](https://huggingface.co/docs/hub/model-cards)，组件关系图参考 [OpenTelemetry 示例架构](https://opentelemetry.io/docs/demo/architecture/)，压测部分参考 [vLLM 服务压测文档](https://docs.vllm.ai/en/stable/cli/bench/serve/) 对请求速率、突发与延迟分位数的区分。图表和数值均来自本仓库项目。
