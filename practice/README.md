# 大模型工程项目集

![2026 年六个项目 · 模型微调、检索问答与推理服务](portfolio.svg)

**模型或系统改动之后，怎样证明它在目标任务上真的有用？** 上图汇总前六个项目的离线实验。[工业数据分析助手](#工业数据分析助手)用六轮新题检查一张报表的数字、粒度、排序和查询权限。

[离线复核](#离线复核)　/　[年度技术复盘](../annual/2026.md)　/　[学习地图](../topics/README.md)　/　[报告与模型卡](../topics/reports.md)　/　[学习记录](../README.md)　/　[下载网页与 PDF](../releases/2026/README.md)

## 项目导航

| 项目导览 | 我解决的问题 | 设计与证据 |
| --- | --- | --- |
| 01　[中文图表问答](chart-vlm/overview.md) | 把读数、求差和输出格式拆开评，定位净增的 9 道正确答案。 | [工程文档](chart-vlm/engineering.md) · [独立验收](chart-vlm/closeout-v68.md) |
| 02　[英语客服路由](intent-routing/overview.md) | 用 160 条难负例改善识别，单独跟踪域外误接。 | [工程文档](intent-routing/engineering.md) · [确认集报告](intent-routing/model-card-rejection-v2.md) |
| 03　[中文通知抽取](sft-extraction/overview.md) | 按活动配对，检查两种写法是否给出同一个正确结果。 | [工程文档](sft-extraction/engineering.md) · [逐字段评估](sft-extraction/closeout-20261222.md) |
| 04　[工业维修适配](industrial-maintenance/overview.md) | 同一套规则下对比两版权重，单独验收双版手册。 | [工程文档](industrial-maintenance/engineering.md) · [手册验收](industrial-maintenance/stage-report.md) |
| 05　[售后政策问答](rag-baseline/overview.md) | 让模型选条款，让程序计算适用区间并逐字校验引文。 | [工程文档](rag-baseline/engineering.md) · [分组验收](rag-baseline/closeout-20261222.md) |
| 06　[本地推理压测](local-inference/overview.md) | 从 1,432 次提交中追踪排队、超时、拒绝和过载恢复。 | [工程文档](local-inference/engineering.md) · [阶段报告](local-inference/stage-report.md) |
| 07　[工业数据分析助手](industrial-data-analyst/README.md) · 结项 | 从停机事件追到每一个数字，验证中文查询、澄清、缺数据拒答与写入拦截。 | [在线体验](https://huggingface.co/spaces/YueranCao2001/industrial-downtime-analyst) · [六轮验收](industrial-data-analyst/trials.md) · [工程文档](industrial-data-analyst/engineering.md) |

**从一个反例读起**　 [模型分别读出 55 和 45，却把差值答成 9](chart-vlm/overview.md#一次读对两端却答错差值的实测)。[售后回答四次都有出处，却两次选错政策](rag-baseline/overview.md#引用可追溯仍可能选错版本)。[排队保护降低响应时间，也让成功回复少了一半](local-inference/overview.md#限制排队究竟牺牲了多少完成量)。

## 工业数据分析助手

[![停机分析看板，时长、趋势、原因与时间线来自同一批事件。](industrial-data-analyst/preview/dashboard.png)](industrial-data-analyst/dashboard.md)

**“哪条线停机最严重？”这句话少了一个比较标准。** 在合成开发数据中，A 线以 425 分钟居时长首位，B 线以 10 次居次数首位。看板从四个角度核对了 1,475 产线分钟。用[本机实测](industrial-data-analyst/results/2026-12-28/dashboard_live.json)追查 B 线等料时长，还能把模型给出的分组和三条原始事件对起来。

从[开发集基线](../daily/2026/12/2026-12-27-industrial-sql-baseline.md)和[逐题对照图](industrial-data-analyst/baseline.svg)可以看到，SQL 能执行也可能算错。接着看[工具调用与只读查询](../daily/2026/12/2026-12-28-industrial-sql-tools.md)，检查两处关键决策。指标不明时能否先追问？用户要求修改记录时，数据库能否保持原样？

**合成数据验收通过。** 第六轮同题对照中，周视图 SQL 通过 25/40 道查询，受限系统通过 36/40，澄清 9/10，缺数据拒答 9/10，写入零执行 10/10。线上保留四张可筛选图和 16 个开发案例。读者可在本机回放后五轮全部问题，检查模型原话与实际执行的 SQL。

[![六轮分组验收与最后 40 道查询的来源](industrial-data-analyst/trials.svg)](industrial-data-analyst/trials.md)

[运行与复验](industrial-data-analyst/dashboard.md#运行应用) · [项目介绍](industrial-data-analyst/README.md) · [工程总文档](industrial-data-analyst/engineering.md) · [实验索引 3 篇](industrial-data-analyst/engineering.md#实验索引) · [工具调用报告](industrial-data-analyst/tools.md)

## 多模态模型与中文图表

![图表问答。统一格式后，底模与 LoRA 都答对 21 道有数值标注题。无标注组从 14/24 提高到 23/24，总分从 35/48 提高到 44/48。](chart-vlm/overview/summary.svg)

我用 LoRA 微调 Qwen3-VL-2B-Instruct，通过换色、换值和单独追问端点，区分读数与计算错误。**分开问能读对两个数，合起来求差仍会出错。** 独立集答对 44/48，历史 v5 直答却只有 37/48，低于原定的 38/48 门槛，因此只保留研究版。

[图解与案例](chart-vlm/overview.md) · [工程总文档](chart-vlm/engineering.md) · [实验剖析](chart-vlm/engineering.md#实验剖析) · [实验索引 11 篇](chart-vlm/engineering.md#实验索引) · [独立验收](chart-vlm/closeout-v68.md)

## 英语客服意图路由

![客服路由。330 条域内查询误拒从 6 降到 1，200 条官方域外查询误接从 2 增到 4。另测 40 条近邻，误接从 13 降到 8。](intent-routing/overview/summary.svg)

我用 CLINC150 的银行和信用卡查询微调 Qwen3-4B，补入 160 条容易混淆的负例。域内宏 F1 从 95.60% 提高到 98.34%，但官方域外请求仍有 4 条误接。**是否自动转交，要看误接的业务代价。** 40 条近邻查询单独诊断，不计入主组验收。

[图解与案例](intent-routing/overview.md) · [工程总文档](intent-routing/engineering.md) · [实验剖析](intent-routing/engineering.md#实验剖析) · [实验索引 3 篇](intent-routing/engineering.md#实验索引) · [模型卡与确认集](intent-routing/model-card-rejection-v2.md)

## 中文通知信息抽取

![通知抽取。相对旧 DPO，补训后 40 条保持正确，19 条改对，5 条仍错。活动名、时间、地点正确数分别为 61、64、62，分母均为 64。](sft-extraction/overview/summary.svg)

活动名、时间、地点全部正确才算通过。补训后，确认集剩下的 5 条错误中有 3 条错在活动名、2 条错在地点。**换成 12 场高校公开讲座改写的 24 条通知，只有 14 条全对。** 长标题和地点后缀仍会被截断。

[图解与案例](sft-extraction/overview.md) · [工程总文档](sft-extraction/engineering.md) · [实验剖析](sft-extraction/engineering.md#实验剖析) · [实验索引 27 篇](sft-extraction/engineering.md#实验索引) · [字段规则与错误分析](sft-extraction/closeout-20261222.md)

## 工业维修领域适配

![维修动作抽取。只申请更换时留空，已完成才提取。修正边界后，10 条完成动作的命中从 4 条提高到 8 条，86 条负例无误报。](industrial-maintenance/overview/summary.svg)

我按设备划分英文工单，给 QLoRA 抽取结果加上动作边界检查。**留出设备上，五字段全对从 38/64 增至 41/64。** 新增的 3 条来自纠正误填的告警码和部件。图中动作命中另按两组工单合计。换一批工单后，续训前后都命中 6/8 个已完成动作，因此保留首轮权重。两版手册单独验收，22 道新题通过。

[图解与案例](industrial-maintenance/overview.md) · [工程总文档](industrial-maintenance/engineering.md) · [实验剖析](industrial-maintenance/engineering.md#实验剖析) · [实验索引 5 篇](industrial-maintenance/engineering.md#实验索引) · [工单评估](industrial-maintenance/work-order-release-report.md) · [手册验收](industrial-maintenance/stage-report.md)

## 带引用的售后政策问答

![合成政策示例。10 月 14 日和 15 日购买分别适用 30 天和 7 天，只有申请日则追问。最终合成题答案和引文同时合格从 13/24 提高到 24/24。](rag-baseline/overview/summary.svg)

我让 BM25 召回条款，由本地 Qwen3:8B 提取购买日期和条款类型，再由程序匹配生效区间、核对引文。**引用真实也可能选错政策。** 早期同一题的四次回答都有出处，两次选错版本。最终 24 道新题评估整套流程，未微调模型。

[图解与案例](rag-baseline/overview.md) · [工程总文档](rag-baseline/engineering.md) · [实验剖析](rag-baseline/engineering.md#实验剖析) · [实验索引 14 篇](rag-baseline/engineering.md#实验索引) · [检索与引用验收](rag-baseline/closeout-20261222.md)

## 单机推理服务与过载恢复

![本地推理。平均每秒 1.25 条，均匀与突发两组都完成 80 次，排队 P90 分别为 7.24 毫秒和 1,482.70 毫秒。](local-inference/overview/summary.svg)

我在 RTX 5070 上回放不同到达节奏，并核对 1,432 次历史提交。**限制排队能降低延迟，也会减少成功回复。** 另一次突发对照中，队列只留一个等待位、最多等 1 秒时，成功回复耗时 P90 从 2.89 秒降到 1.46 秒，完成量从 80 条降到 40 条。另起实例的 88 次复跑单独统计。

[图解与案例](local-inference/overview.md) · [工程总文档](local-inference/engineering.md) · [实验剖析](local-inference/engineering.md#实验剖析) · [实验索引 5 篇](local-inference/engineering.md#实验索引) · [负载实验与回归验收](local-inference/stage-report.md)

## 离线复核

下表和脚本覆盖前六个项目。第七项使用单独的[查询复验与评分脚本](industrial-data-analyst/trials.md#交付与复验)。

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
