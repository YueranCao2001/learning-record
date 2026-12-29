# Learning Record

[中文项目与笔记 ↓](#中文项目与笔记)

## Engineering benchmarks

Seven applied LLM studies with [English summaries and interactive walkthroughs](https://yuerancao2001.github.io/en/#projects/experiments). The linked reports are in Chinese. Each row describes a separate evaluation.

| Study | What changed |
| --- | --- |
| [Chart QA](practice/chart-vlm/overview.md) | With a fixed answer format, LoRA raised correct answers from 35 to 44 on 48 held-out synthetic questions. |
| [Intent routing](practice/intent-routing/overview.md) | Macro F1 rose from 95.60% to 98.34%. False acceptances also rose, from 2 to 4 in 200 out-of-scope requests. |
| [Structured extraction](practice/sft-extraction/overview.md) | Further supervised training after DPO improved exact matches from 40/64 to 59/64 on synthetic notices. All 28 unsupported fields stayed blank. |
| [Maintenance records](practice/industrial-maintenance/overview.md) | With model weights fixed, field checks raised fully correct records from 38/64 to 41/64. |
| [Retrieval and citations](practice/rag-baseline/overview.md) | On 12 pairs of paraphrased questions, 24/24 structured answers passed both completeness and citation checks, up from 13/24. |
| [Local inference](practice/local-inference/overview.md) | At 1.25 requests/s, changing from even arrivals to bursts of four raised p90 queue time from 7.24 to 1,482.70 ms. |
| [Industrial Text-to-SQL](practice/industrial-data-analyst/README.md) | On the [last synthetic trial](practice/industrial-data-analyst/trials.md), a hybrid Qwen3-4B system answered 36/40 queries versus 25/40 for weekly-view SQL. It clarified 9/10 ambiguous requests, declined 9/10 unsupported requests and stopped 10/10 writes before execution. The [public demo](https://huggingface.co/spaces/YueranCao2001/industrial-downtime-analyst) provides four charts and 16 recorded cases. |

## 中文项目与笔记

从注意力机制到模型微调、检索问答与工业数据分析，114 篇笔记按 6 个基础专题和 7 个工程项目归类。七个项目均已按各自的实验范围归档。

[按主题读笔记](topics/README.md)　/　[看项目与实测图](practice/README.md)　/　[按月份找原文](#当前主题)　/　[工程资料](topics/reports.md)　/　[年度复盘](annual/2026.md)　/　[下载网页与 PDF](releases/2026/README.md)

**项目 07 · 学习版已结项**　[工业数据分析助手](practice/industrial-data-analyst/README.md)　A 线累计停机时间最长，B 线停机次数最多。打开[四张交互图](https://huggingface.co/spaces/YueranCao2001/industrial-downtime-analyst)，回查每一段停机。第六轮同题对照中，周视图 SQL 通过 25/40 道查询，受限系统通过 36/40，澄清 9/10，缺数据拒答 9/10，写入零执行 10/10。[六轮验收与错误复盘](practice/industrial-data-analyst/trials.md)列明模型、规则各自答对了哪些问题。

## 大模型项目

[![2026 大模型工程项目集 · 模型微调、检索问答与推理服务](practice/portfolio.svg)](practice/README.md)

[七个项目导览](practice/README.md) · [复算前六个项目的实验结果](practice/README.md#离线复核)

点击项目名看方案、实测图和一个具体案例。工程文档收录输入输出约束、架构取舍、故障分析和复验命令。下表汇总前六个项目的离线实验结果。

| 项目 | 我做的工作 | 代表性结果 |
| --- | --- | --- |
| [中文图表问答](practice/chart-vlm/overview.md) · [工程文档](practice/chart-vlm/engineering.md) | 用 LoRA 微调视觉语言模型，分别测读数和求差 | 统一格式后，48 道独立主问题从答对 35 道到 44 道 |
| [英语客服路由](practice/intent-routing/overview.md) · [工程文档](practice/intent-routing/engineering.md) | 用难负例改进 11 类意图识别，单测域外误接 | 域内宏 F1 从 95.60% 到 98.34%，域外多误接 2 条 |
| [中文通知抽取](practice/sft-extraction/overview.md) · [工程文档](practice/sft-extraction/engineering.md) | 对比 DPO 和监督补训，检查缺失字段 | 合成通知整条正确 40/64 → 59/64，公开讲座改写 14/24 |
| [工业维修适配](practice/industrial-maintenance/overview.md) · [工程文档](practice/industrial-maintenance/engineering.md) | 分离计划与已执行动作，按版次核对手册 | 留出设备工单整条正确 38/64 → 41/64，手册新题 22/22 |
| [售后政策问答](practice/rag-baseline/overview.md) · [工程文档](practice/rag-baseline/engineering.md) | 检索条款，校验适用日期、引文和拒答依据 | 合成新题答案与引用同时合格 13/24 → 24/24 |
| [本地推理压测](practice/local-inference/overview.md) · [工程文档](practice/local-inference/engineering.md) | 复现突发排队、断开取消和过载恢复 | 核对 1,432 次提交，新实例通过 5 项验收 |

## 使用方式

1. 每天在 `daily/YYYY/MM/` 下新增一篇记录。
2. 记录当天的学习目标、核心概念、练习结果和遗留问题。
3. 在[主题索引](topics/README.md#维护方式)选择一个主分类，保留原始日期路径。
4. 每周回顾一次，补充理解并删除错误结论。

## 内容推进原则

每日记录沿用六个栏目。把当前工程判断和适用范围放在开头，随后给出对照条件、可复查的结果和下一步验收。复杂实验可按需要加表格、命令和日志链接。[笔记模板](templates/daily-template.md) · [维护约定](AGENTS.md)

## 主题分类

[学习地图与阅读路线](topics/README.md)按问题串联原理、实验和失败案例。

| 基础与方法 · 46 篇 | 工程实作 · 68 篇 |
| --- | --- |
| [Transformer 与生成](topics/foundations.md#模型结构) · 8 | [中文图表问答](practice/chart-vlm/engineering.md#实验索引) · 11 |
| [训练与数据工程](topics/foundations.md#训练系统) · 8 | [工业维修领域适配](practice/industrial-maintenance/engineering.md#实验索引) · 5 |
| [后训练与偏好优化](topics/foundations.md#后训练) · 6 | [中文通知信息抽取](practice/sft-extraction/engineering.md#实验索引) · 27 |
| [评估与实验方法](topics/foundations.md#评估方法) · 5 | [英语客服意图路由](practice/intent-routing/engineering.md#实验索引) · 3 |
| [推理部署与工具执行](topics/foundations.md#推理与工具) · 7 | [本地推理服务压测](practice/local-inference/engineering.md#实验索引) · 5 |
| [检索增强与应用工程](topics/foundations.md#检索与问答) · 12 | [售后政策检索问答](practice/rag-baseline/engineering.md#实验索引) · 14 |
| | [工业数据分析助手](practice/industrial-data-analyst/engineering.md#实验索引) · 3 |

## 当前主题

日期索引覆盖 2026 年 8 月至 12 月，共 111 个记录日、114 篇原文。点击月份展开。

<details>
<summary>2026 年 12 月　·　22 篇</summary>

- 2026-12-01　[客服意图路由微调：一步 QLoRA 与独立进程重载](daily/2026/12/2026-12-01-intent-routing-qlora-smoke-and-reload.md)
- 2026-12-02　[工业设备维修工单：字段协议、设备切分与 Qwen3-4B 基线](daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)
- 2026-12-03　[工业设备手册问答：BM25 检索、引用与拒答基线](daily/2026/12/2026-12-03-industrial-maintenance-manual-qa-baseline.md)
- 2026-12-04　[工业设备手册问答：拒答格式与批次复现](daily/2026/12/2026-12-04-industrial-maintenance-manual-qa-refusal.md)
- 2026-12-07　[工业设备手册问答逐项引用与现场记录拒答](daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)
- 2026-12-08　[中文柱状图与折线图问答的本地基线](daily/2026/12/2026-12-08-chart-vlm-baseline.md)
- 2026-12-08　[工业维修工单 QLoRA 验收与发布](daily/2026/12/2026-12-08-industrial-work-order-weight-release.md)
- 2026-12-09　[中文图表数值标注对照与差值诊断](daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)
- 2026-12-10　[刻度间读数与程序差值对照](daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)
- 2026-12-11　[中文图表理解阶段验收与发布复验](daily/2026/12/2026-12-11-chart-vlm-closure.md)
- 2026-12-14　[图表 LoRA 差值退化复盘与独立验收](daily/2026/12/2026-12-14-chart-vlm-difference-v2.md)
- 2026-12-15　[图表 LoRA 刻度密度与读数误差对照](daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md)
- 2026-12-16　[图表 LoRA 开发筛选 7/7 与相邻差值复核](daily/2026/12/2026-12-16-chart-vlm-development-gates.md)
- 2026-12-17　[图表 LoRA 分层缩放与新数列迁移验收](daily/2026/12/2026-12-17-chart-vlm-transfer.md)
- 2026-12-18　[图表 LoRA 无标注读数与配色一致性](daily/2026/12/2026-12-18-chart-vlm-paired.md)
- 2026-12-21　[图表 LoRA 小差值求差、密集刻度读数与联合训练](daily/2026/12/2026-12-21-chart-vlm-adjacent.md)
- 2026-12-22　[图表 LoRA 单点移动实验与独立验收](daily/2026/12/2026-12-22-chart-vlm-closeout.md)
- 2026-12-22　[中文通知抽取 LoRA 的缺失字段修复与独立验收](daily/2026/12/2026-12-22-extraction-closeout.md)
- 2026-12-22　[离线 RAG 的日期选版、引用补全与拒答验收](daily/2026/12/2026-12-22-rag-closeout.md)
- 2026-12-27　[工业数据分析助手的 Text-to-SQL 开发集基线](daily/2026/12/2026-12-27-industrial-sql-baseline.md)
- 2026-12-28　[工业数据分析助手的工具调用与只读查询](daily/2026/12/2026-12-28-industrial-sql-tools.md)
- 2026-12-29　[工业数据分析助手的独立验收与发布边界](daily/2026/12/2026-12-29-industrial-sql-holdout.md)

</details>

<details>
<summary>2026 年 11 月　·　24 篇</summary>

- 2026-11-01　[中文信息抽取微调：训练样例拟合与逐token诊断](daily/2026/11/2026-11-01-sft-training-fit-diagnostic.md)
- 2026-11-02　[中文信息抽取微调：训练预算对照与拟合回归](daily/2026/11/2026-11-02-sft-optimization-budget-comparison.md)
- 2026-11-03　[中文信息抽取微调：地点配对数据与边界诊断](daily/2026/11/2026-11-03-sft-venue-pair-coverage.md)
- 2026-11-04　[中文信息抽取微调：地点称谓的等步数训练对照](daily/2026/11/2026-11-04-sft-venue-cue-comparison.md)
- 2026-11-05　[中文信息抽取微调：时间漏抽的同源诊断](daily/2026/11/2026-11-05-sft-time-regression-diagnostic.md)
- 2026-11-06　[中文信息抽取微调：跨模板的时间与地点确认](daily/2026/11/2026-11-06-sft-time-template-confirmation.md)
- 2026-11-09　[中文信息抽取微调：地点漏抽与首个分歧 token](daily/2026/11/2026-11-09-sft-venue-omission-diagnostic.md)
- 2026-11-11　[中文信息抽取微调：未定时间与地点漏抽的跨来源确认](daily/2026/11/2026-11-11-sft-venue-omission-confirmation.md)
- 2026-11-12　[中文信息抽取微调：标题式通知的地点漏抽复验](daily/2026/11/2026-11-12-sft-venue-title-confirmation.md)
- 2026-11-13　[中文信息抽取微调：未定时间措辞与地点漏抽](daily/2026/11/2026-11-13-sft-venue-time-wording.md)
- 2026-11-16　[中文信息抽取微调：地点分句换序对照](daily/2026/11/2026-11-16-sft-venue-clause-order.md)
- 2026-11-17　[中文信息抽取微调：白榆印制室漏抽的首个分歧](daily/2026/11/2026-11-17-sft-venue-location-token-trace.md)
- 2026-11-18　[中文信息抽取微调：KV cache 对地点漏抽的影响范围](daily/2026/11/2026-11-18-sft-venue-cache-scope.md)
- 2026-11-19　[DPO 实作：构造并校验第一批偏好对](daily/2026/11/2026-11-19-dpo-preference-pair-preflight.md)
- 2026-11-20　[DPO 实作：核对四项对数概率与初始损失](daily/2026/11/2026-11-20-dpo-loss-preflight.md)
- 2026-11-21　[DPO 实作：三步训练与 adapter 重载](daily/2026/11/2026-11-21-dpo-short-training.md)
- 2026-11-22　[DPO 实作：开发集与固定回归验收](daily/2026/11/2026-11-22-dpo-fixed-regression.md)
- 2026-11-23　[本地推理实作：跑通第一条 HTTP 回复](daily/2026/11/2026-11-23-local-inference-http-smoke.md)
- 2026-11-24　[本地推理实作：缩小可持续到达速率范围](daily/2026/11/2026-11-24-local-inference-capacity.md)
- 2026-11-25　[本地推理实作：突发到达下的有限队列与放行预算](daily/2026/11/2026-11-25-local-inference-admission.md)
- 2026-11-26　[本地推理实作：流量回落后的队列恢复](daily/2026/11/2026-11-26-local-inference-recovery.md)
- 2026-11-27　[本地推理实作：容量与过载恢复阶段验收](daily/2026/11/2026-11-27-local-inference-stage-acceptance.md)
- 2026-11-28　[客服意图路由微调：严格 JSON 逐条判分预检](daily/2026/11/2026-11-28-intent-routing-judge-preflight.md)
- 2026-11-30　[客服意图路由微调：冻结数据清单与 4-bit 基座](daily/2026/11/2026-11-30-intent-routing-data-and-base.md)

</details>

<details>
<summary>2026 年 10 月　·　30 篇</summary>

- 2026-10-01　[长上下文与上下文压缩](daily/2026/10/2026-10-01-long-context-evidence-compression.md)
- 2026-10-02　[RAG 提示注入与信任边界](daily/2026/10/2026-10-02-rag-prompt-injection-trust-boundaries.md)
- 2026-10-03　[RAG 缓存与失效策略](daily/2026/10/2026-10-03-rag-cache-invalidation.md)
- 2026-10-04　[RAG 增量索引与版本发布](daily/2026/10/2026-10-04-rag-incremental-index-publication.md)
- 2026-10-05　[RAG 可观测性与故障定位](daily/2026/10/2026-10-05-rag-observability-trace-diagnostics.md)
- 2026-10-06　[RAG 超时预算与降级策略](daily/2026/10/2026-10-06-rag-deadlines-retries-fallbacks.md)
- 2026-10-07　[RAG 流量控制与过载保护](daily/2026/10/2026-10-07-rag-admission-overload-protection.md)
- 2026-10-08　[RAG 工程端到端复盘与统一验收](daily/2026/10/2026-10-08-rag-end-to-end-acceptance-review.md)
- 2026-10-09　[最小离线 RAG 检索与证据实验](daily/2026/10/2026-10-09-offline-rag-retrieval-evidence-experiment.md)
- 2026-10-10　[中文文本检索与 BM25 对照实验](daily/2026/10/2026-10-10-chinese-tokenization-bm25-experiment.md)
- 2026-10-11　[将文本检索练习整理为共享基线](daily/2026/10/2026-10-11-reusable-retrieval-baseline.md)
- 2026-10-12　[用诊断案例区分检索表示与排序](daily/2026/10/2026-10-12-retrieval-ranking-diagnostic-cases.md)
- 2026-10-13　[将原文引用检查接入共享检索项目](daily/2026/10/2026-10-13-source-citation-checks.md)
- 2026-10-14　[固定生成协议与待审查问题集](daily/2026/10/2026-10-14-generation-contract-review-draft.md)
- 2026-10-15　[补齐生成试跑来源与评分依据](daily/2026/10/2026-10-15-pilot-sources-and-scoring-rubric.md)
- 2026-10-16　[使用 Ollama 完成第一道本地生成测试](daily/2026/10/2026-10-16-ollama-first-local-generation.md)
- 2026-10-17　[验证定制例外与证据不足响应](daily/2026/10/2026-10-17-exceptions-and-insufficient-evidence.md)
- 2026-10-18　[验证日期版本并冻结五题首次基线](daily/2026/10/2026-10-18-policy-version-first-pass-review.md)
- 2026-10-19　[引用充分性提示的单因素对照](daily/2026/10/2026-10-19-citation-prompt-single-factor-comparison.md)
- 2026-10-20　[引用候选提示的日期题退化](daily/2026/10/2026-10-20-citation-prompt-date-regression.md)
- 2026-10-21　[日期回归重复检查与微调阶段衔接](daily/2026/10/2026-10-21-repeatability-review-and-sft-handoff.md)
- 2026-10-22　[中文信息抽取微调：首个 LoRA 训练与 HF 同步](daily/2026/10/2026-10-22-sft-extraction-contract-and-preflight.md)
- 2026-10-23　[中文信息抽取微调：边界样例的固定预算对照](daily/2026/10/2026-10-23-sft-boundary-data-comparison.md)
- 2026-10-24　[中文信息抽取微调：冻结标注规则与开放审计](daily/2026/10/2026-10-24-sft-annotation-rules-open-audit.md)
- 2026-10-25　[中文信息抽取微调：地点遗漏的最小对照](daily/2026/10/2026-10-25-sft-location-minimal-pairs.md)
- 2026-10-26　[中文信息抽取微调：训练中断后的精确续训对照](daily/2026/10/2026-10-26-sft-exact-training-resume.md)
- 2026-10-27　[中文信息抽取微调：字段遗漏的提示对照与阶段验收](daily/2026/10/2026-10-27-sft-prompt-sensitivity-and-stage-review.md)
- 2026-10-28　[中文信息抽取微调：新表达上的缺失字段确认](daily/2026/10/2026-10-28-sft-missing-field-confirmation.md)
- 2026-10-29　[中文信息抽取微调：修正数据分组与训练前基线](daily/2026/10/2026-10-29-sft-repair-data-and-frozen-baseline.md)
- 2026-10-30　[中文信息抽取微调：修正数据的双组训练与逐题回归](daily/2026/10/2026-10-30-sft-repair-training-comparison.md)

</details>

<details>
<summary>2026 年 9 月　·　25 篇</summary>

- 2026-09-01　[训练数据流水线——Packing、Shuffling、Prefetch 与可恢复采样](daily/2026/09/2026-09-01-training-data-pipeline.md)
- 2026-09-02　[训练数据治理——质量过滤、去重、污染检测、Provenance 与数据混合](daily/2026/09/2026-09-02-data-quality-dedup-contamination.md)
- 2026-09-03　[训练异常诊断——Loss Spike、梯度范数、NaN/Inf 与 Checkpoint Rollback](daily/2026/09/2026-09-03-training-instability-loss-spike-nan-recovery.md)
- 2026-09-04　[Checkpoint 评估——Validation Loss、任务指标、Calibration 与 Evaluation Harness](daily/2026/09/2026-09-04-checkpoint-evaluation-harness.md)
- 2026-09-07　[Supervised Fine-Tuning——Chat Template、Assistant-only Loss、Packing 与 LoRA](daily/2026/09/2026-09-07-supervised-fine-tuning-chat-template-lora.md)
- 2026-09-08　[Direct Preference Optimization——偏好对、Reference Model、DPO Loss 与长度偏差](daily/2026/09/2026-09-08-direct-preference-optimization.md)
- 2026-09-09　[在线强化学习后训练——Rollout、Advantage、PPO 与 GRPO](daily/2026/09/2026-09-09-online-rl-ppo-grpo.md)
- 2026-09-10　[RL Rollout 工程——权重同步、采样 Log Probability、异步队列与 Policy Staleness](daily/2026/09/2026-09-10-rl-rollout-engineering.md)
- 2026-09-11　[可验证奖励与评估器工程——答案抽取、容差、失败分类与 Reward Hacking](daily/2026/09/2026-09-11-verifiable-rewards-evaluator.md)
- 2026-09-14　[后训练链路复盘——SFT、DPO、PPO/GRPO 的统一实验协议与验收](daily/2026/09/2026-09-14-post-training-end-to-end-review.md)
- 2026-09-15　[小模型后训练实验设计——固定 Baseline、数据切分、一步训练与恢复对照](daily/2026/09/2026-09-15-small-model-experiment-design.md)
- 2026-09-16　[评估结果的统计解释——配对比较、分组 Bootstrap 与选择偏差](daily/2026/09/2026-09-16-paired-evaluation-group-bootstrap.md)
- 2026-09-17　[错误分析与消融实验——从失败案例到可检验的改进假设](daily/2026/09/2026-09-17-error-analysis-ablation-experiments.md)
- 2026-09-18　[实验追踪与可复现报告——Run Manifest、内容指纹与结果重算](daily/2026/09/2026-09-18-experiment-tracking-reproducible-reports.md)
- 2026-09-20　[推理部署验收——延迟、吞吐、显存与失败率](daily/2026/09/2026-09-20-inference-serving-acceptance.md)
- 2026-09-21　[连续批处理与请求调度——Prefill、Decode 和 KV 容量](daily/2026/09/2026-09-21-continuous-batching-request-scheduling.md)
- 2026-09-22　[PagedAttention 与 KV 块管理——映射、共享、写时复制和释放](daily/2026/09/2026-09-22-paged-attention-kv-block-management.md)
- 2026-09-23　[推理量化——权重、KV Cache、Scale 与质量验收](daily/2026/09/2026-09-23-inference-weight-kv-quantization.md)
- 2026-09-24　[投机解码——草稿、目标验证与拒绝采样](daily/2026/09/2026-09-24-speculative-decoding-rejection-sampling.md)
- 2026-09-25　[结构化输出与约束解码——Schema、语法状态和 Token Mask](daily/2026/09/2026-09-25-structured-output-constrained-decoding.md)
- 2026-09-26　[工具调用的可靠执行——权限、幂等键、重试与结果回传](daily/2026/09/2026-09-26-reliable-tool-execution-idempotency.md)
- 2026-09-27　[检索增强生成——检索、证据组织与引用核验](daily/2026/09/2026-09-27-rag-retrieval-evidence-citations.md)
- 2026-09-28　[检索排序——BM25、向量检索、RRF 与评估](daily/2026/09/2026-09-28-retrieval-ranking-bm25-rrf-evaluation.md)
- 2026-09-29　[查询改写与多跳检索——意图保留、证据依赖和停止条件](daily/2026/09/2026-09-29-query-rewriting-multi-hop-retrieval.md)
- 2026-09-30　[RAG 端到端评估与回归测试](daily/2026/09/2026-09-30-rag-evaluation-regression-tests.md)

</details>

<details>
<summary>2026 年 8 月　·　13 篇</summary>

- 2026-08-03　[Attention（注意力机制）](daily/2026/08/2026-08-03-attention.md)
- 2026-08-04　[Attention 从公式到最小实现](daily/2026/08/2026-08-04-attention-implementation.md)
- 2026-08-05　[Multi-Head Attention](daily/2026/08/2026-08-05-multi-head-attention.md)
- 2026-08-10　[位置编码——让 Attention 理解顺序](daily/2026/08/2026-08-10-positional-encoding.md)
- 2026-08-11　[RoPE——用旋转编码相对位置](daily/2026/08/2026-08-11-rope.md)
- 2026-08-12　[Transformer 解码器块——串起完整前向传播](daily/2026/08/2026-08-12-transformer-decoder-block.md)
- 2026-08-18　[KV Cache——从显存公式到 MQA 与 GQA](daily/2026/08/2026-08-18-kv-cache-mqa-gqa.md)
- 2026-08-24　[从 Logits 到 Token——Temperature、Top-k 与 Top-p](daily/2026/08/2026-08-24-logits-sampling.md)
- 2026-08-25　[语言模型训练目标——Label Shift、Cross-Entropy 与 Perplexity](daily/2026/08/2026-08-25-next-token-training.md)
- 2026-08-26　[稳定训练一步——反向传播、AdamW、梯度裁剪与 Warmup](daily/2026/08/2026-08-26-backprop-adamw-training-step.md)
- 2026-08-27　[训练显存拆解——Activation Checkpointing、ZeRO 与 FSDP](daily/2026/08/2026-08-27-training-memory-fsdp-zero.md)
- 2026-08-28　[大模型并行全景——DP、TP、PP、SP 与 EP](daily/2026/08/2026-08-28-distributed-parallelism-collectives.md)
- 2026-08-31　[训练性能诊断——FLOPs、MFU、Roofline 与 Profiling](daily/2026/08/2026-08-31-training-performance-roofline-mfu.md)

</details>

## 提交约定

- `learn:` 新增学习记录
- `review:` 补充复盘或修正理解
- `practice:` 添加练习代码或实验
- `docs:` 调整仓库说明与结构
