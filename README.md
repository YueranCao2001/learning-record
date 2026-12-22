# Learning Record

这里记录我在大模型微调、多模态评估、检索问答和推理服务上的实践。项目介绍按问题组织，日常实验保留在日期目录中。

## 大模型项目

[六个项目总览](practice/README.md)按工程问题介绍每个项目。点击项目名可以直接查看技术方案、代表性错例、对照数据和实现代码。以下均为个人离线实验。

| 项目 | 我做的工作 | 代表性结果 |
| --- | --- | --- |
| [中文图表问答](practice/chart-vlm/overview.md) | 用 LoRA 微调视觉语言模型，分别测读数和求差 | 统一格式后，48 道独立主问题从答对 35 道到 44 道 |
| [英语客服路由](practice/intent-routing/overview.md) | 用难负例改进 11 类意图识别，单测域外误接 | 域内宏 F1 从 95.60% 到 98.34%，域外多误接 2 条 |
| [中文通知抽取](practice/sft-extraction/overview.md) | 对比 DPO 和监督补训，检查缺失字段 | 合成通知整条正确 40/64 → 59/64，公开讲座改写 14/24 |
| [工业维修适配](practice/industrial-maintenance/overview.md) | 分离计划与已执行动作，按版次核对手册 | 留出设备工单整条正确 38/64 → 41/64，手册新题 22/22 |
| [售后政策问答](practice/rag-baseline/overview.md) | 检索条款，校验适用日期、引文和拒答依据 | 合成新题答案与引用同时合格 13/24 → 24/24 |
| [本地推理压测](practice/local-inference/overview.md) | 复现突发排队、断开取消和过载恢复 | 核对 1,432 次提交，新实例通过 5 项验收 |

[2026 年度技术复盘 · 六个大模型工程项目](annual/2026.md)涵盖发布状态、历史失败、公开数据对照及迁机边界。

## 使用方式

1. 每天在 `daily/YYYY/MM/` 下新增一篇记录。
2. 记录当天的学习目标、核心概念、练习结果和遗留问题。
3. 在 [topics 主题索引](topics/README.md) 中按内容分类，原笔记保留日期路径。
4. 每周回顾一次，补充理解并删除错误结论。

## 内容推进原则

每日记录沿用六个栏目。把当前工程判断和适用范围放在开头，随后给出对照条件、可复查的结果和下一步验收。复杂实验可按需要加表格、命令和日志链接。[笔记模板](templates/daily-template.md) · [维护约定](AGENTS.md)

围绕一个项目连续推进，先检查已有结果和未完成项，再确定当天要解决的问题。[最小 RAG 项目](topics/rag.md) 于 2026 年 10 月 21 日阶段收尾。10 月 22 日起进行 [大模型微调实践](topics/post-training.md)，完成 SFT 和小规模 DPO 阶段。11 月 23 日完成 [本地大模型推理服务与压测第一阶段](practice/local-inference/stage-report.md)，归档性能基线和五项回归验收。

11 月 27 日完成 [本地推理容量与过载恢复验收](practice/local-inference/stage-report.md#第二阶段容量与过载恢复验收)，归档三天的指标复核和独立实例短回归。

11 月 30 日启动客服意图路由微调，12 月 1 日完成 v2 确认验收、私有模型发布及下载回读。[意图路由项目](practice/intent-routing/README.md)

12 月 2 日完成工业维修工单抽取的设备隔离对照与独立验收。12 月 3 日建立手册问答检索与引用基线，12 月 4 日复现批次宽度引起的格式差异并完成两种拒答修复的配对对照。12 月 7 日完成工单和双版次手册问答的结项复跑。[工业适配项目](practice/industrial-maintenance/README.md) · [结项报告](practice/industrial-maintenance/stage-report.md)

12 月 8 日完成中文图表理解项目的基线、LoRA 对照和双留出验收。基座加输出格式化通过 9/9，发布代码与评测摘要，LoRA 权重留在本地。[图表阶段报告](practice/chart-vlm/stage-report.md)

12 月 8 日将工业维修、本地推理和 RAG 三个阶段的聚合评测整理到 Hugging Face 私有归档，并完成固定提交回读。[评估归档说明](releases/hf-evaluation-archive/README.md) · [发布校验](releases/hf-evaluation-archive/release.json)

12 月 8 日完成工业维修工单 QLoRA 的补充验收与实际权重发布，发布门槛 4/4，从 Hugging Face 下载后在本机逐条复现 112 条输出。[工单权重发布报告](practice/industrial-maintenance/work-order-release-report.md)

12 月 9 日完成图表数值标注配对诊断。同图加入数值标签后，直接差值从 6/12 提升到 12/12。无标注时单点读数仍为 24/24。[当日笔记](daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)

12 月 10 日用 16 张无标签图实测刻度间读数。直接差值 5/16，两次读数加程序相减 10/16，非中点的两道正确差值均由读数误差抵消。[当日笔记](daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)

12 月 11 日完成图表项目的阶段复验，核对 Hugging Face 固定发布和 GitHub 归档，重放 48 条已归档回复并真机抽查，复现本地 LoRA 的已知差值退化。[阶段验收笔记](daily/2026/12/2026-12-11-chart-vlm-closure.md) · [五天计划](practice/chart-vlm/README.md#下一轮-lora-计划)

12 月 14 日完成图表 LoRA 的回答前缀对照。预填 JSON 能改善部分单点读数，直接差值没有提升。原开发筛选仍为 5/7，新独立留出集继续封存。[当日笔记](daily/2026/12/2026-12-14-chart-vlm-difference-v2.md) · [前缀对照与复核](practice/chart-vlm/README.md#v3-回答前缀对照)

12 月 15 日实测图表模型在生成时纠正引号的效果。去掉雨伞图后，三组各从 9/56 提到 12/56。另测 4 个场景仍出现固定点误变，保留原推理方式。[当日笔记](daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#32-实际解码能复现离线估算吗) · [补测](daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#34-换四个场景还会误改固定点吗) · [复算方法](practice/chart-vlm/live-switch-study.md)

12 月 16 日完成图表 LoRA 单点读数与整图平移实验。开发 5/7，移动点读数改善，直接求差未达标。[v18 完整报告](practice/chart-vlm/point-v18.md) · [v17 完整报告](practice/chart-vlm/step-v17.md) · [v16 实验报告](practice/chart-vlm/views-v16.md) · [v15 实验报告](practice/chart-vlm/dual-v15.md) · [v14 同图换问与换图复测](practice/chart-vlm/ratio-v14.md) · [v13 报告](practice/chart-vlm/origin-v13.md) · [v12 实验与逐题核对](practice/chart-vlm/density-v12.md) · [v11 实验与复算](practice/chart-vlm/triangle-v11.md) · [当日笔记](daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [v10 问句与轮次名称对照](practice/chart-vlm/prompt-v10.md) · [v9 读数与求差对照](practice/chart-vlm/operand-v9.md) · [v8 实验与逐组图示](practice/chart-vlm/halfstep-v8.md)

12 月 18 日图表 LoRA v40 开发 7/7，新图诊断通过，迁移 2/3。无标注求差 1/48，低于底模的 2/48。项目继续，权重未发布。[v40 视觉投影](practice/chart-vlm/vision-v40.md) · [v39 连续点位](practice/chart-vlm/sequence-v39.md) · [v38 局部刻度与移动点](practice/chart-vlm/ticks-v38.md) · [当日笔记](daily/2026/12/2026-12-18-chart-vlm-paired.md) · [v37 投影移植](practice/chart-vlm/splice-v37.md) · [v36 注意力投影校准](practice/chart-vlm/balance-v36.md) · [v35 纵轴与求差](practice/chart-vlm/ruler-v35.md) · [v34 读数与配色一致性](practice/chart-vlm/paired-v34.md) · [v33 借位、列式与历史回归](practice/chart-vlm/borrow-v33.md) · [v32 半格训练与同图验收](practice/chart-vlm/half-v32.md) · [v31 平移与刻度翻倍对照](practice/chart-vlm/shift-v31.md) · [配对差值训练与读数误差](practice/chart-vlm/margin-v30.md) · [文字教师与看图求差](practice/chart-vlm/teacher-v29.md) · [末位保护与回归定位](practice/chart-vlm/digit-v27.md) · [四色复测与读数对照](practice/chart-vlm/palette-v28.md)

12 月 22 日，离线 RAG 合成设备政策问答结项。在最终 24 道新题上，自由生成有 13 条同时通过答案和引用审查，结构化方案 24 条全部通过。12 组改写均合格，保留两次未通过记录及旧入口默认提示。 [离线 RAG 的日期选版、引用补全与拒答验收](daily/2026/12/2026-12-22-rag-closeout.md) · [验收报告](practice/rag-baseline/closeout-20261222.md)

12 月 22 日，中文通知抽取 LoRA 以私有实验版结项。历史回归从 8/11 提升到 11/11。新编合成通知上，整条正确从旧 DPO 的 40/64 提升到 59/64，28 个缺失字段全部留空。固定版本下载复跑 64/64 一致，独立人工复核待完成。 [中文通知抽取 LoRA 的缺失字段修复与独立验收](daily/2026/12/2026-12-22-extraction-closeout.md) · [验收报告](practice/sft-extraction/closeout-20261222.md)

**12 月 22 日，中文图表 LoRA 按私有研究版标准结项。v48 的独立验收通过原始 9/9 和求差补充 7/7，统一格式后主问题从 35/48 提升到 44/48。固定版本下载复验 80/80 一致。历史 v5 回归仍未通过。** [12 月 22 日学习笔记](daily/2026/12/2026-12-22-chart-vlm-closeout.md) · [验收明细](practice/chart-vlm/closeout-v68.md)

12 月 21 日历史记录 · [当日笔记](daily/2026/12/2026-12-21-chart-vlm-adjacent.md) · [v41 相邻点实验](practice/chart-vlm/adjacent-v41.md) · [逐组对照图](practice/chart-vlm/results/2026-12-21/adjacent-v41/scores/responses.svg) · [v42 至 v45 训练与验收](practice/chart-vlm/gap-v43.md) · [v48 验收](practice/chart-vlm/contrast-v48.md) · [v49 至 v51 训练与验收](practice/chart-vlm/mid-v50.md) · [v52 至 v54 联合训练与回归](practice/chart-vlm/sprint-v52.md) · [v55 至 v60 类别与数量验收](practice/chart-vlm/binding-v55.md) · [v61 至 v65 读数与差值对照](practice/chart-vlm/endpoints-v61.md) · [刻度与换点实验](practice/chart-vlm/shift-summary-v66.md)

- 练习记录实际输入、运行方式、输出与失败案例；没有运行的任务明确列为待完成。
- 区分合成测试、真实数据实验和真实模型实验，不把局部断言通过写成系统或能力提升。
- 解释当天新增了什么、哪项理解需要修正，以及修正依据。个人经历和掌握程度只记录已确认的信息，不代替作者编造。
- 新内容优先来自当前项目的问题；回顾旧主题时说明新增证据或修正点，避免重复生成相近教程。
- 每个阶段形成一次结果复盘，未完成项继续保留；没有改善的实验也属于有效学习记录。

## 主题分类

- [Transformer 基础与生成](topics/transformer-foundations.md)
- [训练与数据工程](topics/training-engineering.md)
- [后训练与偏好优化](topics/post-training.md)
- [评估与实验方法](topics/evaluation-experiments.md)
- [推理部署与工具执行](topics/inference-tools.md)
- [RAG 检索与应用工程](topics/rag.md)

## 当前主题

- [Attention：从直觉到公式](daily/2026/08/2026-08-03-attention.md)
- [Attention：从公式到最小实现](daily/2026/08/2026-08-04-attention-implementation.md)
- [Multi-Head Attention：多头拆分、计算与合并](daily/2026/08/2026-08-05-multi-head-attention.md)
- [位置编码：让 Attention 理解顺序](daily/2026/08/2026-08-10-positional-encoding.md)
- [RoPE：用旋转编码相对位置](daily/2026/08/2026-08-11-rope.md)
- [Transformer 解码器块：串起完整前向传播](daily/2026/08/2026-08-12-transformer-decoder-block.md)
- [KV Cache：从显存公式到 MQA 与 GQA](daily/2026/08/2026-08-18-kv-cache-mqa-gqa.md)
- [从 Logits 到 Token：Temperature、Top-k 与 Top-p](daily/2026/08/2026-08-24-logits-sampling.md)
- [语言模型训练目标：Label Shift、Cross-Entropy 与 Perplexity](daily/2026/08/2026-08-25-next-token-training.md)
- [稳定训练一步：反向传播、AdamW、梯度裁剪与 Warmup](daily/2026/08/2026-08-26-backprop-adamw-training-step.md)
- [训练显存拆解：Activation Checkpointing、ZeRO 与 FSDP](daily/2026/08/2026-08-27-training-memory-fsdp-zero.md)
- [大模型并行全景：DP、TP、PP、SP 与 EP](daily/2026/08/2026-08-28-distributed-parallelism-collectives.md)
- [训练性能诊断：FLOPs、MFU、Roofline 与 Profiling](daily/2026/08/2026-08-31-training-performance-roofline-mfu.md)
- [训练数据流水线：Packing、Shuffling、Prefetch 与可恢复采样](daily/2026/09/2026-09-01-training-data-pipeline.md)
- [训练数据治理：质量过滤、去重、污染检测、Provenance 与数据混合](daily/2026/09/2026-09-02-data-quality-dedup-contamination.md)
- [训练异常诊断：Loss Spike、梯度范数、NaN/Inf 与 Checkpoint Rollback](daily/2026/09/2026-09-03-training-instability-loss-spike-nan-recovery.md)
- [Checkpoint 评估：Validation Loss、任务指标、Calibration 与 Evaluation Harness](daily/2026/09/2026-09-04-checkpoint-evaluation-harness.md)
- [Supervised Fine-Tuning：Chat Template、Assistant-only Loss、Packing 与 LoRA](daily/2026/09/2026-09-07-supervised-fine-tuning-chat-template-lora.md)
- [Direct Preference Optimization：偏好对、Reference Model、DPO Loss 与长度偏差](daily/2026/09/2026-09-08-direct-preference-optimization.md)

- [在线强化学习后训练：Rollout、Advantage、PPO 与 GRPO](daily/2026/09/2026-09-09-online-rl-ppo-grpo.md)
- [RL Rollout 工程：权重同步、采样 Log Probability、异步队列与 Policy Staleness](daily/2026/09/2026-09-10-rl-rollout-engineering.md)
- [可验证奖励与评估器工程：答案抽取、容差、失败分类与 Reward Hacking](daily/2026/09/2026-09-11-verifiable-rewards-evaluator.md)
- [后训练链路复盘：SFT、DPO、PPO/GRPO 的统一实验协议与验收](daily/2026/09/2026-09-14-post-training-end-to-end-review.md)
- [小模型后训练实验设计：固定 Baseline、数据切分、一步训练与恢复对照](daily/2026/09/2026-09-15-small-model-experiment-design.md)
- [评估结果的统计解释：配对比较、分组 Bootstrap 与选择偏差](daily/2026/09/2026-09-16-paired-evaluation-group-bootstrap.md)
- [错误分析与消融实验：从失败案例到可检验的改进假设](daily/2026/09/2026-09-17-error-analysis-ablation-experiments.md)
- [实验追踪与可复现报告：Run Manifest、内容指纹与结果重算](daily/2026/09/2026-09-18-experiment-tracking-reproducible-reports.md)
- [推理部署验收：延迟、吞吐、显存与失败率](daily/2026/09/2026-09-20-inference-serving-acceptance.md)
- [连续批处理与请求调度：Prefill、Decode 和 KV 容量](daily/2026/09/2026-09-21-continuous-batching-request-scheduling.md)
- [PagedAttention 与 KV 块管理：映射、共享、写时复制和释放](daily/2026/09/2026-09-22-paged-attention-kv-block-management.md)
- [推理量化：权重、KV Cache、Scale 与质量验收](daily/2026/09/2026-09-23-inference-weight-kv-quantization.md)
- [投机解码：草稿、目标验证与拒绝采样](daily/2026/09/2026-09-24-speculative-decoding-rejection-sampling.md)
- [结构化输出与约束解码：Schema、语法状态和 Token Mask](daily/2026/09/2026-09-25-structured-output-constrained-decoding.md)
- [工具调用的可靠执行：权限、幂等键、重试与结果回传](daily/2026/09/2026-09-26-reliable-tool-execution-idempotency.md)
- [检索增强生成：检索、证据组织与引用核验](daily/2026/09/2026-09-27-rag-retrieval-evidence-citations.md)
- [检索排序：BM25、向量检索、RRF 与评估](daily/2026/09/2026-09-28-retrieval-ranking-bm25-rrf-evaluation.md)
- [查询改写与多跳检索：意图保留、证据依赖和停止条件](daily/2026/09/2026-09-29-query-rewriting-multi-hop-retrieval.md)
- [RAG 端到端评估与回归测试](daily/2026/09/2026-09-30-rag-evaluation-regression-tests.md)
- [长上下文与上下文压缩](daily/2026/10/2026-10-01-long-context-evidence-compression.md)
- [RAG 提示注入与信任边界](daily/2026/10/2026-10-02-rag-prompt-injection-trust-boundaries.md)
- [RAG 缓存与失效策略](daily/2026/10/2026-10-03-rag-cache-invalidation.md)
- [RAG 增量索引与版本发布](daily/2026/10/2026-10-04-rag-incremental-index-publication.md)
- [RAG 可观测性与故障定位](daily/2026/10/2026-10-05-rag-observability-trace-diagnostics.md)
- [RAG 超时预算与降级策略](daily/2026/10/2026-10-06-rag-deadlines-retries-fallbacks.md)
- [RAG 流量控制与过载保护](daily/2026/10/2026-10-07-rag-admission-overload-protection.md)
- [RAG 工程端到端复盘与统一验收](daily/2026/10/2026-10-08-rag-end-to-end-acceptance-review.md)
- [最小离线 RAG 检索与证据实验](daily/2026/10/2026-10-09-offline-rag-retrieval-evidence-experiment.md)
- [中文文本检索与 BM25 对照实验](daily/2026/10/2026-10-10-chinese-tokenization-bm25-experiment.md)
- [将文本检索练习整理为共享基线](daily/2026/10/2026-10-11-reusable-retrieval-baseline.md)
- [用诊断案例区分检索表示与排序](daily/2026/10/2026-10-12-retrieval-ranking-diagnostic-cases.md)
- [将原文引用检查接入共享检索项目](daily/2026/10/2026-10-13-source-citation-checks.md)
- [固定生成协议与待审查问题集](daily/2026/10/2026-10-14-generation-contract-review-draft.md)
- [补齐生成试跑来源与评分依据](daily/2026/10/2026-10-15-pilot-sources-and-scoring-rubric.md)
- [使用 Ollama 完成第一道本地生成测试](daily/2026/10/2026-10-16-ollama-first-local-generation.md)
- [验证定制例外与证据不足响应](daily/2026/10/2026-10-17-exceptions-and-insufficient-evidence.md)
- [验证日期版本并冻结五题首次基线](daily/2026/10/2026-10-18-policy-version-first-pass-review.md)
- [引用充分性提示的单因素对照](daily/2026/10/2026-10-19-citation-prompt-single-factor-comparison.md)
- [引用候选提示的日期题退化](daily/2026/10/2026-10-20-citation-prompt-date-regression.md)
- [日期回归重复检查与微调阶段衔接](daily/2026/10/2026-10-21-repeatability-review-and-sft-handoff.md)
- [中文信息抽取微调：首个 LoRA 训练与 HF 同步](daily/2026/10/2026-10-22-sft-extraction-contract-and-preflight.md)
- [中文信息抽取微调：边界样例的固定预算对照](daily/2026/10/2026-10-23-sft-boundary-data-comparison.md)
- [中文信息抽取微调：冻结标注规则与开放审计](daily/2026/10/2026-10-24-sft-annotation-rules-open-audit.md)
- [中文信息抽取微调：地点遗漏的最小对照](daily/2026/10/2026-10-25-sft-location-minimal-pairs.md)
- [中文信息抽取微调：训练中断后的精确续训对照](daily/2026/10/2026-10-26-sft-exact-training-resume.md)
- [中文信息抽取微调：字段遗漏的提示对照与阶段验收](daily/2026/10/2026-10-27-sft-prompt-sensitivity-and-stage-review.md)
- [中文信息抽取微调：新表达上的缺失字段确认](daily/2026/10/2026-10-28-sft-missing-field-confirmation.md)
- [中文信息抽取微调：修正数据分组与训练前基线](daily/2026/10/2026-10-29-sft-repair-data-and-frozen-baseline.md)
- [中文信息抽取微调：修正数据的双组训练与逐题回归](daily/2026/10/2026-10-30-sft-repair-training-comparison.md)
- [中文信息抽取微调：训练样例拟合与逐token诊断](daily/2026/11/2026-11-01-sft-training-fit-diagnostic.md)
- [中文信息抽取微调：训练预算对照与拟合回归](daily/2026/11/2026-11-02-sft-optimization-budget-comparison.md)
- [中文信息抽取微调：地点配对数据与边界诊断](daily/2026/11/2026-11-03-sft-venue-pair-coverage.md)
- [中文信息抽取微调：地点称谓的等步数训练对照](daily/2026/11/2026-11-04-sft-venue-cue-comparison.md)
- [中文信息抽取微调：时间漏抽的同源诊断](daily/2026/11/2026-11-05-sft-time-regression-diagnostic.md)
- [中文信息抽取微调：跨模板的时间与地点确认](daily/2026/11/2026-11-06-sft-time-template-confirmation.md)
- [中文信息抽取微调：地点漏抽与首个分歧 token](daily/2026/11/2026-11-09-sft-venue-omission-diagnostic.md)
- [中文信息抽取微调：未定时间与地点漏抽的跨来源确认](daily/2026/11/2026-11-11-sft-venue-omission-confirmation.md)
- [中文信息抽取微调：标题式通知的地点漏抽复验](daily/2026/11/2026-11-12-sft-venue-title-confirmation.md)
- [中文信息抽取微调：未定时间措辞与地点漏抽](daily/2026/11/2026-11-13-sft-venue-time-wording.md)
- [中文信息抽取微调：地点分句换序对照](daily/2026/11/2026-11-16-sft-venue-clause-order.md)
- [中文信息抽取微调：白榆印制室漏抽的首个分歧](daily/2026/11/2026-11-17-sft-venue-location-token-trace.md)
- [中文信息抽取微调：KV cache 对地点漏抽的影响范围](daily/2026/11/2026-11-18-sft-venue-cache-scope.md)
- [DPO 实作：构造并校验第一批偏好对](daily/2026/11/2026-11-19-dpo-preference-pair-preflight.md)
- [DPO 实作：核对四项对数概率与初始损失](daily/2026/11/2026-11-20-dpo-loss-preflight.md)
- [DPO 实作：三步训练与 adapter 重载](daily/2026/11/2026-11-21-dpo-short-training.md)
- [DPO 实作：开发集与固定回归验收](daily/2026/11/2026-11-22-dpo-fixed-regression.md)
- [本地推理实作：跑通第一条 HTTP 回复](daily/2026/11/2026-11-23-local-inference-http-smoke.md)
- [本地推理实作：缩小可持续到达速率范围](daily/2026/11/2026-11-24-local-inference-capacity.md)
- [本地推理实作：突发到达下的有限队列与放行预算](daily/2026/11/2026-11-25-local-inference-admission.md)
- [本地推理实作：流量回落后的队列恢复](daily/2026/11/2026-11-26-local-inference-recovery.md)
- [本地推理实作：容量与过载恢复阶段验收](daily/2026/11/2026-11-27-local-inference-stage-acceptance.md)
- [客服意图路由微调：严格 JSON 逐条判分预检](daily/2026/11/2026-11-28-intent-routing-judge-preflight.md)
- [客服意图路由微调：冻结数据清单与 4-bit 基座](daily/2026/11/2026-11-30-intent-routing-data-and-base.md)
- [客服意图路由微调：一步 QLoRA 与独立进程重载](daily/2026/12/2026-12-01-intent-routing-qlora-smoke-and-reload.md)
- [工业设备维修工单：字段协议、设备切分与 Qwen3-4B 基线](daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)
- [工业设备手册问答：BM25 检索、引用与拒答基线](daily/2026/12/2026-12-03-industrial-maintenance-manual-qa-baseline.md)
- [工业设备手册问答：拒答格式与批次复现](daily/2026/12/2026-12-04-industrial-maintenance-manual-qa-refusal.md)
- [工业设备手册问答逐项引用与现场记录拒答](daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)
- [中文柱状图与折线图问答的本地基线](daily/2026/12/2026-12-08-chart-vlm-baseline.md)
- [工业维修工单 QLoRA 验收与发布](daily/2026/12/2026-12-08-industrial-work-order-weight-release.md)
- [中文图表数值标注对照与差值诊断](daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)
- [刻度间读数与程序差值对照](daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)
- [中文图表理解阶段验收与发布复验](daily/2026/12/2026-12-11-chart-vlm-closure.md)
- [图表 LoRA 差值退化复盘与独立验收](daily/2026/12/2026-12-14-chart-vlm-difference-v2.md)
- [图表 LoRA 开发筛选 7/7 与相邻差值复核](daily/2026/12/2026-12-16-chart-vlm-development-gates.md)
- [图表 LoRA 刻度密度与读数误差对照](daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md)
- [图表 LoRA 分层缩放与新数列迁移验收](daily/2026/12/2026-12-17-chart-vlm-transfer.md)
- [图表 LoRA 无标注读数与配色一致性](daily/2026/12/2026-12-18-chart-vlm-paired.md)
- [图表 LoRA 小差值求差、密集刻度读数与联合训练](daily/2026/12/2026-12-21-chart-vlm-adjacent.md)
- [图表 LoRA 单点移动实验与独立验收](daily/2026/12/2026-12-22-chart-vlm-closeout.md)
- [中文通知抽取 LoRA 的缺失字段修复与独立验收](daily/2026/12/2026-12-22-extraction-closeout.md)
- [离线 RAG 的日期选版、引用补全与拒答验收](daily/2026/12/2026-12-22-rag-closeout.md)

## 提交约定

- `learn:` 新增学习记录
- `review:` 补充复盘或修正理解
- `practice:` 添加练习代码或实验
- `docs:` 调整仓库说明与结构
