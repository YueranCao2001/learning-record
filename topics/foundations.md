# 大模型基础与工程方法

[全部分类](README.md)　/　[工程项目](../practice/README.md)　/　[日期索引](../README.md#当前主题)

46 篇基础笔记按要解决的问题编排。每一节最后都指向一个实际项目，方便把原理和实验结果对照起来。

[模型结构](#模型结构) · [训练系统](#训练系统) · [后训练](#后训练) · [评估方法](#评估方法) · [推理与工具](#推理与工具) · [检索与问答](#检索与问答)

## 模型结构

**模型怎样从一串词得到下一个 token？**

### 从权重到多头计算

先用一行注意力权重解释信息如何汇合，再沿着张量形状核对拆头、掩码和合并。

- 2026-08-03　[Attention（注意力机制）](../daily/2026/08/2026-08-03-attention.md)
- 2026-08-04　[Attention 从公式到最小实现](../daily/2026/08/2026-08-04-attention-implementation.md)
- 2026-08-05　[Multi-Head Attention](../daily/2026/08/2026-08-05-multi-head-attention.md)

### 顺序、上下文与生成

从没有顺序的注意力出发，跟踪位置编码、解码器和 KV 缓存。读采样一节时，区分模型输出的分布和最终选中的 token。

- 2026-08-10　[位置编码——让 Attention 理解顺序](../daily/2026/08/2026-08-10-positional-encoding.md)
- 2026-08-11　[RoPE——用旋转编码相对位置](../daily/2026/08/2026-08-11-rope.md)
- 2026-08-12　[Transformer 解码器块——串起完整前向传播](../daily/2026/08/2026-08-12-transformer-decoder-block.md)
- 2026-08-18　[KV Cache——从显存公式到 MQA 与 GQA](../daily/2026/08/2026-08-18-kv-cache-mqa-gqa.md)
- 2026-08-24　[从 Logits 到 Token——Temperature、Top-k 与 Top-p](../daily/2026/08/2026-08-24-logits-sampling.md)

对应实作　[中文图表问答](../practice/chart-vlm/engineering.md)　/　[早期专题记录](transformer-foundations.md)　/　[回到分类](README.md)

## 训练系统

**训练突然变慢或发散，先排查哪一层？**

### 训练一步及资源预算

先对齐预测位置与标签，再跟踪一次参数更新需要的梯度、激活和优化器状态。模型放不下一张卡时，先判断哪类状态占用最大。

- 2026-08-25　[语言模型训练目标——Label Shift、Cross-Entropy 与 Perplexity](../daily/2026/08/2026-08-25-next-token-training.md)
- 2026-08-26　[稳定训练一步——反向传播、AdamW、梯度裁剪与 Warmup](../daily/2026/08/2026-08-26-backprop-adamw-training-step.md)
- 2026-08-27　[训练显存拆解——Activation Checkpointing、ZeRO 与 FSDP](../daily/2026/08/2026-08-27-training-memory-fsdp-zero.md)
- 2026-08-28　[大模型并行全景——DP、TP、PP、SP 与 EP](../daily/2026/08/2026-08-28-distributed-parallelism-collectives.md)

### 性能、数据与异常恢复

吞吐掉速先看设备是否在等数据。若损失突升，按批次、采样位置和最近的稳定检查点回放，分开检查数值问题与数据问题。

- 2026-08-31　[训练性能诊断——FLOPs、MFU、Roofline 与 Profiling](../daily/2026/08/2026-08-31-training-performance-roofline-mfu.md)
- 2026-09-01　[训练数据流水线——Packing、Shuffling、Prefetch 与可恢复采样](../daily/2026/09/2026-09-01-training-data-pipeline.md)
- 2026-09-02　[训练数据治理——质量过滤、去重、污染检测、Provenance 与数据混合](../daily/2026/09/2026-09-02-data-quality-dedup-contamination.md)
- 2026-09-03　[训练异常诊断——Loss Spike、梯度范数、NaN/Inf 与 Checkpoint Rollback](../daily/2026/09/2026-09-03-training-instability-loss-spike-nan-recovery.md)

对应实作　[中文通知信息抽取](../practice/sft-extraction/engineering.md)　/　[早期专题记录](training-engineering.md)　/　[回到分类](README.md)

## 后训练

**同一批回答如何变成监督信号或偏好信号？**

### 监督微调与偏好对

把问题、模板和模型输出分开标记。SFT 先核对哪些位置进入损失，DPO 再核对两个回答和参考模型的对数概率。

- 2026-09-07　[Supervised Fine-Tuning——Chat Template、Assistant-only Loss、Packing 与 LoRA](../daily/2026/09/2026-09-07-supervised-fine-tuning-chat-template-lora.md)
- 2026-09-08　[Direct Preference Optimization——偏好对、Reference Model、DPO Loss 与长度偏差](../daily/2026/09/2026-09-08-direct-preference-optimization.md)

### 在线采样与奖励

沿着生成、打分、优势估计和参数更新读一遍。策略一旦改变，旧采样对应的是哪个版本就成了必须追踪的变量。

- 2026-09-09　[在线强化学习后训练——Rollout、Advantage、PPO 与 GRPO](../daily/2026/09/2026-09-09-online-rl-ppo-grpo.md)
- 2026-09-10　[RL Rollout 工程——权重同步、采样 Log Probability、异步队列与 Policy Staleness](../daily/2026/09/2026-09-10-rl-rollout-engineering.md)
- 2026-09-11　[可验证奖励与评估器工程——答案抽取、容差、失败分类与 Reward Hacking](../daily/2026/09/2026-09-11-verifiable-rewards-evaluator.md)
- 2026-09-14　[后训练链路复盘——SFT、DPO、PPO/GRPO 的统一实验协议与验收](../daily/2026/09/2026-09-14-post-training-end-to-end-review.md)

对应实作　[英语客服意图路由](../practice/intent-routing/engineering.md)　/　[早期专题记录](post-training.md)　/　[回到分类](README.md)

## 评估方法

**一项分数提高后，怎样判断改动是否值得保留？**

### 先定比较对象

把用于选模型的开发集和确认效果的留出集分开。先写清比较基线、失败定义、样本分组和停止条件。

- 2026-09-04　[Checkpoint 评估——Validation Loss、任务指标、Calibration 与 Evaluation Harness](../daily/2026/09/2026-09-04-checkpoint-evaluation-harness.md)
- 2026-09-15　[小模型后训练实验设计——固定 Baseline、数据切分、一步训练与恢复对照](../daily/2026/09/2026-09-15-small-model-experiment-design.md)

### 用配对样本解释变化

统计哪些样本改对、哪些改错，同一来源的改写要放在同组。最后回到原始输出，核对复算程序、输入版本和统计单位。

- 2026-09-16　[评估结果的统计解释——配对比较、分组 Bootstrap 与选择偏差](../daily/2026/09/2026-09-16-paired-evaluation-group-bootstrap.md)
- 2026-09-17　[错误分析与消融实验——从失败案例到可检验的改进假设](../daily/2026/09/2026-09-17-error-analysis-ablation-experiments.md)
- 2026-09-18　[实验追踪与可复现报告——Run Manifest、内容指纹与结果重算](../daily/2026/09/2026-09-18-experiment-tracking-reproducible-reports.md)

对应实作　[中文图表问答](../practice/chart-vlm/engineering.md)　/　[早期专题记录](evaluation-experiments.md)　/　[回到分类](README.md)

## 推理与工具

**从一次请求进入队列，到工具生效，在哪一层验收？**

### 资源与延迟

区分排队、预填充和逐 token 解码。观察并发如何改变 KV 占用，再分别评估量化和投机解码的速度与质量代价。

- 2026-09-20　[推理部署验收——延迟、吞吐、显存与失败率](../daily/2026/09/2026-09-20-inference-serving-acceptance.md)
- 2026-09-21　[连续批处理与请求调度——Prefill、Decode 和 KV 容量](../daily/2026/09/2026-09-21-continuous-batching-request-scheduling.md)
- 2026-09-22　[PagedAttention 与 KV 块管理——映射、共享、写时复制和释放](../daily/2026/09/2026-09-22-paged-attention-kv-block-management.md)
- 2026-09-23　[推理量化——权重、KV Cache、Scale 与质量验收](../daily/2026/09/2026-09-23-inference-weight-kv-quantization.md)
- 2026-09-24　[投机解码——草稿、目标验证与拒绝采样](../daily/2026/09/2026-09-24-speculative-decoding-rejection-sampling.md)

### 输出与执行

合法的 JSON 只能说明结构可解析。工具要被执行，还需参数校验、权限检查和可重复请求的处理策略。

- 2026-09-25　[结构化输出与约束解码——Schema、语法状态和 Token Mask](../daily/2026/09/2026-09-25-structured-output-constrained-decoding.md)
- 2026-09-26　[工具调用的可靠执行——权限、幂等键、重试与结果回传](../daily/2026/09/2026-09-26-reliable-tool-execution-idempotency.md)

对应实作　[本地推理服务压测](../practice/local-inference/engineering.md)　/　[早期专题记录](inference-tools.md)　/　[回到分类](README.md)

## 检索与问答

**一条答案引用了原文，为什么依然可能答错？**

### 召回与证据组织

从原始问题开始，检查候选条款是否齐全。分别改变排序、改写和上下文长度，定位哪一步丢失必要条件。

- 2026-09-27　[检索增强生成——检索、证据组织与引用核验](../daily/2026/09/2026-09-27-rag-retrieval-evidence-citations.md)
- 2026-09-28　[检索排序——BM25、向量检索、RRF 与评估](../daily/2026/09/2026-09-28-retrieval-ranking-bm25-rrf-evaluation.md)
- 2026-09-29　[查询改写与多跳检索——意图保留、证据依赖和停止条件](../daily/2026/09/2026-09-29-query-rewriting-multi-hop-retrieval.md)
- 2026-09-30　[RAG 端到端评估与回归测试](../daily/2026/09/2026-09-30-rag-evaluation-regression-tests.md)
- 2026-10-01　[长上下文与上下文压缩](../daily/2026/10/2026-10-01-long-context-evidence-compression.md)

### 版本、边界与服务治理

证据进入上下文前先检查权限与版本。索引更新后要同步考虑缓存失效、观测、限流和降级，最后按失败类型验收。

- 2026-10-02　[RAG 提示注入与信任边界](../daily/2026/10/2026-10-02-rag-prompt-injection-trust-boundaries.md)
- 2026-10-03　[RAG 缓存与失效策略](../daily/2026/10/2026-10-03-rag-cache-invalidation.md)
- 2026-10-04　[RAG 增量索引与版本发布](../daily/2026/10/2026-10-04-rag-incremental-index-publication.md)
- 2026-10-05　[RAG 可观测性与故障定位](../daily/2026/10/2026-10-05-rag-observability-trace-diagnostics.md)
- 2026-10-06　[RAG 超时预算与降级策略](../daily/2026/10/2026-10-06-rag-deadlines-retries-fallbacks.md)
- 2026-10-07　[RAG 流量控制与过载保护](../daily/2026/10/2026-10-07-rag-admission-overload-protection.md)
- 2026-10-08　[RAG 工程端到端复盘与统一验收](../daily/2026/10/2026-10-08-rag-end-to-end-acceptance-review.md)

对应实作　[售后政策检索问答](../practice/rag-baseline/engineering.md)　/　[早期专题记录](rag.md)　/　[回到分类](README.md)
