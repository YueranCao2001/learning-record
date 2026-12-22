# RAG 检索与应用工程

检索、证据、引用、评估、安全和运行治理。当前实践主线是将已有局部练习收拢到同一个可运行的小项目。

## 2026 年 12 月 22 日验收结果

12 月 22 日，离线 RAG 合成设备政策问答结项。在最终 24 道新题上，自由生成有 13 条同时通过答案和引用审查，结构化方案 24 条全部通过。12 组改写均合格，保留两次未通过记录及旧入口默认提示。 当前证据只覆盖合成问答和独立 AI 复核。下方 10 月的暂存表保留当时的状态。[完整验收报告](../practice/rag-baseline/closeout-20261222.md)

## 日期笔记

- 2026-09-27 [检索增强生成：检索、证据组织与引用核验](../daily/2026/09/2026-09-27-rag-retrieval-evidence-citations.md)
- 2026-09-28 [检索排序：BM25、向量检索、RRF 与评估](../daily/2026/09/2026-09-28-retrieval-ranking-bm25-rrf-evaluation.md)
- 2026-09-29 [查询改写与多跳检索：意图保留、证据依赖和停止条件](../daily/2026/09/2026-09-29-query-rewriting-multi-hop-retrieval.md)
- 2026-09-30 [RAG 端到端评估与回归测试](../daily/2026/09/2026-09-30-rag-evaluation-regression-tests.md)
- 2026-10-01 [长上下文与上下文压缩](../daily/2026/10/2026-10-01-long-context-evidence-compression.md)
- 2026-10-02 [RAG 提示注入与信任边界](../daily/2026/10/2026-10-02-rag-prompt-injection-trust-boundaries.md)
- 2026-10-03 [RAG 缓存与失效策略](../daily/2026/10/2026-10-03-rag-cache-invalidation.md)
- 2026-10-04 [RAG 增量索引与版本发布](../daily/2026/10/2026-10-04-rag-incremental-index-publication.md)
- 2026-10-05 [RAG 可观测性与故障定位](../daily/2026/10/2026-10-05-rag-observability-trace-diagnostics.md)
- 2026-10-06 [RAG 超时预算与降级策略](../daily/2026/10/2026-10-06-rag-deadlines-retries-fallbacks.md)
- 2026-10-07 [RAG 流量控制与过载保护](../daily/2026/10/2026-10-07-rag-admission-overload-protection.md)
- 2026-10-08 [RAG 工程端到端复盘与统一验收](../daily/2026/10/2026-10-08-rag-end-to-end-acceptance-review.md)
- 2026-10-09 [最小离线 RAG 检索与证据实验](../daily/2026/10/2026-10-09-offline-rag-retrieval-evidence-experiment.md)
- 2026-10-10 [中文文本检索与 BM25 对照实验](../daily/2026/10/2026-10-10-chinese-tokenization-bm25-experiment.md)
- 2026-10-11 [将文本检索练习整理为共享基线](../daily/2026/10/2026-10-11-reusable-retrieval-baseline.md)
- 2026-10-12 [用诊断案例区分检索表示与排序](../daily/2026/10/2026-10-12-retrieval-ranking-diagnostic-cases.md)
- 2026-10-13 [将原文引用检查接入共享检索项目](../daily/2026/10/2026-10-13-source-citation-checks.md)
- 2026-10-14 [固定生成协议与待审查问题集](../daily/2026/10/2026-10-14-generation-contract-review-draft.md)
- 2026-10-15 [补齐生成试跑来源与评分依据](../daily/2026/10/2026-10-15-pilot-sources-and-scoring-rubric.md)
- 2026-10-16 [使用 Ollama 完成第一道本地生成测试](../daily/2026/10/2026-10-16-ollama-first-local-generation.md)
- 2026-10-17 [验证定制例外与证据不足响应](../daily/2026/10/2026-10-17-exceptions-and-insufficient-evidence.md)
- 2026-10-18 [验证日期版本并冻结五题首次基线](../daily/2026/10/2026-10-18-policy-version-first-pass-review.md)
- 2026-10-19 [引用充分性提示的单因素对照](../daily/2026/10/2026-10-19-citation-prompt-single-factor-comparison.md)
- 2026-10-20 [引用候选提示的日期题退化](../daily/2026/10/2026-10-20-citation-prompt-date-regression.md)
- 2026-10-21 [日期回归重复检查与微调阶段衔接](../daily/2026/10/2026-10-21-repeatability-review-and-sft-handoff.md)
- 2026-12-03 [工业设备手册问答：BM25 检索、引用与拒答基线](../daily/2026/12/2026-12-03-industrial-maintenance-manual-qa-baseline.md)
- 2026-12-04 [工业设备手册问答：拒答格式与批次复现](../daily/2026/12/2026-12-04-industrial-maintenance-manual-qa-refusal.md)
- 2026-12-07 [工业设备手册问答逐项引用与现场记录拒答](../daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)
- 2026-12-22 [离线 RAG 的日期选版、引用补全与拒答验收](../daily/2026/12/2026-12-22-rag-closeout.md)

工业设备手册问答已完成两版手册的本地验收和结项复跑。[工业适配结项报告](../practice/industrial-maintenance/stage-report.md#双版次手册问答验收)

## 当前项目阶段

以下状态截至 2026 年 10 月 21 日，以仓库已有记录为依据。项目阶段暂存，10月22日起学习主线转向微调，未完成项不视为通过。共享项目入口为 [practice/rag-baseline](../practice/rag-baseline/README.md)。

| 阶段 | 当前状态 | 下一项产物 |
| --- | --- | --- |
| 检索与原文引用检查 | 共 41 项本地测试；citation-v2 补定制引用但日期题选版错误，两次原文核验均通过 | 加入事实性回归，不以程序或原文通过抵消答案错误 |
| 中文文本检索对照 | v2 新增词频、长度和词边界诊断，保存 Top-1 与 Top-2 共 48 条记录，原题结果不变 | 增加独立真实问题与语义证据标注，不能用构造目标总分评价业务质量 |
| 端到端生成与引用支持 | 固定 A-B-B-A 四次重复中原提示两次选新版、候选两次错误选旧版，维持原提示默认 | 暂存，不推广候选；真实检索、独立审查和日期说明仍未完成 |
| 回归与复盘 | 已有规则示例，项目级闭环未完成 | 同一配置下重跑固定集，记录改进与新增退化，补充独立确认题 |

## 后续每日记录的选题

固定四次重复已完成，候选退化在本设定内再次出现。按用户安排，明日起转向 [微调实践](post-training.md)，不自动延伸 RAG 提示实验；后续如恢复，继续保留失败与真实检索等未完成项。

每次实验保留原配置与候选配置、实际运行命令、逐题结果及失败案例。没有改善也应记录，不能为了新增一篇笔记而切换算法或抬高结论。

## 相关主题

- [评估与实验方法](evaluation-experiments.md)，用于设计对照、分析误差与管理结果。
- [推理部署与工具执行](inference-tools.md)，用于后续集成与执行验收。

[返回主题索引](README.md)
