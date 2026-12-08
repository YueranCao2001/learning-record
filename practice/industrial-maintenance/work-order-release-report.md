# 工业维修工单权重发布复核

2026 年 12 月 8 日发布 Qwen3-4B 工单抽取 QLoRA 的私有实验版。发布的是已训练的原 pilot adapter 和本次验收过的推理链路。以同一推理链路比较两轮新增 QLoRA，续训对最终精确动作命中没有额外收益，因此只发布一份权重。固定提交下载后用 RTX 5070 独立重载，112 条回复逐字节复现。[Hugging Face 模型](https://huggingface.co/YueranCao2001/qwen3-4b-industrial-work-order-qlora/tree/5e877dbbca7b9ead57e6aa54e2f5b0cab8a6466a) · [下载校验](results/2026-12-08/work-order-release-v2/hf-model-release.json) · [GPU 回读](results/2026-12-08/work-order-release-v2/hf-gpu-readback.json)

## 数据边界

原设备 E 的冻结清单保持 64 条主样本和 16 条诊断，去重池共 833 条。原先只有一条明确告警码的覆盖限制仍然存在。补充验收使用 16 条独立的公开挖掘机维修及检测记录，其中 5 条明确显示告警码，6 条有已完成动作。独立人员复核了全部原文；这些记录与 NIST 的 5,485 条原始工单和面板内其他记录无精确或近似文本重合。补充组按告警和边界案例选择，指标用于这个实验版的验证。[第一面板来源和偏移](results/2026-12-08/work-order-release-v2/external-evidence-index.json) · [冻结清单计数](results/2026-12-08/work-order-release-v2/evaluation-receipt.json)

首次正式测试后新增 16 条工单做动作确认，8 条确有完成动作，8 条为计划、指令或缺少完成证据。三台设备中，两台也有其他历史工单用于第一外部面板，本组使用不同工单，且通过与前述全部文件的近重复检查。[确认组来源和偏移](results/2026-12-08/work-order-release-v2/fresh-action-evidence-index.json)

## 优化和对照

训练池含 NIST A/B/C 的 102 条真实工单，其中 64 条来自原训练，另补 38 条动作正负例。32 条合成告警及计划对照只用于训练。两轮续训分别完成 17、34 步，实际监督 4,389、8,778 个 token。两套方案的完整链路在设备 D 都由 pilot 的 2/5 命中、1 条误报提升为 4/5 命中、0 条误报。按先注册规则选择 17 步版进入首轮正式对照，同时运行同一规则下的原 pilot。[数据清单](results/2026-12-08/work-order-release-v2/data-receipt.json) · [首次冻结记录](results/2026-12-08/work-order-release-v2/confirmation-freeze.json)

首轮正式对照的设备 E 核心项为 10/10，合并字段发布门槛为 3/4。完成动作严格召回为 4/10。抽取有时把工时附注或下一项检查拼入动作，或因为前面的请求而漏掉后面独立的完成动作。改进只收紧动作片段边界，保留字面 span 并对同一动作附近的请求或否定保持谨慎。告警字段继续用已声明的字面规则。两条权重路径重新跑分后均通过，并在新面板上同为 6/8。按冻结规则选择只部署原 pilot 的版本。[首轮失败记录](results/2026-12-08/work-order-release-v2/first-confirmation-summary.json) · [动作修订规范](work-order-action-boundary-protocol.json) · [二次冻结](results/2026-12-08/work-order-release-v2/refinement-freeze.json)

## 最终验收

| 项目 | 发布版结果 |
| --- | --- |
| 原设备 E 核心门槛 | 10/10，原 pilot 整条正确 38/64，发布版 41/64 |
| 部件误报及保留 | 主样本误报 3/9 → 2/9，保留原 pilot 80 条中的全部正确部件抽取 |
| 告警码 | 两组合计 3/6，负例误报 0/90。外部 3/5，设备 E 唯一告警未抽出 |
| 完成动作 | 两组 8/10，负例误报 0/86。设备 E 从 1/4 提升到 3/4，外部 5/6 |
| 全新动作工单 | 6/8，负例误报 0/8 |
| 发布门槛 | 4/4，沿用原数值门槛，以新来源补足告警覆盖 |

逐条结果的 `matched` 顺序为设备、部件、现象、告警码、历史动作。`gold_fields` 和 `present` 都省略设备字段。`1` 代表对应字段匹配或存在，`0` 代表相应检查为假。公开复现材料包含偏移、哈希和通过状态，原文及模型原始回复留在本地。[验收摘要](results/2026-12-08/work-order-release-v2/final-refinement-summary.json) · [首批逐条](results/2026-12-08/work-order-release-v2/final-confirmation-paired-scores.jsonl) · [新动作逐条](results/2026-12-08/work-order-release-v2/fresh-action-paired-scores.jsonl)

## 本地使用

使用项目根说明的 CUDA 环境和已固定的 4-bit 基座缓存。`$inputJsonl` 每行需要 `case_id`、`asset`、`text`，可加 `panel` 保留独立批次。`$weights` 为从下述模型提交下载的目录，`$rawOutput` 与 `$output` 均使用新目录。最终回复位于 `$output/predictions.jsonl` 的 `raw_reply`，其余回复是过程记录。

```powershell
$project = 'practice/industrial-maintenance'
& '..\.venv-hf\Scripts\hf.exe' download 'YueranCao2001/qwen3-4b-industrial-work-order-qlora' --revision '5e877dbbca7b9ead57e6aa54e2f5b0cab8a6466a' --local-dir $weights
if ($LASTEXITCODE -ne 0) { throw '下载发布权重失败' }
& $python -B "$project/work_order_release_runtime.py" --input $inputJsonl --cache-dir $cache --pilot $weights --candidate $weights --output $rawOutput
if ($LASTEXITCODE -ne 0) { throw '工单抽取失败' }
& $python -B "$project/apply_work_order_action_boundaries.py" --input $inputJsonl --predictions "$rawOutput/predictions.jsonl" --output $output
if ($LASTEXITCODE -ne 0) { throw '动作边界验证失败' }
```

工单抽取输出用于记录复核，告警召回及模板覆盖仍受真实来源范围限制。手册问答的两版适用范围继续见[工业项目结项报告](stage-report.md)。
