# 2026-12-08：工业维修工单 QLoRA 验收与发布

## 今日目标

复核工单发布 2/4 的原因并完成可信的修复。设备 E 的原样本、原标注和发布阈值继续保留。完成条件是通过核心回归和真实来源补充验收，发布实际 adapter，并凭远端固定提交验证。

## 核心概念

正例数与召回是两种证据。模型不会改变旧数据只有一条告警正例的事实。额外收集到的明确告警来自不同工单，并单独报告命中和误报。历史动作要求复制已完成陈述里的动作片段。计划、错误编号、工时和后续复核会影响严格评分，需在源文的局部语境中处理。

## 示例与练习

两轮 RTX 5070 QLoRA 续训使用 102 条真实工单和 32 条合成对照，完成 17 和 34 次优化更新。开发集组合方案持平。首次正式验收 10/10 核心项、3/4 发布项，动作 4/10；修订动作边界后，两组动作 8/10、告警 3/6，均无负例误报。设备 E 的动作从 1/4 增至 3/4，新增 16 条真实动作工单中的正例 6/8、负例误报 0/8。[训练及评测入口](../../../practice/industrial-maintenance/work-order-release-report.md)

## 遇到的问题

真实记录带有破折号和工时。一个请求可以出现在完成动作之前，且同一行可能写多个动作。使用结构化局部边界后才重评分，保留首轮失败结果。原设备 E 唯一告警码仍未抽出，外部真实告警的支持和召回单独核对。[首轮失败](../../../practice/industrial-maintenance/results/2026-12-08/work-order-release-v2/first-confirmation-summary.json) · [最终结果](../../../practice/industrial-maintenance/results/2026-12-08/work-order-release-v2/final-refinement-summary.json)

## 今日总结

发布验收 4/4，原核心验收 10/10。新续训权重没有额外动作命中收益，发布既有训练权重和此次通过验收的规则。私有模型按固定提交回读，从下载的权重重跑 112 条实际输入，回复逐字节一致。[Hugging Face 模型](https://huggingface.co/YueranCao2001/qwen3-4b-industrial-work-order-qlora/tree/5e877dbbca7b9ead57e6aa54e2f5b0cab8a6466a) · [重载回读](../../../practice/industrial-maintenance/results/2026-12-08/work-order-release-v2/hf-gpu-readback.json)

## 下一步

本轮发布结项。扩展设备和版式时沿用本次冻结的规则和错例，对新的真实告警和已完成动作另行验收。[复现说明](../../../practice/industrial-maintenance/work-order-release-report.md#本地使用)
