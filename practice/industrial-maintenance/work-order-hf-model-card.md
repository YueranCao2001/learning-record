---
base_model: Qwen/Qwen3-4B-Instruct-2507
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- industrial-maintenance
- information-extraction
- qlora
---

# 工业维修工单抽取 QLoRA 实验版

本仓库提供实际训练过的 PEFT adapter。发布对象为该 adapter 与配套工作单推理链路，基座固定为 `Qwen/Qwen3-4B-Instruct-2507` 的修订 `cdbee75f17c01a7cc42f958dc650907174af0554`。链路复用 V2 部件复核，用字面证据限制告警标识，并按请求、说明和工时边界核对已完成的动作。输入为英文学术及公开设备维修记录，输出字段为设备别名、部件、现象、告警码、历史动作。

| 验收范围 | 实测 |
| --- | --- |
| 原设备 E 核心检查 | 10/10，主样本整条正确 41/64，原 pilot 为 38/64 |
| 两组真实记录的告警码 | 3/6 精确命中，90 条告警负例误报 0 条 |
| 两组真实记录的已完成动作 | 8/10 精确命中，86 条动作负例误报 0 条 |
| 新的 16 条真实工单动作确认 | 6/8 正例精确命中，8 条负例误报 0 条 |
| 四项发布门槛 | 4/4 |

设备 E 仍只有一个真实告警码正例，此流程对此条未命中。告警覆盖依赖另外验证的公开挖掘机工单和检测记录，5 条独立来源告警正例命中 3 条。二次动作确认与前一组无重合工单，两台设备的不同工单来自同一公开历史。本版本适用于这些已验证的英文记录和字段，输出可用于人工复核的记录抽取。

下载固定提交的 `adapter_config.json` 和 `adapter_model.safetensors`。使用 [GitHub 的本地入口](https://github.com/YueranCao2001/learning-record/blob/main/practice/industrial-maintenance/work-order-release-report.md) 加载同一目录作为 `--pilot` 与 `--candidate`，然后运行动作边界整理。两个参数使用的是同一份权重。追加的历史动作续训实验未增加最终命中数，保留在本地。基座、训练记录、完整代码、评测协议与源文档定位均在 [GitHub 项目目录](https://github.com/YueranCao2001/learning-record/tree/main/practice/industrial-maintenance)。
