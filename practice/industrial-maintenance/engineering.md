# 工业维修领域适配 · 工程总文档

[项目导览](overview.md)　/　[交付结论](#交付结论)　/　[输入输出](#输入输出与约束)　/　[架构](#架构与关键取舍)　/　[验收](#验收与故障定位)　/　[剖析](#实验剖析)　/　[复核](#复核与变更)　/　[索引](#实验索引)　/　[实验记录](README.md)

![工业维修领域适配 · 从工单识别已执行动作，按手册版次查证。留出设备工单全对 41 / 64，已完成动作命中 8 / 10，手册独立新题通过 22 / 22](overview/project.svg)

## 交付结论

维修工单写着“要求更换滤芯”，能否把更换动作记入设备履历？手册列出了某台设备的标准参数，能否据此填写现场读数？两类错误都来自**把资料中出现的信息当作已经发生的事实**。我将工单抽取和手册问答分别验收，前者逐字段追溯原文，后者逐项核对型号、版次与引用。

2026 年 12 月 8 日交付的工单实验版保留 Qwen3-4B 首轮 QLoRA 权重，配合部件复核、告警和动作边界处理。留出设备 E 的 64 条主样本中，五字段全对从 38 条提高到 **41 条**。手册侧在 12 月 7 日通过 **22 道独立新题**。工单来自匿名挖掘机设备，手册属于 MOVITRAC LTE-B+，尚无资产对应关系。两条链路各自提供复核材料，不能据工单自动指定手册或下发维修指令。

## 输入输出与约束

[工单协议](contract.json)接收设备代号 `asset` 和英文文本 `text`。设备代号原样复制。部件、异常现象、告警码和历史动作各取一段连续原文，缺失或有歧义时填 `null`。工单分类、成本等后台信息不进入模型。以下自拟片段只测试动作字段。

| 工单原文 | 历史动作 | 判断依据 |
| --- | --- | --- |
| `Request to replace filter.` | `null` | 只有请求 |
| `Request to replace filter. Replaced filter @ 324 hours.` | `Replaced filter` | 第二句确认完成，剔除工时附注 |
| `Filter not replaced.` | `null` | 否定词约束动作 |

手册请求至少要有可识别的型号、版次和问题。当前覆盖 01/2018、03/2024 两版，共 25 个核对过的片段。未提供版次、型号不符或询问手册无法证明的现场事实时，应说明缺少的依据。正常回答的引用必须来自该请求实际收到的同版片段。

## 架构与关键取舍

![英文工单，按设备隔离、五字段抽取，核对动作原文、双版手册，锁定版次和章节、问答核验，片段支持结论](overview/flow.svg)

**设备隔离。** 原始工单按设备划分，A、B、C 用于训练，D 用于开发，E 留给验收。另核对跨集合重复和近似文本。E 的去重池有 833 条，冻结 64 条主样本和 16 条边界诊断。诊断样本用于追踪稀有字段，整条准确率只在 64 条主样本上报告。

**把模型候选交给原文复核。** [推理模块](work_order_release_runtime.py)检查部件与现象是否能在原文定位，告警码须有明确报告语境。[动作处理模块](apply_work_order_action_boundaries.py#L53-L70)按局部分句检查候选，避免前一条请求压掉后一条完成记录。若整条工单统一套用请求词过滤，表中第二个例子就会漏掉有效动作。

**手册先查范围。** [版次路由](manual_qa_editions.py)先查型号和版本，再决定查表、拒答或调用模型。返回时分别拦截未知引用、跨版引用和没有发送过的片段。旧题 `l03` 加入同版无关材料后曾误拒答。终轮采用适配器清单查验，直接引用 2018 版第 43 页，无需生成。[原始诊断](results/2026-12-04/manual-qa-display-binding/l03-diagnostic.json)与[终轮逐条结果](results/2026-12-07/manual-qa-safety-evidence/scores.jsonl)保留了这次变化。

## 验收与故障定位

![完成动作命中 8/10，负例误报 0/86。告警码命中 3/6，负例误报 0/90。](overview/results.svg)

[首轮正式对照](results/2026-12-08/work-order-release-v2/first-confirmation-summary.json)已通过设备 E 核心 10 项检查，但合并字段仅过 3/4 项。已完成动作只精确命中 4/10，主要错误是把工时、下一项检查拼入动作，或把已经完成的记录一同过滤。固定原有门槛，收紧动作片段边界后重算。

| 验收切片 | 正例命中 | 负例误报 | 解释 |
| --- | ---: | ---: | --- |
| E 的 80 条与外部 16 条，已完成动作 | 8/10 | 0/86 | E 命中 3/4，外部命中 5/6 |
| 同组告警码 | 3/6 | 0/90 | E 唯一告警漏掉，命中均来自外部 |
| 新增 16 条动作确认 | 6/8 | 0/8 | 首轮与续训候选采用相同规则，结果持平 |

[原验收协议](work_order_acceptance_protocol.json)要求至少三条告警正例、四条动作正例，两字段召回率分别达到一半。仅用设备 E 会同时缺少告警正例和有效命中。加入补充来源后，完整方案才通过[四项发布检查](work-order-release-report.md)。外部验收按告警和边界样例选取，不能估计现场告警频率。续训版本未在新确认组取得额外命中，因此选择维护一份适配器。固定版本重载后 112 条输出逐字节一致，这只说明能复现原有表现。

## 实验剖析

### 主组多答对两条，为什么没直接换权重

把 [96 条逐单评分](results/2026-12-08/work-order-release-v2/final-confirmation-paired-scores.jsonl)按样本编号对齐，单看设备 E 主组，续训模型直接输出有 43/64 条全对，首轮权重加规则只有 41/64。拆开两条差距，实际有 **14 条工单改变了判定**。两边都对 35 条，都错 15 条，仅续训答对 8 条，仅首轮加规则答对 6 条。若只复盘净差，就会漏掉六条已经解决、换方案后可能重新出现的错误。

![按首轮、裸续训、首轮加规则的顺序，主组正确 38、43、41 条，外部可定位 15、10、16 条。告警命中 6、6、3 条，负例误报 11、10、0 条。](overview/analysis.svg)

图中三列分别对应 `pilot`、`raw_candidate`、`pilot_action_with_rules`。主组 64 条只看整条通过，外部 16 条单看能否在原文定位。告警码则合并主组、16 条边界诊断和 16 条外部工单，再按字段是否出现拆成 6 条正例、90 条负例。三种分母回答不同问题，不能加权拼成一个总分。

逐条看，首轮权重加规则后比原始首轮多通过三条。第 24、59 行原先多填告警码，第 45 行多填部件，修正后都保留空值。主组里原来正确的 38 条全部保住，没有一条新增全对来自补齐已完成动作。若把主组增益记到动作召回上，就会误判下一轮训练应补哪类数据。

**收紧告警判定也有代价。** 加规则后，告警误报从 11/90 降到 0/90，正例命中也从 6/6 降到 3/6。如果把空值解释成“现场没有告警”，漏掉的三条就会被当成正常记录。面向人工复核时，空值只能表示本次没有提取到可信片段。涉及告警的处置仍需查阅源单。

### 五个字段都匹配，为什么整条仍然失败

[第 90 行的外部样本](results/2026-12-08/work-order-release-v2/final-confirmation-paired-scores.jsonl#L90)中，续训输出结构有效，`matched=11111`，同时 `grounded=false`、`whole=false`。[字段评分](work_order_judge.py#L62-L106)允许忽略大小写和连续空白，[原文检查](work_order_judge.py#L45-L52)要求非空片段逐字存在。[整条判定](run_extraction_baseline.py#L76-L92)要求两项同时通过。

读评分文件时注意字段偏移。`matched` 五位依次是设备、部件、现象、告警和动作。`gold_fields` 与 `present` 省去了设备，第四位对应历史动作。把三组标记按同一下标比较，会把告警和动作混到一起。

以下在本项目目录用 Python 运行。自拟工单仅改变动作的首字母大小写，保留相同标注区间。

```python
from work_order_judge import SPAN_FIELDS, score_fields, validate_grounding

text = "Replaced filter."
gold = dict.fromkeys(SPAN_FIELDS)
gold["historical_action"] = [[0, 15]]
for action in ("Replaced filter", "replaced filter"):
    row = dict.fromkeys(SPAN_FIELDS)
    row.update(asset="X", historical_action=action)
    matched = all(score_fields(row, "X", text, gold).values())
    try:
        validate_grounding(row, "X", text)
        print(action, matched, "ok")
    except ValueError as error:
        print(action, matched, str(error))
```

实测两行的字段匹配都为 `True`。第一行原文检查通过，第二行返回 `span_not_in_text:historical_action`。这个例子复现了判分机制。匿名评分没有公开第 90 行的原句和预测全文，无法判定该条具体错在大小写还是空白。

### 换模型前先隔离规则的影响

图中直接输出与完整方案同时改变了权重和后处理，不能据此认定续训必然损坏原文定位。实际[选型代码](score_work_order_release.py#L63-L73)只在两条带规则的路径之间比较，先检查资格，再比较完成动作的命中数减去误报数，平局保留单权重。下一轮应固定相同规则和输入，按设备分别导出两边独有的正确记录。若总体增加但已有正确片段丢失，先逐单核对源文与偏移，再决定是否替换。

## 复核与变更

从公开仓库根目录运行以下 PowerShell 命令。无需模型或工单原文，使用自拟样例验证规则。首条应返回 `None`，第二条应返回 `Replaced filter`。

```powershell
@'
import sys
sys.path.insert(0,'practice/industrial-maintenance')
from apply_work_order_action_boundaries import choose_action
for text in ('Request to replace filter.', 'Request to replace filter. Replaced filter @ 324 hours.'):
    print(choose_action(text, 'E'))
'@ | python -B -S -X utf8 -
```

改动分句规则时，先看[新动作评分](results/2026-12-08/work-order-release-v2/fresh-action-paired-scores.jsonl)第 11、15 行的漏提。选中方案为 `pilot_action_with_rules`，动作对应 `gold_fields`、`present` 第四位及 `matched` 第五位。再检查 8 条负例，防止把指令写成历史动作。[补充确认标准](work-order-action-boundary-protocol.json)要求至少四条正例和四条负例，正例精确召回至少一半，负例误报最多一条。这组结果应与原设备和外部告警验收分开记录。公开评分可核算分母，诊断原句仍需获准使用的源记录。

若引入新版手册，应重新建立片段索引，先回放[原验收](stage-report.md)的 8 组跨版配对与 14 条安全章节题，再为新版补充独立问题。累计 117 条历史评分含重复回放，不能作为独立样本数。

### 从仓库根目录复核

在仓库根目录用 Python 3.10 及以上版本核对五字段全对、告警和动作的正负例。只读取公开记录，无需下载模型。

```sh
python -B -X utf8 practice/verify_portfolio.py industrial-maintenance
```

**预期结果**　主组整条正确从 38/64 提高到 41/64，告警码命中 3/6，完成动作命中 8/10。两版在新增确认组都命中 6/8。按匿名字段的逐项判分重算，公开记录没有原始工单全文。

[项目集](../README.md) · [年度复盘](../../annual/2026.md) · [核验脚本](../verify_portfolio.py)

## 实验索引

本项目共 5 篇记录，按实验问题分组。原理回查　[训练与数据工程](../../topics/foundations.md#训练系统) · [检索增强与应用工程](../../topics/foundations.md#检索与问答)

### 维修工单

按设备划分训练与确认数据，回到同一批工单，核对续训与边界规则各自改变了哪些字段。

- 2026-12-02　[工业设备维修工单：字段协议、设备切分与 Qwen3-4B 基线](../../daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)
- 2026-12-08　[工业维修工单 QLoRA 验收与发布](../../daily/2026/12/2026-12-08-industrial-work-order-weight-release.md)

### 设备手册

从版本和章节召回逐步收紧到逐项引用。手册能说明一般要求，现场是否完成仍需独立记录。

- 2026-12-03　[工业设备手册问答：BM25 检索、引用与拒答基线](../../daily/2026/12/2026-12-03-industrial-maintenance-manual-qa-baseline.md)
- 2026-12-04　[工业设备手册问答：拒答格式与批次复现](../../daily/2026/12/2026-12-04-industrial-maintenance-manual-qa-refusal.md)
- 2026-12-07　[工业设备手册问答逐项引用与现场记录拒答](../../daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)

---

[学习地图](../../topics/README.md) · [专题报告](../../topics/reports.md#工业维修领域适配) · [项目总览](../README.md) · [回到交付结论](#交付结论)
