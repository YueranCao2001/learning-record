# 英语客服意图路由 · 工程总文档

[项目导览](overview.md)　/　[交付结论](#交付结论)　/　[输入输出](#输入输出与约束)　/　[架构](#架构与关键取舍)　/　[验收](#验收与故障定位)　/　[复核](#复核与变更)　/　[实验记录](README.md)

![英语客服意图路由 · 识别 11 类银行意图，同时拒绝范围外请求。域内宏 F1 98.34%，宏 F1 提升（百分点） +2.74，新查询配对确认 570 条](overview/project.svg)

## 交付结论

**采用第 85 步的 QLoRA 适配器，作为英语单意图路由的离线实验版本。** 项目要解决的难点是区分“应该转给哪个业务”和“当前业务能不能受理”。我将这两个问题分别验收，在同一批新查询上对照底模和微调版。微调后，11 类域内意图的宏 F1 从 95.60% 提至 98.34%，330 条有效请求中少拒了 5 条。代价是 200 条官方域外请求中多误接了 2 条。

从业务代价看，一条误拒会让可办请求失去直达入口，一条误接会把不支持的需求分发到错误流程。两类错误的处理成本尚无线上估计，因此本次保留各自的数量和准入条件，不给出统一的成本收益结论。

交付物包括[分类协议](protocol.json)、[训练与选型记录](results/2026-12-01/rejection-v2/selection.json)、[逐条配对答卷](results/2026-12-01/rejection-v2/confirmation/confirmation-paired.jsonl)和可独立运行的评分器。公开答卷支持重算分数。评估覆盖 CLINC150 英文短句，未验证多意图、上下文依赖或真实交易流程。调用方只能据此判断候选路由，涉及资金或账户状态的操作仍需独立授权与确认。

## 输入输出与约束

每次输入一条英语消息，模型只返回一个 JSON 对象。以下是说明分类边界的自拟输入。

| 用户输入 | 期望输出 | 依据 |
| --- | --- | --- |
| When is my bill due? | `{"intent":"bill_due"}` | 查询付款期限 |
| Pay my bill tomorrow. | `{"intent":"pay_bill"}` | 请求安排付款 |
| Please freeze my account. | `{"intent":"out_of_scope"}` | 冻结账户不在 11 类范围内 |

[解析器](judge.py)先保留键值对顺序以识别重复键，再核对唯一键、值类型和标签白名单。空回复、额外解释、未知标签都计为错误，原始答卷保留。即使解析失败的请求在业务上最终也要交给人工，评估时仍要区分格式错误与模型主动拒识，避免把无效回复算成正确拒识。

## 架构与关键取舍

![英语查询，划分域内与域外、补充难负例，8 类各 20 条、开发选型，冻结第 85 步、逐条判分，分类与拒识分开](overview/flow.svg)

[首轮固定评估](results/2026-12-01/fixed-test/eval_summary.json)中，域内宏 F1 提高 2.67 个百分点，但官方域外召回下降 3.50 个百分点，超出允许的 2 个百分点。我保留首轮结果，在原有 650 条训练样本上追加 160 条范围外请求。冻结账户、修改 PIN 码、申请新卡、报告卡片损坏这 4 类业务用于拉开相似意图边界，时间、日历、订单状态、税务这 4 类用于覆盖其他话题，每类各 20 条。所有新增样本只取自训练拆分，统一标为 `out_of_scope`。

[第二轮训练](train_rejection_candidate.py)从 Qwen3-4B-Instruct-2507 重新训练适配器，基座采用 4 位 NF4 双重量化、BF16 计算，LoRA 秩为 8。开发集第 60、85、102 步的宏 F1 相对底模分别变化 −0.24、+2.40、+1.13 个百分点。只有第 85 步满足全部条件，因此在读取确认组答卷前冻结该版本。若直接取最后一步，域内改善会低于预设要求。

[确认清单](results/2026-12-01/rejection-v2/confirmation_manifest.json)按样本编号和规范化文本剔除既往数据。主组包括官方训练拆分中项目未用的 330 条域内样本，以及官方域外测试中的 200 条。另取 40 条同领域近邻单独诊断。两侧固定同一提示、批大小 8、贪心解码和 32 个新 token 的上限。

## 验收与故障定位

![缴账单、账单到期、报告欺诈、刷卡失败的 F1 分别增长 9.87、6.78、4.97、3.57 个百分点。主组 14 道改对、4 道改错。](overview/results.svg)

| 主组验收项 | 底模 | 第 85 步 | 预设条件 |
| --- | ---: | ---: | --- |
| 输出格式有效 | 528/530 | 530/530 | 至少 98% |
| 域内宏 F1 | 95.60% | 98.34% | 提高至少 2 个百分点 |
| 官方域外召回 | 198/200 | 196/200 | 下降不超过 2 个百分点 |
| 域内误拒 | 6/330 | 1/330 | 增幅不超过 2 个百分点 |

宏 F1 仅在 330 条域内查询中按类计算，每类 30 条。先对每个标签分别统计真阳性、假阳性和假阴性，再对 11 个 F1 取等权平均。域外请求误接的代价另看官方域外召回。单靠宏 F1 无法判断路由器有没有把更多陌生问题送进业务流程。

主组中 506 条两边都对、6 条都错、14 条改对、4 条改错。缴账单类改善最大，30 条中从识别出 23 条增至 29 条。沿着[第 99 行](results/2026-12-01/rejection-v2/confirmation/confirmation-paired.jsonl#L99)可以看到付款请求由查询到期日改回缴费。[第 110 行](results/2026-12-01/rejection-v2/confirmation/confirmation-paired.jsonl#L110)仍被两侧都分到转账，说明缴费与转账仍有混淆。

另一个方向的风险见[第 514 行](results/2026-12-01/rejection-v2/confirmation/confirmation-paired.jsonl#L514)。底模正确拒识，第二版却返回账单余额查询。40 条同领域近邻中正确拒识从 27 条增至 32 条，和官方域外组的变化方向相反。若将两组并在一起，容易掩盖对范围外请求的误接。

## 复核与变更

在本项目目录用 Python 3.12 执行以下代码。只读公开答卷，使用[评分模块](evaluate.py)从原始回复重新解析并逐项核对[确认摘要](results/2026-12-01/rejection-v2/confirmation/confirmation-summary.json)，无需模型或 GPU。两行结果依次给出版本名、宏 F1 百分数和 200 条官方域外请求中的正确拒识数，应得到 `baseline 95.6 198` 与 `candidate 98.34 196`。

```python
from pathlib import Path
import json
from evaluate import Submission, score_submissions, summarize

p = Path("results/2026-12-01/rejection-v2/confirmation")
rows = [json.loads(s) for s in (p / "confirmation-paired.jsonl").read_bytes().splitlines()]
report = json.loads((p / "confirmation-summary.json").read_bytes())
assert len(rows) == 570
for arm in ("baseline", "candidate"):
    items = [Submission(r["sample_id"], r["expected_intent"],
                        r[arm]["raw_reply"], r["split"] == "same_domain_oos")
             for r in rows]
    m = summarize(score_submissions(items))
    assert m == report[arm + "_metrics"]
    print(arm, round(100 * m["in_scope_macro_f1"], 2), m["official_oos_recall"]["numerator"])
```

后续若把冻结账户纳入支持范围，应同时修订系统提示、标签白名单和原近邻样本的预期标签，再重新划分训练与确认数据。若只调整解析器，先让两侧历史答卷通过同一新实现，列出哪些样本仅因格式变更改判。需要重新比较模型时，应保留这批已见题作回归，另取未参与调试的样本验收，并单列新增误接。

### 从仓库根目录复核

在仓库根目录用 Python 3.10 及以上版本核对按原始回答重算域内宏 F1 和域外召回。只读取公开记录，无需下载模型。

```sh
python -B -X utf8 practice/verify_portfolio.py intent-routing
```

**预期结果**　域内宏 F1 为 95.60% 与 98.34%，官方域外正确拒识为 198/200 与 196/200。域内宏 F1 只用 330 条域内查询，按 11 个类别等权计算。40 条同域近邻单列。

[项目集](../README.md) · [年度复盘](../../annual/2026.md) · [核验脚本](../verify_portfolio.py)

---
