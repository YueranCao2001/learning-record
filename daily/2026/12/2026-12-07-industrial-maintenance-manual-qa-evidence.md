# 2026-12-07：工业设备手册问答逐项引用与现场记录拒答

## 今日目标

给两版 MOVITRAC LTE-B+ 手册的安全说明问答完成逐项引用和缺现场记录拒答验收。12 月 4 日的新章模型实跑只有 8/14。先保留对照成绩，再实测能否为跨段答案的每项结论绑定证据，并确认新规则能否通过独立题与历史回归。[12 月 4 日记录](2026-12-04-industrial-maintenance-manual-qa-refusal.md) · [本轮冻结协议](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/protocol.json)

## 核心概念

- **引用归属与结论支持。** 引用归属校验能确定片段是否来自指定版次并已被检索到。对受支持的安全问法，将安全提示词和作业人员说明分别绑定到各自支持该结论的片段。逐项核对文号、页节和正文指纹后，再按请求顺序组装答案和引文。
- **手册定义与现场记录。** 询问某个提示词的定义，可以由相应手册表项支持。询问现场报告实际填了哪个词，或者某次服务的人员实际持有什么证书号，需要对应记录。本候选的资料范围是两版手册，对明确的此类记录问法返回调用模型前的拒答。
- **术语校准。** 某一表格的角色标题和正文人员称谓可以指向同一角色。按问题明确要求的表述判分，并给只询问角色的题提供经来源确认的可接受形式。[已核对表述](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/aliases.json)

## 示例与练习

### 验收设置

复用 25 个已经核对的正式手册片段和原有 top-3 检索。先冻结 22 道独立题和 8 组跨版配对，再启用范围限定的安全说明规则。两个结论的题检查每个结论的引文 ID 与顺序，移除任一必要片段时要求整条拒答。用例还覆盖正文篡改、异版片段混入和同版无关片段追加。两条规则覆盖范围外的提示词后果题使用缓存的 Qwen3-4B 做真实本地生成。[独立题集](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/cases.json) · [规则实现](../../../practice/industrial-maintenance/manual_safety_evidence.py)

| 当日验收 | 通过数 |
| --- | ---: |
| 单项安全提示词、正文称谓和表格标题 | 6/6 |
| 跨两段逐项引用，含反序问法 | 4/4 |
| 现场记录缺失的调用前拒答 | 4/4 |
| 缺片段、篡改或混入无关和异版证据 | 5/5 |
| 未知版次的调用前拒答 | 1/1 |
| 模型回退的真实生成与引用 | 2/2 |

新题中 11 条从手册证据直接作答，9 条在调用模型前拒答，2 条进入模型。模型使用固定的原提示、拒答约束和 864 token 填充宽度。三组实跑依次是新回退题 1 批 2 条、历史自然问答 2 批 8/6 条、历史留出 2 批 8/8 条。[摘要](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/summary.json) · [逐题评分](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/scores.jsonl) · [运行指纹](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/run-receipt.json)

### 历史对照

12 月 4 日安全章节的 14 道题经新候选规则复验全部通过。旧章原始模型对照保留为 8/14。把其中两道角色题的实际归档回复单独按来源复核，原冻结字面评分为 0/2，两条引用实际支持表格标题，按角色名称等价表核验为 2/2。此项校准仅统计这两个已核实的行标题和正文称谓。[原对照](../../../practice/industrial-maintenance/results/2026-12-04/manual-qa-new-chapter/summary.json) · [术语与新规则结果](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/summary.json)

历史故障诊断题 12/12、历史混合问答 12/12、现场读数题 2/2。留出组重新执行后全部通过。既有 18 条入口检查和 9 条异常证据注入也全部通过。历史自然问答和留出组的模型分支均实际重新生成。[历史回归](../../../practice/industrial-maintenance/results/2026-12-07/manual-qa-safety-evidence/summary.json)

## 遇到的问题

12 月 4 日有两道跨段题回答了两个事实，却只引用安全提示词表。本轮用冻结的两种问答顺序检查每项结论的引用，并分别移除两个来源中的一个。缺一段时拒答，双段都齐全时按请求顺序返回正确引文。

另外两道历史题曾用通用手册标签回答现场报告中的实际填写内容。新路由在本地仅有手册时将这类请求挡在模型调用前，同组的四个独立现场记录用例均通过。

## 今日总结

15 项预定门槛全部通过，独立新题 22/22，两版安全说明旧题复验 14/14。将逐项引用与现场记录拒答作为这套双版次开发候选的收尾验收。结果覆盖两份已审核手册、已冻结的安全说明问法和本轮实际测试的模型回退。[复现入口](../../../practice/industrial-maintenance/README.md#安全说明逐项引用与现场记录拒答)

## 下一步

代码、来源坐标和评测输出已归档。结项复跑核对了工单与手册问答的逐条评分。扩到其他设备时，先确认新型号的正式版次和现场记录来源，再用新题复验逐项引用与拒答。[结项报告](../../../practice/industrial-maintenance/stage-report.md)
