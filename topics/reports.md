# 工程报告与实验资料

[学习地图](README.md)　/　[项目总览](../practice/README.md)　/　[年度复盘](../annual/2026.md)

六个项目共收录 69 份专题报告、模型卡和协议。这里按工程问题找资料，日期笔记按实验线索收在每份工程总文档的“实验索引”。

[中文图表问答](#中文图表问答) · [英语客服意图路由](#英语客服意图路由) · [中文通知信息抽取](#中文通知信息抽取) · [工业维修领域适配](#工业维修领域适配) · [售后政策检索问答](#售后政策检索问答) · [本地推理服务压测](#本地推理服务压测)

## 中文图表问答

[工程总文档](../practice/chart-vlm/engineering.md) · [实验索引](../practice/chart-vlm/engineering.md#实验索引)

### 交付依据与独立复验

先读最终验收，再对照早期的独立测试，确认每个分母属于哪一批图。

- [中文图表问答 LoRA 验收报告](../practice/chart-vlm/closeout-v68.md)
- [图表 LoRA 的发布验收进度与读数实验](../practice/chart-vlm/contrast-v48.md)
- [中文图表理解阶段报告](../practice/chart-vlm/stage-report.md)
- [v3 独立验收报告](../practice/chart-vlm/independent-v3.md)
- [图表 LoRA v4 修复与独立验收](../practice/chart-vlm/response-v4.md)
- [图表数据说明与适用范围](../practice/chart-vlm/hf-data-card.md)

### 格式、生成与提示

固定同一张图，检查开头、模板、监督范围或计算提示会不会改变判分。

- [整数和字符串开头的跨场景对照](../practice/chart-vlm/openings-study.md)
- [在生成过程中只纠正一次引号](../practice/chart-vlm/live-switch-study.md)
- [图表 LoRA v6 对照实验｜监督完整回答能否保住读数和差值](../practice/chart-vlm/mask-v6.md)
- [图表 LoRA v7｜提前停止和扩大差值范围的两次验证](../practice/chart-vlm/stop-v7.md)
- [v10 同图对照：把“比……多”改成“减去”有用吗？](../practice/chart-vlm/prompt-v10.md)
- [图表 LoRA v16 · 同题切换数值标注](../practice/chart-vlm/views-v16.md)

### 刻度、数值与局部移动

改变目标点的坐标或纵轴范围，检查模型是否跟着数值变化。

- [图表 LoRA v5 复盘｜移动目标点以后，模型跟得上吗？](../practice/chart-vlm/motion-v5.md)
- [图表 LoRA v8｜半格附近只差一个单位，模型能区分吗？](../practice/chart-vlm/halfstep-v8.md)
- [v12　多练小于一格的差值题，能否补回换图后的损失](../practice/chart-vlm/density-v12.md)
- [图表 LoRA v18 · 单点训练能否读准一格以内的移动](../practice/chart-vlm/point-v18.md)
- [图表 LoRA v26，换纵轴范围能让同一个数读得更准吗](../practice/chart-vlm/axis-v26.md)
- [图表 LoRA v27，保护末位数字能保住读数吗](../practice/chart-vlm/digit-v27.md)
- [图表 LoRA v31，刻度翻倍时，模型真的读对了吗？](../practice/chart-vlm/shift-v31.md)
- [图表 LoRA v32，模型读准两个数后为什么仍然答错差值？](../practice/chart-vlm/half-v32.md)
- [图表 LoRA v35，同样的数值为什么在不同的纵轴上读不准？](../practice/chart-vlm/ruler-v35.md)
- [图表 LoRA v38，读得出绝对数值，为什么答不出格内偏移？](../practice/chart-vlm/ticks-v38.md)
- [图表 LoRA v39，连续观察同一个点的移动有用吗？](../practice/chart-vlm/sequence-v39.md)
- [图表 LoRA v41，能读对相邻站点，为什么还会算错差值？](../practice/chart-vlm/adjacent-v41.md)
- [图表 LoRA 的刻度与换点实验](../practice/chart-vlm/shift-summary-v66.md)

### 读数、算术与差值

先隔离取数，再检查计算和直接问答，比较多次调用的正确率与覆盖率。

- [v9 对照实验：读对两个数以后，差值为什么还会错？](../practice/chart-vlm/operand-v9.md)
- [v11 图表求差：三点复核、像素校验与混合任务微调](../practice/chart-vlm/triangle-v11.md)
- [v14　多练差 9 能否同时保住差 10](../practice/chart-vlm/ratio-v14.md)
- [v15　同一张图问两次，换一个低点会更好吗？](../practice/chart-vlm/dual-v15.md)
- [图表 LoRA v17 · 移动一个点能否分清差值 9 和 10](../practice/chart-vlm/step-v17.md)
- [同图练三问能否改善直接求差](../practice/chart-vlm/triad-v23.md)
- [图表 LoRA 的首位数字保护与纵轴对照](../practice/chart-vlm/guard-v24-v25.md)
- [图表 LoRA v29，文字减法能教会模型看图求差吗？](../practice/chart-vlm/teacher-v29.md)
- [图表 LoRA v30，差值从 8 变到 12，为什么总答 10？](../practice/chart-vlm/margin-v30.md)
- [图表 LoRA v33，先列算式能解决哪些求差错误？](../practice/chart-vlm/borrow-v33.md)
- [图表 LoRA v34，端点能读对，差值就会对吗？](../practice/chart-vlm/paired-v34.md)
- [小差值为什么总被高估？从读数对照到 LoRA 迁移验收](../practice/chart-vlm/gap-v43.md)
- [从五项文字取数到图上直接求差](../practice/chart-vlm/binding-v55.md)
- [图表 LoRA 的端点读数、视觉投影与差值范围](../practice/chart-vlm/endpoints-v61.md)

### 训练干预与迁移

把颜色、初始化、投影、数据规模拆开，重新确认开发集增益是否能带到新图。

- [v13　换训练起点能否减少高频错答](../practice/chart-vlm/origin-v13.md)
- [图表 LoRA v19 至 v22 · 开发主问题全对后还差什么](../practice/chart-vlm/transfer-v21.md)
- [图表 LoRA v28，换色能解释求差退步吗？](../practice/chart-vlm/palette-v28.md)
- [图表 LoRA v36，分开调整注意力投影能否保住求差？](../practice/chart-vlm/balance-v36.md)
- [图表 LoRA v37，开发满分后，换一张图还能读对吗？](../practice/chart-vlm/splice-v37.md)
- [图表 LoRA v40，视觉微调能把读数改善带到新图吗？](../practice/chart-vlm/vision-v40.md)
- [换色后仍然答错，问题出在哪一步](../practice/chart-vlm/mid-v50.md)
- [图表 LoRA 联合训练与回归验收](../practice/chart-vlm/sprint-v52.md)

### 诊断专题

这些分析复用部分题目，不按报告数量累加样本数。

- [给相邻读数增加一项训练损失](../practice/chart-vlm/adjacent-training.md)
- [点位移动时的数字分差与局部标注对照](../practice/chart-vlm/digit-study.md)
- [单位移实验的视觉定位与输入尺寸复核](../practice/chart-vlm/encoder-study.md)
- [联合读数与差值的复核方法](../practice/chart-vlm/joint-study.md)
- [交换训练图后，读数改善跟着哪一张图](../practice/chart-vlm/mirror-study.md)
- [无标注图的读数分布对照](../practice/chart-vlm/offset-study.md)
- [用四组差值分布复查开发门槛](../practice/chart-vlm/short-contrast-study.md)
- [32 道图表读数题能否学会](../practice/chart-vlm/small-fit-study.md)
- [开发候选的缩放、冻结与复算](../practice/chart-vlm/strength-study.md)

## 英语客服意图路由

[工程总文档](../practice/intent-routing/engineering.md) · [实验索引](../practice/intent-routing/engineering.md#实验索引)

- [难负例补训与独立确认](../practice/intent-routing/model-card-rejection-v2.md)
- [首版模型卡与拒识退化](../practice/intent-routing/model-card-draft.md)

## 中文通知信息抽取

[工程总文档](../practice/sft-extraction/engineering.md) · [实验索引](../practice/sft-extraction/engineering.md#实验索引)

- [64 条通知的独立验收](../practice/sft-extraction/closeout-20261222.md)
- [原文、缺失值和字段边界](../practice/sft-extraction/annotation-rules-v1.md)
- [可复现性与中断恢复](../practice/sft-extraction/engineering-acceptance.md)
- [边界样例对照模型卡](../practice/sft-extraction/boundary-model-card.md)
- [最小训练模型卡](../practice/sft-extraction/model-card.md)

## 工业维修领域适配

[工程总文档](../practice/industrial-maintenance/engineering.md) · [实验索引](../practice/industrial-maintenance/engineering.md#实验索引)

- [工单权重与动作抽取验收](../practice/industrial-maintenance/work-order-release-report.md)
- [工单模型的用途与数据限制](../practice/industrial-maintenance/work-order-hf-model-card.md)
- [手册按版次验收](../practice/industrial-maintenance/stage-report.md)

## 售后政策检索问答

[工程总文档](../practice/rag-baseline/engineering.md) · [实验索引](../practice/rag-baseline/engineering.md#实验索引)

- [版本、引用与拒答验收](../practice/rag-baseline/closeout-20261222.md)
- [生成输入与评分协议](../practice/rag-baseline/generation-protocol.md)

## 本地推理服务压测

[工程总文档](../practice/local-inference/engineering.md) · [实验索引](../practice/local-inference/engineering.md#实验索引)

- [流式服务、容量与过载恢复验收](../practice/local-inference/stage-report.md)

## 跨项目记录

[阶段评估归档说明](../releases/hf-evaluation-archive/README.md) · [归档清单](../releases/hf-evaluation-archive/release.json) · [年度技术复盘](../annual/2026.md)
