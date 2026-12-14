# 后训练与偏好优化

SFT、DPO、PPO 与 GRPO、Rollout 和奖励评估器。当前记录以概念及合成验证为主，真实模型训练的完成状态需要实际产物支持。

## 中文图表理解与视觉语言模型微调

12 月 8 日完成开放基线及 LoRA 对照。首轮独立测试的答值由基座 43/48 退化为 39/48，候选权重未发布。基座加输出格式化在全新留出上通过 9/9 并发布代码与评测。[图表阶段报告](../practice/chart-vlm/stage-report.md)

12 月 9 日固定图表数据、布局和问题，只改数值标注。直接差值从 6/12 提升到 12/12，无标注单点读数 24/24。将两次单点结果做程序相减得到 12/12 数值正确。[配对诊断](../daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)

12 月 10 日实测刻度间点值。在 16 张无标签图上，程序差值严格正确 10/16，直接回答 5/16。非中点组程序正确的两题都存在两个读数同向等量偏差。[刻度间对照](../daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)

12 月 11 日完成阶段验收。Hugging Face 固定发布成功回读，48 条归档输出重放一致，GPU 抽查与本地 LoRA 已知错误均复现。[阶段复验](../daily/2026/12/2026-12-11-chart-vlm-closure.md) · [五天计划](../practice/chart-vlm/README.md#下一轮-lora-计划)

12 月 14 日首轮错例复测中，基座和原 LoRA 的 32 个单点读数均正确。v2 补强 96 步候选在独立留出集的无标注差值仍为 0/8，单点从 15/16 降至 10/16。当天冻结 v3 数据，两组在同一张图上分别练习目标点和其他点，每组完整遍历均为 2,128 个监督 token。待验证操作数监督能否改善差值并保住单点读数。[差值复盘](../daily/2026/12/2026-12-14-chart-vlm-difference-v2.md) · [数据与复现](../practice/chart-vlm/README.md#v3-数据冻结与复核)

## 客服意图路由微调

11 月 30 日启动 Qwen3-4B QLoRA，12 月 1 日完成 v2 独立确认和 Hugging Face 私有发布，共通过四项原定门槛。[意图路由项目](../practice/intent-routing/README.md)

## 工业设备维修工单与手册助手

12 月 2 日完成工单抽取的跨设备对照、首轮 QLoRA 和设备 E 独立验收。角色证据复核通过 8/10 项门槛，保留首轮试训参考，权重发布通过 2/4 项门槛。12 月 7 日完成手册问答验收及两个阶段的结项复跑。[工业适配项目](../practice/industrial-maintenance/README.md) · [结项报告](../practice/industrial-maintenance/stage-report.md)

12 月 8 日重新复核工单权重。真实外部告警记录补齐覆盖，动作边界改进后通过 4/4 发布门槛并发布已训练的 QLoRA。从固定提交下载后复跑 112 条完全一致。[工单权重发布报告](../practice/industrial-maintenance/work-order-release-report.md)

## 日期笔记

- 2026-12-14 [图表 LoRA 差值退化复盘与独立验收](../daily/2026/12/2026-12-14-chart-vlm-difference-v2.md)
- 2026-12-11 [中文图表理解阶段验收与发布复验](../daily/2026/12/2026-12-11-chart-vlm-closure.md)
- 2026-12-10 [刻度间读数与程序差值对照](../daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)
- 2026-12-09 [中文图表数值标注对照与差值诊断](../daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)
- 2026-12-08 [中文柱状图与折线图问答的本地基线](../daily/2026/12/2026-12-08-chart-vlm-baseline.md)
- 2026-12-08 [工业维修工单 QLoRA 验收与发布](../daily/2026/12/2026-12-08-industrial-work-order-weight-release.md)
- 2026-12-02 [工业设备维修工单：字段协议、设备切分与 Qwen3-4B 基线](../daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)
- 2026-12-01 [客服意图路由微调：一步 QLoRA 与独立进程重载](../daily/2026/12/2026-12-01-intent-routing-qlora-smoke-and-reload.md)
- 2026-11-30 [客服意图路由微调：冻结数据清单与 4-bit 基座](../daily/2026/11/2026-11-30-intent-routing-data-and-base.md)
- 2026-11-28 [客服意图路由微调：严格 JSON 逐条判分预检](../daily/2026/11/2026-11-28-intent-routing-judge-preflight.md)
- 2026-11-22 [DPO 实作：开发集与固定回归验收](../daily/2026/11/2026-11-22-dpo-fixed-regression.md)
- 2026-11-21 [DPO 实作：三步训练与 adapter 重载](../daily/2026/11/2026-11-21-dpo-short-training.md)
- 2026-11-20 [DPO 实作：核对四项对数概率与初始损失](../daily/2026/11/2026-11-20-dpo-loss-preflight.md)
- 2026-11-19 [DPO 实作：构造并校验第一批偏好对](../daily/2026/11/2026-11-19-dpo-preference-pair-preflight.md)
- 2026-11-18 [中文信息抽取微调：KV cache 对地点漏抽的影响范围](../daily/2026/11/2026-11-18-sft-venue-cache-scope.md)
- 2026-11-17 [中文信息抽取微调：白榆印制室漏抽的首个分歧](../daily/2026/11/2026-11-17-sft-venue-location-token-trace.md)
- 2026-11-16 [中文信息抽取微调：地点分句换序对照](../daily/2026/11/2026-11-16-sft-venue-clause-order.md)
- 2026-11-13 [中文信息抽取微调：未定时间措辞与地点漏抽](../daily/2026/11/2026-11-13-sft-venue-time-wording.md)
- 2026-11-12 [中文信息抽取微调：标题式通知的地点漏抽复验](../daily/2026/11/2026-11-12-sft-venue-title-confirmation.md)
- 2026-11-11 [中文信息抽取微调：未定时间与地点漏抽的跨来源确认](../daily/2026/11/2026-11-11-sft-venue-omission-confirmation.md)
- 2026-11-09 [中文信息抽取微调：地点漏抽与首个分歧 token](../daily/2026/11/2026-11-09-sft-venue-omission-diagnostic.md)
- 2026-11-06 [中文信息抽取微调：跨模板的时间与地点确认](../daily/2026/11/2026-11-06-sft-time-template-confirmation.md)
- 2026-11-05 [中文信息抽取微调：时间漏抽的同源诊断](../daily/2026/11/2026-11-05-sft-time-regression-diagnostic.md)
- 2026-11-04 [中文信息抽取微调：地点称谓的等步数训练对照](../daily/2026/11/2026-11-04-sft-venue-cue-comparison.md)
- 2026-11-03 [中文信息抽取微调：地点配对数据与边界诊断](../daily/2026/11/2026-11-03-sft-venue-pair-coverage.md)
- 2026-11-02 [中文信息抽取微调：训练预算对照与拟合回归](../daily/2026/11/2026-11-02-sft-optimization-budget-comparison.md)
- 2026-11-01 [中文信息抽取微调：训练样例拟合与逐token诊断](../daily/2026/11/2026-11-01-sft-training-fit-diagnostic.md)
- 2026-10-30 [中文信息抽取微调：修正数据的双组训练与逐题回归](../daily/2026/10/2026-10-30-sft-repair-training-comparison.md)
- 2026-10-29 [中文信息抽取微调：修正数据分组与训练前基线](../daily/2026/10/2026-10-29-sft-repair-data-and-frozen-baseline.md)
- 2026-10-28 [中文信息抽取微调：新表达上的缺失字段确认](../daily/2026/10/2026-10-28-sft-missing-field-confirmation.md)
- 2026-10-27 [中文信息抽取微调：字段遗漏的提示对照与阶段验收](../daily/2026/10/2026-10-27-sft-prompt-sensitivity-and-stage-review.md)
- 2026-10-26 [中文信息抽取微调：训练中断后的精确续训对照](../daily/2026/10/2026-10-26-sft-exact-training-resume.md)
- 2026-10-25 [中文信息抽取微调：地点遗漏的最小对照](../daily/2026/10/2026-10-25-sft-location-minimal-pairs.md)
- 2026-10-24 [中文信息抽取微调：冻结标注规则与开放审计](../daily/2026/10/2026-10-24-sft-annotation-rules-open-audit.md)
- 2026-10-23 [中文信息抽取微调：边界样例的固定预算对照](../daily/2026/10/2026-10-23-sft-boundary-data-comparison.md)
- 2026-10-22 [中文信息抽取微调：首个 LoRA 训练与 HF 同步](../daily/2026/10/2026-10-22-sft-extraction-contract-and-preflight.md)
- 2026-09-07 [Supervised Fine-Tuning：Chat Template、Assistant-only Loss、Packing 与 LoRA](../daily/2026/09/2026-09-07-supervised-fine-tuning-chat-template-lora.md)
- 2026-09-08 [Direct Preference Optimization：偏好对、Reference Model、DPO Loss 与长度偏差](../daily/2026/09/2026-09-08-direct-preference-optimization.md)
- 2026-09-09 [在线强化学习后训练：Rollout、Advantage、PPO 与 GRPO](../daily/2026/09/2026-09-09-online-rl-ppo-grpo.md)
- 2026-09-10 [RL Rollout 工程：权重同步、采样 Log Probability、异步队列与 Policy Staleness](../daily/2026/09/2026-09-10-rl-rollout-engineering.md)
- 2026-09-11 [可验证奖励与评估器工程：答案抽取、容差、失败分类与 Reward Hacking](../daily/2026/09/2026-09-11-verifiable-rewards-evaluator.md)
- 2026-09-14 [后训练链路复盘：SFT、DPO、PPO/GRPO 的统一实验协议与验收](../daily/2026/09/2026-09-14-post-training-end-to-end-review.md)

## 实践衔接

11月2日完成12/36步预算对照，新训练样例4/6→6/6、新dev8/12→11/12、旧回归42/45→44/45。随后固定三模型，对两个剩余来源做六条件交叉诊断，追加36生成，原候选8/12、12/36步均9/12；只换称谓为“地点”均恢复，只换“尚未确定”并非总有效，六份明确地点正对照全对。当天合计36更新、225生成、12目标前向，125项微调测试通过；HF共追加28份报告，权重不推广。待人工复核队列已建，下一项先审查组合覆盖与来源隔离。

11月1日完成新6条训练样例的只读拟合诊断：原候选/control/repair共18生成+18目标前向、0更新，整条为3/6、3/6、4/6，目标首选138/142、139/142、140/142；repair加权NLL0.027722仍未修复时间限定与明确地点两题。不能将dev失败全归于迁移，也未证明增加步数必然有效。110项微调测试通过，仅同步13份HF报告，权重/main不变；下一项先固定优化预算假设与停止条件，人工审查pending。

10月30日执行昨日双组协议：从相同候选adapter分别新建优化器，各12步、共24次更新及285次生成。基线8/12+40/45，control9/12+41/45，repair8/12+42/45；两组均50/57但收益不同，修正组新dev未超过控制组，不推广。初始化/共同前6步一致、基座冻结和重载验证通过，103项微调测试通过。仅追加16份HF诊断JSON，新权重留本地，main不变；下一项为新6条训练样例的只读拟合诊断，人工审查pending。

10月29日完成数据修正准备：6条新拟训练+12新dev，与6旧train/45历史回归分开；七类错分、重复、标签/采样错误拒绝。固定两组各12步计划，实际监督token为272/278，今天0步训练。57次GPU基线为新dev8/12、旧回归40/45，45条旧输出逐token复现。95项微调测试通过，仅同步9个HF报告，权重/main不变。下一项是新run双组训练执行与逐题回归，人工审查继续pending。

10月28日完成80次只读GPU确认：四种新表达×四种时间/地点提供状态，共16新题，另回放4题。候选原提示与追加规则均14/16，一修复一退化；规则修复地点遗漏但引入时间丢失，两提示均误把未定说明当地点。基座8/16降为4/16。86项微调测试通过，HF只追加11个报告，原提示/权重保留。下一项先整理训练数据修正与来源隔离方案，停止围绕同一开放题集继续调提示；人工复核pending。

10月27日完成120次只读GPU生成：旧12条审计+4组新时间配对8条，基座/固定候选分别比较原提示、键顺序与逐字段规则。候选合计17/20、19/20、20/20；调序修复地点却让另一题遗漏时间，规则在候选上有效而使基座出现格式退化。结果属于开放合成诊断，不自动推广提示/模型。[工程阶段验收](../practice/sft-extraction/engineering-acceptance.md) 已整理，78项微调测试通过。下一项是不同模板和缺失方向的新分组确认，独立人工复核保留pending。

用户已安排自2026年10月22日起，将当前学习主线转向大模型微调。先确认任务、候选模型与脱敏数据，核查训练环境，再用小规模 SFT 做模板与监督边界检查、一步训练、保存恢复和独立评估。已有 LoRA、QLoRA 笔记作为参考，不预先假定显存一定足够。

2026年10月22日完成 [中文信息抽取练习](../practice/sft-extraction/README.md) 的首次真实 GPU 六步 LoRA：`Qwen/Qwen3-0.6B`、3条合成 train + 3条可见 dev。独立训练环境、模板监督边界、基座冻结、本地保存加载均有证据，全部12项测试通过。训练 loss 降低但 dev 整条正确数从2/3降到1/3，adapter 不推广替代基座；这不是泛化准确率。

私有 HF 模型仓库 `YueranCao2001/qwen3-0.6b-zh-extraction-lora` 已创建并上传；commit `def6e17e1d38ae6d618c72dc55ddaaf961a4fb8f` 下载哈希及加载生成与本地一致。Hugging Face 凭据保留在本机，训练数据不随产物上传。

10月23日完成固定六步的数据替换对照：3条旧 train 重复两次 vs 旧3条+新增3条边界样例，各从相同基座和初始 adapter 开始。9条可见合成诊断题的整条匹配为基座5/9、对照3/9、候选9/9，旧3题错误已修复。该题集针对已知失败设计且模板有重叠，不能当作泛化准确率；监督 token 预算和样例曝光/顺序并未匹配。

候选已同步至私有 HF 分支 `boundary-v2-20261023`，commit `e3b24d1115c21cf69feaa5e6e9cf85a98f502c84` 的下载哈希及加载生成通过验证，`main` 保持昨天版本。23项本地测试通过。下一项是标注边界规则和独立人工审查评估，而不是直接推广候选。精确续训和基础能力保留评估仍待完成。

真实模型的模板检查、一步训练、保存恢复与独立评估，不因合成数值测试通过而自动完成。转向训练后先落实 [小模型实验设计](../daily/2026/09/2026-09-15-small-model-experiment-design.md) 中的待办，再扩大算法范围。

10月24日冻结单活动标注规则，对相同基座/候选执行52次只读 GPU 生成，0步训练。旧9题仍为5/9 vs 9/9；新12条开放审计为6/12 vs 11/12，但候选将明确地点“潮汐教室”遗漏为 null。5条基础探针严格通过为2/5 vs 3/5，需区分内容错误与格式问题，不作为综合能力验收。独立人工审查仍为 pending；34项本地测试通过。

审计文件已同步到原 HF 实验分支的 evaluations 子目录（commit `4890a0afc0d0eb3f9561d34f7220e5b0ffeaf6ad`），模型权重和 main 不变。下一项围绕新地点遗漏做最小对照，继续保留人工复核和精确续训待办。

10月25日完成一个来源组上的六种固定最小对照，共12次 GPU 生成、0步训练。候选原题遗漏被重现；补入明确时间或将“场地设在”改为“地点是”后地点恢复，仅改变时间缺失措辞、分句顺序或缩短开头仍遗漏。不是通用修复或内部机制证明。42项本地测试通过，仅同步 HF 诊断文档（commit `5f582e5a3da1d7a86c4116bb0512b9613f0d2ead`），权重/main 不变。

地点问题暂存为已定位、待审和未通用修复；下一工程项是 optimizer-step 边界的精确续训对照，独立人工审查和更广泛质量评估继续保留。

10月26日完成同机单GPU的四进程精确续训对照：连续4步 vs 前缀2步+完整恢复2步，LoRA dropout=0.1、确定性 math SDPA；loss/梯度/样本/LR记录、adapter、optimizer、scheduler、RNG和步数逐项一致，adapter最大差0。仅重置优化器历史的负对照从更新后分离，最终 adapter 最大差约0.000340273。实际共10个优化器步骤，不是质量提升实验。

50项本地测试通过，仅将12个工程 JSON 同步到 HF engineering 目录（commit `12484003bb33219209a7520022ba85aea5923bf5`），原模型和 main 不变。下一工程项为恢复前身份校验及拒绝不匹配状态；多worker/分布式/任意microstep恢复仍未验证，人工审查与质量待办保留。

10月26日按用户要求扩展同一篇笔记：新增 guarded 恢复入口，绑定基座实际文件、数据/顺序/token、tokenizer/模板、训练协议与环境。8类文件副本或元数据故障注入全部在 checkpoint 反序列化前被拒绝，合法路径再跑2步仍与连续参考完全一致。扩展前缀+恢复共4次更新，负例0更新；59项本地测试通过。只同步18个工程 JSON（commit `b28bcea7e7737451f916f1b9414a2304ae29f0d2`），权重/main不变。该入口防误配，不是签名验证；原子写入、并发文件变化及正式格式整合仍未完成。

同日再次扩展单文件容器：4种预定写入场景通过（替换前退出保留旧字节，替换后/正常提交读取新完整文件），5类损坏/身份问题均在反序列化前拒绝；容器恢复2步仍精确一致。69项本地测试通过，仅同步9个工程 JSON（commit `ddf7b3f5fda9d0c4dea516e4b8735bc3ba832f4e`），原权重/main不变。此为单写入者受控进程退出，不证明真实断电持久性或并发安全；工程范围需阶段复盘，质量待办继续保留。

[评估与实验方法](evaluation-experiments.md) 提供这条实践链路的设计与验收入口。

11月18日结束本阶段地点漏抽诊断。单条精度对照中，FP32 无缓存恢复了 BF16 无缓存遗漏的场地。固定开放回归中原提示为3/11，追加规则为5/11，六条共同失败已保留。下一阶段转入 DPO 偏好数据实作。[收尾笔记](../daily/2026/11/2026-11-18-sft-venue-cache-scope.md)

[返回主题索引](README.md)
