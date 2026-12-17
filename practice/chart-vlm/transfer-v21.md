# 图表 LoRA v19 至 v22 · 开发主问题全对后还差什么

**最好的开发结果来自 v21，七项全部通过，24 道主问题全部正确。新数列迁移只通过单点读数一项。** 在同一批新图上，将后 14 层 LoRA 增量减半，比缩放前多对 6 道直接差值题，仍比底模少对 3 道。未进入独立验收，保留本地权重，项目继续。

| 实验 | 预先指定的候选 | 开发七项 | 结构、最大项保护 | 新图迁移 |
| --- | --- | ---: | --- | --- |
| [v19](#v19-只改变第二次显示的位置) | 第二次看下移图 | 5/7 | 两项均未通过 | 未开启 |
| [v20](#v20-把差值均匀铺开) | 第二遍加标注 | 7/7 | 通过 | 1/3 |
| [v21](#v21-分层削弱-lora-更新) | 后 14 层增量减半 | 7/7 | 通过 | 1/3 |
| [v22](#v22-去掉后半层的增量会怎样) | 后 14 层增量归零 | 5/7 | 通过 | 未开启 |

[当日笔记](../../daily/2026/12/2026-12-17-chart-vlm-transfer.md) · [逐题对照图](results/2026-12-17/layer-v21/scores/answers.svg) · [归档复算](#用归档复算) · [项目入口](README.md)

## 这次要解决什么

在 [v18](point-v18.md) 的 48 张无标注图中，整图下移 8 像素，单点组有 28 次改变读数。接下来依次检查三个问题。

1. 固定训练内容和次数，只换第二次显示的位置，能不能让模型在两个位置都读准？
2. 从历史上更接近独立验收的权重出发，第二遍给出数值标注，能不能保住直接求差？
3. 如果读数上升、差值下降，削弱部分语言层的 LoRA 更新，能否让两者同时通过？

**评测口径。** 所有回答均为本机 RTX 5070 上的真实模型生成，题图由脚本合成。Qwen3-VL-2B-Instruct，快照 `89644892e4d85e24eaac8bacfd4f463576704203`，BF16、SDPA、PEFT 0.17.1。推理始终使用[原运行器](run_baseline.py)和[原格式化器](format_chart_output.py)，每次输入一图一问。两次端点追问独立生成，不向求差请求提供读数，不用外部减法替换直接答案。

所有开发筛选都沿用[七项判定](difference-protocol-v2.json)和[两项保护](score_response_v4.py)。每轮只允许预先指定的候选晋级。训练来源的新数列用于检查迁移，三项均须达到同批底模水平。再往后依次要求开发重载 48 条一致、三批回归、另一批独立验收和私有仓库回读。已看过结果的题只用于诊断和回归。

## v19 只改变第二次显示的位置

[实验方案](layout-plan-v19.json) · [构造和训练](train_layout_v19.py) · [训练输入](results/2026-12-17/layout-v19/data/audit.json) · [开发判定](results/2026-12-17/layout-v19/scores/dev.json) · [新图诊断](results/2026-12-17/layout-v19/scores/probe.json)

两组从同一份 v8 local 权重开始，重置 AdamW，种子 608，学习率 `4e-6`，批大小 1。复用 v18 的 64 张训练图。24 组变化场景中，12 组直接求差，12 组读移动点。各任务内部柱图 8 组、折线图 4 组，高低点各移动 6 组，高点的四种排名各出现 3 组。另外加入相同的 8 道固定读数和 8 道最大项。

每张图问两次。根据训练器的洗牌顺序，预先确定哪次先看到原图。重复组两次都看原图，平移组第二次看整体下移 8 像素的图。64 张变换图都能反向还原原始 RGB。训练后核对了 128 次更新的题号、顺序、问题、目标及每步监督长度，两组各监督 2,312 个词元。

两组都停在开发 5/7。相对 v8，追问答值从 15/24 升至 17/24，来自同一组数列的两个配色。无标注差值仍为 4/6，全部差值 10/12。12-a/b 只输出“亲子餐”，结构合规降为 22/24，最大项 2/4。模型输出的名称本身正确，缺少规定的 JSON 结构。新图仅用于解释。

### 平移后不改答也可能一直错

另取 16 组新场景。原图与改动 1 个单位的图各问一次读数和一次差值，原位和整图下移各跑一次。高点上移或低点下移，柱图和折线图各半，四种高点排名均有覆盖。单点改动在 4 组图中移动 1 像素，另外 12 组移动 2 像素。32 个目标数对和全部 224 个不同共现数对均未在历史清单中出现。每份权重独立回答 128 次。

| 原始严格正确 | 重复组 | 平移组 |
| --- | ---: | ---: |
| 原位读数 | 18/32 | 17/32 |
| 下移后读数 | 13/32 | 12/32 |
| **同一张图两个位置都读对** | **11/32** | **10/32** |
| 两个位置给出同一个错数 | 7/32 | 9/32 |
| 改动 1 个单位前后、两个位置都读对 | 3/16 | 3/16 |
| 原位直接差值 | 5/32 | 5/32 |
| 下移后直接差值 | 4/32 | 4/32 |
| 同一张图两个位置都答对差值 | 1/32 | 1/32 |
| 同一张图两个位置的读数和差值都正确 | 0/32 | 0/32 |

主诊断保留 10 张，新增 0 张，丢失 1 张，另 21 张两组都没有过关。丢失的是场景 06 原始数据。问“花港有多少人”，正确值为 87。原位都答对，整图下移后重复组仍答 87，平移组改答 86。

**一个异常值足以改变误差结论。** 下移后的差值平均绝对误差从 4.66 降到 2.47。场景 04 原图中锦缎 140 份、绒布 123 份，真差值 17。两组在原位都答 14，下移后分别答 100 和 24。这一题减少了 76 个单位的绝对误差，全组总误差只减少了 70。仅作敏感性分析，若两组同时拿掉该题，其余 31 题的平均误差从 66/31 增到 72/31。正式结果保留全部题。

[像素核对](results/2026-12-17/layout-v19/probe/data/pixels.json) · [逐题结果](results/2026-12-17/layout-v19/scores/probe.jsonl) · [开发原始记录](results/2026-12-17/layout-v19/scores/dev.jsonl)

## v20 把差值均匀铺开

[预登记](pair-plan-v20.json) · [训练集构造](build_pair_v20.py) · [顺序校验](train_pair_v20.py) · [开发结果](results/2026-12-17/pair-v20/scores/dev.json) · [迁移验收](results/2026-12-17/pair-v20/scores/transfer.json)

起点改用 [v4 read](response-v4.md)，它曾在独立题上通过原 9 项和附加 6 项。v19 和 v20 同时改变了起点和训练分布，不能把两轮之差归因于单个因素。

- 32 个新数列，每个差值 1 至 32 只出现一次。每连续四个差值中，柱图和折线图分别覆盖刻度 10、20。五个点的十种排名组合都出现过，20 组跨过至少一个中间排名。目标数对避开此前 6,304 个共现数对。类别沿用六个训练来源。
- 重新初始化 AdamW，种子 608，学习率 `2e-6`。两组前 32 步按同序看无标注图，监督完整多行 JSON。逐步核对损失、梯度范数和监督长度，前 32 步记录完全一致。后 32 步重复组仍看无标注图，候选组换成每个点都标数的同图，各组共监督 1,134 个词元。
- 两组在原开发题上均通过 7/7 和两项保护。两组各 48 条原文都与训练前相同。这能确认原开发成绩保住了，无法证明新增步骤有效。

### 迁移先按题型验收

原计划按已用模板整体平移三个目标数。场景 07 和 08 找不到同时满足排重、排名、刻度约束的平移解。首次构造在渲染前中止，未产生模型答案。先[修正生成器](transfer_pair_v20.py)，再冻结新题。保持两端间距，交换高到中、中到低两段距离。07 的 7 和 5 对调，08 的 7 和 9 对调。每个场景的三个差值集合完全保留。

16 组新数列，每组对应有标注和无标注两张图，每张图各做三道直接差值、三道读数。48 个目标数对避开历史上已问的 1,299 对，且都没有在本次权重的训练图上共同出现。其中 12 对曾在其他旧图上共现，清单已列入[数据核验记录](results/2026-12-17/pair-v20/transfer/data/audit.json)。题目模板沿用历史版本，不能视为独立发布验收。

| 按原格式化器判定 | 底模 | v20 配对组 | 错转对 | 对转错 | 通过 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无标注差值 | 9/48 | 5/48 | 3 | 7 | 否 |
| 全标注差值 | 35/48 | 31/48 | 2 | 6 | 否 |
| 单点读数 | 56/96 | 68/96 | 13 | 1 | 是 |

合并起来，正确数从 100/192 增至 104/192。只看总分会给出错误的准入决定。两类直接差值各少对 4 题，迁移 **1/3**，不得进入后续回归。

### 与训练前逐题对比

追加 v4 read 在同一套迁移图上的 192 次生成。既有 v20 判定不变。底模用于验收，训练前同一起点用于归因。

| 任务 | 底模 | 训练前 v4 read | 训练后 v20 | 补练净变化 |
| --- | ---: | ---: | ---: | ---: |
| 无标注读数 | 8/48 | 18/48 | 20/48 | +2 |
| 全标注读数 | 48/48 | 48/48 | 48/48 | 0 |
| 无标注差值 | 9/48 | 5/48 | 5/48 | 0 |
| 全标注差值 | 35/48 | 30/48 | 31/48 | +1 |

补练保留了起点已答对的题。新增的全标注正确题只有场景 01 的高中点之差。分别读取 13 和 11，训练前后都正确。直接求差从 4 改为 2。对应的无标注版本，两个权重都能分别读对 13 和 11，直接答案却都为 4。这个比较覆盖从初始权重到补练后的全部变化，不能单独估计第二遍加标注的作用，重复组只跑了开发集。

[逐题对照图](results/2026-12-17/pair-v20/scores/answers.svg) · [起点归因](results/2026-12-17/pair-v20/scores/attribution.json) · [按图片关联高低点](results/2026-12-17/pair-v20/scores/attribution.jsonl)

## v21 分层削弱 LoRA 更新

[预登记](layer-plan-v21.json) · [矩阵核验](layer_v21.py) · [开发明细](results/2026-12-17/layer-v21/scores/dev.jsonl) · [新题构造](transfer_layer_v21.py)

在 v20 配对组权重上做两份独立拷贝。LoRA 秩为 8，alpha 为 16。对每层自注意力的 Q、K、V、O 四个投影，更新量为 `(alpha / r) × B × A`。保持 A、秩、alpha 和底模不变，把所选层的 B 乘 0.5，即可把这部分更新量减半。每份拷贝只改 56 个 B 矩阵，均在 CPU 上以 float32 写出并重新读取，逐个检查乘回 2 后与原值完全相同，其余 168 个张量不变。本轮不做梯度更新。

| 开发项 | v20 起点 | 前 14 层减半 | 后 14 层减半 | 要求 |
| --- | ---: | ---: | ---: | ---: |
| 无标注差值严格正确 | 5/6 | 5/6 | 6/6 | ≥5 |
| 全部差值严格正确 | 11/12 | 11/12 | 12/12 | ≥11 |
| 读数严格正确 | 7/8 | 7/8 | 8/8 | ≥6 |
| 读数答值正确 | 7/8 | 7/8 | 8/8 | ≥6 |
| 主问题数值单位 | 20/20 | 20/20 | 20/20 | 20 |
| 追问答值正确 | 18/24 | 18/24 | 16/24 | ≥16 |
| 追问单位正确 | 24/24 | 24/24 | 24/24 | 24 |
| 原始结构保护 | 24/24 | 24/24 | 24/24 | ≥23 |
| 格式对齐后最大项保护 | 4/4 | 4/4 | 4/4 | 4 |
| 原始主问题严格正确 | 22/24 | 22/24 | **24/24** | 描述项 |

唯一候选为后 14 层减半。01-a 从 9 个改为 10 个，07-b 从 28 人改为 30 人。代价是 03-a/b 的高点追问从 64 件退到 65 件，两个配色其实是同一数列。24 道主问题全对仍有 8 条追问错误。开发集已被多次用于方案比较，不能从这个成绩估计新图准确率。

### 迁移差几道题

新面板排除此前 1,347 个已问数对，包括 v20 的 48 对。生成时保持图形、排名及每段差值相对刻度的大小关系，优先保留原差值。受排重限制，与原始三点模板相比，场景 06 至 08 共六段差值各变化 1 个单位。96 道差值仍有 76 道小于一格。与本次模型训练图共现的目标数对为零，15 对在其他历史图中共同出现过。两批迁移面板数值不同，以下只在同一批题内比较。

| 任务 | 底模 | 后半层减半 | 错转对 | 对转错 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无标注差值 | 7/48 | 6/48 | 3 | 4 | −1 |
| 全标注差值 | 33/48 | 31/48 | 3 | 5 | −2 |
| 单点读数 | 57/96 | 63/96 | 6 | 0 | +6 |

![v21 每个场景的真值、底模和候选答案](results/2026-12-17/layer-v21/scores/answers.svg)

**场景 11 足以改变验收判断。** 对 16 个场景分别统计两种标注下的六次直接求差。候选在四组多答对、四组少答对，另八组持平。场景 11 从 4/6 退到 1/6，恰好等于全部差值净少的三道。两种标注版本共享同一数列，按题数统计不能代替按场景复查。

| 场景 11 的标注图 | 真值 | 底模 | v21 |
| --- | ---: | ---: | ---: |
| 七点、十五点、十三点分开问 | 97、81、71 | 97、81、71 | 97、81、71 |
| 七点比十三点多多少件 | 26 | 26 | 16 |
| 七点比十五点多多少件 | 16 | 16 | 16 |
| 十五点比十三点多多少件 | 10 | 10 | 4 |

单点能读出三个数，但三个直接答案彼此不一致。16 加 4 不等于 16。这能证明输出之间存在矛盾，不能证明模型在求差时实际使用过独立追问里的数值。无标注版本还把第三道差值从正确的 10 改成 8。所有错题均保留，未用标注图去修正无标注图，也未做答案拼接。

[新数列与排重](results/2026-12-17/layer-v21/transfer/data/audit.json) · [分项得失](results/2026-12-17/layer-v21/scores/transfer.json) · [逐题记录](results/2026-12-17/layer-v21/scores/transfer.jsonl)

### 同题复测把缩放和换题分开

在 v21 迁移判定结束后，另把 v20 配对权重放到这批图上。题目、渲染、解码和格式化完全相同。两份权重仅相差后 14 层的 B 矩阵倍率。

| v21 同一批题 | 缩放前 | 缩放后 | 新增正确 | 丢失正确 |
| --- | ---: | ---: | ---: | ---: |
| 无标注差值 | 4/48 | 6/48 | 2 | 0 |
| 全标注差值 | 27/48 | 31/48 | 4 | 0 |
| 无标注读数 | 19/48 | 15/48 | 1 | 5 |
| 全标注读数 | 48/48 | 48/48 | 0 | 0 |

相对于起点，直接求差从 31/96 提至 37/96，六道新增正确、没有丢题。相对于同批底模 40/96，仍少三道。读数相对起点少四道，相对底模多六道。这两个比较分别回答改动有没有用、改完能不能通过验收。补测只用于解释，不能替换正式基准。

[缩放前 192 条生成](results/2026-12-17/layer-v21/post/parent/predictions.jsonl) · [归因汇总](results/2026-12-17/layer-v21/scores/attribution.json) · [逐题端点与差值](results/2026-12-17/layer-v21/scores/attribution.jsonl)

## v22 去掉后半层的增量会怎样

从同一份 v20 配对权重重新出发，把第 14 至 27 层的 56 个 LoRA B 矩阵置零。底模的全部 28 层继续工作。重新载入后，逐个核验 56 个矩阵为零，其余 168 个张量与起点一致。不再插入其他倍率试验。

| 后 14 层增量保留比例 | 主问题原始正确 | 无标注差值 | 全部差值 | 追问答值 | 开发 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100%（v20） | 22/24 | 5/6 | 11/12 | 18/24 | 7/7 |
| 50%（v21） | 24/24 | 6/6 | 12/12 | 16/24 | 7/7 |
| 0%（v22） | 22/24 | 4/6 | 10/12 | 16/24 | 5/7 |

v22 的格式保护和最大项仍为 24/24、4/4。失败来自 05-a/b，两道题的真值都是 101 减 92，模型都把 9 答成 10。两道题只换配色，对应一组数列。只看主问题得分，起点和终点都是 22/24，错的却是不同题。此次没有继续生成迁移题。

[端点预登记](depth-plan-v22.json) · [矩阵处理](depth_v22.py) · [矩阵核对](results/2026-12-17/depth-v22/receipt.json) · [开发验收](results/2026-12-17/depth-v22/scores/dev.json) · [逐题变化](results/2026-12-17/depth-v22/scores/dev.jsonl)

## 范围和下一次验证

| 轮次 | 更新步数 | 开发生成 | 训练外诊断或迁移 | 同题起点复测 | 总生成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v19 | 256 | 96 | 256 | 0 | 352 |
| v20 | 128 | 96 | 384 | 192 | 672 |
| v21 | 0 | 96 | 384 | 192 | 672 |
| v22 | 0 | 48 | 0 | 0 | 48 |
| 合计 | 384 | 336 | 1,024 | 384 | **1,744** |

迁移分母有大量共享图形和问句。每批只含 16 组数列，且生成时允许沿用题型和历史差值，不能视为随机抽取的真实业务图。开发上最好的权重还没有通过新图检查，不能发布模型。已有的基座格式化方案与本次 LoRA 的结论分开维护。

下一轮优先处理**两个点读对后，直接求差仍错**的问题。用新训练数列构造三点图，让同一图的三个差值都参与训练。对照组用相同步数和相同差值分布，但每道题来自不同图片。训练前固定验收条件和候选。比较新图上三道题的联合正确数、两点都读对却求差失败的数量，以及原三项迁移门槛。禁止把两个独立读数相减当作模型回答。

## 用归档复算

在仓库根目录使用 Python 3.12 和 PowerShell。下面 11 个入口只需标准库，核对训练日志、比对模型与样本指纹、重算成绩和逐题图。归档不包含模型权重和 PNG，不能仅凭它对模型再次前向推理。分层矩阵的数值检查在本地生成权重时执行，离线复算核对对应回执。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-17"
foreach ($item in @(
    'train_layout_v19 layout-v19',
    'probe_layout_v19 layout-v19',
    'train_pair_v20 pair-v20',
    'transfer_pair_v20 pair-v20 score',
    'audit_pair_v20 pair-v20',
    'plot_transfer_v21 pair-v20',
    'layer_v21 layer-v21',
    'transfer_layer_v21 layer-v21 score',
    'audit_pair_v20 layer-v21',
    'plot_transfer_v21 layer-v21',
    'depth_v22 depth-v22'
)) {
    $name, $folder, $mode = $item.Split(' ')
    $opts = @('--root', "$arc/$folder", '--replay')
    if ($mode) { $opts += "--$mode" }
    python -B -S "$project/$name.py" @opts
    if ($LASTEXITCODE) {throw $name}
}
```

项目测试在渲染解释器上执行 `python -B -m unittest discover -s practice/chart-vlm -p 'test*.py'`，510 项中 506 项通过、4 项跳过。补充指定已渲染的 v3 训练与评测数据，并在模型解释器下执行依赖 PyTorch 的两组测试，相关 15 项全部通过，含已跑过的项目。自动化检查和模型验收分开记录。

## 本机训练和生成记录

沿用 [v18 的原环境](point-v18.md#在原环境重跑)，需要原 `$v18` 训练图片、`$lg8`、`$dev`、`$read4`（v4 的 `response-v4/reads`）、`$font`、`$snapshot` 和两套解释器。以下为本次实际调用的顺序化记录。部分独立推理实测时并行。使用新的工作目录，保留每一轮的实际输出。

**复现限制。** v21 和 v22 分别锁定上轮迁移汇总的 SHA-256。耗时也会进入原始推理记录，重新推理会产生新指纹。因此复看本次结果使用上面的归档复算。若另开重训，在独立实验目录用新指纹重新登记后续方案，并先检查上一轮资格，不能直接沿用旧记录。这次只执行各轮实际获准的阶段。

<details>
<summary>展开 PowerShell 记录</summary>

```powershell
$project = 'practice/chart-vlm'
$v19 = "$work/layout-v19-run"
$v20 = "$work/pair-v20"
$v21 = "$work/layer-v21"
$v22 = "$work/depth-v22"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous=$env:PYTHONPATH
try {
    & $renderPython -B "$project/train_layout_v19.py" --root $v19 --source "$v18/data"
    if ($LASTEXITCODE) {throw 'v19 images'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/probe_layout_v19.py" --root $v19 --font $font
    if ($LASTEXITCODE) {throw 'probe'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('shift','repeat')) {
        & $modelPython -B "$project/train_layout_v19.py" --root $v19 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v19/dev/$arm" --adapter "$v19/train/$arm/adapter"
        if ($LASTEXITCODE) {throw 'development'}
    }
    python -B -S "$project/train_layout_v19.py" --root $v19
    if ($LASTEXITCODE) {throw 'screen'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('shift','repeat')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v19/probe/data/manifest.jsonl" --output "$v19/probe/$arm" --adapter "$v19/train/$arm/adapter"
        if ($LASTEXITCODE) {throw 'new scenes'}
    }
    python -B -S "$project/probe_layout_v19.py" --root $v19 --score
    if ($LASTEXITCODE) {throw 'paired score'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_pair_v20.py" --root $v20 --v19 $v19 --font $font
    if ($LASTEXITCODE) {throw 'v20 images'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('pair','repeat')) {
        & $modelPython -B "$project/train_pair_v20.py" --root $v20 --arm $arm --parent "$read4/train/read/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v20/dev/$arm" --adapter "$v20/train/$arm/adapter"
        if ($LASTEXITCODE) {throw 'development'}
    }
    python -B -S "$project/train_pair_v20.py" --root $v20
    if ($LASTEXITCODE) {throw 'screen'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/transfer_pair_v20.py" --root $v20 --font $font
    if ($LASTEXITCODE) {throw 'transfer freeze'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v20/transfer/data/combined.jsonl" --output "$v20/transfer/base"
    if ($LASTEXITCODE) {throw 'base answers'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v20/transfer/data/combined.jsonl" --output "$v20/transfer/pair" --adapter "$v20/train/pair/adapter"
    if ($LASTEXITCODE) {throw 'pair answers'}
    python -B -S "$project/transfer_pair_v20.py" --root $v20 --score
    if ($LASTEXITCODE) {throw 'transfer score'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v20/transfer/data/combined.jsonl" --output "$v20/post/parent" --adapter "$read4/train/read/adapter"
    if ($LASTEXITCODE) {throw 'pair answers'}
    python -B -S "$project/audit_pair_v20.py" --root $v20
    if ($LASTEXITCODE) {throw 'parent score'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/layer_v21.py" --root $v21 --prepare
    if ($LASTEXITCODE) {throw 'layer checks'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('late','early')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v21/dev/$arm" --adapter "$v21/variants/$arm/adapter"
        if ($LASTEXITCODE) {throw 'layer output'}
    }
    python -B -S "$project/layer_v21.py" --root $v21
    if ($LASTEXITCODE) {throw 'layer score'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/transfer_layer_v21.py" --root $v21 --font $font
    if ($LASTEXITCODE) {throw 'transfer freeze'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v21/transfer/data/combined.jsonl" --output "$v21/transfer/base"
    if ($LASTEXITCODE) {throw 'base answers'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v21/transfer/data/combined.jsonl" --output "$v21/transfer/late" --adapter "$v21/variants/late/adapter"
    if ($LASTEXITCODE) {throw 'pair answers'}
    python -B -S "$project/transfer_layer_v21.py" --root $v21 --score
    if ($LASTEXITCODE) {throw 'transfer score'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v21/transfer/data/combined.jsonl" --output "$v21/post/parent" --adapter "$v20/train/pair/adapter"
    if ($LASTEXITCODE) {throw 'pair answers'}
    python -B -S "$project/audit_pair_v20.py" --root $v21
    if ($LASTEXITCODE) {throw 'parent score'}
    $env:PYTHONPATH=$visionDeps
    & $modelPython -B "$project/depth_v22.py" --root $v22 --prepare
    if ($LASTEXITCODE) {throw 'zero check'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v22/dev/front" --adapter "$v22/adapter"
    if ($LASTEXITCODE) {throw 'v22 output'}
    python -B -S "$project/depth_v22.py" --root $v22
    if ($LASTEXITCODE) {throw 'v22 score'}
    python -B -S "$project/plot_transfer_v21.py" --root $v20
    if ($LASTEXITCODE) {throw 'plot v20'}
    python -B -S "$project/plot_transfer_v21.py" --root $v21
    if ($LASTEXITCODE) {throw 'plot v21'}
} finally {
    $env:PYTHONPATH=$previous
}
```

</details>
