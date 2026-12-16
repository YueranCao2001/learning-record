# v14 图表 LoRA：多练差 9 能否同时保住差 10

**开发验收 5/7。两张换色图的低点都从 90 修正到了 92，高点仍把 101 读成 100，直接求差仍答 10。** 与对照组相比，候选组的 24 道主问题输出逐字相同。两组还在最大项上各丢掉两道原本正确的题。本轮止于开发，未启用新的迁移集、回归或独立验收。

[冻结方案](ratio-plan-v14.json) · [训练清单审核](results/2026-12-16/ratio-v14/data/audit.json) · [开发判定](results/2026-12-16/ratio-v14/scores/dev.json) · [同图换问](results/2026-12-16/ratio-v14/scores/probe.json) · [交换低点](results/2026-12-16/ratio-v14/scores/sensitivity.json) · [已见数列](results/2026-12-16/ratio-v14/scores/seen.json)

## 从同一个起点分两路训练

[v13 的首位数字检查](origin-v13.md)发现，v8 起点在开发集的两张换色图上偏向先生成 `1`。原训练的 152 道求差题中，答案 9 出现 4 次，答案 10 出现 22 次。要检验补上差 9 的例子能否纠正直接答案，两组均从原始 [v8 local 第 200 步](results/2026-12-16/local-gaps-v8/train/local/train-receipt.json)继续。只允许事前指定的 `balanced` 进入下一关。

| 训练内容 | [control 清单](results/2026-12-16/ratio-v14/data/control.jsonl) | [balanced 清单](results/2026-12-16/ratio-v14/data/balanced.jsonl) |
| --- | ---: | ---: |
| 16 张图中的目标差值 | 全部为 10 | 全部为 9 |
| 8 张共用差值图 | 4 道 9、4 道 10 | 相同 |
| 16 道单点、8 道最大项 | 固定 | 相同 |
| 本轮答案 9 与 10 的次数 | 4 与 20 | 20 与 4 |
| 连同原始训练的出现次数 | 8 与 42 | 24 与 26 |
| 监督 token 合计 | 851 | 835 |

`balanced` 指两段训练累计出现次数接近。两段之间重置了 AdamW，不能把次数相加当成相同的梯度权重。切换了问题所指的低点，正确答案随之缩短一个数字。目标位置、问题与图片的搭配和答案长度会一起变化，不能把所有差异都归给答案出现次数。

- **输入。** 48 张新合成图均不标数值，柱状图与折线图各 24 张。求差图每格 20，跨 100 的两道 9 和两道 10 在两组里都出现，例如 102−93 和 103−93。16 张切换图按相邻两张为一组反转低点位置，使两组问句及其频数相同。两遍独立渲染核对原图 SHA-256。
- **隔离。** [生成器](build_ratio_v14.py)从 62 份历史清单还原 955 组历史目标数对。把有完整序列的图中任意两点也纳入，合计 4,353 组。新旧输入无重复整列或图像，新图任意两点避开旧目标。包含两种问法在内的 40 个新目标均不在上述 4,353 组中。早期清单未记录的点无法反查。
- **训练。** 本机 RTX 5070，Qwen3-VL-2B-Instruct，BF16、SDPA，语言侧自注意力的 Q/K/V/O 投影，LoRA 秩 8、缩放参数 16，可训练参数 3,211,264。每组 batch 1、48 步，种子 608，学习率 0.000012，完整多行 JSON 和 EOS 参与损失。核对了父权重、加载后参数、每一步的图片顺序和目标长度。监督差额只出现在 16 个改问位置。[对照收据](results/2026-12-16/ratio-v14/train/control/train-receipt.json) · [候选收据](results/2026-12-16/ratio-v14/train/balanced/train-receipt.json)

## 开发分数为什么停在五项

| 模型 | 无标注差值 /6 | 全部差值 /12 | 单点 /8 | 操作数答值 /24 | 原始结构 /24 | 最大项 /4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 底模 | 4 | 10 | 6 | 16 | 4 | 4 |
| v8 local | 4 | 10 | 7 | 15 | 24 | 4 |
| control | 4 | 10 | 7 | 16 | 22 | 2 |
| balanced | 4 | 10 | 7 | 18 | 22 | 2 |

仍然执行 [v3 七项及后续保护条件](score_response_v4.py)。无标注差值至少 5/6、全部差值至少 11/12，本轮两项都差一道。单点严格正确与答值均为 7/8，数字题单位 20/20，操作数答值 18/24、单位 24/24，这五项通过。另需原始结构至少 23/24、最大项至少保住底模 4/4，两项都未达到。表中只有原始结构列直接按未整理的字符串检查，其他列使用既定评分流程。

逐题回到 [开发对照](results/2026-12-16/ratio-v14/scores/dev.jsonl) 和 [原始输出](results/2026-12-16/ratio-v14/dev/balanced/predictions.jsonl)：

1. `01-a-low` 在两组中都从 54 改成了 55。差 10 的 `01-a` 和 `06-a` 始终正确。
2. `05-a/b` 是同一数列换色，只提供一组差 9 的证据。候选读出的 100 和 92 相减应为 8，直接回答却为 10，真值为 9。三个请求分开生成，不能把相减的 8 当作模型实际执行的步骤。
3. `12-a/b` 原本能返回完整对象，两次续训均只写了 `亲子餐`，名称正确但没有对象与空单位字段。训练中 8 道最大项都无标注，开发这两张带数值标注，问句也不同。这是排查方向，尚未分离两种影响。

## 同一张图能否同时答对两问

每张切换图有两个很接近的低点。以 `ratio-v14-01` 为例，帆布包为 83，挎包为 74，腰包为 73。把“帆布包比挎包多多少个”换成“帆布包比腰包多多少个”，正确答案由 9 变成 10。每组训练只看到其中一问，诊断同时问两题。再加 32 道共用题，每份权重生成 64 条回答。下表按原始结构、答值和单位同时正确计数，格式整理后计数相同。

| 模型 | 两问全对 | 只对 9 | 只对 10 | 都错 | 两问同答 10 | 另外 8 道差值 | 单点 /16 | 最大项 /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 local | 0 | 0 | 14 | 2 | 10 | 2 | 7 | 8 |
| control | 0 | 0 | 16 | 0 | 14 | 4 | 9 | 8 |
| balanced | 2 | 1 | 9 | 4 | 5 | 3 | 9 | 8 |

前四列每行合计 16 张图。“两问同答 10”是重叠统计。候选少了 5 张两问都填 10 的图，但差 9 从 0 增至 3 的同时，差 10 从 14 降至 11。候选和起点在这 32 问上都答对 14 道，对照组答对 16 道。两问全对的 `01` 和 `02` 恰好共用同一套箱包名称，也是唯一两张高点低于 100 的切换图。题材、数值范围和图形种类都没有独立变化，不能凭这两张判定原因。

再看没有切换的 8 道差值，候选对 4 道差 9 全错。跨百的 102−93、105−96 都回答 10，103−93 回答 12，108−98 回答 10。训练见过正确答案，仍不能稳定复现。[问题与真值](results/2026-12-16/ratio-v14/data/probe.jsonl) · [逐题结果](results/2026-12-16/ratio-v14/scores/probe.jsonl)

## 固定问题，只交换两个低点

这是开发判定后追加的检查。对同一张图，仅交换两个低点的数值，问法与位置名称保持不变。以第一张图为例，83 不动，挎包和腰包从 74、73 换成 73、74。两幅图都对同一对问题评分。每格 20 的绘图区高 272 像素，上限 160，原图一个单位对应 1.7 像素。按渲染器的取整规则，16 组中有 5 组低点相隔 1 像素，11 组相隔 2 像素。这里是源图坐标，经过模型预处理后的可辨性要另测。

### 数字分数和完整回答分开看

在多行 JSON 的答案起始位置，记录数字 `9` 的 logit 减去 `1` 的 logit，记作 M。对固定问句，先取正确答案为 9 时的 M，再减去答案为 10 时的 M。正数表示图形变化让模型相对更偏向正确方向。每张图将两个固定问句的变化量取平均，可抵消只看问句或只看图像形成的固定偏好。[实现](sensitivity_v14.py) · [原始分数](results/2026-12-16/ratio-v14/scores/sensitivity.jsonl)

| 权重 | 64 次 M 均值 | 32 个固定问句的正向 / 持平 / 反向 | 16 张图的变化量中位数 | 四次二选一方向都对 |
| --- | ---: | ---: | ---: | ---: |
| v8 local | −3.34 | 27 / 1 / 4 | 1.25 | 0/16 |
| control | −4.57 | 29 / 1 / 2 | 1.03 | 0/16 |
| balanced | −1.28 | 28 / 2 / 2 | 1.00 | 3/16 |

候选对 9 的整体偏好上升，图形变化带来的分数差中位数却没有上升。在柱状图上三组都是 16 个固定问句全部正向，起点已能对这类微小改动产生响应。候选在折线图上是 12 个正向、2 个持平、2 个反向。样本仅 8 张柱状图和 8 张折线图，数列和题材未严格配平，不能据此断定图形类型导致差异。

| 第一张图的固定问题 | 原图低点 | 原图 M | 原图实答 | 交换后低点 | 交换后 M | 交换后实答 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 帆布包比挎包多多少个 | 74 | +1.50 | 9 | 73 | −4.50 | 10 |
| 帆布包比腰包多多少个 | 73 | −4.00 | 10 | 74 | +3.00 | 9 |

第一道的变化量等于 1.50 减去 −4.50，得到 6.00。第二道为 3.00 减去 −4.00，得到 7.00。组内均值为 6.50。

### 防止把二选一分数当成答对

只给指定候选追加 32 次不加前缀的自由生成。原图、换图各答对 14/32，但同一问句在两图都正确的只有 **5/32**。19 个问句的答值发生变化，换图后结构和单位均为 32/32。按图统计，只有 `01` 和 `02` 四次都对。两图的四个固定问句贡献了上述 5 个稳定问句中的 4 个。

`13` 是关键反例。它四次在 `9` 与 `1` 之间的相对排序都正确，但两次该答 9 时，词表里分数最高的是 `8`，实际也都答成了 8。另一个方向，首位为 `1` 也可能续写出 12 或 14。不能用两个 token 的排序代替全词表生成，更不能用二选一约束改写答案。

[换图真值](results/2026-12-16/ratio-v14/swap/combined.jsonl)保留原问句 ID，后缀表示原图正确答案。换图必须读 `expected` 字段。对照 [32 条自由生成](results/2026-12-16/ratio-v14/swap/response/predictions.jsonl)及[原图和换图逐题配对](results/2026-12-16/ratio-v14/scores/swap.jsonl)。这是训练场景的局部干预，无法证明新图泛化。

## 收益来自哪些题

按方案回放 [v12 已见面板](results/2026-12-16/panel-v12/data/combined.jsonl)，共 16 组数列，每组两种标注状态。每种状态有 3 道差值和 3 道单点。复用底模和原始 v8 的历史回答，核对图片、推理设置、权重和预测摘要。下表为格式整理后严格正确数。

| 模型 | 无标注差值 /48 | 有标注差值 /48 | 差值合计 /96 | 单点 /96 |
| --- | ---: | ---: | ---: | ---: |
| 底模 | 7 | 32 | 39 | 59 |
| v8 local | 16 | 30 | 46 | 67 |
| control | 18 | 30 | 48 | 71 |
| balanced | 23 | 27 | 50 | 74 |

**起点到候选的净增 4 道，来自无标注多对 7 道、有标注少对 3 道。** 无标注改对 10 道、改错 3 道，有标注只改错 3 道。按数列汇总是 6 组净增、9 组持平、1 组下降。单点改对 9 道、改错 2 道。直接比较两种训练比例，候选比对照多对 2 道差值和 3 道单点。

最有用的复查是 `triangle-v12-07`。不显示数值时，两个差值从 8、6 改成正确的 7、5。显示数值时，同一对问题却从正确的 7、5 改成 6、4。合在一起是零变化，分开看才能发现无标注的收益和有标注的损失。

旧面板上真值为 9 的只有 4 道，真值为 10 的只有 2 道。起点、对照和候选三组各答对 2/4 和 2/2，正确题号也相同。**净增的题目来自其他差值。** 两种训练比例下有 40 道差值都错，30 道输出保持相同，10 道变成其它错答，没有一道只是单位不变的 9 与 10 互换。[判定与变化](results/2026-12-16/ratio-v14/scores/seen.json) · [192 道逐题记录](results/2026-12-16/ratio-v14/scores/seen.jsonl)

## 下一次要检验的假设

这轮训练给每张图只展示了一个目标低点。已见图里能对像素变化作出响应，却很少能在同一张图上稳定处理两个目标。下一步检验给同图的两种问法都提供监督，能否让完整回答更准确。

下一轮仍从 v8 local 出发，选 12 张新图，每张训练两次。对照组在同图重复一个问题，6 张差 9、6 张差 10。候选组在每张图上各问一次差 9 和差 10。两组共享图片、更新顺序、两种答案的总次数和复习题，最大项与求差都补上有标注题。再用训练外的诊断图固定问题、交换低点，查完整回答是否随图改变。验收仍需原七项和两项保护全过，才能开启新数列迁移。

本轮额外执行 96 次参数更新、704 次自由生成和 192 次指定前缀评分。两种训练、开发验收与已见图统计按事前方案执行，低点交换和首位分数属于追加诊断，不用于选模。未向 Hugging Face 发布权重。

## 从存档复算

在仓库根目录运行。归档包括训练和推理收据、逐条输出、两种图像的摘要以及指定前缀的原始分数。无 GPU 可检查样本组成、逐步顺序、标签、开发判定、换图算式和配对统计。重新产生像素、权重、预测和 logits 需要原环境。

```powershell
$project = 'practice/chart-vlm'
$v14 = "$project/results/2026-12-16/ratio-v14"
python -B -S "$project/build_ratio_v14.py" --root $v14
if ($LASTEXITCODE -ne 0) {throw 'data'}
foreach ($name in @('contrasts','ratio','probe_ratio','score_ratio','swap_ratio')) {
    python -B -S "$project/test_${name}_v14.py"
    if ($LASTEXITCODE -ne 0) {throw $name}
}
foreach ($name in @('train_ratio','probe_ratio','sensitivity','swap_ratio','score_ratio')) {
    python -B -S "$project/${name}_v14.py" --root $v14 --replay
    if ($LASTEXITCODE -ne 0) {throw $name}
}
```

## 在原环境重跑

沿用 [v13 的运行环境](origin-v13.md#在原环境重跑)，保留 `$lg8` 的原始 local 权重、`$dev` 的开发图及 `$set12` 的旧面板。使用带 Pillow 的 `$renderPython` 和原字体 `$font`（微软雅黑 msyh.ttc，核验哈希），`$modelPython` 与 `$visionDeps` 指向已有的训练环境，`$snapshot` 为本地固定版本。设置 `$work` 为新的输出目录。下面将独立诊断按顺序列出，重跑时不要覆盖既有证据。

```powershell
$project = 'practice/chart-vlm'
$v14 = "$work/ratio-v14"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_ratio_v14.py" --root $v14 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'build'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('control','balanced')) {
        & $modelPython -B "$project/train_ratio_v14.py" --root $v14 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v14/dev/$arm" --adapter "$v14/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'dev'}
    }
    python -B -S "$project/train_ratio_v14.py" --root $v14
    if ($LASTEXITCODE -ne 0) {throw 'score'}
    foreach ($arm in @('local','control','balanced')) {
        $adapter = "$v14/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v14/data/probe.jsonl" --output "$v14/probe/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    python -B -S "$project/probe_ratio_v14.py" --root $v14
    if ($LASTEXITCODE -ne 0) {throw 'probe score'}
    if (-not (Get-Content -Raw -Encoding UTF8 "$v14/scores/dev.json" | ConvertFrom-Json).may_check_transfer) {
        foreach ($arm in @('control','balanced')) {
            & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set12/data/combined.jsonl" --output "$v14/post/$arm" --adapter "$v14/train/$arm/adapter"
            if ($LASTEXITCODE -ne 0) {throw 'post'}
        }
    }
    if (-not (Get-Content -Raw -Encoding UTF8 "$v14/scores/dev.json" | ConvertFrom-Json).may_check_transfer) {
        python -B -S "$project/score_ratio_v14.py" --root $v14
        if ($LASTEXITCODE -ne 0) {throw 'seen score'}
    }
    if (-not (Get-Content -Raw -Encoding UTF8 "$v14/scores/dev.json" | ConvertFrom-Json).may_check_transfer) {
        $env:PYTHONPATH=$null
        & $renderPython -B "$project/sensitivity_v14.py" --root $v14 --font $font
        if ($LASTEXITCODE -ne 0) {throw 'swap'}
        $env:PYTHONPATH=$visionDeps
        & $modelPython -B "$project/sensitivity_v14.py" --root $v14 --model-snapshot $snapshot --local "$lg8/train/local/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'sensitivity'}
        python -B -S "$project/swap_ratio_v14.py" --root $v14 --prepare
        if ($LASTEXITCODE -ne 0) {throw 'swap inputs'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v14/swap/combined.jsonl" --output "$v14/swap/response" --adapter "$v14/train/balanced/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'swap responses'}
        python -B -S "$project/swap_ratio_v14.py" --root $v14
        if ($LASTEXITCODE -ne 0) {throw 'swap scoring'}
    }
} finally {
    $env:PYTHONPATH=$previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
