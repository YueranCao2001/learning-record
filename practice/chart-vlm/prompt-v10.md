# v10 同图对照：把“比……多”改成“减去”有用吗？

**保留原比较问句。** v8 LoRA 在 96 张图上用原问句答对 51 张，改为直接说“减去”后答对 46 张。两组图都退步，无标注少对 2 张，有标注少对 3 张。本轮不把这条改写加入训练，也没有用这批图调整模型。

[事前方案](prompt-plan-v10.json) · [输入审计](results/2026-12-16/panel-v10/data/audit.json) · [逐图配对](results/2026-12-16/prompt-v10/scores/paired.jsonl) · [主结果](results/2026-12-16/prompt-v10/scores/summary.json) · [轮次名称复核](results/2026-12-16/prompt-v10/naming/scores/summary.json)

## 先固定问题和判据

[v9](operand-v9.md) 发现，v8 在有标注图上能分别读对两个点，直接问差值却只答对 13/24。把数值写进题里会改变输入信息量。因此，这次在**完全相同的图**上只改提问，不把读数提供给模型。

以 `prompt-v10-A-01-m-b` 为例。腰包 47 个，帆布包 43 个，正确差值是 4 个。图上印有数值。

| 问法 | 发给模型的原文 | v8 回答 |
| --- | --- | ---: |
| 比较 | 请算出「腰包」比「帆布包」多出的数量，单位为个。 | 4 个 |
| 减法 | 请算出「腰包」减去「帆布包」的差值，单位为个。 | 3 个 |

冻结模型、图片、图内两项、两项的先后顺序、单位和系统提示。每次独立生成一条回答，前一问的结果不传给下一问。两种问法都要求同一 JSON 结构。减法问句在全部 96 张图上均多用 1 个输入词元，结论只适用于这两句完整的表达。

**主判据**沿用[上一轮约定](operand-v9.md#下一步)。先合并 A、B 两批，在 v8 上分别算无标注和有标注两组的改对数减去改错数。两组均不为负且至少一组为正，才考虑训练。基座用作对照。分批统计、去掉单个场景复算和后续错例分析都不能替换主判据。

## 输入与运行边界

- A、B 各有 8 个场景，沿用训练来源的题材与布局。每个场景固定低点和无关点，连续把高点加 1，得到三组读数。每格 10 的目标差值为 4、5、6，每格 20 为 9、10、11。低点都在刻度之间。每组分别画有数值标注和无数值标注两个版本。
- [生成器](build_prompt_v10.py)对照 41 份历史清单，检查完整数列、图片摘要和有序读数对。双次渲染一致。两批共 48 组新数值、96 张图。每个模型每图两问，共 384 次真实推理。
- A、B 的相同场景共用三个无关数值、目标位置和画法。B 的低点均高于 A。两批交换两句的先后次序，每批各刻度和标注组内先问哪句各占一半。批次和数值变化相伴，不能从批次差异推断顺序效应。
- 基座为 `Qwen/Qwen3-VL-2B-Instruct`，版本 `89644892e4d85e24eaac8bacfd4f463576704203`。另一组加载 [v8 local](results/2026-12-16/local-gaps-v8/train/local/train-receipt.json)。同一 RTX 5070，BF16、SDPA、批量 1、贪心生成、最多 64 个新词元。[评分器](score_prompt_v10.py)核对运行环境、模型和适配器指纹、题目顺序、视觉网格与输入词元数。
- 本轮只评估训练来源的合成图。相邻数值和标注版本相互关联，96 张图不能视作 96 个独立场景。没有改开发题、回归题或独立验收题。

## 哪些题从对变错

以下按项目原[格式化器](format_chart_output.py)处理后的整数与单位严格计分。改对指比较问句错、减法问句对，改错方向相反。

| 模型 | 图上数值 | 比较 | 减法 | 两问均对 | 改对 | 改错 | 两问均错 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 无 | 10/48 | 6/48 | 6 | 0 | 4 | 38 |
| 基座 | 有 | 27/48 | 13/48 | 12 | 1 | 15 | 20 |
| v8 | 无 | 25/48 | 23/48 | 21 | 2 | 4 | 21 |
| v8 | 有 | 26/48 | 23/48 | 19 | 4 | 7 | 18 |

主实验中基座原始结构和类型合格 0/192，v8 为 192/192。格式化后两边各 192 条单位全对。v8 原始严格正确数与格式化后相同，减法问句少对 5 题的差距来自答案数值。

![两种模型、两批图、两个标注条件的逐题得失](results/2026-12-16/prompt-v10/scores/changes.svg)

### 换一批数、去掉一个场景，结论还成立吗

- **两批方向一致。** v8 无标注图在 A、B 分别从 13 到 12、12 到 11。有标注图分别从 11 到 10、15 到 13。每个分组均为 24 题。单独应用原判据，两批都没有通过。
- **逐个排除场景。** 每次剔除一个场景的两批、两种标注、三个差值，剩下每种标注各 42 题。8 次复算均未通过。剔除场景 08 时无标注持平，有标注仍少对 4 题。剔除场景 02 时有标注持平，无标注仍少对 2 题。
- **不要只看局部提升。** v8 在每格 20 的有标注图上从 15/24 到 17/24，但每格 10 的有标注图从 11/24 到 6/24。两档还伴随题材、目标数值和标题布局变化，不能把差异单独归于刻度。
- **三张都对的组数也会掩盖变化。** 每组连续看三个相邻差值，v8 无标注两种问法各有 3/16 组全对，新增和失去各 1 组。有标注也各为 3/16，新增和失去各 2 组。两种问法保住的全对组不同。

完整切片见主结果的 `arms.local.slices`、`triples`、`by_batch` 与 `omit_scene`。例如 `A-07-p-b` 的 125 减 114，v8 从 21 改对为 11。相同模型在 `A-05-p-b` 的 78 减 67 上从 11 改错为 15。两题的目标差值相同。

## 追加诊断：模型会把轮次名称当成数字吗

主实验所有目标差值都大于零。减法问句却让基座给出 9 个负数、v8 给出 6 个负数，全部出现在试吃装发放量图。无标注版 `A-08-c-a` 的第三轮为 142 盒、第五轮为 132 盒，v8 比较问句答 10，减法问句答 −2。恰好 3 减 5 等于 −2，提出了一个可检验的猜测。

### 如何复核

只复用场景 08 的 12 张图，先看原轮次名，再把横轴改成“首轮、热身轮、体验轮、互动轮、问答轮”。题目中的“第三轮、第五轮”同步改为“体验轮、问答轮”。保留字数、数据点、数值标注、单位、标题、颜色和画布。[像素差异记录](results/2026-12-16/prompt-v10/naming/data/audit.json)显示，12 对图的差异都限于横轴文字区，像素范围为横向 246 至 652、纵向 410 至 430，从零起算。

在比较、减法两种问句之外，追加“请用「第三轮」的数值减去「第五轮」的数值，单位为盒。”改名版同步替换名称。这个版本同时改了动词和句式。复用原图已有的两问，每图每模型只新增 4 次调用，两模型共新增 96 次。这个场景是看到错误后挑出的，以下数据用于解释异常。

### 符号恢复和算对差值是两回事

每格依次列出**答对题数 / 负数回答数**，每种条件均有 12 题。所有负数都算错。

| 模型与名称 | 比较问句 | 减法问句 | 明说“数值”的问句 |
| --- | ---: | ---: | ---: |
| 基座，原轮次 | 5 / 0 | 1 / 9 | 0 / 12 |
| 基座，改名 | 3 / 0 | 2 / 0 | 1 / 6 |
| v8，原轮次 | 6 / 0 | 5 / 6 | 1 / 11 |
| v8，改名 | 6 / 0 | 7 / 0 | 5 / 6 |

v8 在原轮次的 6 张无标注图上，减法问句给出 5 次 −2 和 1 次 −1。改名后这 6 题全部变成正数，只有 2 道答对，都是目标为 10 的中间题。例子 `A-08-m-a` 中，141 减 132 等于 9，回答从 −2 变成 10，依然错误。6 张有标注图则一直答对 5 题。

进一步强调“数值”，v8 在改名后的 6 张无标注图上仍全部答 −10。即使名称里没有“三”和“五”，错误方向仍会出现。图中文字和问题中的名称一起变动，也无法区分图像文字、题干用词或两者共同作用。现有证据支持模型对命名和问法敏感，无法断言内部执行了 3 减 5。

[追加脚本](audit_naming_v10.py) · [逐图六种回答](results/2026-12-16/prompt-v10/naming/scores/paired.jsonl) · [基座追加答卷](results/2026-12-16/prompt-v10/naming/runs/base/predictions.jsonl) · [v8 追加答卷](results/2026-12-16/prompt-v10/naming/runs/local/predictions.jsonl)

## 工程决定和下一步

保留原比较问句，不对负数取绝对值。本轮共 480 次生成，0 次参数更新。最近的 v8 开发检查仍为 [4/7](results/2026-12-16/local-gaps-v8/scores/dev.json)，最近的独立验收仍为 [v5 的 7/9 和 2/7](motion-v5.md)。

下一轮在新的训练来源图上选高、中、低三个点，用原比较问句分别求高减中、中减低、高减低，再单问三个点的值。对照直接回答的长差值与两段短差值之和，单列三题全对、等式成立但答错、等式不成立三种情况。分别核对有标注和无标注图的改对与改错。两组都不退步且至少一组净增，才考虑把短差值分解用于训练。额外调用单独记账，开发与发布仍按原题的一次直接回答判定。

## 复算与重跑

[主清单](results/2026-12-16/panel-v10/data/combined.jsonl) · [基座主答卷](results/2026-12-16/prompt-v10/runs/base/predictions.jsonl) · [v8 主答卷](results/2026-12-16/prompt-v10/runs/local/predictions.jsonl) · [追加清单](results/2026-12-16/prompt-v10/naming/data/combined.jsonl)

### 从归档复算

在仓库根目录使用 Python 3.12 标准库执行。追加脚本会先重算主结果，再复核名称对照。图表从逐题明细重建。无需模型或 GPU。

```powershell
$project = 'practice/chart-vlm'
$v10 = "$project/results/2026-12-16/prompt-v10"
python -B -S "$project/test_prompt_v10.py"
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
python -B -S "$project/audit_naming_v10.py" --root $v10 --replay
if ($LASTEXITCODE -ne 0) { throw 'Main or follow-up scores changed' }
python -B -S "$project/plot_prompt_v10.py" --root $v10 --replay
if ($LASTEXITCODE -ne 0) { throw 'Figure changed' }
```

### 在原环境重跑

沿用[v9 的本地环境](operand-v9.md#在原环境重新生成)。`$work` 指向一个全新的运行目录，`$lg8` 指向保留原 v8 权重的本地目录。渲染使用原字体与 Pillow 13.0.0。运行回执包含模型加载耗时，重跑结果另存。

```powershell
$project = 'practice/chart-vlm'
$v10 = "$work/prompt-v10"
$set10 = "$work/panel-v10"
$names10 = "$v10/naming"
$model9 = "$lg8/train/local/adapter"
$previous = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v10) { throw 'Choose a new output directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_prompt_v10.py" --font $font --root $set10
    if ($LASTEXITCODE -ne 0) { throw 'Rendering failed' }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/build_prompt_v10.py" --root $set10
    if ($LASTEXITCODE -ne 0) { throw 'Input verification failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$set10/data/audit.json").Hash -ne '1d573177fad38fb63532f798a5ad7237b182371b4004410e5917eb074fd81a8b') { throw 'Incorrect panel' }
    foreach ($arm in @('base','local')) {
        $extra = @()
        if ($arm -eq 'local') { $extra = @('--adapter',$model9) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set10/data/combined.jsonl" --output "$v10/runs/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Chart generation failed' }
    }
    python -B -S "$project/score_prompt_v10.py" --root $v10
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
    python -B -S "$project/plot_prompt_v10.py" --root $v10
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/audit_naming_v10.py" --root $v10 --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Naming render failed' }
    $env:PYTHONPATH = $visionDeps
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$names10/data/audit.json").Hash -ne 'fe4d19f120ddb72786b4f42ea631da81dd1c72a7eeb609cd749b582d7fbcec5a') { throw 'Incorrect panel' }
    foreach ($arm in @('base','local')) {
        $extra = @()
        if ($arm -eq 'local') { $extra = @('--adapter',$model9) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$names10/data/combined.jsonl" --output "$names10/runs/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Chart generation failed' }
    }
    python -B -S "$project/audit_naming_v10.py" --root $v10
    if ($LASTEXITCODE -ne 0) { throw 'Naming audit failed' }
} finally {
    $env:PYTHONPATH = $previous
}
```
