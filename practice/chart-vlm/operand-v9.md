# v9 对照实验：读对两个数以后，差值为什么还会错？

**先检查模型如何把图里的两个数用到比较题中。** v8 LoRA 在 24 张有数值标注的图上，分开问两个点，每张都能把两个数读对。直接问差值只答对 13 张。即使把两个真值写在题里，仍有 4 张答错。去掉图、保留完全相同的文字后，24 题全部答对。

这次只更换输入条件。使用基座和[开发通过 4/7 的 v8 权重](halfstep-v8.md)，没有更新参数。48 张图来自训练用题材，给真值的结果只用来定位错误，不能加入开发、迁移或发布得分。

[预先记录的设计](operand-plan-v9.json) · [输入与历史比对](results/2026-12-16/panel-v9/data/audit.json) · [逐题明细](results/2026-12-16/operand-v9/scores/paired.jsonl) · [分组结果](results/2026-12-16/operand-v9/scores/summary.json) · [事后错例复核](results/2026-12-16/operand-v9/scores/errors.json)

## 同一组数，四种输入

以无标注柱状图 `values-v9-05-m-a` 为例。登山包 92 个，书包 83 个，正确差值为 9 个。下列每一行都重新发起请求，不保留上一条回答。

| 输入 | 模型看到的问题 | v8 答案 |
| --- | --- | ---: |
| 原图 | 请算出「登山包」比「书包」多出的数量，单位为个。 | 10 |
| 原图和真值 | 已知「登山包」为92个，「书包」为83个。请算出「登山包」比「书包」多出的数量，单位为个。 | 7 |
| 只移除图 | 保留上一行全部文字 | 9 |
| 纯文本减法 | 请计算 92 减去 83 的结果，单位为个。 | 9 |

单独问登山包、书包，v8 读出 92 和 83。换成数值印在柱子上的版本 `05-m-b`，直接问和补真值都答 9。这个例子排除了“这两个数字相减总是算错”的解释。不同提问触发的回答仍可能依赖不同信息，不能从单点回答推断模型在第一次请求中也用了 92 和 83。

## 什么改变了，什么固定了

- 从训练来源选 8 个场景，每个场景固定类别、低点和其余数据，只把高点连加两次 1。低点均落在刻度之间。每格 10 的四个场景对应差值 4、5、6，每格 20 的四个场景对应 9、10、11。两档刻度各有两个柱状图场景和两个折线图场景。
- 每组数值画成无标注和有标注两个版本。分别做直接提问、两个单点读数和补真值提问，共 48 × 4 = 192 次。每组再做两次纯文字提问，共 24 × 2 = 48 次。每个模型 240 次，两模型合计 480 次。两张图共用同一条无图回答，按图的标注状态分别比较，不能累加成 48 个独立文字样本。
- [生成器](build_operand_v9.py)两次渲染的结果一致，并对照 40 份既有清单检查图片、新数列和有序读数对。题材、位置和版式有复用。24 组数值中，相邻三组又共用一个场景，不能当成 24 个独立题材。
- 基座为 `Qwen/Qwen3-VL-2B-Instruct`，版本 `89644892e4d85e24eaac8bacfd4f463576704203`。两组固定 BF16、SDPA、批量 1、贪心生成、上限 64 个新词元。系统提示始终要求根据图表回答，并只输出含整数和单位的 JSON。无图请求移除图片和图片占位符，保留系统提示。无图带名称与算式两组之间还改动了措辞，不能把差别单独归于类别名。
- 复算时核对两个模型的输入顺序、词元数、视觉网格、运行版本与 v8 适配器的两个文件指纹。纯文本运行另外核对加载的 224 个 LoRA 张量和输出文件指纹。视觉运行沿用[原脚本](run_baseline.py)，其原始回执没有输出摘要，评分时将四份答卷摘要另存到分组结果中。

## 模型答对了多少

先用项目既有的[格式化器](format_chart_output.py)统一回答形式，再要求整数和单位同时正确。高点、低点和直接问差值是三个独立问题。

| 模型与图 | 高点 | 低点 | 两点均读对 | 直接问 | 补真值 | 两次读数后程序相减 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座，无标注 | 4/24 | 6/24 | 0/24 | 5/24 | 22/24 | 3/24 |
| 基座，有标注 | 24/24 | 24/24 | 24/24 | 13/24 | 21/24 | 24/24 |
| v8，无标注 | 10/24 | 18/24 | 7/24 | 11/24 | 18/24 | 9/24 |
| v8，有标注 | 24/24 | 24/24 | 24/24 | 13/24 | 20/24 | 24/24 |

直接问图时，基座到 v8 从 18/48 到 24/48。无标注图改对 6 题，没有改错。有标注图各答对 13 题，但 v8 改对 4 题、又改错 4 题。给真值后基座答对 43/48，v8 只答对 38/48。单项净变化无法描述两组模型在哪些题上互换了对错。

| 无图条件 | 基座原始严格正确 | 基座格式化后 | v8 原始严格正确 | v8 格式化后 |
| --- | ---: | ---: | ---: | ---: |
| 给真值并保留名称 | 24/24 | 24/24 | 24/24 | 24/24 |
| 显式减法 | 21/24 | 24/24 | 24/24 | 24/24 |

基座的三条算式回答把整数写成字符串，例如 `01-p-calc` 返回 `{"answer": "6", "unit": "个"}`。所有视觉请求中，基座原始输出符合结构与类型要求的为 0/192，v8 为 192/192。格式合格与数值正确分开统计。格式化后，两边视觉请求的单位均正确。

![24 组读数在两种模型和六种输入条件下的逐题回答](results/2026-12-16/operand-v9/scores/matrix.svg)

## 补真值能修复哪类题

每行都在相同图上，从直接问切换到提供真值。按两个单点问题能否同时答对分组。改对、改错的分母均为该行图数。

| 模型与分组 | 图数 | 一直对 | 改对 | 改错 | 一直错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基座，两点读对 | 24 | 12 | 9 | 1 | 2 |
| 基座，至少一点读错 | 24 | 5 | 17 | 0 | 2 |
| v8，两点读对 | 31 | 15 | 10 | 2 | 4 |
| v8，至少一点读错 | 17 | 6 | 7 | 1 | 3 |

v8 直接问的 24 道错题中，16 道在分开提问时能读对两个数。这 16 道补真值后有 10 道改对、6 道仍错。原来直接答对的 15 道双点读对题里也有 2 道改错。例如 `05-c-a` 中 93 减 83 原本答 10，补真值后变成 9。全体 48 张图中，基座改对 26、改错 1，v8 改对 17、改错 3。

移除图片并保持给真值的题干不变，基座在无标注和有标注两个切片中分别改对 2 和 3 题，v8 分别改对 6 和 4 题，均未改错。再改成纯文本算式，两边格式化后均保持 24/24。v8 的 10 个图像错误涉及 9 组数值，`08-m` 两版图都答错，共用同一条正确的无图回答。

### 按刻度和标注分别核对

下表每一格均为 12 道题的答对数，箭头左侧是直接问，右侧是补真值。

| 每格单位数 | 基座无标注 | 基座有标注 | v8 无标注 | v8 有标注 |
| --- | ---: | ---: | ---: | ---: |
| 10 | 3 → 11 | 7 → 9 | 7 → 12 | 6 → 10 |
| 20 | 2 → 11 | 6 → 12 | 4 → 6 | 7 → 10 |

在每格 20 的无标注图上，v8 补真值改对 4 题、改错 2 题。与每格 10 的图相比，这里还改变了数值范围、目标差值、部分题材和标题对齐方式。现有结果只能用于定位复测范围，无法把差异归因于刻度。

### 追加复核：错在什么方向

看完答卷后追加[误差明细](results/2026-12-16/operand-v9/scores/errors.json)，不用于选模型。v8 补真值后答错的 10 题全部偏小。6 题少 1，3 题少 2，1 题少 6。偏差最大的 `08-m-a` 应为 136 减 127 得 9，补真值答 3，有标注版答 7，无图答 9。直接问图时既有高估也有低估，不宜给输出统一加常数。

## 用程序相减能否替代直接问

对两条单点回答执行已有的[带单位检查的减法](score_offgrid_difference.py)。数值无效、单位缺失或单位冲突时拒绝计算。本批没有触发拒绝。程序不接触真实答案，仍需发出两次读数请求。

| v8 输入 | 直接问 | 程序求差 | 改对 | 改错 | 程序正确但读数有误 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 有标注 | 13/24 | 24/24 | 11 | 0 | 0 |
| 无标注 | 11/24 | 9/24 | 5 | 7 | 2 |

两类合并会看到 24/48 提到 33/48，却掩盖无标注图的退步。无标注图 `03-m-a` 真实为 65 减 61，模型读成 64 减 60，刚好都等于 4。`03-c-a` 的两个读数也各少 1。程序算对差值只说明两个读数的误差相同，不能据此判定两点都正确。上述结果不计入模型直接差值分数。

## 下一步

下一轮固定同一张图和两个类别，把“谁比谁多多少”改写成带类别名的减法指令，不给数值。先在未用过的训练来源数列上对照两种问法，同时复测基座和 v8。按有无标注分别统计改对和改错，两组都不退步且至少一组净增，才考虑把这种表达加入训练。正式开发和独立验收仍使用原问题。

即使有标注图上的两次读数法继续有效，也需单独报告额外请求成本和无标注退化。LoRA 仍须通过原开发七项、迁移检查、重载与回归，再用新冻结的独立题评测。本轮没有形成可发布权重。

## 复算与重跑

[图像题清单](results/2026-12-16/panel-v9/data/visual.jsonl) · [文字题清单](results/2026-12-16/panel-v9/data/text.jsonl) · [基座看图](results/2026-12-16/operand-v9/visual/base/predictions.jsonl) · [v8 看图](results/2026-12-16/operand-v9/visual/local/predictions.jsonl) · [基座无图](results/2026-12-16/operand-v9/text/base/predictions.jsonl) · [v8 无图](results/2026-12-16/operand-v9/text/local/predictions.jsonl)

### 从 GitHub 答卷复算

在仓库根目录运行。使用 Python 3.12 标准库即可。[复核脚本](audit_operand_v9.py)先调用[评分器](score_operand_v9.py)验证输入、回执、配对明细和统计，再核对追加分析。[图表脚本](plot_operand_v9.py)复算 SVG 字节。这里验证的是存档的一致性。

```powershell
$project = 'practice/chart-vlm'
$v9 = "$project/results/2026-12-16/operand-v9"
python -B -S "$project/test_text_v9.py"
if ($LASTEXITCODE -ne 0) { throw 'Text runner tests failed' }
python -B -S "$project/test_operand_v9.py"
if ($LASTEXITCODE -ne 0) { throw 'Scoring tests failed' }
python -B -S "$project/audit_operand_v9.py" --root $v9 --replay
if ($LASTEXITCODE -ne 0) { throw 'Scoring or error breakdown changed' }
python -B -S "$project/plot_operand_v9.py" --root $v9 --replay
if ($LASTEXITCODE -ne 0) { throw 'Matrix changed' }
```

### 在原环境重新生成

沿用[v8 环境](halfstep-v8.md#在原环境重新生成)。`$lg8` 指向保存 v8 的原目录，`$work` 指向全新的输出目录。使用原字体、Pillow 13.0.0、原模型快照与本地适配器。重新生成的耗时和回执摘要会变化，结果单独存放。

```powershell
$project = 'practice/chart-vlm'
$v9 = "$work/operand-v9"
$set9 = "$work/panel-v9"
$model9 = "$lg8/train/local/adapter"
$previous = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v9) { throw 'Choose a new output directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_operand_v9.py" --font $font --root $set9
    if ($LASTEXITCODE -ne 0) { throw 'Rendering failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$set9/data/audit.json").Hash -ne 'dfc6052babb410316fb60a7088d1ba3b3d099c981e5b150ea30e8e30aadebefd') { throw 'Panel changed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$model9/adapter_model.safetensors").Hash -ne '55829ec80be11a7f9ba5464fcf934355d304d2f4c35c983beda24aee1ed6b397') { throw 'Weights changed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$model9/adapter_config.json").Hash -ne '15a6cfd0ded4ecd7500b1aa0ea0b12464a80a4d7acbc718a688c60fe6489fa40') { throw 'Config changed' }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/build_operand_v9.py" --root $set9
    if ($LASTEXITCODE -ne 0) { throw 'Input verification failed' }
    foreach ($arm in @('base','local')) {
        $extra = @()
        if ($arm -eq 'local') { $extra = @('--adapter',$model9) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set9/data/visual.jsonl" --output "$v9/visual/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Chart generation failed' }
    }
    foreach ($arm in @('base','local')) {
        $extra = @()
        if ($arm -eq 'local') { $extra = @('--adapter',$model9) }
        & $modelPython -B "$project/run_text_v9.py" --model-snapshot $snapshot --manifest "$set9/data/text.jsonl" --output "$v9/text/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Text generation failed' }
    }
    python -B -S "$project/score_operand_v9.py" --root $v9
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
    python -B -S "$project/plot_operand_v9.py" --root $v9
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
    python -B -S "$project/audit_operand_v9.py" --root $v9
    if ($LASTEXITCODE -ne 0) { throw 'Error breakdown failed' }
} finally {
    $env:PYTHONPATH = $previous
}
```
