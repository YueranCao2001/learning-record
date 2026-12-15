# 32 道图表读数题能否学会

[12 月 15 日笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#23-模型能学会这-32-道读数题吗) · [训练前提交](https://github.com/YueranCao2001/learning-record/commit/c4dfbb448d61d7ed4cc67ce32f6de1835c52b87c) · [取样和判定](small-fit-protocol.json) · [结果](results/2026-12-15/small-fit/scores/summary.json)

本次只判断是否值得扩充读数训练。第 4 轮比基座多答对一道原图题，同题改变无关点后净增为零。先不扩样。所有图都来自训练侧，记录中没有独立验收分数。

## 用 Git 中的文件复算

在仓库根目录用 Python 3.12 执行。只重建题目、核验记录、重算统计，不加载模型。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/small-fit"
python -B -S -m unittest discover -s $project -p 'test_small*.py'
if ($LASTEXITCODE -ne 0) { throw 'Small fit tests failed' }
python -B -S "$project/score_small_fit.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Score replay failed' }
```

| 要查的问题 | 证据 |
| --- | --- |
| 哪些题进入训练 | [构造器](build_small_fit.py)从[上一轮图片清单](results/2026-12-15/offset/inputs.json)重建题目。按图形、主刻度间隔和移动点角色分组，各取编号最小的无标注场景 |
| 是否从相同参数开始 | [训练程序](train_small_fit.py) · [逐步记录及三个检查点指纹](results/2026-12-15/small-fit/train/train-receipt.json) |
| 数值究竟改了多少 | [基座](results/2026-12-15/small-fit/run/base/predictions.jsonl) · [第 1 轮](results/2026-12-15/small-fit/run/e1/predictions.jsonl) · [第 2 轮](results/2026-12-15/small-fit/run/e2/predictions.jsonl) · [第 4 轮](results/2026-12-15/small-fit/run/e4/predictions.jsonl) · [单独重载](results/2026-12-15/small-fit/run/repeat/predictions.jsonl) |
| 哪些回答只改了写法 | [文本变化](results/2026-12-15/small-fit/scores/changes.json) · [逐题配对](results/2026-12-15/small-fit/scores/pairs.jsonl) · [评分逻辑](small_fit_metrics.py) |
| 有正确前缀时能否区分相邻数字 | [记录十个数字的分数](run_small_digits.py) · [原始分数](results/2026-12-15/small-fit/digits/pairs.jsonl) · [逐对分差](results/2026-12-15/small-fit/scores/last-digit.jsonl) |
| 唯一改对的题能否重复 | [补充构图](small_rain.py) · [基座回复](results/2026-12-15/small-fit/rain/base/predictions.jsonl) · [第 4 轮回复](results/2026-12-15/small-fit/rain/e4/predictions.jsonl) · [按月份排成的对照表](results/2026-12-15/small-fit/scores/rain.json) |

## 读表顺序

1. 先看 `checks`。每侧 32 道题都保留在分母内。规范化只沿用已有的格式修复，要求单位相同、整数完全正确。两侧必须分别比基座多答对，且原始和规范化结果均无任何由有效变无效的题。基座全部原始输出均不合格，原始通道的“无新增”在这里不提供正向证据。
2. 再看 `pairs`。同一题的两个版本按第二位配对，00 对 01，10 对 11。稳定的答值包含同对与同错。原清单的 `pair_id` 对应另一方向，不能直接用来统计无关点。
3. `target_moves` 只看每个场景实际移动的点，00 对 10，01 对 11。两次都正确和预测变化量正确分开计。仅凭题面给固定答案，两个位置不可能都对。
4. 条件诊断在两个相同的题面后分别接训练开头或常见的代码围栏开头，再补上两个真值共有的数字前缀。每幅图都计算“移动后末位的分数减移动前末位的分数”。后图分差更大记入 `positive`，从负转正记入 `switched`。全词表首选在两图都正确才计入 `both`。这里没有独立生成完整答案。
5. 雨伞图按四月、六月固定的 20 个组合逐行看五月的三个读数。四张重复图须逐条复现原输出，比较新增答值时剔除。该案例来自查看第 4 轮结果后的定向检查，不参与扩样判定。

## 从图片重新运行

需要已固定的本地 Qwen3-VL-2B-Instruct 快照、BF16 显卡、渲染环境与字体。版本见[基座回执](results/2026-12-15/small-fit/run/base/run-receipt.json)和[训练回执](results/2026-12-15/small-fit/train/train-receipt.json)。沿用[读数平移实验](offset-study.md)的 `$renderPython`、`$font`、`$modelPython`、`$snapshot` 和可选 `$visionDeps`。把 `$fresh` 设为新的工作目录。若已有指纹相同的平移图片目录，可直接将 `$source` 指向它并略过第一条渲染命令。

```powershell
$project = 'practice/chart-vlm'
$source = "$fresh/offset/data"
$fit = "$fresh/small-fit"
$previousPath = $env:PYTHONPATH
function Invoke-ChartFitStep {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $($Arguments[0])" }
}
try {
    $env:PYTHONPATH = $null
    Invoke-ChartFitStep $renderPython @("$project/build_offset.py", "--font", $font, "--output", $source)
    Invoke-ChartFitStep $renderPython @("$project/build_small_fit.py", "--source", $source, "--output", "$fit/data")
    $env:PYTHONPATH = $previousPath
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    $common = @("$project/run_baseline.py", "--model-snapshot", $snapshot)
    $panel = @("--manifest", "$fit/data/combined.jsonl")
    Invoke-ChartFitStep $modelPython ($common + $panel + @("--output", "$fit/run/base"))
    Invoke-ChartFitStep $modelPython @("$project/train_small_fit.py", "--model-snapshot", $snapshot, "--data", "$fit/data", "--output", "$fit/train")
    foreach ($arm in 'e1','e2','e4') {
        Invoke-ChartFitStep $modelPython ($common + $panel + @("--adapter", "$fit/train/$arm/adapter", "--output", "$fit/run/$arm"))
    }
    Invoke-ChartFitStep $modelPython @("$project/run_small_digits.py", "--model-snapshot", $snapshot, "--root", $fit)
    $last = @("--adapter", "$fit/train/e4/adapter")
    Invoke-ChartFitStep $modelPython ($common + $panel + $last + @("--output", "$fit/run/repeat"))
    $modelPath = $env:PYTHONPATH
    $env:PYTHONPATH = $null
    Invoke-ChartFitStep $renderPython @("$project/small_rain.py", "--font", $font, "--root", $fit)
    $env:PYTHONPATH = $modelPath
    $rain = @("--manifest", "$fit/rain/data/manifest.jsonl")
    Invoke-ChartFitStep $modelPython ($common + $rain + @("--output", "$fit/rain/base"))
    Invoke-ChartFitStep $modelPython ($common + $rain + $last + @("--output", "$fit/rain/e4"))
    Invoke-ChartFitStep $modelPython @("$project/score_small_fit.py", "--root", $fit)
} finally {
    $env:PYTHONPATH = $previousPath
}
```

全量运行会验证权重和图片文件。离线复算只核对归档中的指纹及记录之间的一致性。训练时长从处理器就绪、开始加载基座起，到三次保存和设备同步结束，包含五次数字梯度探查，不含后续生成。训练日志中的损失按每步更新前的参数计算，不能直接当作某个检查点在全量题目上的复测。
