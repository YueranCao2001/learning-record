# 用四组差值分布复查开发门槛

[事前提交](https://github.com/YueranCao2001/learning-record/commit/851d5e68887c1967262069c79cd0d022ea363960) · [训练和选择约定](short-contrast-plan.json) · [训练图生成](build_short_contrast.py) · [训练](train_short_contrast.py) · [评分](score_short_contrast.py)

## 只用 Git 记录复算

从仓库根目录运行。需要 Python 3.12 标准库。脚本重新读取每道题的模型原文，分别计算原始格式和规范化结果。它会校验原评分程序、数据摘要、用过的标签、初始化、推理权重指纹和七项判定。逐步日志可用于复核样本顺序和每个数字的监督位置。权重本体和训练图片保留在本地。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16/contrast"
python -B -S -m unittest discover -s $project -p 'test_short_contrast.py'
if ($LASTEXITCODE -ne 0) { throw 'Contrast tests failed' }
python -B -S "$project/score_short_contrast.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Contrast replay failed' }
```

- [开发汇总](results/2026-12-16/contrast/scores/selection.json)的 `checks` 按候选给出七项变化、最低要求和通过状态。`selected` 只可能来自七项全过的候选。`rerun_target` 在没有合格候选时取排名第一的组做故障复核。它不代表入选。
- [逐题结果](results/2026-12-16/contrast/scores/dev.jsonl)按原始顺序列出基座和每份 LoRA 的回答与单位。`probe` 为真时只用于两项探针检查。程序相减没有进入直接差值判定。
- [重载与额外检查](results/2026-12-16/contrast/scores/diagnostics.json)和[额外面板逐题记录](results/2026-12-16/contrast/scores/fresh.jsonl)单独计算。`fresh` 沿用 12 月 14 日的目录名。那批题已经用于早期诊断，不能充当新独立集。

## 训练集有什么变化

每组各 200 题。前 144 张图均无点值标注，按柱状图和折线图、刻度间隔 10 和 20 交叉分层，每层 36 张。四组共用相同的训练来源、坐标轴、问题、低点和其他三个点，只改变高点。后 56 张原训练图逐张核对 PNG 摘要，包括 32 道单点题和 24 道有点值标注的差值题。全体按种子 608 洗牌一次。训练清单和原开发集之间的图片、问题、来源组、版式标识均无重叠。

| 训练清单 | 无标注图上两个点的差值 | 受监督词元数 |
| --- | --- | ---: |
| [uniform](results/2026-12-16/contrast/data/uniform.jsonl) | 1 到 18，每个值出现 8 次 | 533 |
| [boundary](results/2026-12-16/contrast/data/boundary.jsonl) | 半格、1 格、1.5 格和 2 格，各取中心与两侧相差 1 的值 | 575 |
| [below](results/2026-12-16/contrast/data/below.jsonl) | 半格减 1 和整格减 1，数量比为 2 比 1 | 485 |
| [halves](results/2026-12-16/contrast/data/halves.jsonl) | 半格减 1、1 格和 2 格，数量比为 2 比 1 比 1 | 533 |

[实际频数](results/2026-12-16/contrast/data/data.json)显示 `below` 的 144 道无标注题里，4、9、19 分别出现 48、72、24 次。已知旧开发错题有取整现象，这是一组故意偏斜的对照。判断是否只学到了高频数字，需要同时查看答对和新答错的题，尤其是其他刻度间隔下的整格差值。

四组分别训练 57.780、59.014、60.766、59.676 秒。计时从加载基座前的 CUDA 同步结束开始，到最后一次参数更新并同步 GPU 结束。包含加载与训练，不包括前置的权重校验、保存与推理。四组峰值已分配显存均为 5,224,404,480 字节。[uniform](results/2026-12-16/contrast/train/uniform/train-receipt.json) · [boundary](results/2026-12-16/contrast/train/boundary/train-receipt.json) · [below](results/2026-12-16/contrast/train/below/train-receipt.json) · [halves](results/2026-12-16/contrast/train/halves/train-receipt.json)

**训练和推理的边界。** 训练时采用基座常见的带围栏、多行 JSON 开头。只让数字和其后的逗号换行参与交叉熵。提示、图片与回答开头都被遮罩，单位和其余结尾没有进入训练序列。数字按十进制逐位编码，词元编号为数字加 15，逗号换行是 345。训练包装器复用原训练代码，每次只临时替换一条样本的组装方式，结束后恢复。推理仍使用原 `run_baseline.py`，无预填回答、无额外提示、无解码干预。

**可比性。** 四组之间保持基座、初始化、样本顺序、训练步数、学习率和监督范围一致。差值分布改变了正确数字、柱高或折线形状、受监督的词元总数。与之前的实验相比，训练集、学习率和回答上下文也都改变了，不能把所有差异归结为某一项。

## 重新渲染、训练和评测

准备[同版本的本地视觉环境](README.md#首轮训练与发布复现)。渲染器使用 Pillow 13.0.0、原字体 `$font`。推理需要 `$snapshot`、`$modelPython` 和原视觉依赖目录 `$visionDeps`。开发图直接复用原 [v3 构图程序](build_difference_v3.py)生成的 `data/dev`，额外题使用[短差值实验](build_gap_data.py)的 `data/fresh`。分别设为 `$dev`、`$fresh`，两个目录均应含 `combined.jsonl` 和对应的 `images`。`$gap` 设为新的本地输出目录。

```powershell
$project = 'practice/chart-vlm'
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_short_contrast.py" --out "$gap/data" --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    $env:PYTHONPATH = $visionDeps
    $names = @('uniform','boundary','below','halves')
    foreach ($name in $names) {
        & $modelPython -B "$project/train_short_contrast.py" --model-snapshot $snapshot --data "$gap/data" --name $name --output "$gap/train/$name"
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $name" }
    }
    foreach ($name in $names) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$gap/dev/$name" --adapter "$gap/train/$name/adapter"
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $name" }
    }
    $name = python -B -S "$project/score_short_contrast.py" --root $gap --target
    if ($LASTEXITCODE -ne 0) { throw 'Selection failed' }
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$gap/repeat" --adapter "$gap/train/$name/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Reload failed' }
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$fresh/combined.jsonl" --output "$gap/fresh" --adapter "$gap/train/$name/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Regression run failed' }
    python -B -S "$project/score_short_contrast.py" --root $gap
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
```

训练和开发各自使用同一版模型与快照。用归档复算可以逐字节核验评分。重训受硬件与算子实现影响，需记录自己的权重指纹。重载比较逐题原文、词元数和图像网格，排除非确定性的耗时字段。
