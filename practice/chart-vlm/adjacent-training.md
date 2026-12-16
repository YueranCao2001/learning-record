# 给相邻读数增加一项训练损失

**不扩大这一组训练。** 和[原 A 组](small-fit-study.md)的第 4 轮相比，改变无关点位置后的 B 侧仍然只有 1/8 对图能把移动点两次都读对。黄桃还出现了一次新的固定点误变。这个实验只使用训练池，正式开发筛选单独进行。

[训练程序](train_adjacent.py) · [逐步记录](results/2026-12-16/adjacent/train/train-receipt.json) · [主实验与回归](results/2026-12-16/adjacent/scores/adjacent.json) · [十个末位数字的分数](results/2026-12-16/adjacent/digits/pairs.jsonl) · [条件对照](results/2026-12-16/adjacent/digits/compare.json)

## 如何从 Git 复算

在仓库根目录执行。评分和配对检查只依赖 Python 3.12 标准库。梯度单测需要训练环境中的 PyTorch，下面的纯标准库运行会跳过这两项。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16/adjacent"
python -B -S -m unittest discover -s $project -p 'test_*adjacent.py'
if ($LASTEXITCODE -ne 0) { throw 'Adjacent checks failed' }
python -B -S "$project/score_adjacent.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Free generation replay failed' }
python -B -S "$project/score_adjacent_digits.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Digit replay failed' }
```

[自由回答评分](score_adjacent.py)核对训练顺序、监督长度、梯度和损失，再按相同题号比较上一次和这一次训练后的输出。[末位复核](score_adjacent_digits.py)还对照[上一轮的数字记录](results/2026-12-15/small-fit/digits/pairs.jsonl)，要求重跑基座的 64 次条件前向全部一致。复算用归档中的记录核对哈希与统计。训练时核对本地模型和图片，实际推理时另核对适配器。

## 训练只改一项

沿用原 32 题、种子 608、学习率 5e-7、AdamW、梯度范数上限 1 和 3,211,264 个可训练参数。每轮遍历 16 张 A 侧图片，每张分别问一个移动点、一个固定点。四轮共更新 128 步，仅保存第 128 步的适配器。初始化、每一步的题号和监督词元数均与[原训练记录](results/2026-12-15/small-fit/train/train-receipt.json)比较。

1. 每题仍监督完整回答，含冒号后的空格和结束符。每次更新用一张图。固定点只使用完整回答的平均交叉熵。
2. 移动点的两张图只有末位数字不同。例如青梅是 51 和 52。给定本图和共同前缀 5，取最后一位之前的输出，在同一行词表分数中比较 1 和 2。只使用配对图的答案确定竞争数字，不将配对图输入这次前向。
3. 在 64 个移动点训练步上额外加 `softplus(邻图末位分数 − 本图末位分数)`，系数为 1。它等价于对两个候选数字单独做交叉熵。完整回答的交叉熵仍然包含末位的全词表项。改变这一项也会改变梯度裁剪前各项的相对贡献。

训练前，只对青梅的额外损失反向传播。本图与邻图的分数梯度分别为负、正，两题的 112 个 LoRA B 矩阵都有非零梯度。探查后检查参数指纹未变、优化器状态为空、梯度已清除，并恢复随机数状态。回执的 `scores` 和 `score_grad` 都按本图、邻图排序。40.978 秒从处理器就绪、开始加载基座起，到保存适配器、计算文件指纹并同步显卡为止，包含两次探查，不含后续推理。

## 如何判断是否真的读对

| 原 A 组第 4 轮 → 加相邻损失第 4 轮 | 训练图 A 侧 | 无关点换位 B 侧 | 另 4 个场景回归 |
| --- | ---: | ---: | ---: |
| 自由生成，单题正确数 | 7 → 7 / 32 | 5 → 5 / 32 | 6 → 7 / 32 |
| 移动点两次都对 | 1 → 1 / 8 | 1 → 1 / 8 | 0 → 0 / 8 |
| 固定点两次都对 | 1 → 1 / 8 | 0 → 0 / 8 | 0 → 0 / 8 |
| 固定点误变 | 1 → 1 / 8 | 0 → 1 / 8 | 0 → 0 / 8 |

[64 道主实验原文](results/2026-12-16/adjacent/run/e4/predictions.jsonl)中，B 侧青梅仍报 50 和 52。两道固定的黄桃题 `02-01-low`、`02-11-low` 真值都是 48，原来都报 50，这次报 49 和 50。只看单题正确数会漏掉这次退化。[32 道回归题](results/2026-12-16/adjacent/regression/predictions.jsonl)中的周四仍报 35、二组仍报 38，真值分别为 34、36。

**为什么加了损失仍报 50。** 追加一次条件检查，分别使用训练开头和带围栏的开头，再提供两个读数共有的数字前缀。两种开头 × 16 对图 × 每对 2 张 × 基座和新模型，共 128 次前向。此处仅给末位打分。两候选严格领先要求本图真值的分数更高，平分单列。全词表命中要求生成时的首选词元就是正确末位。

| B 侧移动点的末位 | 原 A 组 | 加相邻损失 |
| --- | ---: | ---: |
| 训练开头，二选一严格领先 | 11/16 | 12/16 |
| 训练开头，全词表首选正确 | 7/16 | 7/16 |
| 围栏开头，二选一严格领先 | 11/16 | 11/16 |
| 围栏开头，全词表首选正确 | 6/16 | 6/16 |

新模型在 A 侧青梅 51 的训练开头下，1 的分数为 44.0，高于 2 的 42.5。0 却得到 48.75。B 侧也有同样现象，1、2、0 分别得到 43.5、42.75、49.25。B 侧训练开头下有 5 题在二选一中领先却输给其他词元，5 题都输给了 0 或 5。这个例子说明两候选的相对排序无法单独验证全词表读数，不能从这批题推断所有读数错误的原因。

## 如何在本地重跑

先按[小样本实验](small-fit-study.md#从图片重新运行)准备 `$fit/data`、`$source`、`$modelPython`、`$snapshot`、`$visionDeps` 和新的 `$fresh`。其中 `$fit` 是原 32 题实验目录，`$source` 是原读数分布的 offset 图片目录。运行环境和原训练一致。下面的命令在新目录中放置图片副本和回归清单。复制原基座回执供旧脚本核对，基座的条件分数会重新计算。

```powershell
$project = 'practice/chart-vlm'
$root = "$fresh/adjacent"
if (Test-Path -LiteralPath $root) { throw 'Use a fresh output directory' }
$previousPath = $env:PYTHONPATH
function Invoke-AdjacentStudy {
    param([string[]]$Arguments)
    & $modelPython -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $($Arguments[0])" }
}
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    Invoke-AdjacentStudy @("$project/test_train_adjacent.py")
    Invoke-AdjacentStudy @("$project/train_adjacent.py", "--model-snapshot", $snapshot, "--data", "$fit/data", "--output", "$root/train")
    $common = @("$project/run_baseline.py", "--model-snapshot", $snapshot, "--adapter", "$root/train/e4/adapter")
    Invoke-AdjacentStudy ($common + @("--manifest", "$fit/data/combined.jsonl", "--output", "$root/run/e4"))
    $extra = "$root/extra"
    Copy-Item -Recurse -LiteralPath $source -Destination $extra
    $prepare = @'
from pathlib import Path
import sys
sys.path.insert(0, "practice/chart-vlm")
from build_offset import lines
from run_switch_transfer import inputs
with (Path(sys.argv[1]) / "regression.jsonl").open("xb") as f:
    f.write(lines(inputs()[0].values()))
'@
    $prepare | & $modelPython -B -S - $extra
    if ($LASTEXITCODE -ne 0) { throw 'Regression manifest failed' }
    Invoke-AdjacentStudy ($common + @("--manifest", "$extra/regression.jsonl", "--output", "$root/regression"))
    Invoke-AdjacentStudy @("-S", "$project/score_adjacent.py", "--root", $root)
    Copy-Item -Recurse -LiteralPath "$fit/data" -Destination "$root/data"
    Copy-Item -Recurse -LiteralPath "$project/results/2026-12-15/small-fit/run/base" -Destination "$root/run/base"
    Invoke-AdjacentStudy @("$project/run_small_digits.py", "--model-snapshot", $snapshot, "--root", $root)
    Invoke-AdjacentStudy @("-S", "$project/score_adjacent_digits.py", "--root", $root)
} finally {
    $env:PYTHONPATH = $previousPath
}
```
