# 交换训练图后，读数改善跟着哪一张图

[当日笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#26-交换训练图后改对的题会换边吗) · [训练前提交](https://github.com/YueranCao2001/learning-record/commit/cd0bf7c8969f98c92fa672df9c1c099494417d8b) · [固定方案](mirror-protocol.json) · [统计结果](results/2026-12-15/mirror/scores/summary.json)

## 先认清两组图

A、B 只指图像。对同一问题，A 图的无关点处于原来的位置，B 图处于改动后的位置。两张图的问法、单位和正确答案都一样。每侧 16 张图，每张问两个点。A 组模型只在 A 图上训练，B 组模型只在 B 图上训练。训练清单的顺序和 128 步洗牌结果逐一配对。

| 要回答的问题 | 要看的记录 | 分母 |
| --- | --- | --- |
| 在同一张图上，模型是否从看过这张图中获益 | [每道题的真值及七组预测](results/2026-12-15/mirror/scores/readings.jsonl) | 64 个固定的图与问题组合 |
| 移动目标点时，两个读数能否同时跟对 | [移动点和固定点的预测](results/2026-12-15/mirror/scores/movements.jsonl) | 每侧 8 个场景，分别检查移动点前后都对、固定点前后都对、四个读数全对 |
| 改变无关点后，五月 39 把的读数是否保留 | [四张原图和 56 张变体](results/2026-12-15/mirror/scores/rain.json) | 原图按题号核对，同一场景的变体单列 |
| 两组的权重是否不同 | [每层每种投影的低秩内积](results/2026-12-15/mirror/update-norms.json) | 每个检查点 28 层，各有 Q、K、V、O 四个投影 |

先看 `decisions`。每个模型单独对比基座，固定第 4 轮，两侧都严格增加且逐题无新增原始及规范化格式错误，才考虑扩样。只在 A 侧改善的模型和只在 B 侧改善的模型不能合并成一次达标。

再看 `matched`。在 A 图上把 A 组回答记为 `seen`，B 组记为 `opposite`。在 B 图上调换这两个角色。对同一个图和问题，`seen_only` 表示只有直接训练过该图的模型读对，`opposite_only` 表示只有看过另一版图的模型读对。即使两者总分相同，逐题结果也可能不同。两组都见过相同的问题和答案，未训练过某张图不代表未见过这个场景。

## 仅复算记录

从仓库根目录运行。Python 3.12 标准库即可。旧组与基座沿用[上轮固定记录](small-fit-study.md)，本轮只归档新增计算。复算时重新构造题号，核对训练清单、步序和回执，重算所有对照及判定。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/mirror"
python -B -S -m unittest discover -s $project -p 'test_mirror*.py'
if ($LASTEXITCODE -ne 0) { throw 'Mirror tests failed' }
python -B -S "$project/score_mirror.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }
```

## 本地重训与重载

按[小样本训练](small-fit-study.md#从图片重新运行)恢复 `$fit`、离线快照 `$snapshot` 和模型环境 `$modelPython`。需要原来的 `data`、`rain/data` 和 `train` 目录。原始模型不入库，直接比对权重时需要与原回执指纹一致的三份本地适配器。若重训产生不同的权重文件，保留为另一次运行，不能和本次归档回执混用。将 `$mirror` 指向空的新目录。

```powershell
$project = 'practice/chart-vlm'
$mirror = "$fresh/mirror"
function Invoke-ChartMirrorStep {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $($Arguments[0])" }
}
$originalPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    Invoke-ChartMirrorStep $renderPython @("$project/build_mirror.py", "--source", "$fit/data", "--root", $mirror)
    $env:PYTHONPATH = $originalPath
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    Invoke-ChartMirrorStep $modelPython @("$project/train_mirror.py", "--model-snapshot", $snapshot, "--root", $mirror)
    $runner = @("$project/run_baseline.py", "--model-snapshot", $snapshot)
    foreach ($arm in 'e1','e2','e4','repeat') {
        $checkpoint = if ($arm -eq 'repeat') { 'e4' } else { $arm }
        Invoke-ChartMirrorStep $modelPython ($runner + @("--manifest", "$mirror/data/combined.jsonl", "--adapter", "$mirror/train/$checkpoint/adapter", "--output", "$mirror/run/$arm"))
    }
    Invoke-ChartMirrorStep $modelPython ($runner + @("--manifest", "$fit/rain/data/manifest.jsonl", "--adapter", "$mirror/train/e4/adapter", "--output", "$mirror/rain/e4"))
    Invoke-ChartMirrorStep $modelPython @("$project/mirror_norms.py", "--source", $fit, "--root", $mirror)
    Invoke-ChartMirrorStep $modelPython @("$project/mirror_openings.py", "--model-snapshot", $snapshot, "--source", $fit, "--root", $mirror)
    Invoke-ChartMirrorStep $modelPython @("$project/score_mirror.py", "--root", $mirror)
} finally {
    $env:PYTHONPATH = $originalPath
}
```

## 核查路径

- [图像检查器](build_mirror.py)分别为原位置和新位置建立允许变化的像素范围。柱状图只包括该柱，折线图包括圆点与相邻线段。[像素记录](results/2026-12-15/mirror/pixels.json)保留变化像素数和范围。
- [训练入口](train_mirror.py)先用真实处理器比较两批图输入，记录[相同文本与监督掩码的摘要](results/2026-12-15/mirror/preflight.json)。仅在本次训练调用中替换清单提供函数，沿用原优化循环。[训练回执](results/2026-12-15/mirror/train/train-receipt.json)中 `protocol_sha256` 指向共用的原协议，`mirror_protocol_sha256` 指向交换方案。
- [第 1 轮](results/2026-12-15/mirror/run/e1/predictions.jsonl)、[第 2 轮](results/2026-12-15/mirror/run/e2/predictions.jsonl)、[第 4 轮](results/2026-12-15/mirror/run/e4/predictions.jsonl)和[新进程复跑](results/2026-12-15/mirror/run/repeat/predictions.jsonl)都使用原始系统提示。重载验证比较原始回答与生成长度，不要求计时相同。
- [权重对照](mirror_norms.py)按实际缩放系数 2 计算每个投影的权重增量。先汇总各投影的平方和与内积，再计算整体余弦和相对距离。相对距离的分母是 A 组权重增量的 Frobenius 范数。离线脚本从已保存的内积复算，只有读取本地权重时才直接重建矩阵。
- [评分程序](score_mirror.py)核对三组雨伞图中的四个原题回答，分别给出全部 60 张的逐图读数和剔除重复图后的得失。补查只解释同一场景，未参与开发筛选。
- [回答开头复查](mirror_openings.py)是在查看主结果后追加的。只取六月为 51 或 69 的 12 张雨伞图。共同开头的第 9 个词元设为 220 或 330，后续所有词元均由模型选择。先检查哪一种开头与原回答吻合，要求整段回答能逐字复现，再比较另一种开头下的答案。两条路径在分开之前必须给出相同的分支得分。[原始记录](results/2026-12-15/mirror/openings.jsonl) · [逐题结论](results/2026-12-15/mirror/scores/openings.json)
