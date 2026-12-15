# 无标注图的读数分布对照

[当日笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#20-把读数移到整五附近) · [训练前登记](https://github.com/YueranCao2001/learning-record/commit/e75116493709b262fdb0bad4d8e1b33fd3a159b5) · [原开发检查与两组额外评估](results/2026-12-15/offset/scores/summary.json)

本轮固定图表和题目，在训练图上同时平移两个操作数。模型仍独立回答每道题。训练图检查、参数更新比较属于补充诊断，不计入候选选择。

## 只重算评分

在仓库根目录使用 Python 标准库执行。只需 Git 中的记录，不需要原图、GPU 或模型。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/offset"
python -B -S -m unittest discover -s $project -p 'test_offset*.py'
if ($LASTEXITCODE -ne 0) { throw 'Offset checks failed' }
python -B -S "$project/score_offset.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Score replay failed' }
```

| 需要确认的内容 | 入口 |
| --- | --- |
| 训练设计与图片 | [平移量和构造规则](build_offset.py) · [两组分布、图片指纹和变化范围](results/2026-12-15/offset/inputs.json) |
| 训练过程 | [新训练记录](results/2026-12-15/offset/train/offset/train-receipt.json) · [旧对照](results/2026-12-15/unit-shift/train/unit/train-receipt.json) |
| 正式开发筛选 | [原始输出](results/2026-12-15/offset/dev/offset/predictions.jsonl) · [重载复跑](results/2026-12-15/offset/repeat/offset/predictions.jsonl) · [七项判定](results/2026-12-15/offset/scores/summary.json) |
| 无标注图偏差 | [按尾数分组](results/2026-12-15/offset/scores/rounding.json) · [小位移单点](results/2026-12-15/offset/scores/micro-probes.jsonl) · [小位移配对](results/2026-12-15/offset/scores/micro-offset-pairs.jsonl) |
| 对照之间的得失 | [全部文本变化](results/2026-12-15/offset/scores/changes.json) · [大位移逐场景](results/2026-12-15/offset/scores/points-scenes.json) · [小位移逐场景](results/2026-12-15/offset/scores/micro-scenes.json) |
| 补充诊断 | [训练图交叉结果](results/2026-12-15/offset/scores/fit.json) · [平移前后逐对回答](results/2026-12-15/offset/scores/fit-pairs.jsonl) · [逐层更新量](results/2026-12-15/offset/update-norms.json) |

### 怎样看指标

- `base` 是 Qwen3-VL-2B-Instruct 原始权重，`unit` 是旧小位移 LoRA，`offset` 是本轮 LoRA。基座和旧组沿用已冻结的开发回复。新组从同一初始参数开始，未在旧 adapter 上续训。
- `dev` 为原开发集，主问题 24 道，另有 24 道单点探查题。七项检查使用原来固定的分组和规则。分场景表中的单点指差值题对应的两次探查，不包含独立的 8 道读数主问题。
- `points` 为 32 张大位移图，`micro` 为 48 张小位移图，各图三问。16 张锚点在两组间复用，48 条锚点回答须逐项一致。不要把两组总分相加当作相互独立的测量。
- `all_plain` 按各模型的有效读数计算平均绝对误差，另列无效条数。严格正确率保留全部题目。`common_valid` 只对三组都可解析且单位正确的同一批题计算误差。`to_multiple_five` 与 `to_nearest_five` 仅看真值不是 5 的倍数的有效回答。前者计任意 5 的倍数，后者计离真值最近的一个。
- `around_five` 按每个读数与最近整五之差分组。`next_to_tick` 的 −1 和 +1 表示离本图主刻度恰好一个单位，0 合并其余距离。是否正好在主刻度或中点上另看 `position`。所有计数以单点提问为单位，重复出现的点也计入。
- `fit` 从 12 个无标注训练场景选择 `00` 与 `10`，固定无关点。两种训练分布各 24 张图、48 道单点。对同一问题，先算两域真值之差，再看两次回答是否移动了相同的量。训练图不是独立验证数据。
- 对每个注意力投影，按 `alpha / r = 2` 计算低秩增量。用小矩阵的内积复算完整更新的 Frobenius 范数与余弦相似度，在一个投影上再显式构造稠密矩阵核对。比较对象是两次 LoRA 更新，不含基座参数。离线复算使用保存的内积，原权重留在本地。

## 重建训练图、训练和推理

先按[小位移实验](README.md#12-月-15-日单点移动一个单位)恢复 `$study/data/train`、`$study/data/micro`、`$study/train/unit/adapter`。使用相同的原开发目录 `$dev`、大位移目录 `$panel`、离线快照 `$snapshot`、`$modelPython`、`$renderPython` 和 `$font`。将 `$fresh` 设为未使用的工作目录。图片生成用 Pillow 13.0.0，推理环境中的 Pillow 为 11.3.0。渲染阶段应先清空进程内额外的视觉依赖搜索路径。

```powershell
$offset = "$fresh/offset"
$previousPath = $env:PYTHONPATH
function Invoke-ChartOffsetStep {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $($Arguments[0])" }
}
try {
    $env:PYTHONPATH = $null
    Invoke-ChartOffsetStep $renderPython @("$project/build_offset.py", "--font", $font, "--output", "$offset/data")
    if ((Get-FileHash "$offset/data/inputs.json").Hash -ne (Get-FileHash "$archive/inputs.json").Hash) {
        throw 'Unexpected training inputs'
    }
    $env:PYTHONPATH = $previousPath
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    Invoke-ChartOffsetStep $modelPython @("$project/train_offset.py", "--model-snapshot", $snapshot, "--data", "$offset/data", "--root", $offset)
    $adapter = "$offset/train/offset/adapter"
    $sets = [ordered]@{dev=$dev; micro="$study/data/micro"; points=$panel; repeat=$dev}
    foreach ($key in $sets.Keys) {
        Invoke-ChartOffsetStep $modelPython @("$project/run_baseline.py", "--model-snapshot", $snapshot, "--manifest", "$($sets[$key])/combined.jsonl", "--adapter", $adapter, "--output", "$offset/$key/offset")
    }
    $old = "$study/train/unit/adapter"
    Invoke-ChartOffsetStep $modelPython @("$project/offset_norms.py", "--root", $offset, "--old-adapter", $old)
    Invoke-ChartOffsetStep $modelPython @("$project/offset_fit.py", "--root", $offset, "--unit-work", $study)
    foreach ($arm in @("unit","offset")) {
        $path = if ($arm -eq "unit") { $old } else { $adapter }
        Invoke-ChartOffsetStep $modelPython @("$project/run_baseline.py", "--model-snapshot", $snapshot, "--manifest", "$offset/fit/data/manifest.jsonl", "--adapter", $path, "--output", "$offset/fit/$arm")
    }
    Invoke-ChartOffsetStep $modelPython @("$project/score_offset.py", "--root", $offset)
} finally {
    $env:PYTHONPATH = $previousPath
}
```

全量重训会生成新计时记录。验证时比较题号、输入、输出、训练步序、监督长度和模型指纹。已有归档的逐字节复算由第一节执行，不能代替实际重训和模型重载。
