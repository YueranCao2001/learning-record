# 开发候选的缩放、冻结与复算

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [追加试验登记](strength-plan.json) · [逐项结果](results/2026-12-16/strength/scores/selection.json) · [候选指纹](results/2026-12-16/candidate.json)

**已冻结 `seven_eighths`，开发筛选 7/7。** 本轮只把 `halves` 的 `lora_alpha` 从 16 降到 14。秩 8，未启用 rsLoRA，所有层的参数增量保留原来的 14/16。适配器矩阵没有再训练。只使用原配置加载同一份矩阵会还原首轮的 4/7 结果。下一阶段必须同时核对两份文件。

| 文件 | SHA-256 |
| --- | --- |
| [adapter_config.json](results/2026-12-16/strength/variants/seven_eighths/adapter_config.json) | `f9fb9e4d5c9db2949f2563ee9a75a22b27ac874bfe075299df526baebee66856` |
| 本地 adapter_model.safetensors | `0648e094a356c7ec729fb0ddd2b621f0900c713ca7a62510521cbc11e66aa1c9` |

## 从归档复算

在仓库根目录执行。Python 3.12 标准库即可。先复算[四种训练分布](short-contrast-study.md)，再验证原候选的选择依据、三种强度、48 条复跑与额外的三图对照。原 PEFT 配置 `strength/original.json` 保留导出时的换行与文件末尾字节，用于验证原训练指纹。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
python -B -S "$project/score_short_contrast.py" --root "$arc/contrast" --replay
if ($LASTEXITCODE -ne 0) { throw 'Training study failed' }
python -B -S "$project/score_strength.py" --root "$arc/strength" --source "$arc/contrast" --replay
if ($LASTEXITCODE -ne 0) { throw 'Strength replay failed' }
python -B -S "$project/score_matched_gap.py" --root $arc --replay
if ($LASTEXITCODE -ne 0) { throw 'Candidate or matched panel drift' }
python -B -S -m unittest discover -s $project -p "test_strength.py"
if ($LASTEXITCODE -ne 0) { throw 'Strength tests failed' }
```

如果本机还持有选定的适配器，给最后一个评分脚本同时传入 `--replay --adapter $locked`。这会额外核对两个文件的 SHA-256。仅用 Git 复算时只能比对收据与留档指纹，无法验证本地大文件仍然存在。

## 用本地快照重新运行

沿用[短差值训练的环境与数据](short-contrast-study.md#重新渲染训练和评测)。`$gap` 需要包含原四组训练产物和开发记录，并且 `halves` 文件指纹与登记记录相同。以新目录 `$work` 放置本次输出。示例把原实验的文本证据复制到 `$work/contrast` 供最终复算。原适配器由 `--prepare` 校验并在本地复制。若使用独立重训后指纹不同的模型，应单独登记为新实验。

```powershell
$strength = "$work/strength"
$trio = "$work/trio"
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/score_strength.py" --root $strength --source $gap --prepare
    if ($LASTEXITCODE -ne 0) { throw 'Source check failed' }
    foreach ($name in @('half','three_quarters','seven_eighths')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$strength/dev/$name" --adapter "$strength/variants/$name"
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $name" }
    }
    $name = python -B -S "$project/score_strength.py" --root $strength --source $gap --target
    if ($LASTEXITCODE -ne 0 -or $name -eq 'none') { throw 'No eligible candidate' }
    $locked = "$strength/variants/$name"
    foreach ($item in @(@($dev,'repeat'),@($fresh,'fresh'))) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$($item[0])/combined.jsonl" --output "$strength/$($item[1])" --adapter $locked
        if ($LASTEXITCODE -ne 0) { throw 'Rerun failed' }
    }
    python -B -S "$project/score_strength.py" --root $strength --source $gap
    if ($LASTEXITCODE -ne 0) { throw 'Selection failed' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_matched_gap.py" --out "$trio/data" --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    $env:PYTHONPATH = $visionDeps
    $req = @('--model-snapshot',$snapshot,'--manifest',"$trio/data/matched.jsonl")
    & $modelPython -B "$project/run_baseline.py" @req --output "$trio/base"
    if ($LASTEXITCODE -ne 0) { throw 'Base run failed' }
    & $modelPython -B "$project/run_baseline.py" @req --output "$trio/candidate" --adapter $locked
    if ($LASTEXITCODE -ne 0) { throw 'Candidate run failed' }
    Copy-Item -LiteralPath "$arc/contrast" -Destination "$work/contrast" -Recurse
    python -B -S "$project/score_matched_gap.py" --root $work --adapter $locked
    if ($LASTEXITCODE -ne 0) { throw 'Candidate verification failed' }
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
```

[三图检查](build_matched_gap.py)在选择完成后才加入。每组只移动高点，低点、三个无关点、问题、配色与单位保持一致。训练来源相同，图片指纹和数列与四组训练清单逐一检查无重叠。[复算程序](score_matched_gap.py)保留单题正确、相邻两题都对、仅跟对变化量、两个回答相同以及无法评分的计数。该检查不会改变七项开发结果或选择其他权重。
