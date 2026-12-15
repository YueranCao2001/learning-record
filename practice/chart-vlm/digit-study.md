# 点位移动时的数字分差与局部标注对照

[当天分析](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#16-点移动了数字分数跟着变了吗) · [数字实验设计](https://github.com/YueranCao2001/learning-record/commit/b809f62d284d2dfffba71be6bc216dc7c52c2b91) · [标注实验设计](https://github.com/YueranCao2001/learning-record/commit/1b799442e98153e8e45719193281c0d02e98d10f)

这两次实验使用同一套开发图、基座和小位移 LoRA。第一次固定回答开头，观察数字候选在同一位置的分数。第二次在原图上增加指定点的数值标注，模型自行回答原来的差值问题。第二次的方案是在看过第一次的结果后提出的，两次都没有接触新的独立验收集。

## 从归档复核

在仓库根目录执行。只复算已保存的记录需要 Python 标准库，不需要模型、字体、图像或网络。

```powershell
$project = 'practice/chart-vlm'
$day = "$project/results/2026-12-15"
python -B -S -m unittest discover -s $project -p 'test_digit_shift*.py'
if ($LASTEXITCODE -ne 0) { throw 'Digit and label checks failed' }
python -B -S "$project/score_digit_shift.py" --root "$day/digit-shift" --replay
if ($LASTEXITCODE -ne 0) { throw 'Digit replay failed' }
python -B -S "$project/score_operand_labels.py" --root "$day/operand-labels" --replay
if ($LASTEXITCODE -ne 0) { throw 'Label replay failed' }
```

| 数据 | 可核查内容 |
| --- | --- |
| [基座数字](results/2026-12-15/digit-shift/run/base.jsonl) · [LoRA 数字](results/2026-12-15/digit-shift/run/unit.jsonl) | 按原题编号存储。每位保留 0 到 9 的十个原始 logit、全词表最高分与词元编号、并列数和原始前缀匹配情况。模型的数字词元编号为 15 到 24 |
| [基座配对](results/2026-12-15/digit-shift/scores/base-pairs.jsonl) · [LoRA 配对](results/2026-12-15/digit-shift/scores/unit-pairs.jsonl) | 每组 32 对目标移动、24 对无关点移动。三列依次是指定点、固定点、直接差值。首个分歧位从 0 开始。分数增长、超过对照和前后都答对分别统计 |
| [基座分组](results/2026-12-15/digit-shift/scores/base.json) · [LoRA 分组](results/2026-12-15/digit-shift/scores/unit.json) | `plain` 和 `labelled` 分开。按场景、差值扩大或缩小、目标升降、首个分歧位置拆分。另看自由差值回答不变的子集和无关点对照 |
| [标注清单](results/2026-12-15/operand-labels/data/labels.json) · [标注效果](results/2026-12-15/operand-labels/scores/summary.json) | 每幅原图与四个版本的文件指纹、标注列索引和文字框。按模型及场景记录严格正确、得失题号、变化量、双题全对和无关点稳定性 |

数值位置的 `on_path` 用已归档的自由回答重新分词后比较。原始生成没有保留完整词元序列。若前缀匹配，本次重算的最高分词元必须与该位置的自由回答一致。带引号的数字、紧凑格式和错误的前一位数字都可能使前缀失配。分数保留模型原始精度，差值相同记平，不凭四舍五入补分。

比较目标或差值时，先用新候选得分减去旧候选得分，再比较两图的分差。对同一组候选，在移动前与移动后分别只改变无关点，取这两个分差变化的绝对值中较大者。主比较必须正向且严格超过它。固定点没有新答案，改用正确末位减去其他九位的最高分。分差变化绝对值不超过对应对照、且自由回答两次有效并相同，才记作稳定。稳定性与正确性单列。

每个场景有 3 种目标状态和 2 种干扰状态。每种干扰状态都把原点分别与扩大、缩小后的点配对。由此每场景得到 4 对目标移动和 3 对无关点移动。多个比较共用图片，不能拿配对数充当独立场景数。无关点的移动幅度也更大，这个比较只能检验目标变化能否超过这组具体干扰。

## 重建和实跑

先按[小位移实验](README.md#12-月-15-日单点移动一个单位)准备 `$study`、`$renderPython`、`$modelPython`、`$font`、`$snapshot` 和离线推理环境。使用当天的 Qwen3-VL-2B-Instruct、BF16、SDPA、单题推理，LoRA 仅从本地载入。`$fresh` 设为新的工作目录。重复运行需要不同目录。脚本检查原图、模型、适配器和软件版本。

```powershell
$micro = "$study/data/micro"
$adapter = "$study/train/unit/adapter"
$digit = "$fresh/digit-shift"
$labels = "$fresh/operand-labels"
$traceArgs = @('--data', $micro, '--adapter', $adapter, '--model-snapshot', $snapshot)
$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_operand_labels.py" --data $micro --font $font --output "$labels/data"
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    python -B "$project/prepare_operand_labels.py" --data "$labels/data" --adapter $adapter
    if ($LASTEXITCODE -ne 0) { throw 'Manifest failed' }
    $env:PYTHONPATH = $previousPath
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/run_digit_shift.py" @traceArgs --output "$digit/run"
    if ($LASTEXITCODE -ne 0) { throw 'Digit run failed' }
    & $modelPython -B "$project/run_digit_shift.py" @traceArgs --output "$digit/recheck" --reverse
    if ($LASTEXITCODE -ne 0) { throw 'Digit rerun failed' }
    foreach ($kind in @('run','repeat')) {
        foreach ($arm in @('base','unit')) {
            $extra = @()
            if ($arm -eq 'unit') { $extra = @('--adapter', $adapter) }
            & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$labels/data/$kind.jsonl" --output "$labels/$kind/$arm" @extra
            if ($LASTEXITCODE -ne 0) { throw "Failed at $kind $arm" }
        }
    }
} finally {
    $env:PYTHONPATH = $previousPath
}
python -B "$project/score_digit_shift.py" --root $digit
if ($LASTEXITCODE -ne 0) { throw 'Digit scoring failed' }
python -B "$project/score_operand_labels.py" --root $labels
if ($LASTEXITCODE -ne 0) { throw 'Label scoring failed' }
```

数字实验两次推理交换模型顺序，并倒序读取全部问题。评分要求两次结果逐字节相同，库中保留一份逐题数字和两份回执。标注实验只复跑每场景 `00`、`10` 两个端点的全部版本，倒序执行，要求回复文本、输入与生成词元数、图像网格一致。计时不用于判断复现。复跑记录不计入正式分母。
