# 整数和字符串开头的跨场景对照

[12 月 15 日笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#29-整数开头的优势只出现在雨伞图上吗) · [预先固定的方案](https://github.com/YueranCao2001/learning-record/commit/62b776e2f3c54a2722e3f9fc07695e2635fbd5aa) · [分组与判定](openings-protocol.json) · [主结果](results/2026-12-15/openings/scores/summary.json)

这次比较同一模型在两个不同回答开头下的读数。基座、只用 A 图训练的第 4 轮 LoRA、只用 B 图训练的第 4 轮 LoRA 均已固定。A 和 B 对应同一问题的两个版本，每张图只改变无关点。64 道问题来自训练侧，不计入正式开发筛选。

## 先从仓库复算

只需要 Python 3.12 标准库。从仓库根目录执行，检查模型和数据指纹、主比较、复跑、雨伞图锚点、移动点与固定点。后两条命令分别复算附加的自由生成试验和离线估算。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/openings"
python -B -S -m unittest discover -s $project -p 'test_open*.py'
if ($LASTEXITCODE -ne 0) { throw 'Opening tests failed' }
python -B -S "$project/score_openings.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Opening replay failed' }
python -B -S "$project/probe_integer_prompt.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Prompt replay failed' }
python -B -S "$project/simulate_opening.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Route replay failed' }
```

| 权重 | 原始自由回答 | 两种开头的原文、分数 | 按题号对照 |
| --- | --- | --- | --- |
| 基座 | [自由](results/2026-12-15/small-fit/run/base/predictions.jsonl) | [两条路径](results/2026-12-15/openings/all/base.jsonl) | [读数](results/2026-12-15/openings/scores/base.jsonl) |
| A 组 | [自由](results/2026-12-15/small-fit/run/e4/predictions.jsonl) | [两条路径](results/2026-12-15/openings/all/A_e4.jsonl) | [读数](results/2026-12-15/openings/scores/A_e4.jsonl) |
| B 组 | [自由](results/2026-12-15/mirror/run/e4/predictions.jsonl) | [两条路径](results/2026-12-15/openings/all/B_e4.jsonl) | [读数](results/2026-12-15/openings/scores/B_e4.jsonl) |

## 如何看这些分数

- `rain` 单列上次用于发现问题的场景 09。主比较只看 `bar` 的 32 道题和 `line` 的 24 道题。两者并集为 `other`。每个场景有两种目标点位置、两种无关点位置、两个读点问题，8 道题高度相关。
- `integer_vs_string` 比较固定开头的两个分支。共同的 8 个词元之后，各指定一个词元。220 表示空格，330 表示空格后接左引号。由模型自行生成后续数字、单位和其余文本。读数要求规范化后能解析出整数、单位匹配且数值完全正确。
- `integer_vs_free` 衡量固定整数开头相比原生成的变化。每份权重单独判定，两类图都要净增正确题，且不能有任何原本可评分的回答变成不可评分。该检查只决定是否值得继续研究格式。
- `route` 用自由回答的前 9 个词元判定。另有文本检查，先识别字符串开头，避免把它误归到整数开头。若走过两条路径之一，要求对应回答逐字复现，自由开头属于 `outside` 时保留在总分里并单列。此时分差是在假设已走到共同开头后的结果，不能当作模型自由选择的证据。
- `sum_absolute_error` 依次给出对照和整数开头在同一批有效题上的绝对误差之和。除以 `common_valid` 得到平均值。不要跨题量直接比较总和。`drop_one_scene_net` 是从该图类移除一个完整场景后重新算出的净增题数，仅检查结果对单个场景的依赖。
- [移动点分组](results/2026-12-15/openings/scores/motion.json)和[逐对读数](results/2026-12-15/openings/scores/motion.jsonl)用两种目标点位置构成一对，每个场景有 A、B 两对。分别记录两次都读对、只跟对变化量、固定点误变和四问全对。固定点任一次无效都不算稳定。

## 在本机重新生成

沿用[小样本实验](small-fit-study.md)的 `$fit` 和[交换训练](mirror-study.md)的 `$mirror`，需要当时的图片和两个第 4 轮适配器。使用相同的 `$modelPython` 环境、`$snapshot` 离线快照和一个全新的输出目录。运行器会检查图片、模型版本和适配器指纹。三份权重分别写入记录，若中断可用 `--models` 指定尚未运行的组。

```powershell
$project = 'practice/chart-vlm'
$out = "$fresh/openings"
$inputs = @('--model-snapshot', $snapshot, '--source', $fit, '--mirror', $mirror, '--root', $out)
& $modelPython -B "$project/run_openings.py" @inputs
if ($LASTEXITCODE -ne 0) { throw 'Generation failed' }
& $modelPython -B "$project/run_openings.py" @inputs --part repeat
if ($LASTEXITCODE -ne 0) { throw 'Reload failed' }
& $modelPython -B -S "$project/score_openings.py" --root $out
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
& $modelPython -B "$project/probe_integer_prompt.py" --model-snapshot $snapshot --data "$fit/data" --root $out
if ($LASTEXITCODE -ne 0) { throw 'Free generation failed' }
& $modelPython -B -S "$project/simulate_opening.py" --root $out
if ($LASTEXITCODE -ne 0) { throw 'Route estimate failed' }
```

[主运行器](run_openings.py)复用上次的逐词元控制，未提供答案数字。每份模型对 64 道题生成两次，再另起进程按场景取 `00` 的移动点题各一条，共复跑 8 对。主结果中还有 4 道五月的旧题，每份权重须复现上次的两个开头及分支得分。两种复核都不扩大样本数。

[附加试验](probe_integer_prompt.py)在基座满足两类图的条件后才执行。只在原系统提示末尾加一句话，不插入回答开头。保留[自由生成原文](results/2026-12-15/openings/prompt/predictions.jsonl)、[提示与推理记录](results/2026-12-15/openings/prompt/run-receipt.json)及[逐题得失](results/2026-12-15/openings/scores/prompt.json)。`unquoted` 记录剥除整段代码围栏后原本就为 JSON 整数的数量，`raw_invalid` 按原文严格检查，两者不能互换。

[离线估算](simulate_opening.py)按原始回答的前 9 个词元选择已有回复。只有前 8 个词元与预设开头完全一致且第 9 个为 330 才改用同题整数分支，其余沿用原文。选择时看不到正确答案。这个过程没有运行实时解码器，也没有补救其他开头。[各组触发题号和未覆盖的变化](results/2026-12-15/openings/scores/route.json)
