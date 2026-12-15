# 在生成过程中只纠正一次引号

[当日笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#32-实际解码能复现离线估算吗) · [事前提交](https://github.com/YueranCao2001/learning-record/commit/8e2f5feb1b37a1a71dec7ababfe598aee23ba43f) · [判定条件](live-switch-protocol.json) · [完整结果](results/2026-12-15/live-switch/scores/summary.json)

主实验验证模型在同一批 64 道合成读数题上的解码行为。固定基座和 A、B 两份 LoRA 的第 4 轮检查点。未使用正式开发题或独立验收题。说到权重时，A、B 分别指[两次交换训练](mirror-study.md)的模型。说到图像时，A、B 表示同一场景的两种无关点位置。文末另有 4 个场景的补测。

## 从 Git 复算

在仓库根目录执行，使用 Python 3.12 标准库。先核对指纹、原始回答、词元位置和逐次编辑，再重算两类图的得失及固定点误变。最后逐字节比较统计文件。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/live-switch"
python -B -S -m unittest discover -s $project -p 'test_live_switch.py'
if ($LASTEXITCODE -ne 0) { throw 'Live switch tests failed' }
python -B -S "$project/score_live_switch.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }
```

| 模型 | 旧自由回答 | 第 9 个词元实测 | 独立进程重载 | 其他排版补测 | 逐题对照 |
| --- | --- | --- | --- | --- | --- |
| 基座 | [原文](results/2026-12-15/small-fit/run/base/predictions.jsonl) | [64 条](results/2026-12-15/live-switch/all/base.jsonl) | [10 条](results/2026-12-15/live-switch/repeat/base.jsonl) | [5 条](results/2026-12-15/live-switch/alternate/base.jsonl) | [读数](results/2026-12-15/live-switch/scores/base.jsonl) |
| A 组 | [原文](results/2026-12-15/small-fit/run/e4/predictions.jsonl) | [64 条](results/2026-12-15/live-switch/all/A_e4.jsonl) | [10 条](results/2026-12-15/live-switch/repeat/A_e4.jsonl) | [9 条](results/2026-12-15/live-switch/alternate/A_e4.jsonl) | [读数](results/2026-12-15/live-switch/scores/A_e4.jsonl) |
| B 组 | [原文](results/2026-12-15/mirror/run/e4/predictions.jsonl) | [64 条](results/2026-12-15/live-switch/all/B_e4.jsonl) | [10 条](results/2026-12-15/live-switch/repeat/B_e4.jsonl) | [11 条](results/2026-12-15/live-switch/alternate/B_e4.jsonl) | [读数](results/2026-12-15/live-switch/scores/B_e4.jsonl) |

## 看懂一次切换

[运行器](run_live_switch.py)的解码回调只接收词元历史与当前分数。位置从回答第一个词元开始计数，不包括系统提示、图像和问题。主规则只在位置 9 检查一次。前 8 个词元必须完整匹配带代码围栏和换行的 JSON 开头，且模型原先首选 330（空格和左引号）。满足时只输出 220（空格），让模型继续生成。所有数值和单位都由模型生成。规则只为当前词表和整数读数实验设计，不能直接应用在需要字符串答案的类别题上。

- `generated_ids` 是实际选出的序列。`raw_argmax` 是沿这条实际历史每步干预前的最高分词元。触发之后，两条记录都建立在已改动的历史上。要比较完全未干预的回答，须查表中的旧自由回答。
- `before` 是检查位置原本会选的词元。`scores` 是 220 和 330 的原始分数。`top_score` 是当步最高分。主实验中其他排版的第 9 个词元可能已经进入数字或后续字段，这些分数不能解释成数字前的格式偏好。
- [评分器](score_live_switch.py)检查实际序列与当步首选的差异。未触发时不得有差异，输出与旧自由回答逐字一致。触发时恰好一处不同，输出与[上轮的整数开头](openings-study.md)逐字一致。相同历史下还核对两种选项的分数。
- `free` 是原自由回答，`live` 是主实验，`extended` 为补充诊断。补测只重跑先前不走标准开头的 25 条，其余 167 条沿用主实验。补测只在记录中出现过的其他三种开头上，分别检查第 4、6 或 7 个词元。它没有重新跑一整批 192 条，也不能替代主实验的判定。
- `other` 排除雨伞图，含 32 道柱状图题和 24 道折线图题。`integer_type` 只看去掉整段围栏后原本的 JSON 值类型。`raw_valid` 要求原文无需修复即可评分。`correct` 按沿用的规范化规则核对整数和单位。
- [移动点和固定点](results/2026-12-15/live-switch/scores/movements.jsonl)按实际场景和无关点位置配对。统计固定点新出现的误变时，比较相同题号两次回答是否由稳定变得不一致。固定点始终报错但报同一个数，不算读对。
- [现有回答的覆盖范围](results/2026-12-15/live-switch/scores/coverage.json)只在评分后查看真值。选项包括原回答、第 9 位切换、四种排版切换、固定整数和固定字符串开头。每题至少有一份读对才记为可选，`missing` 列出其余题的真值和实际出现过的数。`beyond_extended` 只列扩展规则答错但其他选项能答对的题。这个上限只约束从这五份现有回答中挑选的方案。

## 重新加载模型运行

沿用[上轮的运行环境与资产](openings-study.md#在本机重新生成)。需要原来的 `$fit/data`、`$fit/train/e4/adapter`、`$mirror/train/e4/adapter`、本地模型快照 `$snapshot` 和 `$modelPython`。输出到新的目录，避免覆盖旧记录。两个推理进程使用相同原始提示和贪心生成设置。

```powershell
$project = 'practice/chart-vlm'
$out = "$fresh/live-switch"
$inputs = @('--model-snapshot', $snapshot, '--source', $fit, '--mirror', $mirror, '--root', $out)
& $modelPython -B "$project/run_live_switch.py" @inputs --parts all alternate
if ($LASTEXITCODE -ne 0) { throw 'Generation failed' }
& $modelPython -B "$project/run_live_switch.py" @inputs --parts repeat
if ($LASTEXITCODE -ne 0) { throw 'Reload failed' }
& $modelPython -B -S "$project/score_live_switch.py" --root $out
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

复跑清单固定每场景一条移动点题和两道黄桃题，核对完整的词元、选择前的分数与文本。复跑和其他排版补测都不扩大独立样本数。

## 另四个训练场景的补测

[生成脚本](run_switch_transfer.py)从[原读数分布的训练图](offset-study.md#重建训练图训练和推理)中取出两份小样本 LoRA 都没用过的 4 个无标注场景。16 张图，每张分别问两个点。每个模型在每题上独立生成原回答和允许四种开头的回答，共 192 次。这里的对照不复用旧生成。它是追加诊断，不能用于发布验收。

| 训练场景 | 不变的点 | 变化的点 | 每份模型的题数 |
| --- | --- | --- | ---: |
| 04 茶叶 | 普洱 | 龙井 | 8 |
| 08 帽子 | 贝雷帽 | 渔夫帽 | 8 |
| 10 | 周四 | 周五 | 8 |
| 14 | 二组 | 四组 | 8 |

[基座](results/2026-12-15/live-switch/transfer/base.jsonl) · [A 组](results/2026-12-15/live-switch/transfer/A_e4.jsonl) · [B 组](results/2026-12-15/live-switch/transfer/B_e4.jsonl) · [配对与得失](results/2026-12-15/live-switch/scores/transfer.json) · [评分器](score_switch_transfer.py)

每行包含两条完整回答。`ids` 是实际输出，`greedy` 保存该回答每步干预前的最高分词元。`scores` 依次记录 220、330 在冒号后一步的分数。未知开头保留原回答，仍进入分母。评分器逐条核对触发前的历史和分数、编辑位置，以及未改动的完整回答。对每个场景分别固定两种无关点位置，各做一次前后比较。两类图的移动方向与点位分布可能不同，不能把差别单独归因于图表类型。

只复算补测时，沿用开头的 `$project` 和 `$archive`。从零重跑需先执行上节，另备好 [offset 的原始训练图](offset-study.md#重建训练图训练和推理)所在的 `$offset/data`。无需重训 offset 权重。

```powershell
python -B -S "$project/score_switch_transfer.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Transfer replay failed' }

# 仅在重跑 GPU 实验时执行以下两步
& $modelPython -B "$project/run_switch_transfer.py" @inputs --data "$offset/data"
if ($LASTEXITCODE -ne 0) { throw 'Paired generation failed' }
& $modelPython -B -S "$project/score_switch_transfer.py" --root $out
if ($LASTEXITCODE -ne 0) { throw 'Transfer scoring failed' }
```
