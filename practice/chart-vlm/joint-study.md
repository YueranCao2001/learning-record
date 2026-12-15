# 联合读数与差值的复核方法

[当日分析](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#18-先写读数能让差值更准吗) · [运行前方案](https://github.com/YueranCao2001/learning-record/commit/70cf770f3efee9e90ec34779fb25ad4404dc882e) · [完整提示](joint-answer-protocol.json) · [两组得分](results/2026-12-15/joint-answer/scores/summary.json)

本实验用同一批 24 张无标注图和对应的双标注版本，检查模型的两个读数、模型报告的差值以及两者是否相符。新增的四字段回答只用于定位错误。正式筛选仍用原来的两字段回答。

## 从 Git 归档复算

在仓库根目录执行。重算分数只用 Python 标准库和已归档的输出，不加载模型，不下载数据。

```powershell
$project = 'practice/chart-vlm'
$day = "$project/results/2026-12-15"
$joint = "$day/joint-answer"
python -B -S -m unittest discover -s $project -p 'test_joint*.py'
if ($LASTEXITCODE -ne 0) { throw 'Joint tests failed' }
python -B -S "$project/score_joint_answer.py" --root $joint --replay
if ($LASTEXITCODE -ne 0) { throw 'Joint replay failed' }
```

| 检查项 | 证据 |
| --- | --- |
| 每次送给模型的题目与图片 | [输入构造](run_joint_answer.py)从第 17 节两组图像清单恢复题目和图片指纹。脚本中 `plain` 是原图，`both` 是同图给两个操作数加标注。每种提示都复用原用户问题 |
| 自由生成的逐题文本与词元 | [基座](results/2026-12-15/joint-answer/run/base.jsonl)与[小位移 LoRA](results/2026-12-15/joint-answer/run/unit.jsonl)。记录编号由图号、图像版本、提问方式组成。按 `unit-dev-05-01/both/reads_first` 可直接找到一条回复 |
| 单问题和单点题的参照 | 复用[原图三问](results/2026-12-15/unit-shift/micro/base/predictions.jsonl)和[双标注差值](results/2026-12-15/operand-labels/scores/base-questions.jsonl)等归档。双标注图还没有独立点值回答，本次分别对两个点提问 |
| 打分与配对 | [四字段解析](joint_response.py)、[逐题和配对指标](joint_metrics.py)、[归档校验](score_joint_answer.py)。保留两组模型的原始回复、各条件下的逐题与逐对记录，并分别统计 4 个场景 |
| 10 道旧错题 | [基座](results/2026-12-15/joint-answer/scores/base-misses.jsonl)与[LoRA](results/2026-12-15/joint-answer/scores/unit-misses.jsonl)按旧双标注单问是否正确选择，保留其他方法在同图上的原始数值。原先答对但退步的题在各组 `changes` 内另列 |
| 原开发集 | [12 道旧差值题](results/2026-12-15/joint-answer/scores/prior-dev.jsonl)只复算原回答。没有把四字段实验生成的数据并入开发筛选 |

### 统计口径

- 主条件 `reads_first` 按顺序要求 `high, low, answer, unit`。对照 `answer_first` 只交换字段次序，要求 `answer, high, low, unit`。两个点按题中先后绑定，不能事后排序或取绝对值。
- 同时记录原始 JSON、格式化后结构正确、单位正确和最终有效。格式化只处理整段 Markdown 围栏与十进制整数字符串。排除重复键、乱序字段、额外文字、浮点数、布尔值等。答案无效时所有正确性指标记失败，分母保留。
- `correct` 比较模型写出的差值与真值。`consistent` 检查它是否等于本条回复中前者减后者。`all_correct` 要求两个读数和回答都正确。程序计算的 `computed` 永远单列。
- 令读数造成的差值偏差为“前者读数减后者读数，再减真实差值”，计算偏差为“回答差值减两个读数之差”。两者之和恰好是答值误差。该分解用来检查输出之间的关系，无法直接还原模型内部的计算过程。
- 每场景 6 张图，形成 4 对目标移动和 3 对无关点移动。对每个方法分别统计带符号变化量正确、前后都答对、只动无关点时回答稳定和稳定且正确。配对共用图像，不能视为独立样本。另在观察结果后统计“固定点持续读错但变化量正确”。
- 预定判断只看原图上的 `reads_first`。与原单问相比，差值正确数和变化量正确数都要严格增加，各场景的差值正确数不下降，且重载复跑一致。通过也只表示值得研究新的监督格式。

## 原模型复跑

先按[单点移动](README.md#12-月-15-日单点移动一个单位)恢复 `$study/data/micro` 和 `$study/train/unit/adapter`，按[局部标注](digit-study.md#重建和实跑)恢复 `$labels/data`。使用对应的 `$modelPython`、`$snapshot`、视觉依赖与离线环境，`$fresh` 指向新工作目录。图像生成与推理所用 Pillow 版本分别为 13.0.0 和 11.3.0。

```powershell
$next = "$fresh/joint-answer"
$jointArgs = @('--data', "$study/data/micro", '--labels', "$labels/data",
               '--model-snapshot', $snapshot, '--adapter', "$study/train/unit/adapter")
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/run_joint_answer.py" @jointArgs --output "$next/run"
    if ($LASTEXITCODE -ne 0) { throw 'Joint run failed' }
    & $modelPython -B "$project/run_joint_answer.py" @jointArgs --output "$next/recheck" --reverse
    if ($LASTEXITCODE -ne 0) { throw 'Joint repeat failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
python -B -S "$project/score_joint_answer.py" --root $next
if ($LASTEXITCODE -ne 0) { throw 'Joint scoring failed' }
```

固定 Qwen3-VL-2B-Instruct 版本 `89644892e4d85e24eaac8bacfd4f463576704203`、PyTorch 2.7.1+cu128、Transformers 4.57.1、BF16、SDPA、单题贪心生成，最多 64 个新词元。不预填答案，不约束候选。每组包含原图和双标注的两种字段顺序共 96 题，以及双标注的两次独立单点共 48 题。

在另一个进程中交换模型加载顺序并倒序处理全部题目，按原编号写回。对比包含词元序列、文本、输入长度、图像网格、停止状态的文件指纹。初次计分要求两份逐题文件都在。仓库只保存一份相同内容及[首轮回执](results/2026-12-15/joint-answer/run/receipt.json)和[复跑回执](results/2026-12-15/joint-answer/recheck/receipt.json)，离线复算核对这两份回执，不能替代再次运行模型。

## 查看原始错题

在恢复图像后，用下列命令生成可离线查看的十题对照。页面同时展示原图和双标注图、两种字段顺序的实际回答及独立读点的程序差值。

```powershell
python -B -S "$project/make_joint_view.py" --root $joint --data "$study/data/micro" --labels "$labels/data" --output "$fresh/joint-review.html"
if ($LASTEXITCODE -ne 0) { throw 'Picture or answer mismatch' }
```
