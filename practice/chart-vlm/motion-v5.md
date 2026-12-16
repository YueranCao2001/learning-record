# 图表 LoRA v5 复盘｜移动目标点以后，模型跟得上吗？

**开发通过 7/7，新独立验收通过 7/9 和 2/7。项目继续，权重仅保留在本地。** 在固定问第四点和第一点的 48 张图上，继续训练让正确数从 23 增至 31。把上一版和这次入选的模型放在同一批新图上，48 道主问题却没有一条输出发生变化。统一格式后两版都答对 36 道，低于基座的 38 道。

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#12-哪一步让有标注差值退步) · [上轮复盘](response-v4.md) · [新独立验收](#v5-新独立验收) · [同题对照](#换题和换权重分别影响了什么) · [如何复算](#如何复算)

## 先找到退步发生在哪个阶段

上轮 `06-b` 是一道带数值标注的折线图题。模型分开回答两个点时给出 26 和 16，直接提问却回答 43。相邻点是 59，恰好有 59 − 16 = 43。为判断模型是否依赖这个相邻点，上次已经构造了 12 组四图对照。这次为同一批图补跑基座、类别问法补练后和混合监督后共三份输出，再与已归档的 v4 候选原文对照。

每组始终问第四点比第一点多多少，纵轴一格为 10 或 20。第四点、第五点分别取两个高度，四张图组成两对只动目标点的比较、两对只动相邻点的比较。不同比较会用到同一张图。四阶段使用同一模型快照、原系统提示、贪心解码和格式化器，严格检查数值和单位。

| 阶段 | 单题答对 /48 | 移动目标后两题都对 /24 | 只动相邻点，答案不变 /24 | 其中两次均正确 /24 |
| --- | ---: | ---: | ---: | ---: |
| 未微调基座 | 46 | 22 | 24 | 23 |
| 补练最大项问法后 `names` | 41 | 17 | 23 | 20 |
| 混合监督后 `anchor` | 23 | 4 | 22 | 11 |
| 再补练单点后 `read` | 23 | 4 | 22 | 11 |

**最大一段损失发生在混合监督之后。** 这一阶段同时改变了训练题分布、学习率和损失覆盖，单凭这张表不能把退步归因于其中某一项。之后的单点复习对这 48 条回答没有产生任何文本变化。另一个容易误读的数字是 22/24。答案保持不变的 22 对里正好有 11 对两次都错。例如 `bar-2-10` 真值从 10 升到 20，四次都回答 20。

这批图都满足第一点 < 第四点 < 第二点 < 第五点 < 第三点，且提问位置固定。结论限于这个场景。对原训练集的 24 道有标注差值题，用两个被问点的横轴位置作为有序对，柱图只覆盖 6 种，折线图只覆盖 5 种，去重合计 9/20。折线图没有出现过第四点减第一点。位置覆盖不足是可检验的风险。

[同题逐组对照](results/2026-12-16/motion-v5/scores/motion.json) · [上轮诊断输入](results/2026-12-16/response-v4/neighbour/manifest.jsonl)

## 新训练集怎样改变点位

在原训练来源上分别画柱图和折线图。五个位置中有序选择高点和低点，共 20 种组合，两种图型各覆盖一次。40 个场景每个生成 4 张带标注图，固定提问、单位、颜色、刻度和无关点。用两个开关控制图中变化。

| 操作 | 实际改动 | 正确答案应怎样变化 |
| --- | --- | --- |
| 改目标数值 | 20 个场景升高被问的高点，另 20 个场景降低被问的低点，每次移动一格 | 增加一格 |
| 改干扰点 | 保持被问的两点不变，另一个点升高一格 | 不变 |

160 张新图覆盖 63 种数值大小顺序，与旧的固定顺序没有重合。另保留 32 道旧无标注短差值、32 道单点和 16 道最大项题。每个分支从相同的 v4 `read` 权重重新开始，重建 AdamW 优化器，种子 608，固定打乱顺序和 240 次单样本更新。全程监督完整的多行 JSON 和结束符，输入不计损失。两个分支仅改变学习率。

[输入生成](build_motion_v5.py) · [训练清单](results/2026-12-16/motion-v5/data/manifest.jsonl) · [训练入口](train_motion_v5.py) · [筛选协议](motion-plan-v5.json)

## 如何选定唯一候选

沿用原开发集七项增量，另保留结构合格至少 23/24 和最大项不低于基座的检查。移动点对照要求相对 v4 的 23/48 单题和 4/24 目标对都提高。符合要求的分支沿用原排序，同分按登记顺序。旧 v3、v4 只做回归检查，不能据此改选另一个分支。

| 对照组 | 开发七项 | 结构 /24 | 主问题 /24 | 探针严格正确 /24 | 移动点单题 /48 | 目标两题都对 /24 | 干扰点两题都对 /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 继续训练前 | 7/7 | 24 | 22 | 18 | 23 | 4 | 11 |
| `gentle`，1.5e-6 | 7/7 | 24 | 22 | **18** | 31 | 10 | 14 |
| `moderate`，5e-6 | 7/7 | 24 | 22 | 17 | **38** | **16** | **19** |

两个分支各监督 4,243 个词元，峰值已分配显存均为 5,237,506,560 字节。从加载基座前同步到最后一步优化并同步，分别耗时 69.695 秒和 67.507 秒，未含保存与推理。

**为什么入选的是 `gentle`？** 通过全部要求后，原排序依次比较无标注差值、全部差值、读数、探针、主问题和原始严格正确数。前三项两组都是 5/6、11/12、7/8，第四项才分出高低。`moderate` 将 `v3-dev-01-b-low` 的正确读数 25 改成 24。移动点实验在本轮只用于检查是否有进步，未用于打破平局。

**进步落在哪里？** 相对继续训练前，`gentle` 在移动点对照中改对 8 道，没有把原本答对的题改错，柱图从 10/24 到 15/24，折线图从 13/24 到 16/24。例如 `bar-1-20` 的正确差值应从 20 增至 40，原来答 20、60，现在答 20、40。两种干扰点高度均恢复。`moderate` 则共改对 15 道，柱图和折线图各达到 20/24、18/24。

**旧问题仍有残留。** `gentle` 的移动点成绩还低于基座的 46/48。`line-0-10` 的真值为 10 和 20，两种干扰点高度下仍都回答 28。只改变干扰点时，24 对中 20 对回答不变，其中 6 对两次都错。原开发集的 48 条回答与继续训练前逐字一致，主问题里那道 10 仍答 9，那道 30 仍答 28。

[开发选择](results/2026-12-16/motion-v5/scores/selection.json) · [逐题回答](results/2026-12-16/motion-v5/scores/dev.jsonl) · [模型与输入核验程序](score_motion_v5.py)

## 旧题回归要分别看

两批旧题分别要求原始结构至少 46/48，统一格式化后的主问题、最大项和无标注差值都不低于同批基座。任一批退步就停下，不按回归分数重新选模型。回归只用于发现旧故障。所有“通过几项”的比较均使用原有分母和阈值。

[开发重载与回归准入](results/2026-12-16/motion-v5/scores/freeze.json) · [v3 逐题](results/2026-12-16/motion-v5/scores/v3.jsonl) · [v4 逐题](results/2026-12-16/motion-v5/scores/v4.jsonl)

| 批次 | 模型 | 主问题 /48 | 无标注差值 /8 | 全部差值 /16 | 单点 /16 | 最大项 /16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v3 | 基座 | 37 | 3 | 9 | 13 | 15 |
| v3 | v4 权重 | 41 | 3 | 11 | 14 | 16 |
| v3 | v5 权重 | 42 | 4 | 12 | 14 | 16 |
| v4 | 基座 | 38 | 3 | 11 | 12 | 15 |
| v4 | v4 权重 | 41 | 4 | 11 | 14 | 16 |
| v4 | v5 权重 | 40 | 4 | 11 | 13 | 16 |

两批的原始结构均为 48/48，表中展示统一格式化后的正确数。独立重载开发集时，原文、输入与生成词元数、图像网格 48/48 一致。按既定回归条件，入选模型可以进入独立验收。

- v3 上，`03-b` 从 40 改对为 45，换色配对的 `03-a` 却仍答 40。另一道 `05-a` 从 30 改为 20，正确值是 35，两次都错。按正式门槛作历史回算为 9/9、7/7。
- v4 上，`15-a` 从 34 改错为 33，导致总数比旧权重低一道。它仍然超过同批基座。上轮 `06-b` 的 26 减 16 仍答成 43。按正式门槛作历史回算仍是 9/9、6/7。两批旧题都不能充当新独立结果。

## v5 新独立验收

[预冻结数据](results/2026-12-16/fresh-v5/input-freeze.json)来自新题材、版式和问法。两次渲染各得到 51 个字节一致的文件。冻结时核对历史清单与派生输入，另在推理前附加本轮 240 行训练清单，核对图片、题干、来源、版式、标题、横轴类别和数列没有交叉。两类标注条件分别安排了 3 道小于一格、2 道等于一格、3 道大于一格的差值题。预检通过后，对基座、唯一候选和重新加载的同一候选各运行 80 次，含 48 道主问题与 32 个单点探针。重新加载前后原文、输入和生成词元数、图像网格均一致。

### 原发布要求通过 7/9

| 原始输出与视觉答值 | 实测 | 最低要求 | 结果 |
| --- | ---: | ---: | --- |
| JSON 结构合格 | 48/48 | 46/48 | 通过 |
| 严格正确 | 36/48 | 32/48 | 通过 |
| 严格正确数增量 | +36 | +8 | 通过 |
| 视觉答值正确 | 36/48 | 34/48 | 通过 |
| 视觉答值增量 | −4 | −2 | **未通过** |
| 无标注图视觉答值增量 | −3 | −2 | **未通过** |
| 图对两题都正确 | 16/24 | 12/24 | 通过 |
| 换数值图对两题都正确 | 8/12 | 5/12 | 通过 |
| 换配色图对两题都正确 | 8/12 | 5/12 | 通过 |

基座原始严格正确 0/48，视觉答值正确 40/48，统一格式化后的严格正确 38/48。视觉答值只比较答值，后者还要求类型和单位正确。候选三项都为 36/48。不能把原始严格正确增加的 36 道当成理解能力的净提升。

### 专项要求通过 2/7

| 格式化后 | 基座 | 候选 | 最低增量 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 无标注直接差值 | 5/8 | 3/8 | +1 | 未通过 |
| 全部直接差值 | 10/16 | 7/16 | +1 | 未通过 |
| 单点严格正确 | 14/16 | 13/16 | 0 | 未通过 |
| 单点答值 | 14/16 | 13/16 | 0 | 未通过 |
| 数值主问题单位 | 32/32 | 32/32 | 0 | 通过 |
| 探针答值 | 27/32 | 24/32 | 0 | 未通过 |
| 探针单位 | 32/32 | 32/32 | 0 | 通过 |

最大项从 14/16 改善为 16/16。但有标注直接差值从 5/8 下降至 4/8，无标注直接差值也损失两道。按刻度间距拆开后可以看到，改善和退步出现在不同范围。

| 差值大小 | 有标注，基座 → 候选 | 无标注，基座 → 候选 |
| --- | ---: | ---: |
| 小于一格 | 0 → 2 / 3 | 0 → 0 / 3 |
| 等于一格 | 2 → 1 / 2 | 2 → 1 / 2 |
| 大于一格 | 3 → 1 / 3 | 3 → 2 / 3 |

小于一格的两道改对题是 `04-a/b` 的同一数列换配色，115 减 99 从 18 改为 16。有标注的大差值里，`08-a/b` 将 55 减 25 从 30 改为 29，同样来自一对换色图。逐题统计保留协议分母，解释时不能把两种配色当成两个独立来源。

### 读对两个点以后为什么还会答错

9 道差值错题中，5 道的两次单点回答正确，其余 4 道至少有一次读错。例如 `06-b` 的两个点分别读成 28 和 18，直接差值却回答 9。`03-a` 的 41 和 39 则同时读成 40，直接回答 4。单点提问和直接提问是不同推理过程，只能定位行为差异，不能据此还原模型内部的计算步骤。

沿用上轮的冲突提示器，16 道差值里提示复核 10 道，捕获 8 道错误，误报 2 道，漏掉 `05-a`。该题实际是 105 减 87，第二个点错读成 85，程序相减与直接回答都得到 20。两者一致时仍可能出错。单点程序相减共答对 10/16，直接回答 7/16，验收只使用直接回答。

[原始回答](results/2026-12-16/motion-v5/independent/candidate/predictions.jsonl) · [直接答案与探针](results/2026-12-16/motion-v5/independent/gaps.jsonl) · [冲突提示](results/2026-12-16/motion-v5/independent/review.jsonl) · [最终判定](results/2026-12-16/motion-v5/independent/decision.json)

## 换题和换权重分别影响了什么

先保存 v5 判定和重载证据，再用两个历史检查点各回答相同的 80 个问题。下表的输入、提示、推理配置、格式化器和评分规则一致。两个历史检查点只作事后分析。所有主问题列均按严格正确计数，探针独立计分。

| 权重 | 无标注差值 /8 | 全部差值 /16 | 单点 /16 | 最大项 /16 | 主问题 /48 | 探针 /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 5 | 10 | 14 | 14 | 38 | 27 |
| v4 最大项补练后 `names` | 5 | 10 | 15 | 14 | 39 | 24 |
| v4 单点复习后 `read` | 3 | 7 | 13 | 16 | 36 | 24 |
| v5 入选模型 `gentle` | 3 | 7 | 13 | 16 | 36 | 24 |

- **同模型换题。** v4 的 `read` 在原 v4 上答对 41/48，在 v5 上只有 36/48。两套题的基座均答对 38/48。把这五题的落差全算在继续训练上会误判。
- **同题换模型。** 从 `read` 到 `gentle`，48 条主回答逐字相同。32 个探针中仅两条改变。低点 `03-b-low` 从错答 40 改对为 39，高点 `07-b-high` 从正确的 90 改错为 88。净分相同掩盖了这一得一失。
- **往前追溯。** 从 `names` 到 `read`，4 道改对、7 道改错，另有 4 道错误答案发生变化。收益来自 `04` 的两道差值和 `24` 的两道最大项，损失来自 5 道差值和 2 道读数。这一段包含混合监督及单点复习。新题没有单独测两步之间的权重，无法将损失拆给某一步。更早的 `names` 已有 3 个探针的净损失，不能直接回退发布。

[同题逐行对照](results/2026-12-16/motion-v5/post/paired.jsonl) · [检查点摘要及变化清单](results/2026-12-16/motion-v5/post/audit.json) · [v4 原始输出](results/2026-12-16/motion-v5/post/read/predictions.jsonl) · [复核脚本](audit_motion_v5.py)

### 下一轮要验证的假设

先验证固定位置上的提升能否迁移到其他位置。只用训练来源，留出未用于更新的横轴位置组合、数值顺序与问法，分别统计有标注、无标注及不同刻度跨度。每组报告改对、改错和两题都对，不能只看总分。再从混合监督前的检查点出发，保持训练样本、更新预算和优化器配置一致，一次只改一个因素，单独检查最大项、两点读数和直接差值的得失。

v3、v4、v5 已经看过，后续只作回归或诊断。不得用这三批题挑选候选、回填训练或重新计算发布成绩。下一次独立验收仍需单独冻结新题，完整通过原 9 项、新增 7 项与重载检查后才能进入发布和回读。

## 如何复算

[评分代码](score_motion_v5.py)固定方案、初始权重、训练顺序、输入和识别结果的指纹，从原始回答重新解析每道题。开发、回归、[独立验收](score_release_v5.py)和事后对照均可从仓库根目录用 Python 3.12 标准库复算。命令返回成功表示记录可重现，发布状态另读验收文件。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16/motion-v5"
python -B -S "$project/test_motion_v5.py"
if ($LASTEXITCODE -ne 0) { throw 'Test failure' }
python -B -S "$project/score_motion_v5.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Selection changed' }
python -B -S "$project/score_motion_v5.py" --root $archive --regression --replay
if ($LASTEXITCODE -ne 0) { throw 'Regression changed' }
python -B -S "$project/audit_motion_v5.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Decision or comparison changed' }
python -B -S "$project/test_release_v5.py"
if ($LASTEXITCODE -ne 0) { throw 'Release tests failed' }
```

### 重跑训练

准备与[上轮相同的本地环境和权重](response-v4.md#从已有权重重新推理)。`$work` 是新目录，`$balanced` 指向 v4 的 288 题训练图目录，`$prior` 指向已核对摘要的 `v4-read` 权重。`$dev` 是原 v3 开发图目录，`$nf` 是上轮 48 张相邻点检查图的目录。先复制归档中的三组对照预测供比较。独立复跑得到的新时间、收据和判定应单独保留。

```powershell
$v5 = "$work/motion-v5"
$hold5 = "$work/fresh-v5"
$oldPath = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v5) { throw 'Use a new directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_motion_v5.py" --font $font --data $balanced --root $v5
    if ($LASTEXITCODE -ne 0) { throw 'Training set mismatch' }
    & $renderPython -B "$project/build_fresh_v5.py" --font $font --output $hold5
    if ($LASTEXITCODE -ne 0) { throw 'Holdout mismatch' }
    Copy-Item -LiteralPath "$archive/control" -Destination $v5 -Recurse -ErrorAction Stop
    $env:PYTHONPATH = $visionDeps
    foreach ($arm in @('gentle','moderate')) {
        & $modelPython -B "$project/train_motion_v5.py" --model-snapshot $snapshot --adapter $prior --root $v5 --arm $arm
        if ($LASTEXITCODE -ne 0) {throw 'Training failed'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter "$v5/train/$arm/adapter" --manifest "$dev/combined.jsonl" --output "$v5/dev/$arm"
        if ($LASTEXITCODE -ne 0) {throw 'Development failed'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter "$v5/train/$arm/adapter" --manifest "$nf/manifest.jsonl" --output "$v5/diagnostic/$arm"
        if ($LASTEXITCODE -ne 0) {throw 'Motion check failed'}
    }
    python -B -S "$project/score_motion_v5.py" --root $v5
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

### 用同一份入选权重复跑回归和独立评测

接上一步，`$old`、`$panel` 分别指向 v3 和 v4 已渲染的留出图目录，每个都包含 `combined.jsonl`。以下命令先核对重载和旧题成绩，达到条件后再验证新题与权重摘要。v5 题已使用，再次运行只能验证实验能否重现。

```powershell
$oldPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $visionDeps
    $selected=(Get-Content -Encoding utf8 -Raw "$v5/scores/selection.json" | ConvertFrom-Json).motion_selection
    if ($selected -notin @('gentle','moderate')) {throw 'Development ineligible'}
    $model5="$v5/train/$selected/adapter"
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter $model5 --manifest "$dev/combined.jsonl" --output "$v5/repeat"
    if ($LASTEXITCODE -ne 0) {throw 'Repeat failed'}
    foreach ($k in @('v3','v4')) {
        $inputs = if ($k -eq 'v3') { $old } else { $panel }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter $model5 --manifest "$inputs/combined.jsonl" --output "$v5/regression/$k"
        if ($LASTEXITCODE -ne 0) {throw 'Regression failed'}
    }
    python -B -S "$project/score_motion_v5.py" --root $v5 --regression
    if ($LASTEXITCODE -ne 0) {throw 'Checks failed'}
    $freeze = Get-Content -Encoding utf8 -Raw "$v5/scores/freeze.json" | ConvertFrom-Json
    if (-not $freeze.may_open_fresh) { throw 'Holdout locked' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/score_release_v5.py" --root $v5 --data $hold5 --adapter $model5
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
    $env:PYTHONPATH = $visionDeps
    foreach ($run in @('base','candidate','repeat')) {
        $extra = @()
        if ($run -ne 'base') { $extra = @('--adapter',$model5) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$hold5/data/holdout/combined.jsonl" --output "$v5/independent/$run" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Generation failed' }
    }
    python -B -S "$project/score_release_v5.py" --root $v5
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

事后对照单独保存。仅当上述实验复现了这次未通过的结果，才用同一个留出清单和相同推理参数分别载入历史 `names` 和 `read`，将输出存入 `$v5/post/names` 和 `$v5/post/read`。随后运行 `python -B -S "$project/audit_motion_v5.py" --root $v5`。原始验收文件只读。
