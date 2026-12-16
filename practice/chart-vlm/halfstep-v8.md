# 图表 LoRA v8｜半格附近只差一个单位，模型能区分吗？

**修正了每格 20 的训练样本全为偶数的问题，开发检查从 5/7 降至 4/7。** 开发主回答 24 条逐字相同，只有一个单点探针由对变错。按预先约定停止，未对新模型开启迁移、回归或独立验收。下面的三连图只比较历史模型。

[今日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#20-半格附近只改变一个单位) · [逐组对照图](#三个模型的逐组回答) · [训练修正](#单独修正每格-20-的短差值) · [开发复查](#开发复查) · [复算](#复算与重跑)

## 先看模型是否响应一个单位的变化

[上一轮的差值统计](stop-v7.md#开发结果和一个会被均值掩盖的问题)显示，每格 20 的训练图中，短差值均值为 9，却全是偶数。实验先用新图逐一测量半格附近的行为，再决定是否需要改训练样本。[预测前固定的输入与条件](https://github.com/YueranCao2001/learning-record/commit/d27df2dff4bb8ee118af4d4c3dfabfa50c620fd1)把三份历史模型都限定在诊断用途。

| 固定条件 | 设计 |
| --- | --- |
| 图型和刻度 | 柱图、折线图各配每格 10 和 20 两种刻度，每个组合一个题材 |
| 低点 | 固定为第 3 格或第 3.2 格。每格 10 时为 30 或 32，每格 20 时为 60 或 64 |
| 标注 | 同一数列各画无标注和有标注两版 |
| 三张图中的变化 | 只升高被问的高点，每次加一。低点、无关点、刻度、配色、问题、横轴位置均不变 |
| 回答方式 | 分三次分别问差值、高点和低点。保持原系统提示、贪心解码和格式化器 |

4 种图型与刻度组合 × 2 种低点 × 2 种标注，共 16 组三连图。每一组包含两次相邻变化，二者共用中间图。实际只有 8 个不同的数列变化过程。48 张图共生成 144 道题。每个模型回答全部问题。题材和问法沿用训练来源，图片与数列都经过历史重复检查，不能用于发布验收。

### 怎样区分“跟着变”和“答得对”

假设正确差值为 9、10、11。评分以相同格式下含正确单位的整数为准。程序相减另记，不能代替模型的直接回答。

| 回答序列示例 | 单题正确 /3 | 回答恰好加一 /2 | 相邻两题都对 /2 | 三题全对 |
| --- | ---: | ---: | ---: | --- |
| 10、10、10 | 1 | 0 | 0 | 否 |
| 8、9、10 | 0 | 2 | 0 | 否 |
| 9、10、11 | 3 | 2 | 2 | 是 |

第一行是总答中间值的情况，第二行能跟随变化却始终偏低。保留每一步的原文和答案变化，才能区分这两类错误。

[场景生成器](build_halfstep_v8.py) · [数列与问题](results/2026-12-16/panel-v8/data/combined.jsonl) · [固定协议](halfstep-plan-v8.json) · [逐组评分](score_halfstep_v8.py)

## 三个模型的逐组回答

基座为 Qwen3-VL-2B-Instruct。“原分布”指从 `names` 开始，按原 200 道题完整监督得到的 `full`。“扩大分布”指把其中 128 行差值从 5 种扩到 29 种的 `spread`。两者起点、更新步数、样本顺序和学习率相同。图中按先后顺序列出直接回答，带下划线的数字为错误答案。

![16 组图上的直接差值回答。每行依次给出正确值、基座、原分布和扩大分布的三次回答](results/2026-12-16/halfstep-v8/scores/triples.svg)

| 模型 | 直接正确 /48 | 恰好加一 /32 | 相邻两题都对 /32 | 三题全对 /16 | 高点正确 /48 | 低点正确 /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 22 | 12 | 8 | 3 | 30 | 42 |
| 原分布 | 15 | 7 | 4 | 2 | 36 | 42 |
| 扩大分布 | 21 | 12 | 6 | 1 | 40 | 42 |

扩大分布后，直接答对数较原分布增加 6 道，但三题全对从两组降到一组。高点读数有 40/48 正确，直接差值仍低于基座的 22/48。三个模型在无标注图上均没有一组三题全对。

| 条件 | 基座 /12 | 原分布 /12 | 扩大分布 /12 |
| --- | ---: | ---: | ---: |
| 每格 10，无标注 | 3 | 4 | 4 |
| 每格 10，有标注 | 11 | 3 | 9 |
| 每格 20，无标注 | 4 | 1 | 3 |
| 每格 20，有标注 | 4 | 7 | 5 |

### 三种容易混淆的失败

1. **始终回答中间值。** 基座在每格 20 的四组无标注图上都输出 10、10、10，因而得到 4/12。实际 8 次相邻变化中，没有一次答案跟着增加一。
2. **正确变化，数值始终错一。** 扩大分布模型的 `02-on-a` 回答 8、9、10，低点固定在 60，真值应为 9、10、11。两次变化幅度全对，三张图却都答错。
3. **分别能读对，直接求差仍出错。** 同一数列加标注后，`02-on-b` 的高点依次读为 69、70、71，低点均读为 60。直接回答却是 2、10、10。两次单点推理无法代表直接作答时模型内部提取了哪些数字。

在扩大分布模型的 27 道差值错误中，19 道能单独读对两个点。程序相减可答对 38/48，其中两道为误差抵消。实际部署时，两个数都偏移相同数量会产生看似正确的差值。报告保留原始直接回答，不用程序相减替代。

[汇总和触发条件](results/2026-12-16/halfstep-v8/scores/diagnosis.json) · [基座](results/2026-12-16/halfstep-v8/scores/base.jsonl) · [原分布](results/2026-12-16/halfstep-v8/scores/full.jsonl) · [扩大分布](results/2026-12-16/halfstep-v8/scores/spread.jsonl) · [绘图脚本](plot_halfstep_v8.py)

## 单独修正每格 20 的短差值

只要扩大分布模型在每格 20 的 8 组里有一组未能三题全对，就按登记方案测试一次修正。用训练来源的图重新渲染，保留原来的非目标点、低点、提问、刻度、颜色和样本顺序。新诊断图和评测图都不参加训练。

| 每种图型的短差值，按图片去重 | 取值 | 奇数 / 偶数 | 平均值 |
| --- | --- | ---: | ---: |
| 每格 10，保持原样 | 1、2、3、4、4、5、6、7 | 4 / 4 | 4 |
| 每格 20，修正前 | 2、4、6、8、10、12、14、16 | 0 / 8 | 9 |
| 每格 20，修正后 | 2、3、8、9、10、11、14、15 | 4 / 4 | 9 |

柱图、折线图各改 5 张训练图，每张各训练两次。200 行里只有 20 行变化，涉及 10 张不同图片，另 158 张图片保持不变。只移动高点，改动分别为 4 → 3、6 → 8、8 → 9、12 → 11、16 → 15。128 行差值仍有 29 种答案、208 位数字。每种图型都有 9、10、11 的不同底图各一张。奇偶性和局部取值同时改变，不能只归因于某一个数字。

[输入生成器](build_local_gaps_v8.py) · [逐图变动及分组频次](results/2026-12-16/local-gaps-v8/data/audit.json) · [200 道训练输入](results/2026-12-16/local-gaps-v8/data/manifest.jsonl) · [训练和评分](train_local_gaps_v8.py)

### 开发复查

扩大分布模型在每格 20 的 8 组三连图上全部未能三题全对，满足训练触发条件。修正组从同一份 `names` 权重开始，学习率 3.5e-5，种子 608，AdamW 重新初始化，完整多行回答监督。训练 200 步，每步样本编号和监督词元数都与修正前一致，共 3,539 个监督词元。RTX 5070 从加载前同步到最后一步优化后同步耗时 56.313 秒，峰值已分配显存为 5,233,244,160 字节，未计入保存和推理。

两次训练前 17 步日志相同，第 18 步第一次使用改过的图，日志从这一步开始不同，最终参数摘要也不同。20 个变化行均在两次训练中产生 348 个监督词元，裁剪前梯度范数超过 1 的步数都是 18。训练实际发生了变化。

| 统一格式后的开发项 | 基座 | 修正前 | 修正后 | 最低要求 | 修正后判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无标注直接差值 | 4/6 | 4/6 | 4/6 | 5/6 | 未通过 |
| 全部直接差值 | 10/12 | 10/12 | 10/12 | 11/12 | 未通过 |
| 单点严格正确 | 6/8 | 7/8 | 7/8 | 6/8 | 通过 |
| 单点答值 | 6/8 | 7/8 | 7/8 | 6/8 | 通过 |
| 数值题单位 | 20/20 | 20/20 | 20/20 | 20/20 | 通过 |
| 探针答值 | 16/24 | 16/24 | 15/24 | 16/24 | 未通过 |
| 探针单位 | 24/24 | 24/24 | 24/24 | 24/24 | 通过 |

修正组原始结构合格 24/24，最大项 4/4，主问题严格正确 21/24。两项差值均未超过基座，探针答值又少一道。对照权重和本轮权重的 48 条开发原文里，47 条完全相同，只有 `01-a-low` 从正确的 55 变为 54。

### 答案里有 9，为什么开发题还答 10

把训练行数、不同图片数和直接回答分开看。原分布的 128 行无标注题里，9 出现 32 次，共 16 张图。扩大分布时变为零次。补回后是 4 行、2 张图，分别为柱图的 79 减 70 和折线图的 36 减 27。开发题 `05-a/b` 为同一柱图数列的两种配色，要求算 101 减 92。题材、点位和数值范围都与两张训练图不同。

| 检查点 | 高点读数 | 低点读数 | 按读数相减 | 直接回答 |
| --- | ---: | ---: | ---: | ---: |
| 基座 | 100 | 95 | 5 | 10 |
| 原分布 | 100 | 90 | 10 | 9 |
| 扩大分布 | 100 | 90 | 10 | 10 |
| 修正短差值 | 100 | 90 | 10 | 10 |
| 正确值 | 101 | 92 | 9 | 9 |

原分布曾经在这对图上直接答对 9，两个单点却都读错。前面的无标注三连图中，真正答案为 9 的四张图，三份历史模型均答对 0/4。新模型在开发阶段已停止，没有加入这四张图的比较。已有证据支持“补齐取值并不足以解决这道题”，尚无法从这对换色图确认模型内部用了什么计算方式。

修正模型在 12 道开发差值题里，10 道直接正确，7 道两点都读准，7 道三问都对。程序相减答对 9 道，其中 2 道由读数偏差抵消。它们是同一组换色图 `03-a/b`，把 64 和 14 均少读 1，仍得到正确差值 50。

[训练记录](results/2026-12-16/local-gaps-v8/train/local/train-receipt.json) · [开发判定](results/2026-12-16/local-gaps-v8/scores/dev.json) · [所有回答](results/2026-12-16/local-gaps-v8/scores/dev.jsonl) · [训练和输出变化](results/2026-12-16/local-gaps-v8/scores/audit.json) · [四个检查点逐题复核](results/2026-12-16/local-gaps-v8/scores/operands.jsonl) · [核验脚本](audit_local_gaps_v8.py)

### 下一步

下一轮先分开验证读数和求差。用新的训练来源数列，固定题材和数值，比较直接问图、在题干中给出两个真实数值后问差值、只给同样数值的文本减法。记录三种输入的改对与改错，单独统计两个点已经读对的题。给出真值只用于定位错误，不能计入开发或发布分数。保留开发 7/7、分项迁移、重载、回归和新独立验收要求。

## 复算与重跑

### 使用 GitHub 里的回答离线复算

在仓库根目录用 Python 3.12 执行，不需要下载模型。核对脚本会校验三组原始回答、训练起点、两条训练路线的逐步顺序和监督词元，以及开发结果。成功复算只表示判定可重现。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
python -B -S "$project/test_halfstep_v8.py"
if ($LASTEXITCODE -ne 0) { throw 'Motion tests failed' }
python -B -S "$project/test_local_gaps_v8.py"
if ($LASTEXITCODE -ne 0) { throw 'Data tests failed' }
python -B -S "$project/plot_halfstep_v8.py" --root "$arc/halfstep-v8" --replay
if ($LASTEXITCODE -ne 0) { throw 'Comparison or chart changed' }
python -B -S "$project/audit_local_gaps_v8.py" --root "$arc/local-gaps-v8" --diagnosis "$arc/halfstep-v8" --replay
if ($LASTEXITCODE -ne 0) { throw 'Training or development result changed' }
```

### 在原环境重新生成

沿用[v7 的本地环境](stop-v7.md#重新推理与训练)，包括原模型快照、字体、渲染环境、GPU 依赖、原始训练权重和开发图像。令 `$sp7` 指向原 `spread-v7` 运行目录，`$work` 指向空的新目录。历史权重只保存在本地。重跑结果应单独存档。

```powershell
$v8 = "$work/halfstep-v8"
$set8 = "$work/panel-v8"
$lg8 = "$work/local-gaps-v8"
$oldPath = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v8) { throw 'Choose a fresh directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_halfstep_v8.py" --font $font --root $set8
    if ($LASTEXITCODE -ne 0) { throw 'Panel render failed' }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/build_halfstep_v8.py" --root $set8
    if ($LASTEXITCODE -ne 0) { throw 'Panel verification failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$set8/data/combined.jsonl").Hash -ne 'bcf3ede9fadd5daf1b22dff61b53f0ba5288b59612f489bf8625425c5d1f9529') { throw 'Panel changed' }
    foreach ($arm in @('base','full','spread')) {
        $extra = @()
        if ($arm -eq 'full') { $extra = @('--adapter',"$v6/train/full/adapter") }
        if ($arm -eq 'spread') { $extra = @('--adapter',"$sp7/train/spread/adapter") }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set8/data/combined.jsonl" --output "$v8/runs/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Half-tick generation failed' }
    }
    python -B -S "$project/score_halfstep_v8.py" --root $v8
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
    python -B -S "$project/plot_halfstep_v8.py" --root $v8
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
    $decision = Get-Content -Raw -Encoding utf8 "$v8/scores/diagnosis.json" | ConvertFrom-Json
    if (-not $decision.run_one_training_control) { throw 'Training not triggered' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_local_gaps_v8.py" --font $font --root $lg8
    if ($LASTEXITCODE -ne 0) { throw 'Training images failed' }
    $env:PYTHONPATH = $visionDeps
    & $modelPython -B "$project/train_local_gaps_v8.py" --root $lg8 --diagnosis $v8 --previous $v4 --model-snapshot $snapshot
    if ($LASTEXITCODE -ne 0) {throw 'Local training failed'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter "$lg8/train/local/adapter" --manifest "$dev/combined.jsonl" --output "$lg8/dev/local"
    if ($LASTEXITCODE -ne 0) {throw 'Development failed'}
    python -B -S "$project/train_local_gaps_v8.py" --root $lg8 --diagnosis $v8
    if ($LASTEXITCODE -ne 0) {throw 'Development scoring failed'}
    python -B -S "$project/audit_local_gaps_v8.py" --root $lg8 --diagnosis $v8
    if ($LASTEXITCODE -ne 0) { throw 'Post-decision audit failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```
