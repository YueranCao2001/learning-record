# 图表 LoRA v6 对照实验｜监督完整回答能否保住读数和差值

**完整回答监督在 200 步时已通过开发 7/7，后续复习没有改变这组开发回答。迁移检查只通过 2/3。** 在训练来源的新组合上，无标注图直接差值答对 7/12，低于基座的 8/12。按固定条件停在开发阶段。没有开启新独立验收，也未上传权重。

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#15-补上混合监督和单点复习之间的检查点) · [开发对照](#开发-77-的两条路线) · [迁移检查](#跨位置和问法的迁移检查) · [复算](#怎样复算)

## 先分清两个训练阶段的得失

[v5 的逐题结果](motion-v5.md#换题和换权重分别影响了什么)只能把问题定位到一段训练。这里补测中间检查点 `anchor`，仍用相同的 48 道主问题和 32 个探针，保留原提示、推理参数和格式化器。输入已经看过，只有故障归因价值。这三行都是原有 v4 权重，不涉及本轮训练得到的新权重。

| 检查点 | 无标注差值 /8 | 直接差值 /16 | 单点 /16 | 最大项 /16 | 主问题 /48 | 探针 /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 类别问法补练后 `names` | 5 | 10 | 15 | 14 | 39 | 24 |
| 混合监督后 `anchor` | 2 | 6 | 13 | 16 | 35 | 25 |
| 单点复习后 `read` | 3 | 7 | 13 | 16 | 36 | 24 |

- 第一段主问题改对 4 道、改错 8 道。差值改对 2 道、改错 6 道，另损失 2 道单点，补回 2 道最大项。只看最大项或探针，方向都会与主问题相反。
- 第二段只改变两条评分记录。`07-b` 问九点整比十二点整多多少盒，90 减 30 从 70 改对为 60。同一数列另一种配色的 `07-a-high` 从正确的 90 改错为 88。这次复习在 16 道独立单点主问题上没有净提升。

因此，先检验混合监督这 200 步。历史对照定位了退步发生的阶段，但这一阶段还同时涉及样本构成、训练顺序和优化参数，需要把它们固定住。

[历史检查点的 80 条新回答](results/2026-12-16/mask-v6/history/anchor/predictions.jsonl) · [三阶段逐条得失](results/2026-12-16/mask-v6/scores/history.json) · [含期望值的对照表](results/2026-12-16/mask-v6/scores/history.jsonl)

## 只改短差值的监督范围

从同一份 `names` 开始。旧路线复用[原训练记录](results/2026-12-16/response-v4/anchor/train/original/train-receipt.json)，新路线实际重新训练。两条路线的第一阶段各有 200 步，第二阶段各有 32 步。单样本更新，种子 608，每段重新建立 AdamW，权重衰减为 0，裁剪阈值为 1。逐步检查样本编号、参数来源、模型版本和运行配置。

| 训练内容 | 旧路线 | 新路线 |
| --- | --- | --- |
| 128 道无标注短差值 | 数字及后面的逗号和换行参与损失 | 回答的完整多行 JSON 及结束符参与损失 |
| 其余 72 道 | 24 道有标注差值、32 道读数、16 道最大项，均监督完整回答 | 完全相同 |
| 前 200 步，学习率 3.5e-5 | `anchor` | `full` |
| 再复习 32 道单点，学习率 4e-6 | `read` | `rehearsed` |

两条路线都不监督用户输入。仅将新路线的最后一个检查点作为候选。中间结果用于分析。检查点选择和后续条件见[固定方案](mask-plan-v6.json)。

### 梯度发生了什么变化

| 样本组 | 参与损失的词元数，旧 → 新 | 裁剪前梯度范数中位数，旧 → 新 | 范数超过 1 的步数，旧 → 新 |
| --- | ---: | ---: | ---: |
| 短差值 128 步 | 320 → 2,240 | 9.4817 → 1.3657 | 99 → 80 |
| 其他任务 72 步 | 1,283 → 1,283 | 0.0124 → 0.0132 | 14 → 16 |
| 后续单点复习 32 步 | 581 → 581 | 0.0073 → 0.0124 | 5 → 5 |

按样本更新时，每道短差值都产生一次优化步骤。只监督少量数字仍然可能产生较大的梯度。改变监督范围同时改变了数字在单题损失中的相对占比，以及结构、单位和结束符的训练信号。中位数下降不能直接换算成权重变化，也无法区分稀释数字损失与增加其他词元监督各自的贡献。

在 RTX 5070 上，从开始加载模型前的 GPU 同步到最后一步优化后同步，两段分别用时 60.591 秒和 12.762 秒。峰值已分配显存分别为 5,233,244,160 和 5,225,654,272 字节。不包含保存和推理时间。

[训练入口](train_mask_v6.py) · [200 步记录](results/2026-12-16/mask-v6/train/full/train-receipt.json) · [32 步记录](results/2026-12-16/mask-v6/train/rehearsed/train-receipt.json)

## 开发 7/7 的两条路线

| 检查点 | 无标注差值 /6 | 全部差值 /12 | 单点 /8 | 探针 /24 | 主问题 /24 | 通过项 /7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `names` | 4 | 10 | 7 | 16 | 21 | 5 |
| `anchor` | 5 | 11 | 5 | 18 | 20 | 5 |
| `read` | 5 | 11 | 7 | 18 | 22 | 7 |
| `full` | 5 | 11 | 7 | 18 | 22 | 7 |
| `rehearsed` | 5 | 11 | 7 | 18 | 22 | 7 |

五个检查点的主问题结构均为 24/24，最大项均为 4/4。最终候选的无标注和全部差值严格正确数各比基座多 1，读数严格正确、读数答值各多 1，探针答值多 2，数值题与探针的单位均未退步。

**能单独看到的改善是一对换色题。** `09-a/b` 都问“图中「飞鸟」有多少张？”，正确答案是 41。旧路线在 200 步后分别回答 40 和 42，复习后两次均为 41。新路线在 200 步后已两次答对。两张图使用同一数列，因此这只提供一个数列上的证据。

`full`、`rehearsed` 和 `read` 的 48 条开发原文逐字相同。`01-a` 仍把 10 答成 9，`07-b` 仍把 30 答成 28。新方案减少了在这组开发题上恢复读数的步骤，最终答对数没有超过旧方案。

[开发评分与梯度复核](results/2026-12-16/mask-v6/scores/dev.json) · [逐题对照](results/2026-12-16/mask-v6/scores/dev.jsonl) · [评分代码](score_mask_v6.py)

## 跨位置和问法的迁移检查

只在训练侧取原来的 6 个题材，另构造 12 个场景。每个场景画两张图，`a` 只给坐标轴，`b` 在相同位置加入点值标注。图型、配色、纵轴、问题、数列均不改。逐图问一次直接差值，再分开问高点和低点。合计 24 道主问题、48 个单点探针。没有把探针结果拼回模型的直接回答。

- 柱图与折线图、刻度间距 10 与 20、差值小于一格、等于一格或大于一格，三组条件全部交叉。每种标注条件下每档只有 4 题。
- 核对 35 个历史输入文件。12 个场景中的“来源与有序目标点”组合未作为原训练差值题出现，点值的大小顺序在同题材范围的对应图型中也未见过。原题材和横轴名称仍沿用训练来源。
- 新问法直接在题干中给出单位。不同题材各占 1 至 3 个场景，标注与无标注成对使用同一数列。不能把 72 次回答当作 72 个独立样本，也不能把本组成绩当作发布验收。

[场景与问法](build_transfer_v6.py) · [交叉核对](results/2026-12-16/transfer-v6/data/audit.json) · [输入顺序](results/2026-12-16/transfer-v6/data/combined.jsonl) · [判定代码](score_transfer_v6.py)

按[预先登记的条件](mask-plan-v6.json)，只看 `rehearsed` 能否进入后续回归。无标注差值、有标注差值和探针严格正确数须分别不低于同批基座。“三问都对”要求同张图的直接差值和两次单点回答全部正确，另作诊断。

| 权重 | 无标注 /12 | 有标注 /12 | 差值 /24 | 探针 /48 | 三问都对 /24 | 两种标注条件都答对差值 /12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 8 | 7 | 15 | 41 | 13 | 6 |
| 起点 `names` | 8 | 7 | 15 | 39 | 11 | 6 |
| 旧路线 `read` | 8 | 9 | 17 | 42 | 14 | 8 |
| 新路线 `rehearsed` | **7** | 9 | 16 | 42 | 13 | 7 |

**2/3 项迁移检查通过，暂不进入后续回归。** 统一格式后，候选相对基座改对 4 道、改错 3 道。四道改善只来自两组数列，三道损失都在无标注图上。原始严格正确数从 0 到 16，基座经格式化后已答对 15 道，因此模型在共同格式下净增一道。

| 差值跨度 | 无标注，基座 → 新路线 | 有标注，基座 → 新路线 |
| --- | ---: | ---: |
| 小于一格 | 1/4 → 2/4 | 0/4 → 2/4 |
| 等于一格 | 3/4 → 2/4 | 4/4 → 4/4 |
| 大于一格 | 4/4 → 3/4 | 3/4 → 3/4 |

### 三个例子说明为什么需要分开计分

| 无标注题 | 图中两点 | 两次单点回答 | 直接回答 | 含义 |
| --- | --- | --- | ---: | --- |
| `04-a`，绒布与锦缎 | 51、42 | 52、43 | 9 | 直接答对。两次读数各高 1，程序相减也会碰巧正确 |
| `09-a`，十五点与七点 | 30、20 | 30、20 | 12 | 两点都能单独读对，仍把相差一格答错 |
| `11-a`，第三轮与第五轮 | 115、35 | 115、35 | 90 | 大跨度也有直接错误，增加点值标注后仍答 90 |

8 道直接错题里，7 道能分别读对两个点。用读数做程序相减可答对 21/24，其中 1 道是误差抵消。程序结果只作诊断。即使三问都对和基座一样达到 13/24，也不能掩盖无标注图退步。

[四组评分和判定](results/2026-12-16/mask-v6/scores/transfer.json) · [逐题及读数诊断](results/2026-12-16/mask-v6/scores/transfer.jsonl)

## 复习是否让两种训练路线都受益

保存[原迁移判定](https://github.com/YueranCao2001/learning-record/commit/11f8c922f4cebe11cc06882a337a67f84117b8c0)后，再让两份 200 步权重各回答同一批 72 个问题。以下比较用于判断该在哪个阶段继续排查，不替换本轮预定候选。

| 训练路线 | 无标注差值 /12 | 有标注差值 /12 | 直接差值 /24 | 探针 /48 | 三问都对 /24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 混合监督 200 步 | 8 | 9 | 17 | 43 | 15 |
| 混合监督再复习 32 步 | 8 | 9 | 17 | 42 | 14 |
| 完整回答监督 200 步 | 8 | 9 | 17 | 44 | 16 |
| 完整回答监督再复习 32 步 | 7 | 9 | 16 | 42 | 13 |

**固定 200 步，替换监督范围。** 两组都是 17/24。完整回答监督让 `09-a` 从 10 改错为 12，同时让 `11-a` 从 90 改对为 80。两题的增减相互抵消。带标注的 `11-b` 则从 98 变成 78，仍然错误。

**固定完整回答监督，追加单点复习。** `09-a` 仍答 12。`11-a` 从正确的 80 退回 90，`11-b` 也改成 90。高点探针 `06-a-high` 将 100 改错为 99，低点探针 `10-a-low` 将 55 改错为 56。两条路线都在复习后丢掉了 `06-a-high`，适合作为后续回归案例。

**读数复习有条件地起作用。** 它恢复了原路线开发集的换色读数，对新路线开发回答没有影响，却让新路线在迁移题上少答对一道差值和两个探针。第 200 步的表现值得单独验证。目前只有一个训练种子、12 个场景，且这些题已被用于诊断。不能根据这张表改选检查点并宣称通过。

[中间权重对照](results/2026-12-16/mask-v6/post/audit.json) · [逐题记录](results/2026-12-16/mask-v6/post/paired.jsonl) · [复核脚本](audit_mask_v6.py)

### 下一步

先验证完整回答监督在第 200 步停止能否稳定保住迁移效果。将“是否追加 32 步单点复习”作为唯一变量，保留两份权重，事先指定 200 步模型为待验证对象。用另一组未参与训练和比较的训练来源场景复核，分别统计不同刻度跨度下的改对和改错。保留开发 7/7 与迁移分项检查，全部通过再复核重载及三批旧题。旧 v3 至 v5 只作回归。新的独立验收仍须通过原 9 项、新增 7 项和重载检查。

128 道短差值的正确答案只有 4、9、10、20、40 五个数。若停止时间的对照仍不能解决无标注图退步，下一项实验再单独扩大差值覆盖。两个变量分开验证。

## 怎样复算

### 从仓库复算，无需 GPU

在仓库根目录运行。脚本用 Python 3.12 标准库，校验历史权重摘要、训练顺序、样本和推理设置，重新解析每条原始回答。退出码 0 表示成绩复现，能否进入后续回归另看 `may_check_regression`。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16"
python -B -S "$project/build_transfer_v6.py" --root "$archive/transfer-v6"
if ($LASTEXITCODE -ne 0) { throw 'Panel changed' }
python -B -S "$project/test_transfer_v6.py"
if ($LASTEXITCODE -ne 0) { throw 'Panel tests failed' }
python -B -S "$project/test_mask_v6.py"
if ($LASTEXITCODE -ne 0) { throw 'Training or scoring tests failed' }
python -B -S "$project/audit_mask_v6.py" --root "$archive/mask-v6" --replay
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }
```

### 从本地权重重新训练和生成

沿用[v4 的本地运行环境](response-v4.md#从已有权重重新推理)。需准备 `$snapshot`、`$modelPython`、`$visionDeps`、`$renderPython` 和 `$font`。令 `$work` 指向新的工作目录，`$v4` 指向原始 v4 工作目录，含训练图和原始 adapter。另需 `$dev` 和 `$hold5`，分别指向 v3 的开发图片目录和 v5 的 `fresh-v5` 根目录。原权重和图片未提交到 GitHub。重新生成的结果另行保存，不能覆盖冻结收据。

```powershell
$v6 = "$work/mask-v6"
$transfer = "$work/transfer-v6"
$anchor = "$v4/anchor/train/original/adapter"
$names = "$v4/follow/train/names/adapter"
$prior = "$v4/reads/train/read/adapter"
$manifest5 = "$hold5/data/holdout/combined.jsonl"
$oldPath = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v6) { throw 'Use a fresh directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_transfer_v6.py" --root $transfer --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Panel generation failed' }
    $env:PYTHONPATH = $visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter $anchor --manifest $manifest5 --output "$v6/history/anchor"
    if ($LASTEXITCODE -ne 0) {throw 'anchor post-check failed'}
    foreach ($arm in @('full','rehearsed')) {
        & $modelPython -B "$project/train_mask_v6.py" --root $v6 --previous $v4 --model-snapshot $snapshot --arm $arm
        if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
    }
    foreach ($arm in @('full','rehearsed')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter "$v6/train/$arm/adapter" --manifest "$dev/combined.jsonl" --output "$v6/dev/$arm"
        if ($LASTEXITCODE -ne 0) { throw 'Development failed' }
    }
    python -B -S "$project/score_mask_v6.py" --root $v6
    if ($LASTEXITCODE -ne 0) { throw 'Development scoring failed' }
    python -B -S "$project/build_transfer_v6.py" --root $transfer
    if ($LASTEXITCODE -ne 0) {throw 'Transfer mismatch'}
    foreach ($arm in @('base','names','read','rehearsed')) {
        $extra = @()
        if ($arm -eq 'names') { $extra = @('--adapter',$names) }
        if ($arm -eq 'read') { $extra = @('--adapter',$prior) }
        if ($arm -eq 'rehearsed') { $extra = @('--adapter',"$v6/train/rehearsed/adapter") }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$transfer/data/combined.jsonl" --output "$v6/transfer/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Transfer generation failed' }
    }
    python -B -S "$project/score_transfer_v6.py" --root $v6
    if ($LASTEXITCODE -ne 0) { throw 'Transfer scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

### 复核后续的中间检查点

仅在复现迁移未通过的判定后运行。先重放原判定，再独立推理，原有结果文件保持不变。

```powershell
$oldPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/score_transfer_v6.py" --root $v6 --replay
    if ($LASTEXITCODE -ne 0) { throw 'Decision changed' }
    foreach ($stage in @('anchor','full')) {
        $adapter = if ($stage -eq 'anchor') { $anchor } else { "$v6/train/full/adapter" }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter $adapter --manifest "$transfer/data/combined.jsonl" --output "$v6/post/$stage"
        if ($LASTEXITCODE -ne 0) { throw 'Post-decision diagnostic failed' }
    }
    python -B -S "$project/audit_mask_v6.py" --root $v6
    if ($LASTEXITCODE -ne 0) { throw 'Post-check failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```
