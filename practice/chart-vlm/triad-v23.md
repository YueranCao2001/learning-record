# 同图练三问能否改善直接求差

**2026-12-17 · v23 通过开发 7/7，迁移 2/3，未结项。** 预先指定的同图组在新图上多答对 4 道无标注差值题、10 道单点读数题，但少答对 2 道全标注差值题。三项单独判定，全标注退步就停止。[协议](triad-plan-v23.json) · [开发判定](results/2026-12-17/triad-v23/scores/dev.json) · [迁移判定](results/2026-12-17/triad-v23/scores/transfer.json) · [逐题记录](results/2026-12-17/triad-v23/scores/transfer.jsonl)

## 1. 用相同的答案检验图像复用

[上一轮](transfer-v21.md)的场景 11 暴露了一个问题。带标注时，模型能分别读出三个点，却无法给出彼此吻合的三个差值。如果同一张图反复对应三个问题，模型会更好地关联目标点吗？

把三个目标值从大到小记为 H、M、L。每次推理只问一道原题，长差为 H−L，两个短差分别为 H−M 和 M−L。另问三个单点，只用于定位。没有把单点答案送回求差问题。每张图的三道差值都通过格式化后的严格判分，才计作一张全对。

| 训练样例 01 | 三次使用同图 triad | 每问换图 cross | 答案 |
| --- | --- | --- | ---: |
| H−L | 3, 13, 59, 76, 6 | 3, 13, 59, 76, 6 | 10 |
| H−M | 3, 13, 59, 76, 6 | 3, 13, 48, 59, 6 | 7 |
| M−L | 3, 13, 59, 76, 6 | 3, 13, 38, 62, 6 | 3 |

三个目标数是 13、6、3。右侧的两张变体图只换了另两个点，保持五点相对排序。32 组共 96 道题，两臂有 32 张输入完全相同，另 64 道只改干扰点。两组的题面、单位、答案、配色、标注和打乱后的训练顺序相同。triad 实际使用 32 张不同的图，cross 使用 96 张。图像复用与干扰点多样性同时变化，实验只能比较两种数据组织方式。

- 两组从同一个 v21 late 权重重新启动 AdamW。Qwen3-VL-2B-Instruct，28 层语言注意力的 Q/K/V/O 投影，LoRA 秩 8，alpha 16，可训练参数 3,211,264。RTX 5070，BF16、SDPA，每步一题，学习率 4e-6，种子 608，各训练 96 步，完整多行 JSON 各监督 1,684 个 token。三问分开训练，损失函数没有强制三者相加。
- 柱状图、折线图各半，刻度 10、20 各半，标注开关各半。8 个组合各 4 组数列。小于一格的差值占 76/96，在刻度 10 下为 28/48，在刻度 20 下为 48/48。不同刻度下的差异同时受题型分布影响。
- 生成前核对 89 份历史清单。96 对训练目标都没被历史题直接问过，其中 11 对曾在其他旧图中共同出现。未使用场景 11 的错答作为训练样本。训练、开发和评估都是在合成中文图表上实际运行本地模型。

[数据与排重](results/2026-12-17/triad-v23/data/audit.json) · [同图训练日志](results/2026-12-17/triad-v23/train/triad/train-receipt.json) · [换图训练日志](results/2026-12-17/triad-v23/train/cross/train-receipt.json)

## 2. 同为 7/7，开发题的得失不同

| 权重 | 无标注差值 /6 | 差值 /12 | 读数 /8 | 最大项 /4 | 追问 /24 | 主问题严格正确 /24 | 原始格式合规 /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v21 late 起点 | 6 | 12 | 8 | 4 | 16 | 24 | 24 |
| cross | 5 | 11 | 7 | 4 | 18 | 22 | 24 |
| triad | 5 | 11 | 7 | 4 | 18 | 22 | 24 |

两组训练后的 48 条回答逐条相同。与起点相比，主问题 v3-dev-01-a 从 10 变为 9，v3-dev-07-b 从 30 变为 28，均由对变错。追问净增加 2 题。七项门槛与同批底模比较，因而开发通过和相对起点退步可以同时发生。只允许预先指定的 triad 进入迁移。[开发明细](results/2026-12-17/triad-v23/scores/dev.jsonl)

## 3. 在相同旧图上检查三道题是否一起答对

主比较用 v21 已经评估过的 16 组数列，每组两种视图。两臂逐题各对 43/96，三问同时正确都为 6/32。32 张图里没有一张从三问未全对变成全对，也没有反向变化。两个视图共享数列，不能把它们当成 32 个独立数列来估计泛化。

| 权重 | 无标注求差 /48 | 全标注求差 /48 | 三问全对（无 / 有标注，各 16） | 两点都读对却答错（无 / 有标注） |
| --- | ---: | ---: | --- | --- |
| 底模 | 7 | 33 | 0 / 4 | 3/3、15/48 |
| v21 late | 6 | 31 | 1 / 5 | 4/5、17/48 |
| cross | 10 | 33 | 1 / 5 | 4/8、15/48 |
| triad | 11 | 32 | 1 / 5 | 4/7、16/48 |

对照 cross，triad 在无标注场景 07 的 M−L 从 6 改到正确的 5，在全标注场景 03 的 M−L 却从正确的 5 改成 7。两处变化互相抵消。旧图场景 11 的三个标注读数仍然全对，起点和两个训练组也都回答了同样的 16、16、4。

还有一个容易漏掉的情况。无标注场景 01 的 triad 回答为 9、3、6，满足 3 + 6 = 9，但正确答案是 8、2、6。这样的自洽错答在无标注图里出现 4/16 次。把算式是否闭合作为唯一标准会高估能力。

![v21 旧图上三个直接差值的逐场景对照](results/2026-12-17/triad-v23/scores/seen.svg)

[旧图逐题结果](results/2026-12-17/triad-v23/scores/seen.jsonl) · [整图统计](results/2026-12-17/triad-v23/scores/seen.json)

## 4. 迁移题如何冻结

训练记录和开发判定固定后，第一次沿用 v21 的全部排序，排题器未找到解，在渲染和推理前停止。排除 1,491 对历史目标与 2,011 对训练共现后，刻度 10 下有五个场景需要同时满足两个短差各小于一格、长差大于一格。原先两个干扰点分别放在三点上方和下方，要求 L ≥ 5、H ≤ 75，目标还不能落在整刻度上。枚举只剩 (32, 24, 21)、(59, 52, 44)、(71, 65, 59) 三组，无法填满五个场景。

在产生任何新图预测前，场景 02 把一个干扰点移到上方，场景 03 则移到下方，分别容纳 (15, 7, 2) 和 (79, 71, 66)。其余 14 个场景保持五点排序。所有题保留目标位置、问题、单位、图形、刻度、标注开关及每个差值相对一格的大小关系。变更写入 [changed_ranks](results/2026-12-17/triad-v23/transfer/data/audit.json)，判分和入选条件保持原样。

- 16 组新数列各渲染有、无标注两张图。两次渲染的 32 张图逐张哈希一致。每张图 3 道差值和 3 道读数，共 192 道。新旧数列的 80 个位置值都变了，但独立差值答案只变了 13/48。
- 48 个目标数对均未在历史题中作为目标出现，且与本轮两组训练和核对的父训练池共现数对零交集。其中 24 对曾在其他历史图上共同出现。题面仍来自已用模板，这轮只检验换数迁移。
- [题目清单](results/2026-12-17/triad-v23/transfer/data/combined.jsonl)的 SHA-256 为 `98fb3e5bb5f92625fa120c4c0c4e93d949e6451019dbb6fa7c210e8b249e7f12`。

## 5. 迁移为什么只过两项

| 原指标 | 底模 | triad | 错转对 | 对转错 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无标注求差 | 5/48 | 9/48 | 5 | 1 | 通过 |
| 全标注求差 | 29/48 | 27/48 | 3 | 5 | 未通过 |
| 单点读数 | 55/96 | 65/96 | 10 | 0 | 通过 |

两种标注下的求差合并会得到 36 对 34，掩盖全标注的回退。全标注下两边 48 次独立读数全对，三道求差都对的图却从 3/16 降至 2/16。逐次去掉一个完整场景，另外 15 个场景上 triad 相对底模的全标注答对数仍少 1 至 4 题。仅看未调整排序的 14 个场景，triad 为 23/42，底模为 24/42。以上是事后敏感性检查，正式结果使用全量数据。

### 先找出五道退步题

正式判定落盘后，再用同一批图运行起点和 cross。下表记录格式化后的数值，单位都正确。题号省略共同前缀 `triangle-v23-`，b 表示全标注。

| 题号 | 题目 | 底模 | v21 late | cross | triad |
| --- | --- | ---: | ---: | ---: | ---: |
| 01-b-ml | 29 − 23 = 6 | 6 | 4 | 6 | 4 |
| 03-b-ml | 71 − 66 = 5 | 5 | 4 | 4 | 4 |
| 04-b-ml | 52 − 44 = 8 | 8 | 7 | 7 | 7 |
| 05-b-hl | 59 − 53 = 6 | 6 | 2 | 2 | 2 |
| 06-b-hm | 63 − 62 = 1 | 1 | 4 | 4 | 4 |

这五道退步在起点就存在。换图组仅救回第一道，在全标注题上仍为 28/48。triad 与起点同为 27/48，严格正确的逐题集合完全相同。部分错误数字发生变化，例如 09-b-ml 的正确差值为 3，起点答 23，triad 答 2。这个变化不能算救回一道题。

| 拆分 | 底模 | v21 late | cross | triad |
| --- | ---: | ---: | ---: | ---: |
| 全标注，刻度 10 | 15/24 | 11/24 | 12/24 | 11/24 |
| 全标注，刻度 20 | 14/24 | 16/24 | 16/24 | 16/24 |
| 无标注，刻度 10 | 5/24 | 8/24 | 10/24 | 9/24 |
| 无标注，刻度 20 | 0/24 | 1/24 | 0/24 | 0/24 |
| 单点读数 | 55/96 | 61/96 | 65/96 | 65/96 |

刻度 10 的全标注题净少 4 道，刻度 20 净多 2 道。另一方面，无标注刻度 20 的求差中，两边都没答对任何一道，说明达到相对门槛仍可能伴随很低的绝对正确率。不能据此把问题归因于刻度本身。

[四组逐题表](results/2026-12-17/triad-v23/scores/trace.jsonl) · [分层得失与逐场景剔除](results/2026-12-17/triad-v23/scores/trace.json) · [三问统计](results/2026-12-17/triad-v23/scores/triad.json)

## 6. 是否只要改 JSON 开头就能救回这五题

在全标注 48 道求差题上，底模的原回答都带 Markdown 代码围栏，triad 都直接输出 JSON。格式化器能移除外层围栏，但生成数字时模型已经读过自己输出的前缀。为区分这种影响，做了两项额外检查。它们不改变验收答案。

1. **固定前缀。** 对每张图的每道求差题分别输入两种开头，都停在 answer 的数值之前。对底模和 triad 各执行 96 次无缓存前向，记录全词表最高分词元和十个数字的分数。没有喂入真值。这里只检查第一位，例如正确答案 13 的首位是 1，答 19 也会被算作首位正确。
2. **从原提示完整生成。** 不给前缀，按原配置重新贪心生成，额外保存首位生成分数。两组各 48 条原始文本和生成长度全部复现。这是对已见迁移题的诊断，未启动后续开发集重载验收。

| 首位答对数 | 固定纯 JSON | 固定带围栏 JSON | 原提示完整生成 |
| --- | ---: | ---: | ---: |
| 底模 | 34/48 | 34/48 | 35/48 |
| triad | 31/48 | 31/48 | 30/48 |

总数相同仍可能改答。切换开头后，底模有 3 题首位发生变化，triad 有 2 题。重点检查五道从对变错的题，下面给出**正确数字分数减原错答数字分数**。分数是模型输出的 logits，负数表示更偏向错答。五题的正确值和错答都是一位数。

| 题号 | 正确 / 错答 | triad 纯 JSON | triad 带围栏 | triad 完整生成 | 底模完整生成 |
| --- | --- | ---: | ---: | ---: | ---: |
| 01-b-ml | 6 / 4 | +0.25 | +1.25 | 0.00 | +4.75 |
| 03-b-ml | 5 / 4 | −2.00 | −1.75 | −2.25 | +0.75 |
| 04-b-ml | 8 / 7 | −2.50 | −0.75 | −2.75 | +1.50 |
| 05-b-hl | 6 / 2 | −0.75 | −0.50 | −0.75 | +3.00 |
| 06-b-hm | 1 / 4 | −4.25 | −3.00 | −4.50 | +4.00 |

**四道题在三种测量下都更偏向错误数字。** 对 01-b-ml，完整生成时 6 和 4 的分数都是 38.75，实际选出 4。纯 JSON 整段输入却选出 6。底模 05-b-hm 也有类似差异，固定原生前缀时 2 与 3 同为 41.75，完整生成时 3 高出 0.25。整段计算与逐词生成的数值路径不同，仅凭这两例无法确认具体算子或精度原因。正式分数只认原始生成。

[固定前缀的分数](results/2026-12-17/triad-v23/scores/prefix.json) · [完整生成与逐题分数](results/2026-12-17/triad-v23/scores/decode.json)

## 7. 本轮决定与后续实验

保留 v21 与 v23 的本地权重和本次失败记录。正式流程停在全标注差值，未执行开发集重载、v3/v4/v5 回归、新独立验收或 Hugging Face 发布。换图组也未达到全标注底模水平。单次训练种子和 16 组迁移数列不足以证明同图复用永远无效。

下一轮先检验能否保住底模已经会做的全标注求差。仅用训练池新图，固定 v21 起点、数据和步数，比较原训练与增加首位数字保护的训练。只对训练图中底模本来就答对的差值施加保护，检查是否同时损伤无标注题和读数。v23 新图转为已见回归样本，五道退步题不进训练。候选先过开发 7/7 和格式保护，再用事前冻结规则的新题逐项对照底模，三项全部通过才允许重载与回归。

具体做法是先在独立于评估的训练图上记录底模答对的题目。两组沿用同一批训练样本和完整 JSON 监督，实验组额外约束首位正确数字相对其他数字的分差。先查训练池里符合条件的样本覆盖和分数分布，再固定保护强度。统计原先答对的题丢了几道、原先答错的题救回几道，同时保留多位数的完整答案判分。这个方案尚未训练。

本轮归档含 192 步新训练、1,248 条原问题生成、192 次固定前缀前向、96 条完整复跑。第一次完整复跑的校验代码用模型名查找前缀，因键名不匹配中断。修正为先映射到实际格式后重跑，表中仅使用修正后可验证的记录。全套发现 548 项测试，其中 544 项通过、4 项跳过。另在对应的数据与训练环境运行三组共 15 项测试，均通过。这些测试验证代码和记录的一致性，模型质量仍以第 5 节为准。

## 8. 复算与重跑

### 用已提交的输出复算

从仓库根目录运行。Python 3.12 的标准库即可核对归档，不需要下载权重或读取本机缓存。复算会检查清单、训练与推理回执、逐题输出、迁移判定、四组对照和首位记录。GPU 上的训练和前向计算需要另行重跑。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-17/triad-v23"
python -B -S "$project/train_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'train_triad_v23' }
python -B -S "$project/audit_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'audit_triad_v23' }
python -B -S "$project/plot_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'plot_triad_v23' }
python -B -S "$project/transfer_triad_v23.py" --root "$arc" --score --replay
if ($LASTEXITCODE) { throw 'transfer_triad_v23' }
python -B -S "$project/trace_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'trace_triad_v23' }
python -B -S "$project/prefix_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'prefix_triad_v23' }
python -B -S "$project/decode_triad_v23.py" --root "$arc" --replay
if ($LASTEXITCODE) { throw 'decode_triad_v23' }
```

### 本地训练与推理

沿用 [v21 本地环境](transfer-v21.md)及其 late 权重。准备渲染用的 `$renderPython`、模型环境 `$modelPython`、视觉依赖 `$visionDeps`、字体 `$font`、本地底模快照 `$snapshot`、开发集 `$dev` 及含原图的 `$v21` 目录。将 `$v23` 指向一个未使用的路径，禁止覆盖已存的回执。下列命令复现本次实际分支，正式评估只使用底模和 triad。

```powershell
$project = 'practice/chart-vlm'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $null
& $renderPython -B "$project/build_triad_v23.py" --root $v23 --font $font
if ($LASTEXITCODE) {throw 'training data'}
$env:PYTHONPATH=$visionDeps
foreach ($arm in @('triad','cross')) {
    & $modelPython -B "$project/train_triad_v23.py" --root $v23 --arm $arm --parent "$v21/variants/late/adapter" --model-snapshot $snapshot
    if ($LASTEXITCODE) {throw 'train'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v23/dev/$arm" --adapter "$v23/train/$arm/adapter"
    if ($LASTEXITCODE) {throw 'dev answers'}
}
python -B -S "$project/train_triad_v23.py" --root $v23
if ($LASTEXITCODE) {throw 'dev score'}
$env:PYTHONPATH=$visionDeps
foreach ($arm in @('triad','cross')) {
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v21/transfer/data/combined.jsonl" --output "$v23/post/$arm" --adapter "$v23/train/$arm/adapter"
    if ($LASTEXITCODE) {throw 'seen'}
}
python -B -S "$project/audit_triad_v23.py" --root $v23
if ($LASTEXITCODE) {throw 'audit'}
if (!(Get-Content "$v23/scores/dev.json" -Raw -Encoding utf8 | ConvertFrom-Json).may_check_transfer) { throw 'development' }
$env:PYTHONPATH=$null
& $renderPython -B "$project/transfer_triad_v23.py" --root $v23 --font $font
if ($LASTEXITCODE) {throw 'freeze panel'}
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v23/transfer/data/combined.jsonl" --output "$v23/transfer/base"
if ($LASTEXITCODE) {throw 'base answers'}
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v23/transfer/data/combined.jsonl" --output "$v23/transfer/triad" --adapter "$v23/train/triad/adapter"
if ($LASTEXITCODE) {throw 'triad answers'}
python -B -S "$project/transfer_triad_v23.py" --root $v23 --score
if ($LASTEXITCODE) {throw 'transfer score'}
if ((Get-Content "$v23/scores/transfer.json" -Raw -Encoding utf8 | ConvertFrom-Json).may_check_reload) { throw 'separate reload required' }
```

### 事后诊断的运行边界

额外对照用以下命令生成。事后分析脚本锁定了本次迁移判定和相应预测的 SHA-256，完整重跑会因耗时字段等差异产生新哈希。新运行需要单独审阅并冻结其证据，不应覆盖本次记录或跳过校验。归档验证使用上面的 `--replay`。

```powershell
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v23/transfer/data/combined.jsonl" --output "$v23/extra/parent" --adapter "$v21/variants/late/adapter"
if ($LASTEXITCODE) {throw 'triad answers'}
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v23/transfer/data/combined.jsonl" --output "$v23/extra/cross" --adapter "$v23/train/cross/adapter"
if ($LASTEXITCODE) {throw 'triad answers'}
python -B -S "$project/trace_triad_v23.py" --root $v23
if ($LASTEXITCODE) {throw 'trace'}
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/prefix_triad_v23.py" --root $v23 --model-snapshot $snapshot
if ($LASTEXITCODE) {throw 'prefix probe'}
$env:PYTHONPATH=$visionDeps
& $modelPython -B "$project/decode_triad_v23.py" --root $v23 --model-snapshot $snapshot
if ($LASTEXITCODE) {throw 'prefix probe'}
python -B -S "$project/plot_triad_v23.py" --root $v23
```
