# 图表 LoRA v7｜提前停止和扩大差值范围的两次验证

**换一批数列后，原先的提前停止优势消失。** 第 200 步模型通过开发 7/7，迁移检查仅 2/3。扩大差值范围的另一次训练通过开发 5/7。两次均未进入新的独立验收。保留原判定，未发布权重。

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#18-复习的收益能否换一批数列重现) · [停训对照](#换数列后复习的影响变了) · [训练分布](#扩大训练差值的取值范围) · [复算](#复算与重跑)

## 第 200 步是否值得单独保留

[上一轮](mask-v6.md#复习是否让两种训练路线都受益)在保存判定后，才发现 `full` 的迁移差值为 17/24，`rehearsed` 为 16/24。由于已经看过两份结果，这次先[登记候选与条件](stop-plan-v7.json)，再换数列。唯一候选是 `full`。基座用于给出同题参照，`rehearsed` 只回答追加 32 步读数训练改变了哪些答案。

| 变量 | 如何控制 |
| --- | --- |
| 起点和训练 | 两份权重共享同一段 200 步训练，完整回答监督，学习率 3.5e-5。对照组从该权重继续用 4e-6 复习 32 个单点读数 |
| 开发条件 | 复算原始七项开发检查、至少 23/24 条结构合格及最大项不低于基座。两份权重均为 7/7，结构 24/24，最大项 4/4 |
| 数据 | 固定上轮 12 个题材与位置组合、问题文本、颜色、图型和刻度跨度分类。每个组合重新取两组数列，种子 161207 |
| 标注对照 | 同一数组分别画有标注和无标注图。每张图独立询问一次差值、一次高点和一次低点 |
| 进入回归 | 统一格式后，无标注差值、有标注差值和单点探针的严格正确数须分别不低于基座。任一项退步就停。不能改选复习后的检查点 |
| 发布条件 | 进入回归后还需重载和三批已见题复核。只有另外冻结的新独立题才可用于原 9 项、新增 7 项验收 |

### 新数列怎样生成

`on` 组令较低的目标点恰好处于刻度线上，`off` 组令较低的目标点落在两条线之间。每组均有柱图和折线图、10 和 20 两种刻度间距。短差值小于一格，等距差值为一格，长差值为两到四格。两组各 12 条数列、24 张图、72 个问题。两个组的其余点和部分差值也发生了变化，因此组间得分只能用来描述难度，不能直接解释为某个低点移动带来的效果。

对生成器做了两遍独立渲染，逐张核对图片摘要和清单。已排除历史数列、图片以及同一题材使用过的点值大小顺序。问题文本按设计重复，替换的是图中数字。只有 24 组数列，不能把同图三问、同数列两种标注算成六个独立样本。

[冻结提交](https://github.com/YueranCao2001/learning-record/commit/cad2f944f2bec1c1476069b0a8ea79346bd80b9d) · [生成器](build_stop_v7.py) · [数据摘要](results/2026-12-16/panel-v7/data/audit.json) · [144 个输入](results/2026-12-16/panel-v7/data/combined.jsonl) · [评分程序](score_stop_v7.py)

## 换数列后，复习的影响变了

| 检查点 | 无标注差值 /24 | 有标注差值 /24 | 直接差值 /48 | 探针 /96 | 三问全对 /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基座 | 11 | 15 | 26 | 73 | 20 |
| 第 200 步 `full` | 13 | **13** | 26 | 80 | 21 |
| 第 232 步 `rehearsed` | 15 | 15 | 30 | 82 | 24 |

第 200 步通过 2/3 项。两道有标注题的净损失触发停止条件。第 232 步在这一批题上的三个计数均不低于基座，上轮它却在无标注图上退步。不能在两批题上分别挑出表现更好的检查点，再把结果拼成一次通过。

| 追加 32 步前后 | 差值变化 | 单点探针变化 | 三问全对变化 |
| --- | ---: | ---: | ---: |
| 上轮 12 组数列 | 17 → 16 /24 | 44 → 42 /48 | 16 → 13 /24 |
| 本轮低点落在刻度线 | 14 → 16 /24 | 47 → 47 /48 | 13 → 15 /24 |
| 本轮低点在刻度之间 | 12 → 14 /24 | 33 → 35 /48 | 8 → 9 /24 |

本轮复习后，差值改对 4 道、改错 0 道。改对的两道有标注题为 `on-03-b` 的 60 减 30 和 `on-10-b` 的 140 减 120。另两道无标注题为 `off-01-a` 的 20 减 18 和 `off-05-a` 的 36 减 26。探针改对的两条来自同一张 `off-12-a`，另两条探针的错误数值发生变化，仍未答对。

[三份推理的汇总和判定](results/2026-12-16/stop-v7/scores/transfer.json) · [逐题读数与差值](results/2026-12-16/stop-v7/scores/transfer.jsonl)

### 从基座到第 200 步，差值总分为什么不动

基座的原始输出严格正确 0/48，经同一格式化器处理后为 26/48。第 200 步的原始严格正确和格式化后正确均为 26/48。相同格式下，模型改对 7 道，也改错 7 道。单点探针则改对 7 道，没有改错。七道改善全在无标注图。

| 跨度 | 无标注，基座 → 第 200 步 | 有标注，基座 → 第 200 步 | 两类合计改对 / 改错 |
| --- | ---: | ---: | ---: |
| 小于一格 | 0/8 → 1/8 | 3/8 → 1/8 | 1 / 2 |
| 等于一格 | 6/8 → 6/8 | 6/8 → 5/8 | 1 / 2 |
| 大于一格 | 5/8 → 6/8 | 6/8 → 7/8 | 5 / 3 |

**有标注题可以把读数和直接差值分开。** 两个模型对有标注图的 48 个探针都能答对。第 200 步在这一组的直接差值却改对 2 道、改错 4 道。以下四道均能分开读对两点，基座直接答对，候选直接答错。

| 题目 | 两点读数 | 正确差值 | 第 200 步直接回答 |
| --- | --- | ---: | ---: |
| `on-01-b`，腰包与帆布包 | 36、30 | 6 | 4 |
| `off-01-b`，腰包与帆布包 | 20、18 | 2 | 5 |
| `on-03-b`，棉布与锦缎 | 60、30 | 30 | 29 |
| `off-09-b`，十五点与七点 | 48、38 | 10 | 9 |

全体 22 道直接差值错误中，17 道的两个点都能分别读对。程序相减能答对 42/48，其中 4 道是两边的读数偏差互相抵消。三次独立提问可能产生不同的行为，无法据此确定模型在直接作答时已经正确提取了两个数字。程序结果不参加验收。

## 扩大训练差值的取值范围

上一组只检验何时停训。这一组回到 `names`，另跑 200 步完整回答监督，在相同步数比较训练数据。只登记了一种替代分布。数列由训练素材生成，生成时不读取迁移答卷。训练前核对原方案已停止，再核对 16 份开发、回归及迁移输入的图片和数列没有交叉。

| 控制项 | 实际处理 |
| --- | --- |
| 训练设置 | 保持来源权重、模型版本、学习率 3.5e-5、AdamW、种子 608 和样本更新顺序。两条路线都使用完整多行 JSON 监督 |
| 保持原样 | 72 道有标注差值、单点和最大项任务逐行相同。其余 128 行保留题材、问法、颜色、目标点位、无关点和重复次数 |
| 改变的内容 | 32 个场景重新画 96 张图，其中 32 行按原规则重复。128 行中 88 个正确答案改变，差值从 5 种扩至 29 种 |
| 分布约束 | 小于、等于、大于一格各有 64、32、32 行。按图型和刻度保留低点直方图，三个跨度组的平均差值也保持不变 |
| 仍有的差异 | 为避免原图重复，组内重排低点。32 个场景中有 2 个改变了低点是否位于半格，数字总位数增加 16。结果只能归因于这组数据改动整体 |

[训练图生成](build_spread_v7.py) · [分布与输入核验](results/2026-12-16/spread-v7/data/audit.json) · [训练清单](results/2026-12-16/spread-v7/data/manifest.jsonl) · [训练与打分](train_spread_v7.py)

### 成本与优化信号

本轮在 RTX 5070 上从加载模型前同步至最后一次更新后同步，共 59.299 秒，GPU 峰值已分配 5,233,244,160 字节。不含保存和后续推理。完整回答参与损失的词元从 3,523 增至 3,539。128 步差值训练中，裁剪前梯度范数中位数从 1.37 升至 2.78，超过 1 的步数从 80 增至 104。训练信号变化不等于模型答对了更多题。

### 开发结果和一个会被均值掩盖的问题

| 训练版本 | 无标注差值 /6 | 全部差值 /12 | 单点 /8 | 探针 /24 | 主问题 /24 | 通过项 /7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座，统一格式 | 4 | 10 | 6 | 16 | 20 | — |
| 原分布，200 步 | 5 | 11 | 7 | 18 | 22 | 7 |
| 新分布，200 步 | 4 | 10 | 7 | 16 | 21 | 5 |

新分布的原始结构仍为 24/24，最大项 4/4。两项差值都只追平基座，未达到净增一道的条件。按登记规则在开发阶段停止。新权重未用于下一轮迁移、回归或独立验收。

- `01-a` 中 65 减 55 从错答 9 改对为 10。
- `05-a/b` 中 101 减 92 从正确的 9 改错为 10。两题是同一数列换色，这一次失误同时影响无标注和全部差值两个分项。
- `03-a/b` 的高点从正确的 64 读成 63，低点从 12 改为 13，真实低点是 14。两个高点错误让探针从 18 降到 16。

每种刻度只有 16 张不同的短差值图，每张重复一次。下表统计的是进入训练的次数。承载差值的图像数为对应次数的一半。

| 每格 | 短差值分布 | 均值 | 奇数 / 偶数出现次数 | 半格减一、半格、半格加一 |
| --- | --- | ---: | ---: | ---: |
| 10 | 原分布 | 4 | 0 / 32 | 32、0、0 |
| 10 | 新分布 | 4 | 16 / 16 | 8、4、4 |
| 20 | 原分布 | 9 | 32 / 0 | 32、0、0 |
| 20 | 新分布 | 9 | 0 / 32 | 0、4、0 |

最后一行使用 2、4、6、8、10、12、14、16 各四次，均值正好为 9，却一次也没有训练答案 9。只检查全局的 29 种取值或各组的均值都看不出这个缺口。这与 `05-a/b` 的退步相符。由于其他数列和标签频次也变了，尚不能认定奇偶性是唯一原因。

[训练收据](results/2026-12-16/spread-v7/train/spread/train-receipt.json) · [开发判定](results/2026-12-16/spread-v7/scores/dev.json) · [逐题结果](results/2026-12-16/spread-v7/scores/dev.jsonl) · [分组频次与改错清单](results/2026-12-16/spread-v7/scores/support.json) · [频次复核程序](audit_support_v7.py)

### 接下来验证什么

下一轮先在训练来源单独设计半格附近的数值对照。对每种刻度同时保留半格、半格减一和半格加一，在两种图型中检查奇偶覆盖、频次与去重样本数。固定低点位置、其他点和提问方式，只移动高点。先用未参加训练的新图测模型能否跟随一个单位的变化，再判断是否需要替换训练样本。继续保留开发 7/7、迁移分项、重载和旧题回归要求。旧题不再计入新独立验收。

## 复算与重跑

### 仅复算仓库中的答卷

在仓库根目录运行。Python 3.12 标准库足以核对输入、训练记录、检查点、原始回答和判定。复算成功只说明本地归档与判定一致。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
python -B -S "$project/test_stop_v7.py"
if ($LASTEXITCODE -ne 0) { throw 'Panel tests failed' }
python -B -S "$project/build_stop_v7.py" --root "$arc/panel-v7"
if ($LASTEXITCODE -ne 0) { throw 'Panel verification failed' }
python -B -S "$project/score_stop_v7.py" --root "$arc/stop-v7" --replay
if ($LASTEXITCODE -ne 0) { throw 'Scores changed' }
python -B -S "$project/test_spread_v7.py"
if ($LASTEXITCODE -ne 0) { throw 'Distribution tests failed' }
python -B -S "$project/audit_support_v7.py" --root "$arc/spread-v7" --stopped "$arc/stop-v7" --replay
if ($LASTEXITCODE -ne 0) { throw 'Spread results changed' }
```

### 重新推理与训练

本地需要[v6 的模型、渲染环境和图像](mask-v6.md#从本地权重重新训练和生成)，包括 `$snapshot`、`$modelPython`、`$visionDeps`、`$renderPython`、`$font`、`$dev`、`$v4` 和 `$v6`。将 `$work` 指向新目录，保留原权重和历史运行目录。训练用的本地权重没有上传。若重跑时提前停止方案通过，按登记顺序改为检查重载和回归，不能继续以下备选训练。

```powershell
$v7 = "$work/stop-v7"
$set7 = "$work/panel-v7"
$sp7 = "$work/spread-v7"
$oldPath = $env:PYTHONPATH
try {
    if (Test-Path -LiteralPath $v7) { throw 'Choose a new run directory' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_stop_v7.py" --font $font --root $set7
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/build_stop_v7.py" --root $set7
    if ($LASTEXITCODE -ne 0) { throw 'Panel verification failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$set7/data/combined.jsonl").Hash -ne '70541b64388fd54ad926af444d4ac47224fb993b8f0fd30a255da7ed764c73df') { throw 'Panel changed' }
    foreach ($arm in @('base','full','rehearsed')) {
        $extra = @()
        if ($arm -ne 'base') { $extra = @('--adapter',"$v6/train/$arm/adapter") }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set7/data/combined.jsonl" --output "$v7/transfer/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Transfer generation failed' }
    }
    python -B -S "$project/score_stop_v7.py" --root $v7
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
    $decision = Get-Content -Raw -Encoding utf8 "$v7/scores/transfer.json" | ConvertFrom-Json
    if ($decision.may_check_regression) { throw 'Stop here and perform regression checks' }
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_spread_v7.py" --font $font --root $sp7
    if ($LASTEXITCODE -ne 0) { throw 'Spread rendering failed' }
    $env:PYTHONPATH = $visionDeps
    & $modelPython -B "$project/train_spread_v7.py" --root $sp7 --stopped $v7 --previous $v4 --model-snapshot $snapshot
    if ($LASTEXITCODE -ne 0) {throw 'Spread training failed'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --adapter "$sp7/train/spread/adapter" --manifest "$dev/combined.jsonl" --output "$sp7/dev/spread"
    if ($LASTEXITCODE -ne 0) {throw 'Spread development failed'}
    python -B -S "$project/train_spread_v7.py" --root $sp7 --stopped $v7
    if ($LASTEXITCODE -ne 0) {throw 'Spread scoring failed'}
    python -B -S "$project/audit_support_v7.py" --root $sp7 --stopped $v7
    if ($LASTEXITCODE -ne 0) { throw 'Support audit failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```
