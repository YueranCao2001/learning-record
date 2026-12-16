# 图表 LoRA v18 · 单点训练能否读准一格以内的移动

**移动点读得更准，求差仍未达标。** 移动 1 个单位时，单点组比等步数差值组多读对 2 组，直接差值连续两次正确的场景却从 2 组降到 0 组。原开发验收 **5/7**，原始格式和最大项两项保护也未通过。继续保留 v8 作为训练起点。

[开发验收](#原开发题哪里退步了) · [读数对照](#单点读数改善到哪一步) · [整图平移](#数值不动只换整张图的位置) · [短训复查](#补练-16-步能否恢复输出格式) · [复算命令](#用归档复算)

## 为什么把位移大一点的图也放进来

[v17](step-v17.md) 里，无标注图的 24 次直接回答全部是 10。单看答对一半，无法识别这个问题。这里先独立检查单点读数，固定同一场景中的其他四个点。每个场景只有两种可能的移动方式。

- 移动高点时，基准图之后分别加 1 和加 5。低点不变。
- 移动低点时，基准图之后分别减 1 和减 5。高点不变。

两个偏移量都从原始图开始量，差值分别增大 1 和 5。每张图单独问高点、低点和差值。**主诊断**只数从原图到移动 1 个单位的图，两次都把移动点读对的场景数。另算方向、实际改答幅度、固定点是否保持正确、直接求差是否同步改善。模型直接生成的差值是唯一计分答案。

| 读数变化示例 | 两次读数都对 | 增量正确 | 方向正确 |
| --- | --- | --- | --- |
| 真值 125 → 126，回答 125 → 126 | 是 | 是 | 是 |
| 同一真值，回答 124 → 125 | 否 | 是 | 是 |
| 同一真值，回答 125 → 130 | 否 | 否 | 是 |

上表演示计分规则。后续结果都来自真实生成。原来的七项开发判定与两项保护单独计算，主诊断、旧图和后续检查都不参与晋级。

## 如何确定两组比较的是训练任务

从同一份 v8 local 载入 Qwen3-VL-2B-Instruct 的 LoRA。两组都重建 AdamW，学习率 `1.2e-5`、种子 608、每步一张图、共 64 次更新。RTX 5070，BF16、SDPA。语言层注意力四个投影的 LoRA 秩为 8，alpha 为 16，可训练参数共 3,211,264。 底模快照为 `89644892e4d85e24eaac8bacfd4f463576704203`，PEFT 0.17.1。

| 对照项 | 差值组 difference | 单点组 point |
| --- | --- | --- |
| 24 组训练场景，每组两图 | 直接求差 | 只读发生移动的点 |
| 训练 01 原图 | 挎包 126，帆布包 110，答 16 | 问挎包，答 126 |
| 训练 01 高点增加 1 | 答 17 | 答 127 |
| 另 16 张复习图 | 8 道读数、8 道最大项 | 与差值组完全相同 |
| 监督词元 | 1,148 | 1,168 |

逐步核对图片哈希、题号和训练顺序。完整多行 JSON 都参与监督，单点组多出的 20 个词元来自数值位数。两组按训练图片和更新次数匹配，问题、答案及其长度随任务一起变化。

**数据检查。** 76 份历史清单含 1,139 个已问目标数对，加入同图共现后共 5,597 对。训练 48 对和诊断 48 对均未与上述数对相交。组内固定问句、配色、刻度和其余点。训练和诊断隔离整组数列、求差问句和移动点读数问句。类别表沿用以往训练来源，不主张所有类别或问句都从未见过。

- **位置。** 高点在五个数中分别排第 1、2、3、4，低点紧随其后。诊断集的柱图、折线图和两种方向交叉后，每种组合各覆盖四种排名。训练场景 16 组柱图、8 组折线图，方向各 12 组。高低点始终相邻，尚未检验跨排名的任意数对。
- **数值。** 每种位移下，诊断集的高低点除以 4 所得余数组合都恰好覆盖全部 16 种，各一次。只看这两个余数不能识别当前的位移档位。差值随场景而变，本轮新图不复用 v17 固定的 9、10 两个答案。
- **像素。** 纵轴 0 至 160，每格 20。112 张不同图片渲染两遍，哈希一致。训练图移动 1 个单位时，10 组移动 1 像素，14 组移动 2 像素。诊断图中分别是 1 组和 15 组。改为 5 个单位时，5 组移动 8 像素，11 组移动 9 像素。读取柱顶或折线标记的颜色边界确认位移，检查固定点和允许变化范围外的像素。

[冻结方案](point-plan-v18.json) · [数据审计](results/2026-12-16/point-v18/data/audit.json) · [像素坐标](results/2026-12-16/point-v18/data/pixels.json) · [差值组训练记录](results/2026-12-16/point-v18/train/difference/train-receipt.json) · [单点组训练记录](results/2026-12-16/point-v18/train/point/train-receipt.json)

## 原开发题哪里退步了

| 判定 | 底模 | v8 起点 | 差值组 | 单点组 | 要求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无标注差值严格正确 | 4/6 | 4/6 | 4/6 | 3/6 | ≥5/6 |
| 全部差值严格正确 | 10/12 | 10/12 | 10/12 | 9/12 | ≥11/12 |
| 读数严格正确 | 6/8 | 7/8 | 7/8 | 7/8 | ≥6/8 |
| 读数答值正确 | 6/8 | 7/8 | 7/8 | 7/8 | ≥6/8 |
| 数值题单位正确 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| 单点追问答值正确 | 16/24 | 15/24 | 16/24 | 16/24 | ≥16/24 |
| 单点追问单位正确 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 |
| 原始结构合规 | 4/24 | 24/24 | 22/24 | 22/24 | ≥23/24 |
| 最大项严格正确 | 4/4 | 4/4 | 2/4 | 2/4 | 4/4 |

前七行按原规则对齐输出格式再与底模比较，结构保护直接检查原始生成，最大项保护按格式对齐后的严格正确数计分。另核对原始最大项，两组同样都是 2/4。两组都只通过前七项里的五项，两项保护都失败。只有单点组是预定候选，未进入迁移。

1. **开发 01-b。** 真值 45 和 25。两组都单独读成 45、24，差值组直接答 20，单点组答 21。后者恰好与两次独立读数的差相同，不能据此确定内部计算过程。
2. **开发 05-a/b。** 实际为 101 和 92。两组都读成 100、92，低点相对起点改善。直接求差分别答 10 和 12，真值为 9。两种配色共享数列。
3. **开发 12-a/b。** 两组都只生成“亲子餐”，没有按要求输出 JSON。名称正确，协议仍不合格。两道主问题因此计错。另有 07-b 的读数沿用旧错误，把 30 人答成 28 人。

[开发汇总](results/2026-12-16/point-v18/scores/dev.json) · [逐题计分](results/2026-12-16/point-v18/scores/dev.jsonl) · [单点组原始回答](results/2026-12-16/point-v18/dev/point/predictions.jsonl)

## 单点读数改善到哪一步

每行 16 个场景。移动点的方向、带符号变化量、两次准确读数由宽到严。固定点和直接差值两列都要求原图和新图答对。三问全对需要同一组的六次独立回答全部正确。

| 移动量 | 权重 | 移动方向对 | 变化量对 | 移动点两次对 | 固定点两次对 | 直接差值两次对 | 三问全对 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | v8 起点 | 10 | 1 | 0 | 3 | 0 | 0 |
| 1 | 差值组 | 10 | 5 | 2 | 2 | 2 | 0 |
| 1 | 单点组 | 14 | 8 | **4** | 3 | 0 | 0 |
| 5 | v8 起点 | 16 | 9 | 4 | 3 | 1 | 0 |
| 5 | 差值组 | 16 | 6 | 3 | 2 | 1 | 0 |
| 5 | 单点组 | 16 | 8 | 5 | 3 | 1 | 0 |

**主诊断净增两组。** 移动 1 时，单点组保留差值组读对的 02、07，新增 04、12，没有丢题，另 12 组都没通过。14 组方向正确中，6 组改变量不对，4 组改变量正确却带有偏差，最后只有 4 组把两个数都读对。同一批场景直接问差值，单点组从差值组的 2 组降到 0 组。移动 5 时，三份权重都能判断方向，只有场景 15 在三份权重下都能把前后两张图的高低点全部读对。

![16 组移动前后的真实读数和三份模型的回答](results/2026-12-16/point-v18/scores/points.svg)

把三个位置合并看，每列有 48 次生成。括号内为平均绝对误差，越小越好。各组回答均可解析为整数，且单位正确。每幅图的单位与问题一致，误差按图上数值计算。每组三图共用基准场景，不能把它们视为 48 个独立场景。

| 权重 | 移动点正确数（误差） | 固定点正确数（误差） | 直接差值正确数（误差） | 同图两点都对 | 同图三问都对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 12（1.33） | 9（2.67） | 5（3.02） | 3 | 0 |
| 差值组 | 15（1.08） | 9（1.04） | 9（2.40） | 3 | 1 |
| 单点组 | 21（0.71） | 13（0.85） | 7（2.35） | 5 | 2 |

### 两个点都读对，差值还会错吗

单点组在 5 张图上把两次独立追问都答对。直接问差值时，答对的是 13 组偏移 5 和 15 组原图，另外三张如下。反过来，在它答对的 7 道差值题中，有 5 道至少一项单独读数错误。

| 场景与移动量 | 比较对象 | 单独问高点 | 单独问低点 | 真差值 | 直接回答 |
| --- | --- | ---: | ---: | ---: | ---: |
| 04，移动 1 | 挎包与腰包 | 124 | 85 | 39 | 40 |
| 08，移动 5 | 书包与帆布包 | 133 | 102 | 31 | 34 |
| 15，移动 5 | 锦缎与亚麻 | 125 | 88 | 37 | 38 |

在 [逐题记录](results/2026-12-16/point-v18/scores/probe.jsonl) 里按 `scene` 和 `offset` 对齐三个 `role`。汇总文件中 `arms.point.raw.offsets` 下的 `direct_wrong_both_reads` 列出这三行。每次都是一次独立提问，模型回答差值时没有看到先前两次读数。三次输出存在矛盾，单凭这些结果还无法区分求差时重新读错和算错。

[主诊断汇总](results/2026-12-16/point-v18/scores/probe.json) · [单点组完整输出](results/2026-12-16/point-v18/probe/point/predictions.jsonl) · [差值组完整输出](results/2026-12-16/point-v18/probe/difference/predictions.jsonl)

## 数值不动，只换整张图的位置

针对移动点读数追加两次检查。把每张原图的全部内容连同标题、刻度和文字整体右移或下移 8 像素，画布大小、题目和真值不变。共 96 张新图，反向平移后逐像素核对 RGB，无内容裁切。原位回答取自主诊断。此处只评两份训练后的权重，各新增 96 次生成。

| 权重 | 位置 | 读对 / 48 | 相对原位改答 | 错转对 | 对转错 | 移动 1 时两次读对的场景 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 差值组 | 原位 | 15 | — | — | — | 02、07 |
| 差值组 | 右移 | 17 | 11 | 3 | 1 | 02、04 |
| 差值组 | 下移 | 14 | 28 | 6 | 7 | 03 |
| 单点组 | 原位 | 21 | — | — | — | 02、04、07、12 |
| 单点组 | 右移 | 20 | 10 | 3 | 4 | 02、12 |
| 单点组 | 下移 | 14 | 28 | 5 | 12 | 07、11 |

**场景 02，锦缎有多少份？** 真值依次为 67、66、62。单点组在原位、右移后都答 67、66、62，下移后答 66、65、60。前两张图读数仍减少 1，绝对值均偏低 1。这里模型能跟随变化，但读数随画布位置漂移。

单点组下移后净少 7 道正确题，实际有 28 次改答，其中 11 次从一个错数换成另一个错数。三种位置都给出同一数字的有 14 张，一半始终正确，一半始终错误。两组在三种位置下都能把移动 1 的前后两图读对的场景均为 **0/16**，移动 5 时各有 **2/16**。只有一个平移距离和两个方向，尚不能确定误差来自图像预处理、视觉编码还是后续解码。

[像素还原核对](results/2026-12-16/point-v18/layout/data/audit.json) · [平移统计](results/2026-12-16/point-v18/scores/layout.json) · [同图三位置读数](results/2026-12-16/point-v18/scores/layout.jsonl)

## 回到 v17 的相邻差值题

每个场景含差值 9、10 两个版本，各有无标注和全标注两种图。下表前五个结果都来自无标注图。移动点两次对要求两张图上的绝对读数都正确。变化量对只要求读数之差带方向且数值正确。v8 与 v17 行沿用旧记录，v18 两组各重跑 144 道已见题。

| 权重 | 差值 / 24 | 回答 10 / 24 | 单点 / 48 | 移动点两次对 / 12 | 变化量对 / 12 | 全标注差值 / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 12 | 24 | 1 | 0 | 0 | 15 |
| v17 配对组 | 12 | 24 | 2 | 0 | 0 | 18 |
| v18 差值组 | 10 | 19 | 1 | 0 | 1 | 11 |
| v18 单点组 | 10 | 22 | 3 | 1 | 3 | 13 |

全标注单点四组都是 48/48，仍然没有一个场景能把四次差值全部答对。减少回答 10 的次数也没有提高无标注差值正确率。这批题已经用于前一轮分析，不能作为新迁移证据。

[旧题复测](results/2026-12-16/point-v18/scores/seen.json) · [逐题复测](results/2026-12-16/point-v18/scores/seen.jsonl)

## 补练 16 步能否恢复输出格式

看到最大项退步后，先用训练数据固定[补练方案](results/2026-12-16/point-v18/data/recover-plan.json)，再跑两组短训。两组都从单点组出发，重新初始化 AdamW，学习率 `8e-6`，种子 608。共同复习 8 道最大项题，另外 8 张图来自训练场景 01、02、16、18 的原图和移动 1 的版本。按编号取首个同时满足四种排名、两种图形各两组、两种移动方向各两组的组合。恰好两组柱图都移动高点，两组折线图都移动低点，无法分别估计图形和方向的影响。 两组都训练 16 步，readback 监督 285 个词元，mixed 监督 281 个词元。

| 设置 | 额外 8 张图的任务 | 无标注差值 | 全部差值 | 追问答值 | 追问单位 | 主问题结构 | 最大项 | 七项通过数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单点组 | 未补练 | 3/6 | 9/12 | 16/24 | 24/24 | 22/24 | 2/4 | 5/7 |
| readback | 继续读移动点 | 3/6 | 9/12 | 15/24 | 23/24 | 22/24 | 2/4 | 3/7 |
| mixed | 直接求差 | 4/6 | 10/12 | 15/24 | 23/24 | 22/24 | 2/4 | 3/7 |

两次短训都没能补回 12-a/b 的 JSON。混合组把 01-b 的差值从 21 改回 20，但两组对同一题的高点追问都从含单位的 JSON 退化为裸数字 `45`。尽管数字本身正确，按原始结构解析失败，追问答值和单位各少一题。主问题的结构保护只看 24 道主问题，所以仍为 22/24。

这是看到失败后追加的诊断。两组都不参与选型。下一轮应保留 v8 的完整输出能力，对照原图重复训练和整图平移训练，配平读数、差值与最大项的题量。先检查无标注差值和原始格式，再用新的训练外场景同时测试真实数值变动与纯位置变动。若读数更稳却仍答错差值，单独记录两项已知时的文本求差表现。原图的直接回答继续单独计分。

[补练汇总](results/2026-12-16/point-v18/scores/recover.json) · [逐题对照](results/2026-12-16/point-v18/scores/recover.jsonl) · [混合组原始输出](results/2026-12-16/point-v18/recover/dev/mixed/predictions.jsonl)

## 复核范围

本轮四次训练共 160 步。开发 96 次、新图 432 次、旧题 288 次、位置变换 192 次、短训复查 96 次，共 1,104 次自由生成。仓库保存样本清单、训练与推理记录、逐题答案、分数和复核脚本。权重与渲染用图片保留在本地。没有启动新的迁移评测、独立验收或 Hugging Face 权重发布。

渲染环境运行 v18 的 33 项自动化测试，全部通过。另用下方命令从归档复算。测试覆盖数据构造、评分、图像变动、绘图和补练流程，模型能否进入迁移只看原开发判定。

## 用归档复算

在仓库根目录执行。只用 Python 标准库核验清单、训练记录和已归档的回答，重新计分并检查图表。重画 PNG、检查原图像素、重新训练及生成答案需要下面的原环境。

```powershell
$project = 'practice/chart-vlm'
$v18 = "$project/results/2026-12-16/point-v18"
python -B -S "$project/build_point_v18.py" --root $v18
if ($LASTEXITCODE -ne 0) {throw 'data'}
foreach ($name in @('build_layout','train_point','score_point','plot_point','audit_point','score_layout','recover_point')) {
    python -B -S "$project/${name}_v18.py" --root $v18 --replay
    if ($LASTEXITCODE -ne 0) {throw $name}
}
```

## 在原环境重跑

沿用 [v17 的本地环境](step-v17.md#在原环境重跑)。保留原来的 `$lg8` 父权重目录、`$dev` 开发集和 `$v17` 复跑图目录，为 `$work` 指定新的输出位置。渲染环境含 Pillow。下面按依赖顺序运行，实测时旧题和新图的部分推理并行执行。原计划的准入规则由开发集脚本检查。后续诊断可以在未达标时执行。

```powershell
$project = 'practice/chart-vlm'
$v18 = "$work/point-v18"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous=$env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B -m unittest discover -s $project -p '*v18.py' -q
    if ($LASTEXITCODE -ne 0) {throw 'v18 tests'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_point_v18.py" --root $v18 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'build'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('difference','point')) {
        & $modelPython -B "$project/train_point_v18.py" --root $v18 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v18/dev/$arm" --adapter "$v18/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'dev'}
    }
    python -B -S "$project/train_point_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'score'}
    foreach ($arm in @('local','difference','point')) {
        $adapter = "$v18/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v18/data/probe.jsonl" --output "$v18/probe/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    python -B -S "$project/score_point_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'diagnostics'}
    python -B -S "$project/plot_point_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'plot'}
    foreach ($arm in @('difference','point')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v17/data/probe.jsonl" --output "$v18/post/$arm" --adapter "$v18/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'post'}
    }
    python -B -S "$project/audit_point_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'paired review'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_layout_v18.py" --root $v18 --render
    if ($LASTEXITCODE -ne 0) {throw 'layout'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('difference','point')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v18/layout/data/manifest.jsonl" --output "$v18/layout/$arm" --adapter "$v18/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'layout inference'}
    }
    python -B -S "$project/score_layout_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'layout scores'}
    python -B -S "$project/recover_point_v18.py" --root $v18 --prepare
    if ($LASTEXITCODE -ne 0) {throw 'recovery data'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('readback','mixed')) {
        & $modelPython -B "$project/recover_point_v18.py" --root $v18 --arm $arm --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'recovery training'}
    }
    foreach ($arm in @('readback','mixed')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v18/recover/dev/$arm" --adapter "$v18/recover/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'recovery evaluation'}
    }
    python -B -S "$project/recover_point_v18.py" --root $v18
    if ($LASTEXITCODE -ne 0) {throw 'recovery scores'}
} finally {
    $env:PYTHONPATH=$previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
