# v11 图表求差：三点复核、像素校验与混合任务微调

**在同一批 32 张图的 96 道差值题上，v8 直接答对 49 题。用图像像素独立复核，两端读数和差值都正确的有 96 题。** 这项改善来自识别特定图表的程序。LoRA 的成绩只取未经辅助的原始作答，单独评估。

[预先登记的方案](triangle-plan-v11.json) · [三点对照](results/2026-12-16/triangle-v11/scores/summary.json) · [像素校验](results/2026-12-16/triangle-v11/pixel/scores/summary.json) · [新 LoRA 开发判定](results/2026-12-16/mixed-v11/scores/dev.json)

## 为什么先检查三个点

[v10](prompt-v10.md) 直接改问“减去”让 v8 少答对 5 题。本轮保持原来的“请算出「甲」比「乙」多出的数量，单位为个。”同图选三个点，按数值从高到低记为 H、M、L，分别问 H 与 L、H 与 M、M 与 L 的差，再分开读出三个值。点的名称来自原题，提问时不给数值。中间点由实验设计者事先指定，实际用户只问两个点时还要另行寻找合适的中间点。

[生成器](build_triangle_v11.py)核对 43 份历史清单，产生 16 组新数列，48 对目标读数均未在这些清单的有序读数对中出现。每种数列各有一张无数值标注图和一张带数值标注图。柱状图和折线图各占一半，刻度间距 10 和 20 各占一半。三点都在刻度之间，每个短差都小于一格。这里的“长差”只表示最高点到最低点之差，未必超过一格。

每图的六问都是独立生成。两种模型共 32 × 6 × 2 = 384 次。下表每格分母为 16，只统计 H 与 L 这一个长差值。先用原格式化器，再要求单位和整数同时正确。

| 模型与图 | 直接问长差 | 两个短差相加 | 读两端后做减法 | 两段相加改对 / 改错 |
| --- | ---: | ---: | ---: | ---: |
| 基座，无标注 | 2 | 1 | 1 | 0 / 1 |
| 基座，有标注 | 11 | 6 | 16 | 1 / 6 |
| v8，无标注 | 4 | 0 | 6 | 0 / 4 |
| v8，有标注 | 12 | 7 | 16 | 2 / 7 |

两段相加需要两次模型调用。v8 总共改对 2 题、改错 11 题，两种标注条件都退步，因此不把两段分解加入训练。读两端后相减也需要两次模型调用，v8 答对 22/32，但无标注图中有一道靠两个误差抵消。[逐题记录](results/2026-12-16/triangle-v11/scores/paired.jsonl)

![16 组图中直接问、短差相加、读数相减与像素校验的结果](results/2026-12-16/triangle-v11/scores/routes.svg)

### 等式成立能否当成正确的凭据

| 模型 | 三个差都对 | 等式成立但有错 | 等式不成立 | 无法比较 |
| --- | ---: | ---: | ---: | ---: |
| 基座 | 5 | 6 | 21 | 0 |
| v8 | 5 | 7 | 20 | 0 |

对 v8 来说，如果仅检查“两个短差相加等于长差”，会留下 12 张图，其中有 7 张仍含错答。

- **04-b** 的三个数是 47、39、32。三个单点全部读对，长差却答 13，两个短差答 7 和 6。加法成立，正确长差为 15。
- **07-a** 的三个数是 66、59、54。长差答 13，两段也加成 13。另问两端读出 65 和 53，均少 1。用这两个数相减正好得到正确的 12。
- **16-a** 的三个数是 90、75、58。三个读数全对，但直接答 30，两段回答为 13 和 17，正确长差是 32。

因此，仅用等式筛选模型自己生成的训练答案会引入错误。三点读数是另外三次请求，无法证明直接提问时内部采用了同一组数。

## 从图像独立读取数值

[几何读数器](read_pixels_v11.py)只接收重新构造的 RGB 像素、问题字符串及字体文件。调用时没有文件名、模型答案、场景号、目标位置、数值数组或标准答案。读数完成后，[评分器](score_pixels_v11.py)才连接模型回答与参考值。

1. 利用坐标轴颜色定位纵轴、基线和水平网格。匹配纵轴文字的字形，校验各行刻度都符合从零起的线性比例。
2. 在五个等距横轴位置查找题干中的两个类别，要求每个类别只匹配一次。按图上的单位字形复核提问单位。
3. 从绘图区的主色提取柱顶或折线圆点中心。按基线到标记的像素距离换算整数，复算得到的标记位置必须与观察值吻合。
4. 根据读出的五个数重画绘图区，检查内部像素是否完全吻合。只有通过校验、程序读出正差值、模型给出整数且单位一致时才使用两端差值，否则保持模型回答。单次直接作答之外无需额外调用模型。

### 三组数据分别核对

| 数据范围 | v8 直接答对 | 辅助后答对 | 两个读数都正确 | 改对 / 改错 | 平均校验耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新三点图，32 张各三问 | 49/96 | 96/96 | 96/96 | 47 / 0 | 2.95 ms |
| v10 旧图，只取比较问句 | 51/96 | 96/96 | 96/96 | 45 / 0 | 3.13 ms |
| 原开发集的 12 道差值题 | 10/12 | 12/12 | 12/12 | 2 / 0 | 3.51 ms |

计时从调用读数器前开始，到返回校验结果结束，含字体缓存与重画，不含磁盘读取、PNG 解码、模型推理和评分。数据来自本机一次顺序执行。新图的 96 题中，无标注 18/48 提至 48/48，有标注 31/48 提至 48/48。每题均采用了程序读数，单独运行几何读数器也足以回答这批差值题。这批数据无法说明模型与程序相互补充后超过了程序单独使用的表现。v10 图在读数器开发中已用过，开发集也多次使用过。

[新图原始证据](results/2026-12-16/triangle-v11/pixel/raw/triangles.jsonl) · [v10 复查](results/2026-12-16/triangle-v11/pixel/scores/seen.jsonl) · [开发图中的两个错题](results/2026-12-16/triangle-v11/pixel/raw/dev.jsonl)

### 一道开发错题的完整换算

`v3-dev-05-a` 询问素食餐和早餐相差多少份。v8 原答 10 份。基线纵坐标为 404，绘图区顶部为 124，八格，每格 20 份。两个柱顶的纵坐标为 227、243。每份对应 (404 − 124) ÷ 160 = 1.75 像素。两端分别四舍五入得到 101、92，差 9 份。换色图 `05-b` 重复同一组数值，两次纠正只代表一个数列。

在原本地环境中可用[单图命令](verify_chart_v11.py)重现这次纠正。输入是既有模型回答，不会重新调用模型。该入口只支持正差值且较高项在前，证据不足时保留原答并标记原因。

```powershell
& $renderPython -B "$project/verify_chart_v11.py" --font $font --image "$dev/images/v3-dev-05-a.png" --question '图中「素食餐」和「早餐」的差值是多少份？' --model-answer 10 --model-unit '份'
```

### 检查是否依赖固定位置和数字

固定读数器指纹后，用[合成检查脚本](stress_pixels_v11.py)另画 32 组图，替换题材、颜色、画布、坐标轴位置与类别，采用每格 11 或 19、共 6 或 9 格。无损原图、目标值加 1、无关值加 3、交换两个类别名称，各 32 题的两端读数与答案全部正确。题干单位冲突、双三次缩放和擦除横轴名称各 32 题，均拒绝使用程序读数。[逐项证据](results/2026-12-16/triangle-v11/pixel/stress/runs.jsonl) · [统计](results/2026-12-16/triangle-v11/pixel/stress/summary.json)

**适用范围很窄。** 这些图均由同一绘图代码生成。识别器依赖相同字体与字号、轴线和网格颜色、五个等距类别、整数数据和无损绘图特征。它适合作为当前合成图表的交叉核验工具。对任意截图、压缩图片、截断纵轴、多序列和其他字体均未验证可用性。


## 单独检查 LoRA 能否直接答对

开发目标要求模型看一张图、读原问题、直接给出一次回答。这里沿用原格式化和严格判分，不提供像素读数、三点提示或标准答案。回到通过开发筛选的 v6 `full` 检查点，在同一批图上比较两种复习方式。

- **对照 `rehearsed`** 依次复习 32 道单点读数题。
- **候选 `mixed`** 保留 16 道无数值标注的读数题。对另外 16 张带数值标注的图，保留原目标，找到数值最接近的另一个类别，距离相同取横轴上靠左的点。将两项按值从大到小排列，改问原形式的差值。输入次序和训练步数不变。

基座为 Qwen/Qwen3-VL-2B-Instruct。两组均从已训练 200 步的同一份权重出发，重新初始化 AdamW，学习率 0.000004，种子 608，批大小 1，完整回答监督，继续 32 步。可训练参数 3,211,264。更换问题后监督 token 数从 581 变为 572，故两组只匹配更新次数和图像顺序。新增模型文件 SHA-256 为 `5019552e69cfed6aad84f7e1c468624b4982682d60dd5d157ca42449c2d91f1f`。

[训练构造及判定](train_mixed_v11.py) · [训练题](results/2026-12-16/mixed-v11/data/manifest.jsonl) · [训练记录](results/2026-12-16/mixed-v11/train/mixed/train-receipt.json) · [开发集逐题结果](results/2026-12-16/mixed-v11/scores/dev.jsonl)

### 通过开发筛选，却没有超过父模型

| 开发指标 | 基座 | mixed |
| --- | ---: | ---: |
| 无标注差值严格正确 | 4/6 | 5/6 |
| 全部差值严格正确 | 10/12 | 11/12 |
| 读数严格正确 | 6/8 | 7/8 |
| 读数答值正确 | 6/8 | 7/8 |
| 数值题单位正确 | 20/20 | 20/20 |
| 补问单点答值正确 | 16/24 | 18/24 |
| 补问单点单位正确 | 24/24 | 24/24 |

七项均达标。原始输出结构合规 24/24，严格正确 22/24，最大项保持 4/4。对照父模型和上次纯读数复习，24 道主问题和 24 道补问的生成字符串分别都与本轮逐字相同。**7/7 的能力在续训前已经具备。**

看回 `05-a` 和 `05-b`，模型直接回答 9 份，改对了基座的两次 10 份。再单问两个点，却读出 100 和 90，仍相差 10。另有两道原来答对的题退步，`01-a` 从 10 变成 9，`07-b` 从 30 变成 28。仅检查开发总分会漏掉这些变化。

### 在新图上逐题对照

预先约定三个指标都要至少追平基座。每组图有三个直接差值、三个单点补问，按题计数。同一张图的问题以及同一数列的两个版本有关联，独立数列只有 16 组。v8 在开发集只通过 4/7，不能在这里临时换成 v8 参评。

| 新图任务 | 基座 | mixed | 改对 | 改错 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无标注差值 | 8/48 | 5/48 | 5 | 8 | 未过 |
| 有标注差值 | 29/48 | 23/48 | 4 | 10 | 未过 |
| 单点读数 | 61/96 | 72/96 | 12 | 1 | 通过 |

全部差值从 37/96 下降到 28/96。若只看最高点和最低点，两者都是 13/32，正好掩盖了另外两种差值合计净少答对的 9 题。**迁移通过 1/3，停止晋级。** 本轮未进入重复生成、回归或新独立验收，权重保留在本地。

[迁移判据](judge_mixed_v11.py) · [原始判定](results/2026-12-16/triangle-v11/transfer/summary.json) · [逐题变化](results/2026-12-16/triangle-v11/transfer/paired.jsonl)

## 追查退步发生在哪一步

迁移判定写入后，才在这批图上补跑父模型 `full` 和纯读数复习 `rehearsed`，各 192 次。这里仅定位问题，不重新选模型。

| 训练状态 | 无标注差值 | 有标注差值 | 单点读数 |
| --- | ---: | ---: | ---: |
| v6 训练 200 步后 | 6/48 | 21/48 | 70/96 |
| 同一起点再复习 32 道单点 | 6/48 | 21/48 | 72/96 |
| 同一起点再复习 16 道单点和 16 道差值 | 5/48 | 23/48 | 72/96 |

**父模型在两种差值题上就已经落后于基座。** 单独看更换复习任务的影响，与纯读数复习相比，混合复习改对了 2 道有标注差值，改错了 1 道无标注差值。96 道单点的生成字符串全部相同。把相对基座少答对的 9 题全归因于这 32 步，会误判改动的影响。

### 检查训练与评测是否重合

前述 43 份清单检查只覆盖当时已有的题目。这次在旧图上新造的 16 道差值题，实际只有 12 条不同五点数列、11 对不同目标数值。追加核对发现以下重合。

| 训练图 | 评估题 | 重合的两个数 |
| --- | --- | --- |
| v3-train-32-a/b | 新图 03-a 和 03-b 的高减中 | 44、36 |
| v3-train-40-a/b | 原开发 01-a | 65、55 |

完整数列和图像都不同。保留原评分，额外把场景 03 的两张图和所有问题整组去掉。无标注差值为基座 7/45、候选 5/45，有标注差值为 26/45 和 22/45，单点读数为 58/90 和 67/90。迁移仍只有 1/3。开发集有重复使用及数对重合，不能据此声称泛化通过。

### 下一项最值得验证的假设

把每题的真实差值除以该图相邻刻度的数值间隔，小于 1 的题单列。训练中仅 5/16 属于这一类，迁移却有 76/96。无标注小差值从 7/38 降为 4/38，有标注从 23/38 降为 18/38，合计净少答对 8 题。其余 20 题从 7 题降为 6 题。这里按相对刻度统计，与按三点排序划分长短差值的定义不同。

下一轮固定父模型、32 步预算和 16 道无标注单点题。另造 16 道不重复的有标注差值题，其中 12 至 13 道小于一格。先排除与开发和迁移重合的数对与数列，再冻结对照。将本轮图作为已见诊断，在另一批新图上检验两种差值和单点读数是否同时追平基座。若提高小差值比例仍然伤害无标注题，就应回查父模型训练阶段。现有结果只显示分布差异，无法证明因果。

[追加复核脚本](audit_mixed_v11.py) · [配对与去重统计](results/2026-12-16/triangle-v11/post/scores/summary.json) · [逐题对照](results/2026-12-16/triangle-v11/post/scores/paired.jsonl)

## 复算与重跑

### 从仓库复算

在仓库根目录运行。只用 Python 标准库，校验归档的预测、像素读数、错题配对、判定和图表。不会重新读取 PNG、训练或访问模型服务。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
$v11 = "$arc/triangle-v11"
$mix = "$arc/mixed-v11"
foreach ($script in @('test_triangle_v11','test_mixed_v11')) {
    python -B -S "$project/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
foreach ($script in @('score_triangle_v11','score_pixels_v11','stress_pixels_v11','plot_triangle_v11')) {
    python -B -S "$project/$script.py" --root $v11 --replay
    if ($LASTEXITCODE -ne 0) { throw $script }
}
python -B -S "$project/train_mixed_v11.py" --root $mix --replay
if ($LASTEXITCODE -ne 0) { throw 'Mixed training or development changed' }
python -B -S "$project/audit_mixed_v11.py" --root $v11 --mixed $mix --replay
if ($LASTEXITCODE -ne 0) { throw 'Post-decision audit failed' }
```

### 在原环境重跑

沿用 [v8 环境](halfstep-v8.md#在原环境重新生成)和 [v10 环境](prompt-v10.md#在原环境重跑)中的两个解释器、字体、模型快照与依赖路径。先保留已有的 `$v4`、`$v6`、`$lg8`、`$set10` 和 `$dev` 路径，分别指向原读数训练数据所在实验、两个对照权重所在实验、v8 本地训练目录、v10 图集与 v3 开发集。将 `$work` 设为新的输出目录。原始 PNG 和本地权重未提交，缺少它们时可执行上方的离线复算。

```powershell
$project = 'practice/chart-vlm'
$mix = "$work/mixed-v11"
$v11 = "$work/triangle-v11"
$set11 = "$work/panel-v11"
$model9 = "$lg8/train/local/adapter"
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_triangle_v11.py" --font $font --root $set11
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    & $renderPython -B "$project/score_pixels_v11.py" --root $v11 --font $font --triangles "$set11/data" --seen "$set10/data" --dev $dev
    if ($LASTEXITCODE -ne 0) { throw 'Pixel extraction failed' }
    & $renderPython -B "$project/stress_pixels_v11.py" --root $v11 --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Reader stress checks failed' }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/build_triangle_v11.py" --root $set11
    if ($LASTEXITCODE -ne 0) { throw 'Input verification failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$set11/data/audit.json").Hash -ne '04253098e66945709f3f2d6be46cdd70152e3f34b5907bd82643f7917eecb6e6') { throw 'Incorrect panel' }
    foreach ($arm in @('base','local')) {
        $extra = @()
        if ($arm -eq 'local') { $extra = @('--adapter',$model9) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set11/data/combined.jsonl" --output "$v11/runs/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Chart generation failed' }
    }
    python -B -S "$project/score_triangle_v11.py" --root $v11
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
    python -B -S "$project/score_pixels_v11.py" --root $v11
    if ($LASTEXITCODE -ne 0) { throw 'Pixel comparison failed' }
    python -B -S "$project/plot_triangle_v11.py" --root $v11
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
    python -B -S "$project/train_mixed_v11.py" --root $mix --build --reads "$v4/reads/data"
    if ($LASTEXITCODE -ne 0) { throw 'Rehearsal build failed' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath "$mix/data/audit.json").Hash -ne '9086ad205aaa77ab44e9a7e08636a20542f2eb1407288730677cefddd726e330') { throw 'Rehearsal inputs changed' }
    & $modelPython -B "$project/train_mixed_v11.py" --root $mix --model-snapshot $snapshot --parent "$v6/train/full/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Rehearsal training failed' }
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$mix/dev/mixed" --adapter "$mix/train/mixed/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Original development failed' }
    python -B -S "$project/train_mixed_v11.py" --root $mix
    if ($LASTEXITCODE -ne 0) { throw 'Development scoring failed' }
    $decision = Get-Content "$mix/scores/dev.json" -Raw -Encoding utf8 | ConvertFrom-Json
    if ($decision.may_check_transfer) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set11/data/combined.jsonl" --output "$v11/runs/mixed" --adapter "$mix/train/mixed/adapter"
        if ($LASTEXITCODE -ne 0) { throw 'Transfer generation failed' }
        python -B -S "$project/judge_mixed_v11.py" --root $v11 --mixed $mix
        if ($LASTEXITCODE -ne 0) { throw 'Transfer checking failed' }
        $result = Get-Content -Encoding utf8 -Raw "$v11/transfer/summary.json" | ConvertFrom-Json
        if (-not $result.allow_regression) {
            foreach ($arm in @('full','rehearsed')) {
                & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set11/data/combined.jsonl" --output "$v11/post/$arm" --adapter "$v6/train/$arm/adapter"
                if ($LASTEXITCODE -ne 0) { throw 'Post-decision comparison failed' }
            }
            python -B -S "$project/audit_mixed_v11.py" --root $v11 --mixed $mix
            if ($LASTEXITCODE -ne 0) { throw 'Post-decision audit failed' }
        }
    }
} finally {
    $env:PYTHONPATH = $previous
}
```

像素耗时依赖运行环境，重跑应核对读数和判定。训练及评分保留原始输入与权重摘要检查，版本变化可能使脚本提前停止。此时应先核对环境和输入来源。

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
