# 图表 LoRA v16 · 同题切换数值标注

**开发 5/7，停止晋级。** 第二次训练时切换标注，24 个训练外场景中两版都答对的从 3 个变成 4 个，仍少于微调前的 5 个。唯一新增的正确题沿用了训练问句。最值得继续查的是同一组数单问都读对，直接求差却受其余数字影响。

本轮更新 96 步，新增 1,008 次生成。两项开发保护均通过，差值两项未过，未开启新的迁移、回归或独立验收。权重保留在本地，项目继续。

## 训练对照如何隔离变量

[v15](dual-v15.md) 在第二次出现时换了问题。这次问题和答案都固定，只切换图上是否印有数字。先写入[实验计划](views-plan-v16.json)，只有切换组可以按原规则向下走，固定组和 v8 起点用于解释结果。

| 训练条件 | 固定组 fixed | 切换组 switch |
| --- | --- | --- |
| 16 组差值题各练两遍 | 8 组始终无标注，8 组始终全标注 | 第一次与固定组相同，第二次互换 |
| 无标注与全标注差值题 | 16 + 16 | 16 + 16 |
| 复习题 | 单点读数 8，最大项 8 | 完全相同 |
| 不同图片总数 | 32 | 48 |
| 参数更新 / 监督 token | 48 / 843 | 48 / 843 |

两组都从 v8 local 载入 Qwen3-VL-2B-Instruct 的 LoRA，重建 AdamW，种子 608，学习率 `1.2e-5`。语言层注意力的四个投影参与训练，秩 8，alpha 16，可训练参数 3,211,264。RTX 5070 上使用 BF16、SDPA、单样本批次，监督完整多行回答。

逐步核对数列、问句、答案和监督长度，只有 16 步的图片发生变化。第一次差异在第 8 步。题目、目标值、刻度、颜色与标注条件的组合频数也相同。切换同时增加了图片多样性，所以这次估计的是整套展示方式的效果，无法再把两者分开。

从 69 份历史清单整理出 1,043 个既往目标数对及 4,917 个含同图共现的数对。训练的 16 对和诊断的 24 对避开历史共现，诊断目标也没有在本轮训练图同现。所有数列均为合成数据。训练和主诊断共 96 张不同的图，两次渲染哈希一致。

[数据核验](results/2026-12-16/views-v16/data/audit.json) · [固定组训练](results/2026-12-16/views-v16/train/fixed/train-receipt.json) · [切换组训练](results/2026-12-16/views-v16/train/switch/train-receipt.json)

## 两道错题只对应一个数值场景

两组在开发集的 24 道主问题和 24 道单点追问上逐字相同。主问题共答对 21 道。下表前七行是原开发判定，对齐格式后与底模比较，末两行独立检查原始回答。单点追问与主问题分开生成，未把读数或计算结果写回答案。

| 检查项 | 底模 | v8 起点 | 固定组 | 切换组 | 最低要求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无标注差值严格正确 | 4/6 | 4/6 | 4/6 | 4/6 | 5/6 |
| 全部差值严格正确 | 10/12 | 10/12 | 10/12 | 10/12 | 11/12 |
| 读数严格正确 | 6/8 | 7/8 | 7/8 | 7/8 | 6/8 |
| 读数答值正确 | 6/8 | 7/8 | 7/8 | 7/8 | 6/8 |
| 数值题单位正确 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| 单点追问答值正确 | 16/24 | 15/24 | 16/24 | 16/24 | 16/24 |
| 单点追问单位正确 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 |
| 原始结构合规 | 4/24 | 24/24 | 24/24 | 24/24 | 23/24 |
| 原始最大项正确 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

- `05-a/b` 只换配色。素食餐 101 份、早餐 92 份，单问各少读 1 份和 2 份，直接答 10 份，真值为 9 份。这两道同时计入前两行。两项均差一题，因此修复任一配色且保住其他题就能跨线，但只修一色仍需查稳定性。
- `01-a` 的 65 和 55 都读对，直接答 10 也正确。两种情况都答 10，无法仅凭最终答值判定计算过程。
- 第三处主问题错误是 `07-b`，第三节实有 30 人，答 28 人。最大项已全部答对，未改用 v15 的附加提示。

[原始判定](results/2026-12-16/views-v16/scores/dev.json) · [开发逐题对照](results/2026-12-16/views-v16/scores/dev.jsonl)

## 切换组多对的一题来自哪里

主诊断只问一个问题。同一数列分别画成无标注、全标注两张图，模型能否在两版都直接答对差值？24 组中，柱图、折线图分别搭配 10 和 20 两种刻度，每格 6 组。每版再单独问两个点。三份模型合计 432 次自由生成，按原始结构、答值和单位一起计分。

| 模型 | 无标注差值 /24 | 全标注差值 /24 | 两版都对 /24 | 两版都错 /24 | 无标注读数 /48 | 全标注读数 /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 7 | 13 | 5 | 9 | 27 | 48 |
| 固定组 | 5 | 14 | 3 | 8 | 28 | 48 |
| 切换组 | 6 | 14 | 4 | 8 | 26 | 48 |

切换组相对固定组保住了 07、12、18 三组，只新增了 05。全标注差值没有任何题发生正误翻转。无标注单点读数反而失去 06 的低点和 21 的高点。切换组相对起点多了 05，丢了 11、24。新数列只做诊断，不据此换候选。

诊断图 05 问腰包 75 个比书包 65 个多多少。无标注时，两组单问都读成 75 和 64。直接求差时固定组答 12，切换组答对 10。两个读数都没变，而且它们相减得到 11。**这次改对不能归因于单点读数改善。** 排除沿用训练问句的 05 和 08 后，两组都是 3/22。这个事后分组用来检查结论是否只靠一个样本。

[主诊断统计](results/2026-12-16/views-v16/scores/probe.json) · [原始与格式对齐后的逐题结果](results/2026-12-16/views-v16/scores/probe.jsonl)

## 只标所问的两个数会怎样

开发判定锁定后追加两张局部标注图。复用主诊断的无标注和全标注结果，两组各追加 48 次直接求差。每个场景保持同一问句、输入长度、图形与刻度。先复原原图和全标注图，再检查两组数字的像素变化互不重叠，合并后逐像素还原全标注版。

| 同题直接求差 | 无标注 | 只标两个目标 | 只标其余三点 | 全部标注 |
| --- | ---: | ---: | ---: | ---: |
| 固定组 | 5/24 | 16/24 | 5/24 | 14/24 |
| 切换组 | 6/24 | 16/24 | 4/24 | 14/24 |

切换组从无标注改为只标目标，11 道由错变对、1 道由对变错。保留两个目标数字，再补上其他三个数字，两组都只修好 16，却丢掉 04、20、21。每组只有 07、12、18 在四种条件下都对，另有 5 组始终答错。

| 图号与计算 | 无标注 | 只标目标 | 只标其他 | 全标注 | 全标注时分别单问 |
| --- | ---: | ---: | ---: | ---: | --- |
| 04 · 48 − 40 = 8 盒 | 8 | 8 | 7 | 6 | 48、40 |
| 16 · 142 − 133 = 9 盒 | 10 | 8 | 10 | 9 | 142、133 |
| 20 · 112 − 100 = 12 件 | 20 | 12 | 28 | 20 | 112、100 |
| 21 · 93 − 80 = 13 张 | 14 | 13 | 24 | 17 | 93、80 |

表中四个场景的两组回答一致。20 号图尤其有用。无标注和全标注时，分别问十三点、九点都能读对 112 和 100，但两版直接求差都答 20。只标目标时才答 12。16 号又提供了相反的例子，补上其他三个数字才答对。

两组在全标注版都读对了全部 48 个单点，却各有 10 道直接差值错误。单问和求差是独立生成，单问正确不能证明直接求差时取了同样的数。只标目标还给出了位置提示，因此这些结果无法分离目标选择、数字识别和计算各自的贡献。局部标注由题目真值索引生成，只用于定位问题，不能拿 16/24 替换原验收。

[局部标注生成与校验](partial_views_v16.py) · [四种条件的增减明细](results/2026-12-16/views-v16/scores/partial.json) · [24 组逐题结果](results/2026-12-16/views-v16/scores/partial.jsonl)

## 回看旧图时，个别修复能否代表整批

把 v12 的 16 个已见场景拆成 48 个求差配对、48 个读数配对。每对都包含无标注和全标注。以下用已见面板原有计分方式，历史权重沿用归档输出，仅为两组 v16 权重新增 384 次生成。

| 来源 | 求差两版都对 | 仅无标注对 | 仅全标注对 | 两版都错 | 读数两版都对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 7 | 9 | 23 | 9 | 19 |
| v15 双问 | 9 | 11 | 19 | 9 | 22 |
| v16 固定 | 12 | 8 | 20 | 8 | 27 |
| v16 切换 | 10 | 8 | 21 | 9 | 26 |

旧图 07 的高点与中点相差 7 件。固定组分别答 8、7，切换组答 7、7。单看这道题会判切换有利。但展开 96 道求差题，切换相对固定修好 3 道、丢掉 6 道。按场景合并，2 个进步、9 个持平、5 个退步。这批图用过多次，不参与选模，也不能替代迁移验收。

[旧图配对统计](results/2026-12-16/views-v16/scores/seen.json) · [逐题输出](results/2026-12-16/views-v16/scores/seen.jsonl)

## 训练数据是否迫使模型读取目标点

给每个完全相同的问句分组，按组内出现最多的差值作答，同票时任选其一。两组训练数据都只含 7 种差值问句，按这个规则在原训练集上可以命中 28/32。再按刻度或配色拆分，就能命中 32/32。例如“腰包比书包多多少个”在刻度为 20 的训练图中答案都是 9，在刻度为 10 的训练图中都是 12。诊断图 05 沿用问句，答案换成了 10。

这项[查表检查](test_views_v16.py)只度量训练集里存在的关联，无法证明模型实际依赖了这些信息。24 个诊断场景使用 22 种问句。其中 05 和 08 沿用了训练问句，两题真值都没在对应的训练问句里出现过。应当分别说明数列、目标数对、问句是否重用。

**下一次训练先改数据约束。** 固定同一组的问句、刻度、配色、目标位置、其他点和坐标范围，只移动一个目标 1 个单位，让差值分别为 9 和 10。每种差值都生成有标注和无标注两版。训练前检查只看问句、刻度、配色和标注条件的组内查表命中率至多一半，且渲染后的目标位置确实变化。按整组隔离训练与诊断，记录四问全对数、答案是否随目标移动恰好变化 1、两个读数分别偏了多少。与等预算重复组比较，继续按原题和原门槛决定是否进入迁移。

## 用归档复算

在仓库根目录运行。这里核验清单、训练收据、已保存的逐题输出和判定结果。没有重新训练模型，也不会下载底模。

```powershell
$project = 'practice/chart-vlm'
$v16 = "$project/results/2026-12-16/views-v16"
python -B -S "$project/build_views_v16.py" --root $v16
if ($LASTEXITCODE -ne 0) {throw 'data'}
foreach ($name in @('views','score_views','audit_views','partial_views')) {
    python -B -S "$project/test_${name}_v16.py"
    if ($LASTEXITCODE -ne 0) {throw $name}
}
foreach ($name in @('train','score','audit','partial')) {
    python -B -S "$project/${name}_views_v16.py" --root $v16 --replay
    if ($LASTEXITCODE -ne 0) {throw $name}
}
```

## 在原环境重跑

沿用 [v15 的本地环境](dual-v15.md#在原环境重跑)。指定新的输出目录 `$work`，保留原有的 `$lg8`、`$dev`、`$set12` 和本地 `$snapshot`。复现像素需要相同的微软雅黑字体和 Pillow 环境。两条独立推理任务实测时有重叠，下面按顺序执行，不用实测耗时比较吞吐量。

```powershell
$project = 'practice/chart-vlm'
$v16 = "$work/views-v16"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous=$env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_views_v16.py" --root $v16 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'build'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('fixed','switch')) {
        & $modelPython -B "$project/train_views_v16.py" --root $v16 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v16/dev/$arm" --adapter "$v16/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'dev'}
    }
    python -B -S "$project/train_views_v16.py" --root $v16
    if ($LASTEXITCODE -ne 0) {throw 'score'}
    foreach ($arm in @('local','fixed','switch')) {
        $adapter = "$v16/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v16/data/probe.jsonl" --output "$v16/probe/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    python -B -S "$project/score_views_v16.py" --root $v16
    if ($LASTEXITCODE -ne 0) {throw 'diagnostics'}
    foreach ($arm in @('fixed','switch')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set12/data/combined.jsonl" --output "$v16/post/$arm" --adapter "$v16/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'post'}
    }
    python -B -S "$project/audit_views_v16.py" --root $v16
    if ($LASTEXITCODE -ne 0) {throw 'paired review'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/partial_views_v16.py" --root $v16 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'partial render'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('fixed','switch')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v16/partial/data/manifest.jsonl" --output "$v16/partial/$arm" --adapter "$v16/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'partial inference'}
    }
    python -B -S "$project/partial_views_v16.py" --root $v16
    if ($LASTEXITCODE -ne 0) {throw 'partial scores'}
} finally {
    $env:PYTHONPATH=$previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
