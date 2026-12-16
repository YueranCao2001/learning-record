# 图表 LoRA v17 · 移动一个点能否分清差值 9 和 10

**开发验收 5/7，未进入迁移。** 训练外 12 个场景，两组在无标注图上 24 次全答 10。全标注下都能把 6 组的差值 9 和 10 同时答对。把两个数一起平移后，配对组比重复组多保住两道全标注题。这个局部改善没有解决无标注读数问题。

[逐题对照](#当正确差值从-9-变成-10) · [平移复测](#平移两个数后模型会不会跟着余数改答) · [条件分数](#回答不变时模型对-10-的偏好有没有变化) · [离线复算](#用归档复算)

本轮只允许配对组按原门槛晋级。两项保护通过，两项差值未通过，未开新迁移、回归或独立验收，未发布权重。正式对照新增 96 次更新、912 次自由生成。另有一次重新运行的 96 次更新与 96 次开发生成用于核验。

## 从一道题看懂训练对照

[v16](views-v16.md) 的训练差值只要按问句和刻度查表，就能在训练集命中 32/32。这里先把同一句话配给两个不同的正确答案，再检查改一个点能否改变模型回答。

以“腰包比帆布包多多少个”为例，A 和 B 的其余三个点各不相同。每个场景内部只把腰包增加 1 个，其他四个点不变。下面是实际训练顺序中的四步，均不显示数字。

| 更新步 | 正确差值 | 重复组 | 配对组 |
| ---: | ---: | --- | --- |
| 1 | 9 | A · 160 − 151 | A · 160 − 151 |
| 13 | 10 | B · 185 − 175 | B · 185 − 175 |
| 37 | 10 | B · 185 − 175 | A · 161 − 151 |
| 40 | 9 | A · 160 − 151 | B · 184 − 175 |

这样，配对组在同一背景上练到两个差值，重复组只见其中一个。每步正确答案、问句、目标位置和标注状态都对齐。组内移动 1 个单位是指 A 与 A、B 与 B 比较。两组在第 37 步看到的两张图本身有多个点不同。

- 每组 32 道差值题、8 道单点读数和 8 道最大项。两组差值题均有 16 道答 9、16 道答 10。用问句、刻度、配色、图形、标注方式和移动方向查表，按每个组合取多数答案，两组都只能在训练集上命中 16/32。
- 两组从同一份 v8 local 权重启动，重建 AdamW，学习率 `1.2e-5`，种子 608。Qwen3-VL-2B-Instruct，语言层注意力 LoRA 秩 8、alpha 16，可训练参数 3,211,264，RTX 5070 上用 BF16 和 SDPA，每步一个样本。
- 每组 48 步，监督完整多行回答，逐步 token 数相同，总计各 847。前 23 步的训练日志完全相同。第 24 步开始，两组共有 16 步输入不同。配对组看过 48 张不同的图，重复组看过 32 张。图片数量和配对方式共同变化，不能单独归因于其中一项。

[训练前方案](step-plan-v17.json) · [重复组清单](results/2026-12-16/step-v17/data/repeat.jsonl) · [配对组清单](results/2026-12-16/step-v17/data/paired.jsonl) · [训练记录](results/2026-12-16/step-v17/train/paired/train-receipt.json)

## 新数列和图像核验

清点 72 份历史清单，共有 1,083 个目标数对，计入同图出现的数对后共 5,168 个。若把差 9 时的高点限定在 21 至 155，无论选择移动高点还是低点，都找不到两对数同时避开历史共现的例子。因此本轮把训练与诊断的纵轴上限从 160 提到 200，起点仍为 0，间隔仍为 20。原开发集与旧图保持不变。

训练用 8 个场景，另取 12 个新场景诊断。每个场景有差值 9 和 10 两个版本，各画成无标注和全标注。40 个目标数对均避开上述历史清单。训练和诊断的目标值互不相交，也没有出现在对方的干扰点里。12 个诊断问句在本轮训练中都没出现。此前历史题面仍有重用。例如 08、09 的问句在 v8 local 的训练清单中已经出现过。

| 核查 | 训练配对 | 训练外诊断 |
| --- | ---: | ---: |
| 柱图 / 折线图 | 4 / 4 | 6 / 6 |
| 高点加 1 / 低点减 1 | 4 / 4 | 6 / 6 |
| 在图上移动 1 像素 / 2 像素 | 5 / 3 | 9 / 3 |
| 所问两点恰为最高和次高 | 8/8 | 10/12 |

同一批 96 张不同图片渲染两次，逐张哈希一致。在原始 PNG 中沿柱中心或折线标记的中心列找颜色边界，核对两个版本的目标位置、其余四点和允许变化区域之外的像素。缩放和视觉编码后能否分辨这 1 至 2 个像素仍未知。另一个限制是数值靠近纵轴上端，训练题里可以始终选择最高的两项。不能据此声称已经学会任意类别定位。

[数据审计](results/2026-12-16/step-v17/data/audit.json) · [坐标实测](results/2026-12-16/step-v17/data/pixels.json) · [像素核验实现](pixel_step_v17.py)

## 开发验收的变化

两组各自生成 24 条主回答与 24 条追问，组间 48 条逐字相同。原始主回答都为 21/24，结构合规 24/24，最大项 4/4。前七项按原规则对齐格式后判定，后两项单独检查未修正输出。

| 判定 | 底模 | v8 起点 | 重复组 | 配对组 | 要求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无标注差值严格正确 | 4/6 | 4/6 | 4/6 | 4/6 | ≥5/6 |
| 全部差值严格正确 | 10/12 | 10/12 | 10/12 | 10/12 | ≥11/12 |
| 读数严格正确 | 6/8 | 7/8 | 7/8 | 7/8 | ≥6/8 |
| 读数答值正确 | 6/8 | 7/8 | 7/8 | 7/8 | ≥6/8 |
| 数值题单位正确 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| 单点追问答值正确 | 16/24 | 15/24 | 17/24 | 17/24 | ≥16/24 |
| 单点追问单位正确 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 |
| 原始结构合规 | 4/24 | 24/24 | 24/24 | 24/24 | ≥23/24 |
| 原始最大项正确 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

相对 v8，唯一改变的是开发图 `05-a/b` 的低点追问。早餐从 90 读回 92，素食餐仍把 101 读成 100。按两个独立读数相减会得到 8，直接生成却仍答 10，正确值是 9。两个颜色版本合计多答对两题，只对应一个数值场景。另一个主问题错误是 `07-b`，第三节 30 人仍答 28。

首次跑完开发回答后，候选单独计分时仍用上轮键名 `switch`，引发 `KeyError: paired`。修正键名并增加候选映射测试，计划文件只更新了训练脚本哈希。两组从父权重和新优化器完整重跑。对每组分别核对前后 48 步训练日志、权重哈希和 48 条回答，完全一致。计分只使用修复后的记录，首次运行单独归档。

[开发判定](results/2026-12-16/step-v17/scores/dev.json) · [开发逐题输出](results/2026-12-16/step-v17/scores/dev.jsonl) · [首次记录](results/2026-12-16/step-v17/first/) · [重跑核验](recheck_step_v17.py)

## 当正确差值从 9 变成 10

每个训练外场景，分别在无标注和全标注下问差 9、差 10 两道题。预先指定的主诊断是四道原始回答的结构、数值与单位全部正确。每张图再各问一次高点和低点，三份权重共生成 432 条回答。单问和直接求差互不传递结果。

| 模型 | 无标注答对 /24 | 全标注答对 /24 | 无标注两题都对 /12 | 全标注两题都对 /12 | 四问全对 /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 12 | 15 | 0 | 4 | 0 |
| 重复组 | 12 | 18 | 0 | 6 | 0 |
| 配对组 | 12 | 18 | 0 | 6 | 0 |

![12 组数据移动前后的原始回答](results/2026-12-16/step-v17/scores/steps.svg)

**总分相同的原因可以逐题核对。** 两个新模型的 144 条输出逐字一致，尽管训练后的权重哈希不同。三份模型在无标注时都连续 24 次答 10，恰好答对半数。全标注时，两个新模型都答对全部 12 道差 10 的题，差 9 只答对 6 道。相对起点共同修好了 03、06 的差 9 以及 09 的差 10。

| 无标注读数 | v8 起点 | 重复组 | 配对组 |
| --- | ---: | ---: | ---: |
| 单点读数正确 | 1/48 | 2/48 | 2/48 |
| 移动点按实际方向变化 1 | 0/12 | 0/12 | 0/12 |
| 固定点两次回答相同 | 11/12 | 12/12 | 12/12 |
| 固定点两次都读对 | 0/12 | 0/12 | 0/12 |

03 号图把高点 172 移到 173，低点固定 163。配对组无标注时两次都把两点读成 170、160，直接求差也两次答 10。全标注后读数全对，直接答案变成 9、10。另看 07 号图，188 和 179 在全标注时都能单独读对，直接问差值却答 5。全标注下两组单点都为 48/48，仍有 6 道求差错误。单问与求差分开生成，这些读数不能证明求差时模型取了相同的数。

[诊断统计](results/2026-12-16/step-v17/scores/probe.json) · [逐题回答](results/2026-12-16/step-v17/scores/probe.jsonl) · [原图数据](results/2026-12-16/step-v17/data/probe.jsonl)

## 旧范围内答值是否集中到 9 和 10

复用 v16 的已见题，分别看 8 道真值为 9 或 10 的题和 40 道其他差值题。v8 和 v16 复用原始记录，两个 v17 模型新增 288 次生成。题面不同，不能把新旧面板的差距归结为纵轴上限一项。

| 模型 | 9 或 10 答对 | 其他差值答对 | 其他题误答 9 或 10 | 两种标注都对 |
| --- | ---: | ---: | ---: | ---: |
| v8 起点 | 3/8 | 17/40 | 6/40 | 5/24 |
| v16 切换 | 5/8 | 15/40 | 6/40 | 4/24 |
| v17 重复 | 4/8 | 15/40 | 5/40 | 4/24 |
| v17 配对 | 4/8 | 16/40 | 5/40 | 4/24 |

配对相对重复修复了 12 的无标注题和 23 的全标注题，丢掉 24 的无标注题。其他题误答 9 或 10 的总数没有增加。新面板中无标注全部回答 10 的现象，不能推广到所有旧题。

[旧题分组](results/2026-12-16/step-v17/scores/seen.json) · [逐题变化](results/2026-12-16/step-v17/scores/seen.jsonl)

## 平移两个数后，模型会不会跟着余数改答

训练后复查生成器，发现一个没有被问句查表覆盖的规律。若任一目标数除以 4 余 1 就答 10，否则答 9。这个规则在两组训练差值题均命中 32/32，在主诊断命中 48/48。它需要取得两个数，本身不能证明模型采用了这一规则。

为检验该规律，对高点移动的题把两个数都加 1，对低点移动的题都减 1。两条数列之间仍然只差一个点，正确差值、问句与其他三个点不变。要求数对未见、图中点间距至少 4、所有值不超过原批次最大值 197。保留 02、03、04、05、07、09、10、12 共 8 组，柱图和折线图各半。上述余数规则在新图上变成 0/32。复用原图输出，每份权重新生成 32 条回答。

| 原题与平移后同组比较 | 无标注正确 /16 | 全标注正确 /16 | 全标注两题均对 /8 |
| --- | ---: | ---: | ---: |
| v8 起点 | 8 → 6 | 10 → 6 | 3 → 0 |
| 重复组 | 8 → 8 | 12 → 8 | 4 → 1 |
| 配对组 | 8 → 8 | 12 → 10 | 4 → 3 |

全标注的两处差异均为差 9 的题。02 从 168、159 平移到 169、160，重复组答 20，配对组仍答 9。03 从 172、163 移到 173、164，重复组答 89，配对组仍答 9。配对组自己也丢了 04 的两道题，原来答对 9、10，平移后答 11、16。

因此配对组在这个小样本上多保住了两道题。它在无标注时仍答 10，在全标注时也没有出现简单余数规则预言的全面反转。平移同时改变了数字字形和相对刻度位置，不能单独归因于余数。这是开发判定后的追加诊断，未替换原 12 组主结果。

[反例生成与判定](shift_step_v17.py) · [选入场景](results/2026-12-16/step-v17/shift/data/audit.json) · [配对得失](results/2026-12-16/step-v17/scores/shift.json) · [平移前后逐题回答](results/2026-12-16/step-v17/scores/shift.jsonl)

## 回答不变时，模型对 10 的偏好有没有变化

在相同的 JSON 数值字段前缀下，用候选 10 到字段末尾的条件对数概率，减去候选 9 到字段末尾的条件对数概率。记作 D，使用自然对数。正值表示在这两个候选中更倾向 10。把差 9 的图改成差 10，D 增加表示方向正确。只有从负变正才表示两种图的偏好都对。两者都不等于自由回答正确。

| 12 组训练外数列 | 无标注 D 增加 | 无标注从负变正 | 全标注 D 增加 | 全标注从负变正 |
| --- | ---: | ---: | ---: | ---: |
| v8 起点 | 12 | 0 | 11 | 9 |
| 重复组 | 11 | 0 | 12 | 11 |
| 配对组 | 11 | 0 | 12 | 10 |

配对组 03 号图无标注时，D 从 +2.72 升到 +2.99，两个答案仍都偏向 10。全标注时从 −3.21 升到 +6.60，直接回答也从 9 变成了 10。无标注时方向正确的 11 组里有一组增量仅约 0.01，单次 BF16 前向的小差异不能当作稳定改善。

配对组无标注的差 9 样本中，D 最大为 4.27。差 10 样本中，D 最小为 1.98。两个区间已经重叠，给所有题统一减去一个常数无法同时分开这批样本。在原开发图 05 的两种配色下，D 仍为 +6.50 和 +6.88，错答 10 与这项偏好一致。

**分词校验。** 首次计算只把逗号接在数字后面。检查真实多行回答后发现，单独逗号的词元编号为 11，逗号与换行一起编码时为 345。已废弃前一批条件分数，并用完整 JSON 续文核验候选序列 `[24,345]` 和 `[16,15,345]` 后重算。每份模型检查配对组的 32 道训练差值题、48 道诊断差值题和 4 道开发题，共 252 组双候选比较、504 条有效候选续文。重复组只在本轮训练中看过上述 32 张训练图里的 16 张。条件分数不参与验收。

[分词和计分实现](likelihood_step_v17.py) · [按场景汇总](results/2026-12-16/step-v17/scores/field.json) · [逐词元条件分数](results/2026-12-16/step-v17/scores/field.jsonl)

## 下一轮先解决哪一步

优先验证模型能否把无标注图中移动的点读准。用训练来源生成没有参与本轮判定的场景，在同一组内固定问句与样式，随机化数值起点与余数，轮换目标在五个点中的高低排名。对照单点监督和等步数的差值复习，保留固定点复测。先比较移动点两次都读对的组数，再比较差值两题都对的组数。若增量方向改善但真实值仍错，不视为达标。继续保留原开发题、七项门槛和两项保护。

## 用归档复算

在仓库根目录运行。标准库路径从清单重建顺序与分组，核对两次训练记录、逐题回答、条件分数汇总和对照图。CUDA 前向和原始像素提取需要原环境。像素单元测试单独用带 Pillow 的解释器执行。

```powershell
$project = 'practice/chart-vlm'
$v17 = "$project/results/2026-12-16/step-v17"
python -B -S "$project/build_step_v17.py" --root $v17
if ($LASTEXITCODE -ne 0) {throw 'data'}
python -B -S "$project/recheck_step_v17.py" --root $v17
if ($LASTEXITCODE -ne 0) {throw 'recheck'}
foreach ($name in @('step','score_step','audit_step','likelihood_step','plot_step','shift_step')) {
    python -B -S "$project/test_${name}_v17.py"
    if ($LASTEXITCODE -ne 0) {throw $name}
}
foreach ($name in @('train','score','audit','likelihood','plot','shift')) {
    python -B -S "$project/${name}_step_v17.py" --root $v17 --replay
    if ($LASTEXITCODE -ne 0) {throw $name}
}
```

## 在原环境重跑

沿用 [v16 的本地环境](views-v16.md#在原环境重跑)。保留 `$lg8` 的父权重、`$dev` 的原始开发集和 `$v16` 的诊断图，指定新的 `$work` 目录。脚本直接使用修复后的候选映射，无需重演首次计分异常。两条独立推理任务实测时部分并行，下列命令按顺序执行。旧面板只用来定位其他差值的退化。

```powershell
$project = 'practice/chart-vlm'
$v17 = "$work/step-v17"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous=$env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/test_pixel_step_v17.py"
    if ($LASTEXITCODE -ne 0) {throw 'pixels'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_step_v17.py" --root $v17 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'build'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('repeat','paired')) {
        & $modelPython -B "$project/train_step_v17.py" --root $v17 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v17/dev/$arm" --adapter "$v17/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'dev'}
    }
    python -B -S "$project/train_step_v17.py" --root $v17
    if ($LASTEXITCODE -ne 0) {throw 'score'}
    foreach ($arm in @('local','repeat','paired')) {
        $adapter = "$v17/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v17/data/probe.jsonl" --output "$v17/probe/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    python -B -S "$project/score_step_v17.py" --root $v17
    if ($LASTEXITCODE -ne 0) {throw 'diagnostics'}
    foreach ($arm in @('repeat','paired')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v16/data/probe.jsonl" --output "$v17/post/$arm" --adapter "$v17/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'post'}
    }
    python -B -S "$project/audit_step_v17.py" --root $v17
    if ($LASTEXITCODE -ne 0) {throw 'paired review'}
    & $modelPython -B "$project/likelihood_step_v17.py" --root $v17 --model-snapshot $snapshot --parent "$lg8/train/local/adapter" --dev $dev
    if ($LASTEXITCODE -ne 0) {throw 'likelihood'}
    python -B -S "$project/plot_step_v17.py" --root $v17
    if ($LASTEXITCODE -ne 0) {throw 'plot'}
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/shift_step_v17.py" --root $v17 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'shift render'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('local','repeat','paired')) {
        $adapter = "$v17/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v17/shift/data/manifest.jsonl" --output "$v17/shift/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    python -B -S "$project/shift_step_v17.py" --root $v17
    if ($LASTEXITCODE -ne 0) {throw 'diagnostics'}
} finally {
    $env:PYTHONPATH=$previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
