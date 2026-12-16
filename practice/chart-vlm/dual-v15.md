# v15 图表 LoRA：同一张图问两次，换一个低点会更好吗？

**开发验收仍为 5/7。** 同图双问在 12 张训练图上多拿到一组两问全对。换到训练外的 8 组数列后，重复一问和同图双问都只通过 3/16 组四问检查，低于 v8 起点的 4/16。双问没有带来稳定收益，不替换原权重。另一个发现是，补充一句 JSON 格式要求能修复部分最大项的输出错误，复测仍有类别选错的情况。

[事前方案](dual-plan-v15.json) · [数据审计](results/2026-12-16/dual-v15/data/audit.json) · [开发判定](results/2026-12-16/dual-v15/scores/dev.json) · [换图判定](results/2026-12-16/dual-v15/scores/probe.json) · [已见数列](results/2026-12-16/dual-v15/scores/seen.json) · [问句复核](results/2026-12-16/dual-v15/scores/hint.json)

## 把重复次数和问题多样性分开

[v14](ratio-v14.md) 的候选组多练了 16 道差 9，只有两张训练图能在交换低点后保持四问全对。当时每张图只学一个问题。这次给每张图两次机会，比较第二次重复同一问和改问另一低点。以下为本地真实模型在程序渲染的中文图表上的实测。

| 固定项 | [repeat 重复组](results/2026-12-16/dual-v15/data/repeat.jsonl) | [dual 双问组](results/2026-12-16/dual-v15/data/dual.jsonl) |
| --- | --- | --- |
| 12 张无标注图的第一次提问 | 6 道差 9，6 道差 10 | 图像与问题逐条相同 |
| 这 12 张图的第二次提问 | 原问题再问一次 | 高点不动，改问另一低点 |
| 全部核心题 | 差 9 和差 10 各 12 道 | 两个答案的总次数及问句频数相同 |
| 24 道共用复习题 | 有标注求差 8、无标注读数 8、最大项有无标注各 4 | 内容、顺序、像素相同 |
| 训练总量 | 36 张图，48 步，842 个监督 token | 相同 |

以书包为例，第一张图的高点是 16，两个低点是 7 和 6。重复组两次都问 16 与 7 的差。双问组先问 16 与 7，再问 16 与 6。相邻另一张图的高点是 17，重复组改为两次都问差 10 的问题。这样整组保留相同的问句频数。每个答案仍会出现在不同更新位置，无法把问题切换与更新顺序中的答案变化完全分开。

- [数据生成器](build_dual_v15.py)从 66 份旧清单还原 995 个历史目标数对，把可还原数列的任意两点也计入共有 4,667 个数对。训练图避开历史目标和整列重复，24 个核心数对中 10 个曾作为旧图的其他点共同出现。它们均未在 v3 开发图或 v12 面板共同出现。诊断的 16 个目标数对在上述 4,667 个数对和本轮训练图任意两点中均未出现。68 张图片独立渲染两次，哈希逐张一致。
- [训练脚本](train_dual_v15.py)从同一份 v8 local 第 200 步权重加载 Qwen3-VL-2B-Instruct。沿用秩 8、缩放参数 16 的语言侧注意力 LoRA，3,211,264 个可训练参数。RTX 5070，BF16、SDPA，重置 AdamW，学习率 0.000012，种子 608，batch 1，监督完整多行 JSON 与 EOS。
- 步号按实际更新顺序确定，清单后缀 a/b 不代表训练先后。前 7 步的损失、梯度范数等日志逐项相同，第 8 步首次改变提问。两组有 12 步的监督长度相差一个数字，6 次多一位、6 次少一位。保留[重复组收据](results/2026-12-16/dual-v15/train/repeat/train-receipt.json)和[双问组收据](results/2026-12-16/dual-v15/train/dual/train-receipt.json)。

## 开发集只改变一条输出

| 原始输入下的指标 | 底模 | v8 起点 | 重复组 | 双问组 | 通过条件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无标注差值 /6 | 4 | 4 | 3 | 3 | ≥5 |
| 全部差值 /12 | 10 | 10 | 9 | 9 | ≥11 |
| 单点严格正确 /8 | 6 | 7 | 7 | 7 | ≥6 |
| 操作数答值 /24 | 16 | 15 | 16 | 16 | ≥16 |
| 原始结构 /24 | 4 | 24 | 22 | 23 | ≥23 |
| 最大项 /4 | 4 | 4 | 2 | 3 | 4 |

其余三项中，双问组的单点答值 7/8、数字单位 20/20、操作数单位 24/24 均达到要求。原始结构和最大项属于额外保护条件。双问组通过了结构保护，未保住最大项。只有双问组有资格进入下一关，本轮没有启用新的迁移评测或独立验收。

[48 条逐题输出](results/2026-12-16/dual-v15/scores/dev.jsonl)中，两次续训只有 `12-b` 的原始回答不同。重复组输出“亲子餐”，双问组输出了带空单位的 JSON 对象。另一个配色 `12-a` 仍直接返回文本。两个差值错误分别暴露了不同问题。

| 题号 | 真实操作数 | 双问组分开读 | 读数相减 | 直接问差值 | 正确值 |
| --- | --- | --- | ---: | ---: | ---: |
| `01-a` | 65、55 | 65、55 | 10 | 9 | 10 |
| `05-a/b` | 101、92 | 100、90 | 10 | 10 | 9 |

第一题的两个操作数都能单独读对，直接求差仍错。第二组两张图只换了颜色，读数和求差同时出错。每个请求单独生成，读数相减只用于排查，不能据此断定模型内部进行了哪种运算。

## 训练图的收益能带到其他图吗

在开发判定后，用双问组的 [48 道训练题及 8 道改写题](results/2026-12-16/dual-v15/data/revisit.jsonl)复查三份权重。重复组训练时没接触其中 12 道替代问题。下表用未经修复的原始回答评分，单位、类型、答值都正确才算通过。

| 权重 | 重复组见过的问法 /12 | 另一低点 /12 | 差 9 /12 | 差 10 /12 | 两问全对 /12 张 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 4 | 5 | 1 | 8 | 1 |
| 重复组 | 7 | 7 | 2 | 12 | 2 |
| 双问组 | 7 | 8 | 3 | 12 | 3 |

双问组相对重复组只多答对一道差 9。双问组已经训练过全部 12 道差 9，仍错了 9 道，差 10 则全部答对。两组的有标注复习差值都是 4/8，单点都是 4/8，最大项都是 8/8。详见[训练图复测结果](results/2026-12-16/dual-v15/scores/revisit.json)。

### 训练外的四问检查

[诊断清单](results/2026-12-16/dual-v15/data/probe.jsonl)有 8 组新数列，每组画两个低点交换前后的图片，并各保留有无数值标注两个版本。固定一种标注状态，在原图问两道题，交换后再问相同的两道题，正确顺序一律是 9、10、10、9。每份权重有 64 道题、32 对固定问句、16 组四问、8 组八问。不同层级的计数不能相加。

![三份权重在 8 组数列的有无标注视图上分别回答四问的完整数字](results/2026-12-16/dual-v15/scores/swaps.svg)

| 权重 | 无标注 /32 | 有标注 /32 | 合计 /64 | 固定问题前后全对 /32 | 四问全对 /16 | 八问全对 /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 18 | 23 | 41 | 12 | 4 | 0 |
| 重复组 | 14 | 21 | 35 | 9 | 3 | 0 |
| 双问组 | 13 | 23 | 36 | 9 | 3 | 0 |

[逐题记录](results/2026-12-16/dual-v15/scores/probe.jsonl)显示，双问组相对重复组改对 3 道、改错 2 道。四问全对的仍是第 1、2、3 组有标注图。第 4 组无标注折线图上，v8 原先四问全对，两次续训都变成 8、9、9、8。两个问题都跟随低点变化，四次答案却都少了 1。

进一步把无标注的 16 对固定问句按真值 9 和 10 排列。双问组出现了 7 对 `10 / 10`、5 对 `8 / 10`、3 对 `8 / 9`、1 对 `7 / 10`。**其中 9 对答案随图改变，却没有一对前后都正确。** 有标注版本的 16 对里，有 9 对前后都对。

诊断图按历史数对排重后，4 组高点在 14 至 19，另 4 组在 150 至 158。两段范围对应每格 10 和每格 20，高点范围和刻度同时变化。这些图只支持上述配对观察，不能据此估计日常图表准确率或孤立刻度的影响。

## 最大项错误能否通过一句提示修复

最初在训练问法下答对的“登山包”和“绒布”，换成开发问法后都只生成了名称。为检查提问措辞的影响，保持双问组权重、系统提示和图片固定，在 8 张训练图与 4 张开发图上交叉开关两个短句。四种用户问句均以“图中哪一项的数量最多？”开头。原问句重跑 12 条，全部逐字复现。[问句与逐题结果](results/2026-12-16/dual-v15/scores/wording.jsonl)

| 末尾追加的文字 | 训练图严格正确 /8 | 开发图严格正确 /4 | 合计 /12 |
| --- | ---: | ---: | ---: |
| 无 | 7 | 4 | 11 |
| 用横轴原文回答。 | 6 | 3 | 9 |
| 请按要求输出 JSON 对象。 | 7 | 4 | 11 |
| 用横轴原文回答。请按要求输出 JSON 对象。 | 8 | 4 | 12 |

原问句的三次错误都是裸名称。两句同时保留后，三次都输出了完整且正确的对象。单独要求 JSON 也有反例，模型找到了“七点”，却把类别答案的单位写成“件”，按协议应为 `null`。因此要分别检查结构、类别和单位。

随后在前面 8 组诊断数列的 **32 张图片**上，只复查原问句和两句组合。两种问法都是 32/32 结构有效、28/32 严格正确，正确题号一致。按数列汇总都是 7/8 组四张图全对。剩余 4 张都来自第 7 组，最高的锦缎为 157，模型在有无标注以及交换前后都选成棉布。这里的 4 次错误共享同一数列。

这项追加检查只解释格式问题。原系统提示已要求返回 JSON，再在用户问句末尾重申要求对部分已知错误有用。另 32 张图没有格式错误可修复，也没有观察到类别判断改善。原开发问句和得分保持不变。[两种问句的配对清单](results/2026-12-16/dual-v15/data/hint.jsonl) · [分组判定](results/2026-12-16/dual-v15/scores/hint.json) · [原始回答](results/2026-12-16/dual-v15/hint/dual/predictions.jsonl)

## 复查上轮有标注差值的退步

[v12 的旧面板](results/2026-12-16/panel-v12/data/combined.jsonl)包含 16 组数列，每组有高减低、高减中、中减低三道求差题。把同一道题的两种标注版本配起来，共 48 对。仅此处采用原面板的固定格式整理流程，复用并校验了 v8 和 v14 的历史回答。它们不参与 v15 的候选选择。

| 权重 | 无标注 /48 | 有标注 /48 | 差值合计 /96 | 两版都对 /48 | 单点 /96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v8 起点 | 16 | 30 | 46 | 7 | 67 |
| v14 balanced | 23 | 27 | 50 | 12 | 74 |
| v15 重复组 | 18 | 28 | 46 | 7 | 72 |
| v15 双问组 | 20 | 28 | 48 | 9 | 70 |

同轮比较，双问组在无标注差值上改对 4 道、改错 2 道。有标注差值的正确题号完全一样。两版都对增加 2 对，来自 `11-ml`、`12-hm`、`16-ml` 补回无标注答案，同时 `09-hl` 丢掉无标注答案。单点反而丢掉 2 道。与 v14 相比，双问组有标注差值多对 1 道，但两版都对的数量少了 3 对，两轮的训练内容不同，不能把跨轮差异单独归因于双问。

第 07 组的两个老问题没有解决。真实差值为 7 和 5，两次续训都在无标注图答对，有标注图却答成 6 和 4。把两种标注的正确数相加会掩盖哪一侧退步。[48 对的变化明细](results/2026-12-16/dual-v15/scores/seen.json) · [原面板逐题结果](results/2026-12-16/dual-v15/scores/seen.jsonl)

## 结论与下一次实验

训练时多学一种问法，没有改善本轮训练外的四问通过数。只看差 10 的题，甚至会在训练图上得到 12/12 的满分，实际差 9 仅答对 3/12。暂不沿用这份续训权重，也不把追加的 JSON 提示并入既有验收。

下一轮回到 v8 起点，固定同一数列、同一问句和正确答案，只改变第二次训练时是否切换数值标注。对照组各有一半数列重复无标注或有标注图，候选组每个数列都见两版。两组配平更新步数、标注总量和复习题。先核对训练外同题两版都答对的数量，单列有标注退步和无标注退步。开发继续用原问句，七项与两项保护全部通过后才开启新数列迁移。

本轮新增两组各 48 步训练，合计 96 次参数更新。自由生成共 952 次，其中开发 96 次、训练外换图 192 次、已见面板 384 次、训练图复查 168 次、最大项措辞交叉实验 48 次、另图复查 64 次。后三项均为判定后的诊断。历史回答不重复计数。权重保留在本机。

## 用归档复算

在仓库根目录运行。脚本从原始回答复核计分和换图顺序，并重建配对图。离线复算无需 GPU。归档只包含清单、摘要、收据和回答，重新生成像素和权重需要原环境。

```powershell
$project = 'practice/chart-vlm'
$v15 = "$project/results/2026-12-16/dual-v15"
python -B -S "$project/build_dual_v15.py" --root $v15
if ($LASTEXITCODE -ne 0) {throw 'data'}
foreach ($name in @('dual','score_dual','audit_dual','wording_dual','hint_dual')) {
    python -B -S "$project/test_${name}_v15.py"
    if ($LASTEXITCODE -ne 0) {throw $name}
}
foreach ($name in @('train','score','plot','revisit','wording','hint','audit')) {
    python -B -S "$project/${name}_dual_v15.py" --root $v15 --replay
    if ($LASTEXITCODE -ne 0) {throw $name}
}
```

## 在原环境重跑

沿用 [v14 的本地环境](ratio-v14.md#在原环境重跑)。保留 `$lg8` 的父权重、`$dev` 的 v3 开发图片、`$set12` 的历史面板及 `$snapshot` 的固定本地模型，指定新的输出目录 `$work`。两遍渲染均使用原微软雅黑字体文件 `$font` 和带 Pillow 的 `$renderPython`。下方命令按依赖顺序排列。实际运行时，两条独立推理任务有部分重叠，不能用本轮推理耗时判断吞吐量。

```powershell
$project = 'practice/chart-vlm'
$v15 = "$work/dual-v15"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$previous=$env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_dual_v15.py" --root $v15 --font $font
    if ($LASTEXITCODE -ne 0) {throw 'build'}
    $env:PYTHONPATH=$visionDeps
    foreach ($arm in @('repeat','dual')) {
        & $modelPython -B "$project/train_dual_v15.py" --root $v15 --arm $arm --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) {throw 'training'}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v15/dev/$arm" --adapter "$v15/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'dev'}
    }
    python -B -S "$project/train_dual_v15.py" --root $v15
    if ($LASTEXITCODE -ne 0) {throw 'score'}
    foreach ($arm in @('local','repeat','dual')) {
        $adapter = "$v15/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v15/data/probe.jsonl" --output "$v15/probe/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'probe'}
    }
    foreach ($name in @('score','plot')) {
        python -B -S "$project/${name}_dual_v15.py" --root $v15
        if ($LASTEXITCODE -ne 0) {throw $name}
    }
    foreach ($arm in @('repeat','dual')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set12/data/combined.jsonl" --output "$v15/post/$arm" --adapter "$v15/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) {throw 'post'}
    }
    python -B -S "$project/audit_dual_v15.py" --root $v15
    if ($LASTEXITCODE -ne 0) {throw 'paired review'}
    python -B -S "$project/revisit_dual_v15.py" --root $v15 --prepare
    if ($LASTEXITCODE -ne 0) {throw 'extra questions'}
    foreach ($arm in @('local','repeat','dual')) {
        $adapter = "$v15/train/$arm/adapter"
        if ($arm -eq 'local') {$adapter="$lg8/train/local/adapter"}
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v15/data/revisit.jsonl" --output "$v15/revisit/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) {throw 'revisit'}
    }
    python -B -S "$project/revisit_dual_v15.py" --root $v15
    if ($LASTEXITCODE -ne 0) {throw 'revisit score'}
    python -B -S "$project/wording_dual_v15.py" --root $v15 --dev $dev
    if ($LASTEXITCODE -ne 0) {throw 'wording inputs'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v15/wording/data/manifest.jsonl" --output "$v15/wording/dual" --adapter "$v15/train/dual/adapter"
    if ($LASTEXITCODE -ne 0) {throw 'wording generation'}
    python -B -S "$project/wording_dual_v15.py" --root $v15
    if ($LASTEXITCODE -ne 0) {throw 'wording score'}
    python -B -S "$project/hint_dual_v15.py" --root $v15 --prepare
    if ($LASTEXITCODE -ne 0) {throw 'hint inputs'}
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$v15/data/hint.jsonl" --output "$v15/hint/dual" --adapter "$v15/train/dual/adapter"
    if ($LASTEXITCODE -ne 0) {throw 'hint generation'}
    python -B -S "$project/hint_dual_v15.py" --root $v15
    if ($LASTEXITCODE -ne 0) {throw 'hint score'}
} finally {
    $env:PYTHONPATH=$previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
