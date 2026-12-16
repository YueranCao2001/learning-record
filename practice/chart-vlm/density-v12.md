# v12 图表 LoRA：多练小于一格的差值题，能否补回换图后的损失

**同图对照中，把 16 道差值训练题中的小差值从 5 道增加至 13 道，换图后仅从 17/76 提到 18/76。** 增益只来自一组数列。候选在原开发集通过 7/7，在新数值上只通过单点读数，迁移 1/3。停止晋级，保留本地权重。

| 训练方案 | 训练小差值 | 无标注差值 | 有标注差值 | 其中小于一格的差值 | 单点读数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对照 | 5/16 | 4/48 | 21/48 | 17/76 | 69/96 |
| 改每格 10 | 9/16 | 4/48 | 22/48 | 18/76 | 67/96 |
| 改每格 20 | 9/16 | 4/48 | 23/48 | 19/76 | 68/96 |
| 两种都改 | 13/16 | 4/48 | 22/48 | 18/76 | 69/96 |

表中小差值包含两种标注条件，属于前两列差值题的子集。基座对应的无标注差值、有标注差值、小差值和单点读数分别为 7/48、32/48、31/76、59/96。

单改每格 10 的题，多答对 1 道小差值。单改每格 20 的题，多答对 2 道。两种一起改仍只多答对 1 道。两种单独改法都修正了 15-b-hm，重叠的收益只能计一次。另外，09-b-ml 的 75 减 72 只有单改每格 20 时答对，其余三组都答成 23。

两种调整的联合增量比单独增量之和少 2 题。直接相加会高估效果。单点读数的方向也不同，单独调整分别少答对 2 题和 1 题，两种一起调整则持平。以下结果只描述这批题。

## 为什么重新生成训练图

[v11 的追查](triangle-v11.md#下一项最值得验证的假设)显示，候选相对基座净少答对 9 道差值题，其中 8 道小于一格。定义很简单，图的纵轴每格表示 20，差值 19 属于这一组，20 就不算。v11 的 16 道带标注训练题只有 5 道符合，换图测试却有 76/96。

逐张枚举旧图的 10 种类别组合。训练组 28、30、34、40 共有 8 张图，任意两点的差都至少有一格。即使放开原来的提问对象，旧图每张只取一题也至多凑出 8 题。为避免把换图的影响算到训练比例上，对照组和实验组从同一份父权重出发，使用完全相同的新图完成这 32 步。

## 如何在相同图片上改训练比例

[预先固定的比较规则](density-plan-v12.json)只允许 `both` 进入下一步。其余三组用来分开看两个刻度条件的影响。四组共用 v6 第 200 步的 `full` 权重，每次重置 AdamW，学习率 0.000004，种子 608，批大小 1，完整多行回答监督。每组顺序相同，均为 16 道原无标注单点题和 16 道新有标注差值题。

| 训练组 | 每格 10 中小于一格 | 每格 20 中小于一格 | 合计 | 监督 token |
| --- | ---: | ---: | ---: | ---: |
| 对照 `control` | 2/8 | 3/8 | 5/16 | 575 |
| 只改每格 10 的题 `ten` | 6/8 | 3/8 | 9/16 | 571 |
| 只改每格 20 的题 `twenty` | 2/8 | 7/8 | 9/16 | 575 |
| 两种都改 `both` | 6/8 | 7/8 | 13/16 | 571 |

### 一对图如何交换提问对象

每张图的高点类别保持不变。选两个不同的较低类别，在同组的两张图上交换问题。下表展示训练组 26 和 32，所有数字均来自训练清单。

| 图号 | 每格 | 同图对照 | 同图改问 |
| --- | ---: | --- | --- |
| 26-a | 10 | 绸缎 55 − 棉布 43 = 12 | 绸缎 55 − 锦缎 52 = 3 |
| 26-b | 10 | 绸缎 65 − 锦缎 48 = 17 | 绸缎 65 − 棉布 57 = 8 |
| 32-a | 20 | 花港 128 − 石桥 105 = 23 | 花港 128 − 水街 115 = 13 |
| 32-b | 20 | 花港 127 − 水街 101 = 26 | 花港 127 − 石桥 111 = 16 |

以 26-a 为例，送给模型的问题是“读图计算，绸缎比锦缎多多少份？”。表中的读数来自图和训练标签，没有写进问题。26-b 刚好交换棉布与锦缎，所以两组中的问题文本及出现次数完全相同。每一训练步对应的图像哈希也相同。两组都用 16 个不同的五点数列和 16 对不同目标读数。

**解释对照时先看两点。** 第一，改问另一个类别也改变了在图上需要寻找的位置。第二，每格 10 的四个目标差值由两位数变成了一位数，监督量相差 4 个 token。单改每格 20 时监督量不变，可以单独检查这一组。四组均只用一个随机种子。

[生成与校验](build_density_v12.py) · [对照训练题](results/2026-12-16/density-v12/data/control.jsonl) · [候选训练题](results/2026-12-16/density-v12/data/both.jsonl) · [训练记录](results/2026-12-16/density-v12/train/both/train-receipt.json)

### 确认训练实际受到影响

四组最终权重摘要互不相同。回看被替换的八个训练位置，统计裁剪前梯度范数超过 1 的次数。下表的分母恒为 4，仅用来确认训练信号发生变化。

| 训练位置 | 对照 | 只改每格 10 | 只改每格 20 | 两种都改 |
| --- | ---: | ---: | ---: | ---: |
| 每格 10，第 3、8、16、26 步 | 0 | 4 | 0 | 4 |
| 每格 20，第 1、24、25、27 步 | 1 | 1 | 3 | 3 |

开发结果却无法区分这四组。每组 48 条原始生成文本均与父模型逐字相同。四组均通过 7/7，主问题原始结构合格 24/24，严格正确 22/24，最大项 4/4。错题仍是 `v3-dev-01-a` 和 `v3-dev-07-b`。因此不能把 7/7 归为增加小差值训练后的收益。

[监督与梯度检查](results/2026-12-16/density-v12/scores/audit.json) · [开发七项](results/2026-12-16/density-v12/scores/dev.json) · [开发逐题回答](results/2026-12-16/density-v12/scores/dev.jsonl)

## 换一组读数，保持差值不变

[迁移图生成器](build_panel_v12.py)沿用上轮 16 组数列的三点位置、类别、问法、刻度、相对排序和三种差值。每张图把三个目标点一起平移，再改动两个干扰点。每组画两张图，一张有数值标注，一张没有，每张问三道差值和三道单点。96 道差值题共用 42 种问题文本。每次请求仅提供图和该题题干，按原格式化器核对答案与单位，不引入像素工具。

- 从 57 份历史清单的可用字段还原 883 对数值，新的 48 对均与这些数对互斥。早期清单缺少读数且无法反推的题目不在覆盖范围内。
- 再将新图清单加入排除范围，训练题生成时排除已知目标数对和五点数列。四种训练方案合计使用 24 对不同目标数值。
- 题干和正确差值有意复用，只检验数值变化后的表现。192 个请求来自同一批 16 组数列，不能视为 192 个独立样本，也不能充当发布验收。

### 先看基座对同一差值是否稳定

| 标注 | v11 答对 | v12 答对 | 答值改变 | 改对 | 改错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无 | 8/48 | 7/48 | 14 | 1 | 2 |
| 有 | 29/48 | 32/48 | 24 | 10 | 7 |

例如 `01-b-hl` 的两个目标值从 63、55 改为 53、45，正确差值仍是 8，基座从 8 改答 7。`16-b-hl` 从 90、58 改为 97、65，基座把 31 改回了正确的 32。净多答对 2 题的背后有 38 次答值变化。由于两个干扰点也改变了，不能把所有变化归因于三个目标值的平移。

[新图清单与去重记录](results/2026-12-16/panel-v12/data/audit.json) · [基座同题逐项比较](results/2026-12-16/density-v12/scores/base-same-gap.jsonl)

## 从哪些题看出有效或无效

小于一格的 76 道题中，`control` 答对 17 题，`both` 答对 18 题。无标注保持 3/38，有标注从 14/38 增到 15/38。按事先约定，合计净增且两类均不退，获得描述性支持。16 个场景中只在一个场景净增，去掉它就完全持平，证据很弱。

对照和候选的 192 条生成文本只有下列三处不同，均来自有数值标注的图。逐题对照可区分改对和仅仅改变答值。

| 题号 | 两端 | 应答 | 基座 | 对照 | 候选 | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 10-b-hm | 云霞 134，古塔 131 | 3 | 3 | 2 | 1 | 仍错 |
| 13-b-ml | 锦缎 113，绸缎 107 | 6 | 10 | 44 | 14 | 仍错 |
| 15-b-hm | 十五点 114，十三点 103 | 11 | 11 | 114 | 11 | 改对 |

`15-b-hm` 问“请算出「十五点」比「十三点」多出的数量，单位为件。”对照回答恰好等于高点 114。候选给出正确的 11。另行提问时两组都读对了这两个点。单点正确可以帮助定位问题，但不能证明直接求差时模型内部也取了同样的两个数。

![两种复习比例在 16 组图上逐题作答的差异](results/2026-12-16/density-v12/scores/differences.svg)

### 问法次数相同，还有什么跟着变了

- 在交换提问的 8 道训练题中，低点恰好是高点在数值排序里紧邻的下一项，比例从 0/8 变成 7/8。这里按数值排序，不要求横轴位置相邻。
- 两个训练组的 16 道差值题都包含 14 种答案，但对照覆盖新图 76 道小差值中的 32 道，候选覆盖 58 道。这里的覆盖只看答案数字，题干、单位和两端数值可以不同。
- 进一步分组，两个训练组都出现过目标差值的 28 道题均为 7/28。只有候选训练中出现过的 30 道从 0/30 变为 1/30，唯一的收益来自上面的 11。新训练题 `34-b` 对应 127 − 116，迁移题对应 114 − 103。答案相同不足以说明模型学会了新的计算方法。

因此能确认的范围仅限于这次交换提问对象的整体影响。无法从这次实验分离小差值比例、目标位置、数值相邻关系和答案覆盖各自的贡献。

## 为什么仍然不能进入回归

| 预先约定的检查 | 基座 | 候选 | 改对 | 改错 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无标注差值 | 7/48 | 4/48 | 3 | 6 | 未过 |
| 有标注差值 | 32/48 | 22/48 | 2 | 12 | 未过 |
| 单点读数 | 59/96 | 69/96 | 10 | 0 | 通过 |

候选差值从基座 39/96 降至 26/96。分层后，小于一格的题从 31/76 降至 18/76，其余题均为 8/20。**13 题的净损失全部集中在小于一格的题上。** 其余 20 题恰好改对 1 题、改错 1 题。候选与基座对照衡量的是整条训练路线的差异，不能把全部损失归因于刚完成的 32 步。

单点的 10 题净增全部来自无标注图，从 11/48 提高到 21/48。有标注图的两组单点均为 48/48，但对应的直接差值仍有 10 题净差。即使所有点都能单独读对，直接求差仍可能退步。

### 排除数值重合，判断是否改变

这几种重合需要分别检查。以下分析均在原判定后执行，不参与选模型或重算门槛。

| 范围 | 发现 | 复核 |
| --- | --- | --- |
| 新增 16 张标注训练图 | 与开发或新迁移目标相比，连两个目标数值同时出现在同一张训练图上的情况都没有 | 两组评测共用该排除规则 |
| 父模型最后 200 步与旧开发题 | 01-b、04-a、06-a、06-b 的目标数对曾作为训练目标 | 去掉这四题，开发差值为基座 6/8，四组均 7/8 |
| 父模型最后 200 步与新迁移题 | 目标数对没有重合。另查图上任意两点，发现 6 对曾出现在同图 | 排除 01、02、04、07、08、12 整组六个场景 |

排除六组后，无标注差值从基座 5/30 降至 3/30，有标注差值从 21/30 降至 16/30，单点从 35/60 提至 39/60。结论仍为 1/3。这里检查的是现有训练清单，不包括基座预训练语料。

## 哪些错误值得换训练起点再查

候选在三张有标注图上遇到 51 − 46、73 − 68、49 − 44，正确答案都是 5，基座三次都答对，候选三次都回答 4。本轮 96 道差值题没有一道的正确答案是 4，候选却在有标注图上答了 9 次 4。

回查 v6 父模型的 152 道差值训练题，答案 20、4、9、40、10 分别出现 36、32、32、21、18 次，合计 139/152。此次有标注图的 26 道错题中，12 道落在这五个数上。无标注图的 44 道错题中，37 道落在这五个数上。

### 在相同的旧图上复核

只比较同一批 v11 图的历史原始回答。v6 和 v8 从相同的初始参数开始，均训练 200 步，学习率 0.000035。v8 的训练差值分布更宽。下表每个比值的分母是该模型在这类图上的错题数，分子是落入 v6 五种高频答值的错题数。

| v11 旧图上的模型 | 无标注错误落在五个数上 | 有标注错误落在五个数上 | 全部差值答对 |
| --- | ---: | ---: | ---: |
| 基座 | 25/40 | 3/19 | 37/96 |
| v6 复习前 | 35/42 | 17/27 | 27/96 |
| v8 local | 8/30 | 4/17 | 49/96 |

这组历史对照说明换训练起点值得验证。不同训练数据还有其他差异，且这五个数是观察本轮错误后才挑出来复查的，暂不能把高频答案当成唯一原因。v8 原开发只有 4/7，无资格替代本轮候选。

**下一次只改启动权重。** 沿用 `both` 的 32 张图、顺序、完整回答监督和优化器设置，把起点从 v6 换成 v8 `local`。先固定五个数及错误统计口径，对照已经完成的 v6 结果。开发 7/7、原始结构与最大项保护通过后，另换新数列。三项迁移全部追平基座，再做开发重载与既有回归。v11、v12 已见题只用于诊断。

[评分脚本](score_density_v12.py) · [统计定义](effects_v12.py) · [迁移判定](results/2026-12-16/density-v12/scores/panel.json) · [逐题数据](results/2026-12-16/density-v12/scores/panel.jsonl) · [追加核验](audit_density_v12.py) · [重合、读数与高频答案统计](results/2026-12-16/density-v12/scores/audit.json)

## 复算与重跑

### 从归档复算

仓库根目录使用 Python 3.12，仅需标准库。先校验清单，再由审计脚本从四份训练记录和原始回答重算开发、迁移与诊断。最后核对逐题对照图。归档不含本机权重或 PNG。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
$v12 = "$arc/density-v12"
foreach ($name in @('panel','effects','density')) {
    python -B -S "$project/test_${name}_v12.py"
    if ($LASTEXITCODE -ne 0) { throw "Test failed $name" }
}
python -B -S "$project/build_panel_v12.py" --root "$arc/panel-v12"
if ($LASTEXITCODE -ne 0) { throw 'Panel verification failed' }
python -B -S "$project/build_density_v12.py" --root $v12
if ($LASTEXITCODE -ne 0) { throw 'Training input verification failed' }
foreach ($name in @('audit','plot')) {
    python -B -S "$project/${name}_density_v12.py" --root $v12 --replay
    if ($LASTEXITCODE -ne 0) { throw "Replay failed $name" }
}
```

### 在原环境重新训练

沿用 [v11 重跑环境](triangle-v11.md#在原环境重跑)。保留原来的 `$v4`、`$v6`、`$dev`、`$set11` 路径，分别提供原读数图、父权重、开发图及仅在开发失败时使用的旧诊断图。两个 Python 解释器、字体、模型快照和 `$visionDeps` 保持不变，另选空目录作为 `$work`。分别渲染两次并比较图像摘要后训练。下面的流程到本轮迁移判定和复核为止。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
$set12 = "$work/panel-v12"
$v12 = "$work/density-v12"
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH=$null
    & $renderPython -B "$project/build_panel_v12.py" --font $font --root $set12
    if ($LASTEXITCODE -ne 0) { throw 'panel' }
    python -B -S "$project/build_panel_v12.py" --root $set12
    if ($LASTEXITCODE -ne 0) { throw 'panel verification' }
    $expected = (Get-FileHash "$arc/panel-v12/data/audit.json").Hash
    if ((Get-FileHash "$set12/data/audit.json").Hash -ne $expected) { throw 'Panel drift' }
    & $renderPython -B "$project/build_density_v12.py" --root $v12 --font $font --reads "$v4/reads/data"
    if ($LASTEXITCODE -ne 0) { throw 'data' }
    python -B -S "$project/build_density_v12.py" --root $v12
    if ($LASTEXITCODE -ne 0) { throw 'data verification' }
    $env:PYTHONPATH = $visionDeps
    foreach ($arm in @('control','ten','twenty','both')) {
        & $modelPython -B "$project/train_density_v12.py" --root $v12 --arm $arm --parent "$v6/train/full/adapter" --model-snapshot $snapshot
        if ($LASTEXITCODE -ne 0) { throw "Training $arm failed" }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v12/dev/$arm" --adapter "$v12/train/$arm/adapter"
        if ($LASTEXITCODE -ne 0) { throw "Development $arm failed" }
    }
    python -B -S "$project/train_density_v12.py" --root $v12
    if ($LASTEXITCODE -ne 0) { throw 'Development failed' }
    $decision = Get-Content -Raw -Encoding utf8 "$v12/scores/dev.json" | ConvertFrom-Json
    if ($decision.may_check_transfer) {
        $manifest = "$set12/data/combined.jsonl"
        $arms = @('base','both','control','ten','twenty')
    } else {
        $manifest = "$set11/data/combined.jsonl"
        $arms = @('both','control','ten','twenty')
    }
    foreach ($arm in $arms) {
        $extra = @()
        if ($arm -ne 'base') { $extra = @('--adapter',"$v12/train/$arm/adapter") }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest $manifest --output "$v12/runs/$arm" @extra
        if ($LASTEXITCODE -ne 0) { throw "Panel $arm failed" }
    }
    python -B -S "$project/score_density_v12.py" --root $v12
    if ($LASTEXITCODE -ne 0) { throw 'Panel scoring failed' }
    python -B -S "$project/audit_density_v12.py" --root $v12
    if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
    python -B -S "$project/plot_density_v12.py" --root $v12
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
} finally {
    $env:PYTHONPATH = $previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
