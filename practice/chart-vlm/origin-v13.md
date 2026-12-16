# v13 图表 LoRA：换训练起点能否减少高频错答

**同一批已见图上，差值从 26/96 提高到 44/96。** 换成 v8 起点后，16 组数列中 12 组净增，4 组持平。补测发现 v8 在本轮复习前已达到 46/96，新增 32 步反而少答对 2 道。两次开发检查均为 5/7，未开启新迁移、回归或独立验收。

[冻结方案](origin-plan-v13.json) · [开发集](results/2026-12-16/origin-v13/scores/dev.json) · [已见图判定](results/2026-12-16/origin-v13/scores/seen.json) · [等权合并](results/2026-12-16/origin-v13/scores/midpoint.json) · [两个起点的复核](results/2026-12-16/origin-v13/scores/parents.json)

## 比较对象与验收边界

[v12](density-v12.md) 显示，当 16 道带数值标注的复习题里，小于一格的差值从 5 道提升到 13 道，模型只多答对一道。v6 前一阶段 152 道差值训练题中，20、4、9、40、10 共出现 139 次。本轮提前固定这五个数字，检查换起点后，错答落在这五个数上的次数是否减少，同时核对总正确数。正确答案恰好属于这五个数且模型答对时，不计入错误。

| 归档名 | 进入本轮前的训练 | 本轮复习 | 用途 |
| --- | --- | --- | --- |
| `full` | v6 的 200 步 | 无 | 补查原始起点 |
| `both` | v6 的 200 步 | v12 的 32 步 | 已有对照 |
| `local` | v8 的 200 步 | 无 | 补查替代起点 |
| `restart` | v8 的 200 步 | 同一套 32 步 | 唯一重新训练的候选 |
| `midpoint` | 两个复习后模型各贡献一半更新 | 无额外训练 | 满足预设条件后单独检查 |

两份起始权重从相同参数出发，都曾训练 200 步，期间使用的数据不同。**只改变起点**指这次配对的 32 步。直接沿用 [v12 both 清单](results/2026-12-16/density-v12/data/both.jsonl)，16 道无标注读数、16 道有标注差值。模型为 Qwen/Qwen3-VL-2B-Instruct，LoRA 秩 8，alpha 16，可训练参数 3,211,264。学习率 0.000004，重置 AdamW，种子 608，批大小 1。核对每张 PNG 的哈希、每一步样本编号和监督长度，均与 v12 对照相同，共 571 个监督 token。训练前可训练参数的摘要与 v8 结束时一致。

开发仍要求原七项、原始结构至少 23/24、最大项不低于基座。另用 v12 已见的 32 张图复查错误类型，按同一数列的两种标注合并为 16 组。每张图各有三个差值和三个单点问题，分开生成，不向模型提供端点、标准答案或像素辅助结果。复查只用于解释差异。只有过开发的候选才可在全新数列上检查迁移。

[训练入口](train_origin_v13.py) · [续训记录](results/2026-12-16/origin-v13/train/restart/train-receipt.json) · [比较规则](score_origin_v13.py) · [频次定义](frequency_v13.py)

## 开发集的两处变化

| 模型 | 无标注差值 | 全部差值 | 读数 | 补问读数 | 原始结构 | 最大项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 4/6 | 10/12 | 6/8 | 16/24 | 4/24 | 4/4 |
| v12 对照 | 5/6 | 11/12 | 7/8 | 18/24 | 24/24 | 4/4 |
| v8 复习前 | 4/6 | 10/12 | 7/8 | 15/24 | 24/24 | 4/4 |
| v8 复习后 | 4/6 | 10/12 | 7/8 | 16/24 | 23/24 | 3/4 |
| 等权合并 | 4/6 | 10/12 | 7/8 | 16/24 | 24/24 | 4/4 |

表中答题列按原格式化器处理后判分，原始结构单独报告。v8 复习后，48 条原始回答只有两条改变。

- `v3-dev-01-a-low` 从 54 修正为 55，补问答值追平基座，开发由 4/7 升至 5/7。
- `v3-dev-12-a` 答出了“亲子餐”，却只返回这三个字，丢掉了 JSON 结构。主问题原始严格正确从 21/24 降至 20/24。结构数量仍够，但最大项保护失守。

两项差值检查都要求比基座至少多答对一题。开发图 `05-a`、`05-b` 只更换了配色，读数是 101 和 92。两个回答都是 10，正确答案为 9。这两题高度相关，不能当成两个独立的失败场景。

[逐题开发比较](results/2026-12-16/origin-v13/scores/dev.jsonl) · [原始回答](results/2026-12-16/origin-v13/dev/restart/predictions.jsonl)

## 复查已见图上的 96 道差值题

| 题目范围 | v12 对照 | v13 续训 | 改对 | 改错 |
| --- | ---: | ---: | ---: | ---: |
| 无数值标注 | 4/48 | 13/48 | 10 | 1 |
| 有数值标注 | 22/48 | 31/48 | 9 | 0 |
| 小于一格 | 18/76 | 34/76 | 16 | 0 |
| 至少一格 | 8/20 | 10/20 | 3 | 1 |
| 全部差值 | 26/96 | 44/96 | 19 | 1 |
| 另问单点 | 69/96 | 70/96 | 7 | 6 |

前四行按标注和差值大小两种方式切分，不可相加。基座在相同图上两类差值分别为 7/48 和 32/48。续训后的总数超过基座的 39/96，但有标注项仍少一题。唯一由对变错的差值题是 `12-a-hl`，91 减 61 从 30 变成 27。同一组有标注图另改对一道，所以按组统计仍然持平。

![同题的高频错误去向和按数列统计的净变化](results/2026-12-16/origin-v13/scores/transitions.svg)

### 少了 35 次高频错答，为什么只多答对 18 题

旧对照有 49 道错答落在五个预设数字上。逐题追踪后，11 道变为正确，24 道仍错但换成五个数字以外的答案，14 道仍落在五个数里。其余旧错题另有 8 道改对。最后还要扣掉一道从对变错的题，所以净增为 11 + 8 − 1 = 18。

| 错误答值 | 20 | 4 | 9 | 40 | 10 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v12 对照 | 10 | 14 | 18 | 1 | 6 | 49 |
| v13 续训 | 1 | 4 | 4 | 0 | 5 | 14 |

回到上轮的三个真实差值均为 5 的例子。73 减 68、49 减 44 都从 4 改回 5，51 减 46 仍答 4。按真值分组，答案不属于这五个数的 90 题从 23 题正确升到 40 题，属于这五个数的 6 题从 3 题升到 4 题。

[逐题作答](results/2026-12-16/origin-v13/scores/seen.jsonl) · [配对变化](results/2026-12-16/origin-v13/scores/seen.json) · [作图程序](plot_origin_v13.py)

## 等权合并只修复了输出结构

续训候选没有通过开发，两组在旧图上又分别有 19 题和 1 题独自答对，触发事先约定的唯一一次等权合并。没有扫描其他比例。两个秩 8 的更新各占一半，保持底座不变。把两份 A 矩阵上下拼接，把各自乘以 0.5 的 B 矩阵左右拼接，秩增到 16，alpha 调成 32，缩放仍为 2。这样相乘只产生各端自己的更新。直接分别平均 A 和 B 会多出交叉项。

在 CPU 上读回新权重，用双精度矩阵乘法逐一验证 28 层的 112 个投影，最大绝对误差约为 2.17 × 10⁻¹⁹。验证对象是各个线性层的更新量，模型预测仍要实际运行。合并后的参数量为 6,422,528，约为单端的两倍，没有额外优化步。

与 v13 续训相比，48 条开发回答中只有 `12-a` 改变。JSON 结构恢复，最大项 4/4，原始严格正确 21/24。两项差值仍未提高，开发保持 5/7。按登记规则停止，没有为合并版开启新数列迁移。

[合并程序](blend_origin_v13.py) · [逐层校验摘要](results/2026-12-16/origin-v13/blend/receipt.json) · [开发结果](results/2026-12-16/origin-v13/scores/midpoint.jsonl)

## 复习前后各做一次，能把收益归到哪一步

在候选与合并版的判定写入后，分别让两个未复习的起点回答相同的 192 个问题。下表四行都在 v12 已见图上实测，没有把 v11 旧分数拼进来。

| 起点和状态 | 无标注差值 | 有标注差值 | 全部差值 | 单点读数 | 差值错答落入五个数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v6 复习前 | 4/48 | 21/48 | 25/96 | 67/96 | 49/71 |
| v6 复习后 | 4/48 | 22/48 | 26/96 | 69/96 | 49/70 |
| v8 复习前 | 16/48 | 30/48 | 46/96 | 67/96 | 13/50 |
| v8 复习后 | 13/48 | 31/48 | 44/96 | 70/96 | 14/52 |

**复习前相差 21 题，复习后相差 18 题。** 同一套复习使 v6 净增 1 道差值，v8 净减 2 道。换起点的收益已经存在于父模型。v8 保住了大部分优势，但这次复习缩小了差距。两条路线更早阶段的数据不同，无法把起点优势进一步归因到某一项训练改动。

具体看 v8 在复习后新丢掉的三题。无标注图 `01-a-hl` 从 8 变成 9，`08-a-hm` 从 7 变成 8，`15-a-hl` 从 24 变成 25，三题都多答了 1。有标注图 `10-b-hm` 则把原答 1 修正为 3。单点读数改对 4 道、改错 1 道。仅看平均成绩就会忽略无标注差值的退步。

[起点复核脚本](audit_origin_v13.py) · [四模型汇总](results/2026-12-16/origin-v13/scores/parents.json) · [四模型逐题记录](results/2026-12-16/origin-v13/scores/parents.jsonl)

## 同一道题为什么在 9 和 10 之间切换

追加检查只分析开发集里正确差值为 9 或 10 的四道题，加上发生格式变化的 `12-a`。每题检查五个模型，共 25 次前向计算。数字题给定模型原先实际生成的公共 JSON 前缀，到数值开始之前为止。记录下一个 token 中，数字 9 的原始分数减去数字 1 的原始分数。正值偏向 9，负值偏向 1。对本次样本，再核对完整自由回答，首位为 1 时最终都答了 10。

| 开发图 | 正确差值 | v6 前 | v6 后 | v8 前 | v8 后 | 等权合并 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-a，65 − 55 | 10 | +6.50 | +5.50 | −3.00 | −2.00 | −1.25 |
| 05-a，101 − 92 | 9 | +6.50 | +5.75 | −8.50 | −8.50 | −2.25 |
| 05-b，101 − 92 | 9 | +6.75 | +5.50 | −8.625 | −9.00 | −2.00 |
| 06-a，45 − 35 | 10 | −1.00 | −1.25 | −4.50 | −4.625 | −4.25 |

v6 复习后的权重能答对两张 05，却把 01-a 也答成了 9。v8 复习后的权重能答对 01-a，却把两张 05 都答成了 10。合并后这三题的分差均为负，正确答案不同的两类题没有被分开。分数差不能当成完整答案的概率，也没有用来反推新的混合比例。

对 `12-a` 不给回答前缀。直接比较 JSON 开头 token 和“亲子”起始 token 的分数差。v8 复习前为 +0.50，复习后为 −0.75，合并后为 +22.6875。三次自由回答依次是完整 JSON、裸类别名、完整 JSON。全部 25 次检查中，词表最高分的 token 都与实际生成位置一致。推理使用 BF16，报告的分数仅代表这次运行。

### 再查两种答案在训练数据中的覆盖

| 训练清单 | 答案为 9 的题数 | 不同数对 | 答案为 10 的题数 | 不同数对 |
| --- | ---: | ---: | ---: | ---: |
| v6，200 步 | 32 | 12 | 18 | 11 |
| v8，200 步 | 4 | 2 | 22 | 13 |
| 本轮共同复习，32 步 | 0 | 0 | 0 | 0 |

v8 的四道 9 只有两对读数，79 减 70 和 36 减 27。两者都没有跨过 100。两组采用的 32 步复习也没有增加答案为 9 或 10 的差值题。数据分布与答题倾向值得进一步核对，当前对照还不能确定是训练频率、读数范围，还是其他差异造成了分歧。

[分数检查脚本](margin_origin_v13.py) · [输入、原始分数与训练分布](results/2026-12-16/origin-v13/scores/margins.json)

## 后续验证

下一轮从 v8 local 出发，先做一次训练数据对照。两组共用新的训练图、更新顺序、单点题和最大项复习题，只改变无标注差值题里 9 与 10 的比例。让两种答案都覆盖跨过 100 和不跨过 100 的情况，排除开发与已见诊断图的目标数对和完整数列。先看 9 和 10 能否同时答对，并检查原始结构、最大项和单点是否保住。仍以原七项及保护条件决定能否开启全新数列迁移，已见图仅供诊断。

## 从仓库归档复算

在仓库根目录运行。标准库可核验训练顺序和摘要，重算开发判定、已见图逐题变化、父模型比较与图示，检查已记录的分数差。没有 PyTorch 时，矩阵乘法示例会跳过。离线复算不能重新生成权重、读取图像或重做前向计算。

```powershell
$project = 'practice/chart-vlm'
$arc = "$project/results/2026-12-16"
$v13 = "$arc/origin-v13"
foreach ($name in @('frequency_v13','origin_v13','blend_origin_v13')) {
    python -B -S "$project/test_$name.py"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
foreach ($name in @('audit','plot','margin')) {
    python -B -S "$project/${name}_origin_v13.py" --root $v13 --replay
    if ($LASTEXITCODE -ne 0) { throw $name }
}
```

## 在原环境重跑

沿用 [v12 运行环境](density-v12.md#在原环境重新训练)，先保留旧实验路径。`$v6` 提供原始 full 权重，`$lg8` 提供 local 权重，`$v12` 提供共同训练数据和 both 权重，`$set12` 提供已见图，`$dev` 提供 v3 开发集。另设 `$work` 为新输出目录。下面流程对应本轮实际结果，只有满足条件才执行合并或追加分数检查。权重及 PNG 均留在本机。

```powershell
$project = 'practice/chart-vlm'
$v13 = "$work/origin-v13"
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $visionDeps
    & $modelPython -B "$project/train_origin_v13.py" --root $v13 --source $v12 --parent "$lg8/train/local/adapter" --model-snapshot $snapshot
    if ($LASTEXITCODE -ne 0) { throw 'v8 restart failed' }
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v13/dev/restart" --adapter "$v13/train/restart/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Development generation failed' }
    python -B -S "$project/train_origin_v13.py" --root $v13
    if ($LASTEXITCODE -ne 0) { throw 'Development scoring failed' }
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set12/data/combined.jsonl" --output "$v13/seen/restart" --adapter "$v13/train/restart/adapter"
    if ($LASTEXITCODE -ne 0) { throw 'Seen question diagnostics failed' }
    python -B -S "$project/score_origin_v13.py" --root $v13
    if ($LASTEXITCODE -ne 0) { throw 'Seen score failed' }
    python -B -S "$project/plot_origin_v13.py" --root $v13
    if ($LASTEXITCODE -ne 0) { throw 'Plot failed' }
    $seen = Get-Content "$v13/scores/seen.json" -Raw -Encoding utf8 | ConvertFrom-Json
    if ($seen.may_blend) {
        & $modelPython -B "$project/blend_origin_v13.py" --root $v13 --left "$v12/train/both/adapter" --right "$v13/train/restart/adapter"
        if ($LASTEXITCODE -ne 0) { throw 'Midpoint failed' }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$dev/combined.jsonl" --output "$v13/dev/midpoint" --adapter "$v13/blend/adapter"
        if ($LASTEXITCODE -ne 0) { throw 'Midpoint generation failed' }
        python -B -S "$project/score_origin_v13.py" --root $v13 --midpoint
        if ($LASTEXITCODE -ne 0) { throw 'Midpoint score failed' }
    }
    foreach ($arm in @('local','full')) {
        $adapter = if ($arm -eq 'local') { "$lg8/train/local/adapter" } else { "$v6/train/full/adapter" }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$set12/data/combined.jsonl" --output "$v13/post/$arm" --adapter $adapter
        if ($LASTEXITCODE -ne 0) { throw "Parent $arm failed" }
    }
    python -B -S "$project/audit_origin_v13.py" --root $v13
    if ($LASTEXITCODE -ne 0) { throw 'Parent audit failed' }
    if ($seen.may_blend) {
        $result = Get-Content -Raw -Encoding utf8 "$v13/scores/midpoint.json" | ConvertFrom-Json
        if (-not $result.may_check_transfer) {
            & $modelPython -B "$project/margin_origin_v13.py" --root $v13 --dev $dev --model-snapshot $snapshot --full "$v6/train/full/adapter" --both "$v12/train/both/adapter" --local "$lg8/train/local/adapter"
            if ($LASTEXITCODE -ne 0) { throw 'Token diagnostics failed' }
        }
    }
} finally {
    $env:PYTHONPATH = $previous
}
```

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md) · [项目入口](README.md)
