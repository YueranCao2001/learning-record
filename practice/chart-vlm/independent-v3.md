# v3 独立验收报告

**2026 年 12 月 16 日完成验收。冻结候选未通过，停止发布。** 原发布门槛通过 2/9，新增差值与读数门槛通过 5/7。候选重载 80/80 条复现。开发筛选和这次独立验收的工作均已完成，项目保留未达标状态。没有向 Hugging Face 上传这份适配器或修改已发布版本。

[当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#6-独立验收为何没有通过) · [冻结时的候选](results/2026-12-16/candidate.json) · [验收前核对](results/2026-12-16/independent/before.json) · [正式判定](results/2026-12-16/independent/decision.json) · [逐题证据](results/2026-12-16/independent/original/paired.jsonl)

## 验收对象与边界

- [开发阶段归档](https://github.com/YueranCao2001/learning-record/commit/0243bc7985024309df3249183a93de691facd25a)已经选定 `halves / seven_eighths`。秩为 8，`lora_alpha` 为 14。权重与配置分别核对 SHA-256，保持基座版本、原系统提示、BF16、SDPA、贪心生成与 64 词元上限。模型只有一份候选，重载进程不参与选模。
- [v3 输入冻结](results/2026-12-14/v3/input-freeze.json)在开发前完成。本轮重新核对两个渲染目录内的 180 个文件，得到相同的冻结摘要。对新增的四份训练清单、三图诊断和原开发输入，再核对图片、来源组、问题、模板与有序数列，和留出均无重叠。
- 独立集共 48 张图。直接差值、单点、最大项各 16 道主问题。16 道差值各追加两个单点探针，共 32 道。每次推理 80 条。探针只用于诊断和两项保护性指标。报告中的程序相减结果没有替代模型直接作答。
- 判定必须同时通过[原发布要求](release-protocol-v1.json)、[新增七项](difference-protocol-v2.json)和本地重载检查。独立结果仅为本次发布决定使用，已见数据转入回归集，后续不得再把该批输入当作未见数据。

## 原发布要求

原始严格评分要求整条回复符合 JSON 约定。视觉答值按既有规则去除一层完整代码围栏，允许把纯数字字符串转为整数，比较答案值。以下增量均以候选减基座计算。

| 判定项 | 实测 | 最低要求 | 判定 |
| --- | ---: | ---: | --- |
| 原始结构合格 | 0/48 | 46/48 | 未通过 |
| 原始严格正确 | 0/48 | 32/48 | 未通过 |
| 原始严格正确数增量 | −2 | +8 | 未通过 |
| 视觉答值正确 | 35/48 | 34/48 | 通过 |
| 视觉答值正确数增量 | −3 | −2 | 未通过 |
| 无标注图视觉答值增量 | −2 | −2 | 通过 |
| 两张原始回答都严格正确 | 0/24 对 | 12/24 对 | 未通过 |
| 换数值的图对都严格正确 | 0/12 对 | 5/12 对 | 未通过 |
| 换配色的图对都严格正确 | 0/12 对 | 5/12 对 | 未通过 |

48 条候选主回答全部带代码围栏，原始评分全部记作 `invalid_json`。额外做一次只去围栏的复核，候选有 32 条答对、10 条数字错、3 条类型错、3 条单位错，基座则有 37 条答对。只修围栏仍有内容退步。该诊断不参与任何门槛。

## 格式化后的七项要求

以下各列都经原格式化器处理，分母按题型分别计算。开发集上的 7/7 不带入此表。

| 题型与指标 | 基座 | 候选 | 最低增量 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 无标注图直接差值严格正确 | 3/8 | 0/8 | +1 | 未通过 |
| 全部直接差值严格正确 | 9/16 | 8/16 | +1 | 未通过 |
| 单点严格正确 | 13/16 | 14/16 | 0 | 通过 |
| 单点数值正确 | 13/16 | 14/16 | 0 | 通过 |
| 数值类主问题单位正确 | 32/32 | 32/32 | 0 | 通过 |
| 探针数值正确 | 25/32 | 26/32 | 0 | 通过 |
| 探针单位正确 | 31/32 | 32/32 | 0 | 通过 |

**净损失集中在最大项。** 格式化后主问题从 37/48 降至 32/48，共改对 3 道、改错 8 道。单点增加 1 道，差值减少 1 道，最大项从 15/16 降至 10/16。换数值图对的双对数从 8/12 降至 6/12，换配色保持 9/12。[图对记录](results/2026-12-16/independent/pairs.json)里保留两次回答的正误，避免把两种配色当成两个独立场景。

**差值错误需要分开看。** 有标注图从 6/8 提至 8/8，无标注图从 3/8 降到 0/8。候选在无标注图的 4 道题上单独询问时能得到两个准确读数，直接差值仍答错。其余 4 道至少有一个探针读错。原开发阶段的两道改对题来自同一组小于一格的差值。本次 16 道独立差值里没有小于一格的题。独立结果揭示了其他差值上的退步，无法估计原短差值改善在新来源上能否复现。[逐题操作数、读数误差和直接答案](results/2026-12-16/independent/differences.jsonl)

## 运行与复核

| 进程 | 题数 | 累计生成时间 | 峰值已分配显存 |
| --- | ---: | ---: | ---: |
| [基座](results/2026-12-16/independent/base/predictions.jsonl) | 80 | 54.52 秒 | 4,402,608,128 字节 |
| [候选](results/2026-12-16/independent/candidate/predictions.jsonl) | 80 | 72.94 秒 | 4,415,453,184 字节 |
| [重载候选](results/2026-12-16/independent/repeat/predictions.jsonl) | 80 | 74.24 秒 | 4,415,453,184 字节 |

每道题从输入进入 GPU 并完成同步后起算，到生成结束再次同步为止，累加 80 次。显存从加载模型前开始统计，到最后一题生成结束。重载比较全部原文、输入与输出词元数、图像网格，忽略耗时。重载只验证同机可复现性。

在仓库根目录用 Python 3.12 标准库复算，不要求持有本机权重。评分器从原文重算，核对[原评分器汇总](results/2026-12-16/independent/original/summary.json)和逐题记录，再校验两套判定、候选指纹与重载结果。脚本成功代表归档可复算，模型发布结论读取 `decision.local_pass`。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16/independent"
python -B -S -m unittest discover -s $project -p 'test_independent.py'
if ($LASTEXITCODE -ne 0) { throw 'Gate tests failed' }
python -B -S "$project/score_independent.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Evidence replay failed' }
```

若复现实机运行，沿用[开发阶段环境](strength-study.md#用本地快照重新运行)和当时的两份渲染目录 `$v3/data`、`$v3/rebuild`，`$v3/preflight.json` 是数据预检结果。将 `$locked` 指向冻结候选目录，`$work` 指向已有的本地工作目录，输出子目录需尚未使用。重新运行这套已见数据只能复核历史决定。

```powershell
$hold = "$v3/data/holdout"
$ind = "$work/independent"
$oldPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/verify_data_v3.py" --data "$v3/data" --rebuild "$v3/rebuild" --preflight "$v3/preflight.json" --output "$work/v3-before-independent.json"
    if ($LASTEXITCODE -ne 0) { throw 'Rebuild mismatch' }
    python -B -S "$project/preflight_independent.py" --adapter $locked --panel $hold --audit "$work/v3-before-independent.json" --out $ind
    if ($LASTEXITCODE -ne 0) { throw 'Invalid freeze or overlap' }
    $env:PYTHONPATH = $visionDeps
    $common = @('--model-snapshot',$snapshot,'--manifest',"$hold/combined.jsonl")
    & $modelPython -B "$project/run_baseline.py" @common --output "$ind/base"
    if ($LASTEXITCODE -ne 0) { throw 'Base failed' }
    foreach ($run in @('candidate','repeat')) {
        & $modelPython -B "$project/run_baseline.py" @common --adapter $locked --output "$ind/$run"
        if ($LASTEXITCODE -ne 0) { throw "Failed $run" }
    }
    python -B -S "$project/score_difference_v2.py" --manifest "$hold/manifest.jsonl" --protocol "$project/release-protocol-v1.json" --base "$ind/base" --candidate "$ind/candidate" --output "$ind/original"
    if ($LASTEXITCODE -ne 0) { throw 'Original scoring failed' }
    python -B -S "$project/score_independent.py" --root $ind
    if ($LASTEXITCODE -ne 0) { throw 'Independent scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

[预检脚本](preflight_independent.py) · [判定与交叉检查](score_independent.py) · [边界测试](test_independent.py)

## 处置

保留本地权重作对照，停用该候选的发布流程。后续开发先检查原始 JSON、最大项的字符串与空单位，以及无标注直接差值。新候选只在开发数据上选择。下一次独立判定需另行冻结未见数据，同时覆盖小于一格、等于一格和超过一格的情况。
