# 中文图表理解与视觉语言模型微调

用本地图像模型读取合成中文柱状图和折线图，检验 LoRA 是否改善读数和比较，并检查同题换数据、同数据换配色时的回答。图表由确定性脚本生成，程序保存原始数值和题目预期答案。

**12 月 22 日，中文图表 LoRA 按私有研究版标准结项。v48 的独立验收通过原始 9/9 和求差补充 7/7，统一格式后主问题从 35/48 提升到 44/48。固定版本下载复验 80/80 一致。历史 v5 回归仍未通过。** [12 月 22 日学习笔记](../../daily/2026/12/2026-12-22-chart-vlm-closeout.md) · [验收明细](closeout-v68.md)

12 月 21 日历史记录 · [当日笔记](../../daily/2026/12/2026-12-21-chart-vlm-adjacent.md) · [相邻点移动与等差对照](adjacent-v41.md) · [逐组对照图](results/2026-12-21/adjacent-v41/scores/responses.svg) · [v42 至 v45 训练与验收](gap-v43.md) · [v48 验收](contrast-v48.md) · [v49 至 v51 训练与验收](mid-v50.md) · [v52 至 v54 联合训练与回归](sprint-v52.md) · [v55 至 v60 类别与数量验收](binding-v55.md) · [v61 至 v65 读数与差值对照](endpoints-v61.md) · [刻度与换点实验](shift-summary-v66.md)

本次研究交付到此结束。复用时保留已验版本和失败记录，不将其作为通用图表读数服务。若以后另做通用版，优先用独立的真实图表检验无标注求差，并恢复逐套回归要求。

**12 月 18 日，v40 开发 7/7，新图诊断通过，迁移 2/3。无标注求差 1/48，低于底模的 2/48。项目继续，权重未发布。** [v40 视觉投影](vision-v40.md) · [v39 连续点位](sequence-v39.md) · [v38 局部刻度与移动点](ticks-v38.md) · [逐图读数](results/2026-12-18/ticks-v38/scores/answers.svg) · [v37 投影移植](splice-v37.md) · [v36 注意力投影校准](balance-v36.md) · [v35 纵轴与求差](ruler-v35.md) · [跨轴顶读数](results/2026-12-18/ruler-v35/scores/range.svg) · [v34 读数与配色一致性](paired-v34.md) · [同图三问](results/2026-12-18/paired-v34/scores/paired.svg) · [v34 历史回归](results/2026-12-18/paired-v34/scores/regression.json) · [v33 借位、列式与历史回归](borrow-v33.md) · [v33 迁移判定](results/2026-12-17/borrow-v33/scores/transfer.json) · [v33 历史回归](results/2026-12-17/borrow-v33/scores/regression.json) · [v32 半格训练与同图验收](half-v32.md) · [v32 迁移判定](results/2026-12-17/half-v32/scores/transfer.json) · [v32 四模型对照](results/2026-12-17/half-v32/scores/matched.json) · [区间读图](interval_half_v32.py) · [v31 平移与刻度翻倍对照](shift-v31.md) · [逐对答案图](results/2026-12-17/shift-v31/scores/scale.svg) · [拆题与成本](results/2026-12-17/shift-v31/scores/route.json) · [配对差值训练与读数误差](margin-v30.md) · [v30 迁移判定](results/2026-12-17/margin-v30/scores/transfer.json) · [读数相减对照](results/2026-12-17/margin-v30/scores/subtract.json) · [文字教师与看图求差](teacher-v29.md) · [四色复测与读数对照](palette-v28.md) · [v27 末位保护与回归定位](digit-v27.md) · [回归判定](results/2026-12-17/digit-v27/scores/regression.json) · [迁移判定](results/2026-12-17/digit-v27/scores/transfer.json) · [跨纵轴训练与末位诊断](axis-v26.md) · [v26 判定](results/2026-12-17/axis-v26/scores/transfer.json) · [旧图对照](results/2026-12-17/axis-v26/scores/seen.svg) · [保护训练与纵轴对照](guard-v24-v25.md) · [v25 判定](results/2026-12-17/residual-v25/scores/transfer.json) · [同图三问与复算](triad-v23.md) · [v23 判定](results/2026-12-17/triad-v23/scores/transfer.json) · [当日笔记](../../daily/2026/12/2026-12-17-chart-vlm-transfer.md) · [分层缩放](transfer-v21.md) · [逐题图](results/2026-12-17/layer-v21/scores/answers.svg) · [阶段报告](stage-report.md)

12 月 16 日 v18 开发 5/7，结构和最大项保护均未通过。 目标移动 1 个单位时，单点组连续读对 4/16 组，直接差值连续正确 0/16 组。未进入新迁移。最近一次独立验收仍为 v5 的 7/9 和 2/7，LoRA 权重尚未发布。[v18 报告与复算](point-v18.md) · [读数对照图](results/2026-12-16/point-v18/scores/points.svg) · [v17 报告与复算](step-v17.md) · [逐题回答](results/2026-12-16/step-v17/scores/steps.svg) · [v16 报告与复算](views-v16.md) · [局部标注逐题结果](results/2026-12-16/views-v16/scores/partial.jsonl) · [v15 复算报告](dual-v15.md) · [换图逐题对照](results/2026-12-16/dual-v15/scores/swaps.svg) · [v14 报告与复算](ratio-v14.md) · [交换前后逐题核对](results/2026-12-16/ratio-v14/scores/swap.jsonl) · [v13 实验报告](origin-v13.md) · [高频错答去向](results/2026-12-16/origin-v13/scores/transitions.svg) · [复习前后对比](results/2026-12-16/origin-v13/scores/parents.json) · [v12 报告](density-v12.md) · [逐题变化](results/2026-12-16/density-v12/scores/differences.svg) · [v12 迁移](results/2026-12-16/density-v12/scores/panel.json) · [v11 报告与复算](triangle-v11.md) · [三点对照图](results/2026-12-16/triangle-v11/scores/routes.svg) · [v11 开发判定](results/2026-12-16/mixed-v11/scores/dev.json) · [v11 迁移判定](results/2026-12-16/triangle-v11/transfer/summary.json) · [v10 报告](prompt-v10.md) · [问句对照图](results/2026-12-16/prompt-v10/scores/changes.svg) · [v9 报告](operand-v9.md) · [逐题矩阵](results/2026-12-16/operand-v9/scores/matrix.svg) · [v8 报告](halfstep-v8.md) · [逐组图示](results/2026-12-16/halfstep-v8/scores/triples.svg) · [v8 开发判定](results/2026-12-16/local-gaps-v8/scores/dev.json) · [v7 分布对照](stop-v7.md) · [v5 独立验收](motion-v5.md) · [当日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md) · [阶段报告](stage-report.md)

12 月 8 日完成首轮训练和独立验收，12 月 11 日完成阶段复验。基座加输出格式化在当时的独立确认集通过 9/9，严格正确 42/48，答值正确数保持 42/48。Hugging Face 已发布格式化代码和评测。[阶段报告](stage-report.md) · [Hugging Face 发布](https://huggingface.co/datasets/YueranCao2001/qwen3-vl-2b-zh-chart-qa-evaluation/tree/c681c9523e067cfb3786833bd4aca327620d4255)

## 12 月 8 日开放开发基线

RTX 5070 上完成两轮 16 题推理，逐题输出一致，严格通过 1/16。原始输出有 15 条 Markdown 围栏，单独做格式诊断后仍有差值和类别错误。[日期笔记](../../daily/2026/12/2026-12-08-chart-vlm-baseline.md) · [评分摘要](results/2026-12-08/open-baseline/summary.json) · [复跑记录](results/2026-12-08/open-baseline/replay-verification.json)

开放集共 16 题，八张柱状图、八张折线图，每题输入一张图和一个问题。4 组配对保留题目、坐标轴和配色，仅变更图中的数值。另 4 组保留数据、文字和布局，仅换绘制颜色。图上没有为每个数据点另印数值。生成清单保存答案与单位，推理脚本只把图像和问题放进提示。

- 单题要求输出含 `answer`、`unit` 的 JSON 对象。数值用整数，类别用图中的原文，单位单独填写。逐项记录格式、类型、单位和答案错误。
- 配对分别报告两题都答对，以及答案是否按预期改变或保持。关系符合只说明两个解析出的答案之间满足该条件。单位错误或两边都错仍可能符合关系。
- 本组用于定位错误，独立测试按图表模板隔离后另行冻结。

## 本地复现

以下命令从仓库根目录运行。`$renderPython` 使用有 Pillow 13.0.0 的 Python 3.12 环境和同一版微软雅黑字体 `msyh.ttc`。`$modelPython` 使用具备 CUDA BF16 的 PyTorch，本次环境为 PyTorch `2.7.1+cu128`、torchvision `0.22.1+cu128`、Transformers `4.57.1`、Pillow `11.3.0`。若视觉依赖以独立 `--target` 目录安装，请在当前终端将该目录加入 `PYTHONPATH`。

先将 [Qwen3-VL-2B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) 下载到本地，并把 `$snapshot` 指向名为 `89644892e4d85e24eaac8bacfd4f463576704203` 的快照目录。模型从该目录离线加载。`$runRoot` 选择新的输出目录，推理入口会拒绝覆盖已有运行。

```powershell
$project = 'practice/chart-vlm'
$inputDir = Join-Path $runRoot 'inputs'
$runDir = Join-Path $runRoot 'baseline'
$font = Join-Path $env:WINDIR 'Fonts\msyh.ttc'
& $renderPython "$project/build_dev.py" --output $inputDir --font $font
if ($LASTEXITCODE -ne 0) { throw 'Chart rendering failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$inputDir/manifest.jsonl" --output $runDir
if ($LASTEXITCODE -ne 0) { throw 'Model inference failed' }
& $modelPython "$project/score_dev.py" --manifest "$inputDir/manifest.jsonl" --predictions "$runDir/predictions.jsonl" --output "$runDir/scores.jsonl" --summary "$runDir/summary.json"
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

渲染环境的 Pillow 版本和字体文件影响 PNG 指纹。启动推理前检查权重和逐张图像的 SHA-256。运行记录包含软件版本、生成参数、模型加载时间及 CUDA 峰值。单题生成计时从输入在 GPU 上就绪后开始，到生成完成并同步 CUDA 为止。

<a name="提前结项复现"></a>

## 首轮训练与发布复现

按 12 月 8 日的安排，同日追加微调、独立测试和发布验收。开放开发基线保留在 [原归档提交](https://github.com/YueranCao2001/learning-record/tree/fe3d241c09bde51c0169972e5ddd1e574eac9673/practice/chart-vlm)。生成训练池和留出集时，训练与留出使用不同的图表布局、主题、问题文字和数值种子；图像指纹无交叉。两套留出布局各 24 题，一套带数值标注，一套依赖坐标轴。[数据记录](results/2026-12-08/release/data-receipt.json) · [锁定协议](release-protocol-v1.json)

原定 96 和 192 步在开放题上出现答值退化。基于同一组开放题评估较小学习率的短训和三档 LoRA 缩放，按提前写定的规则选出 `32` 步、学习率 `5e-5` 的版本。其余 48 道题在选定权重后才用于模型推理。[补充选择规则](candidate-repair-v1.json) · [冻结记录](results/2026-12-08/release/freeze.json)

复跑训练时沿用上面的渲染器、模型环境和 `$snapshot`。模型环境另外需要 PEFT 0.17.1。`$releaseRoot` 选择新的本地输出目录。Git 保留实验脚本、协议和归档的原始字节，判分时据此核对 SHA-256。

```powershell
$project = 'practice/chart-vlm'
$data = Join-Path $releaseRoot 'data'
$trainDir = Join-Path $releaseRoot 'train'
& $renderPython "$project/build_release_data.py" --output $data --font $font
if ($LASTEXITCODE -ne 0) { throw 'Release fixtures failed' }
& $modelPython "$project/train_lora.py" --model-snapshot $snapshot --manifest "$data/train/manifest.jsonl" --output $trainDir --steps 32 --seed 608 --lr 0.00005
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
```

上面的训练产物写到 `$trainDir/adapter`。以下首轮冻结对照需要提前设置 `$adapter`，指向原本机保留的权重目录。配置和权重必须匹配 [首轮冻结记录](results/2026-12-08/release/freeze.json) 的 `adapter_sha256`。只持有 GitHub 归档时，可以直接查看[首轮评分](results/2026-12-08/release/first-holdout-summary.json)，并使用下方的[离线重放](#离线重放已发布评测)复核正式发布。

```powershell
$base = Join-Path $releaseRoot 'base'
$candidate = Join-Path $releaseRoot 'candidate'
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$data/holdout/manifest.jsonl" --output $base
if ($LASTEXITCODE -ne 0) { throw 'Base inference failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$data/holdout/manifest.jsonl" --output $candidate --adapter $adapter
if ($LASTEXITCODE -ne 0) { throw 'Adapter inference failed' }
& $modelPython "$project/compare_release.py" --manifest "$data/holdout/manifest.jsonl" --protocol "$project/release-protocol-v1.json" --freeze "$project/results/2026-12-08/release/freeze.json" --base $base --candidate $candidate --output "$releaseRoot/report"
if ($LASTEXITCODE -ne 0) { throw 'Release comparison failed' }
```

命令成功退出表示完成了计算。发布判定读取报告中 `summary.json` 的 `eligible_for_release` 和各项 `gates`。该候选的退化和未通过门槛写入[阶段报告](stage-report.md)。

二次确认对基座原始输出及加格式化的链路使用同一批预测。格式化器只读取回复字符串，保留数值、类别和单位。格式契约适用于自然语言类别标签与整数读数，纯数字类别标签超出此范围。

```powershell
$confirm = Join-Path $releaseRoot 'confirmation'
$raw = Join-Path $releaseRoot 'confirmation-base'
& $renderPython "$project/build_confirmation_data.py" --output $confirm --font $font
if ($LASTEXITCODE -ne 0) { throw 'Confirmation fixtures failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$confirm/holdout/manifest.jsonl" --output $raw
if ($LASTEXITCODE -ne 0) { throw 'Confirmation inference failed' }
& $modelPython "$project/score_formatter.py" --manifest "$confirm/holdout/manifest.jsonl" --protocol "$project/release-protocol-v1.json" --freeze "$project/results/2026-12-08/release/confirmation-freeze.json" --base $raw --output "$releaseRoot/format-report"
if ($LASTEXITCODE -ne 0) { throw 'Formatter evaluation failed' }
```

## 12 月 9 日数值标注对照

原定 12 月 9 日的数据和门槛冻结在 12 月 8 日随发布完成。今天用 12 组新合成图单独改变数值标注。每组图在两种条件下分别问差值和两个单点，共 72 次独立生成。固定发布时的基座、提示、调用和格式化器。测试样本用于诊断读数，发布记录按原验收保存。[实验协议](results/2026-12-09/annotation-audit/protocol.json) · [日期笔记](../../daily/2026/12/2026-12-09-chart-vlm-value-label-ablation.md)

以下命令沿用前文的 `$renderPython`、`$modelPython`、`$snapshot` 和 `$font`。`$auditRoot` 选择新的本地目录。

```powershell
$project = 'practice/chart-vlm'
$inputs = Join-Path $auditRoot 'inputs'
$run = Join-Path $auditRoot 'run'
& $renderPython "$project/build_annotation_audit.py" --output $inputs --font $font
if ($LASTEXITCODE -ne 0) { throw 'Annotation fixtures failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$inputs/manifest.jsonl" --output $run
if ($LASTEXITCODE -ne 0) { throw 'Annotation inference failed' }
& $modelPython "$project/score_annotation_audit.py" --manifest "$inputs/manifest.jsonl" --predictions "$run/predictions.jsonl" --output "$auditRoot/score"
if ($LASTEXITCODE -ne 0) { throw 'Annotation scoring failed' }
```

比较两次推理时使用同一份 `manifest.jsonl`，为第二次选择新的推理目录。原始回复、生成 token 数、输入 token 数和视觉网格参与一致性检查，生成计时另记。

## 12 月 10 日刻度间差值对照

延续 12 月 9 日的诊断，新建 16 张无数值标注的图，所有数据点都落在纵轴主刻度之间。对每张图共调用模型三次，分别直接问差值、较高值和较低值。直接回答与程序相减共用同一张图和固定格式化器。程序仅在两个单点均返回整数、且单位非空并完全相同的情况下计算。评分同时记录数值、单位、拒算原因和两种路径的模型生成耗时。[实验协议](results/2026-12-10/offgrid-difference/protocol.json) · [日期笔记](../../daily/2026/12/2026-12-10-chart-vlm-offgrid-difference.md)

直接差值严格正确 5/16，程序差值严格正确 10/16。非中点组的两道程序正确题都由两次单点误差抵消。两轮各 48 条回复一致，逐图评分逐字节一致。[评分摘要](results/2026-12-10/offgrid-difference/summary.json) · [复跑记录](results/2026-12-10/offgrid-difference/replay-verification.json)

下面沿用上文的渲染器、CUDA 环境、字体和模型快照。`$offgridRoot` 使用新的运行目录。

```powershell
$project = 'practice/chart-vlm'
$inputs = Join-Path $offgridRoot 'inputs'
$run = Join-Path $offgridRoot 'run'
& $renderPython "$project/build_offgrid_difference.py" --output $inputs --font $font
if ($LASTEXITCODE -ne 0) { throw 'Off-grid fixtures failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$inputs/manifest.jsonl" --output $run
if ($LASTEXITCODE -ne 0) { throw 'Off-grid inference failed' }
& $modelPython "$project/score_offgrid_difference.py" --manifest "$inputs/manifest.jsonl" --predictions "$run/predictions.jsonl" --output "$offgridRoot/score"
if ($LASTEXITCODE -ne 0) { throw 'Off-grid scoring failed' }
```

复跑使用同一份清单和新的推理与评分目录。结果按 16 张图配对，直接差值计一次生成，程序差值计两个单点的生成耗时之和。

<a name="12-月-11-日结项验收"></a>

## 12 月 11 日阶段验收

从 Hugging Face 固定提交回读三个发布文件，使用下载的格式化器重放二次确认集的 48 条原始回复，输出、评分和摘要与 GitHub 的归档逐字节一致。在 RTX 5070 上重新生成 4 道归档题，核对二次确认集的 `confirm-01-a/b` 发布输出。首轮留出的 `holdout-10-a/b` 用同一对图重载本地 LoRA，复现了两道差值错误。复现时沿用上述模型环境、数据构建和推理入口，从两份冻结清单抽取这两对题，保留原图、题目和图像哈希。[发布回读](results/2026-12-11/closure/release-readback.json) · [真机复验](results/2026-12-11/closure/smoke-evidence.json) · [日期笔记](../../daily/2026/12/2026-12-11-chart-vlm-closure.md)

### 离线重放已发布评测

从仓库根目录用 PowerShell 和 Python 3.12 运行。输入为 GitHub 已归档的 48 条原始回复、对应清单和运行收据，仅使用 Python 标准库。脚本复核冻结哈希，然后重放格式化和判分。

```powershell
$project = 'practice/chart-vlm'
$archive = Join-Path $project 'results/2026-12-08/release'
$replay = Join-Path ([System.IO.Path]::GetTempPath()) ("chart-vlm-" + [guid]::NewGuid())
$raw = Join-Path $replay 'raw'
$report = Join-Path $replay 'report'
New-Item -ItemType Directory -Path $raw -ErrorAction Stop | Out-Null
Copy-Item "$archive/confirmation-base-predictions.jsonl" "$raw/predictions.jsonl" -ErrorAction Stop
Copy-Item "$archive/confirmation-base-run-receipt.json" "$raw/run-receipt.json" -ErrorAction Stop
python "$project/score_formatter.py" --manifest "$archive/confirmation-manifest.jsonl" --protocol "$project/release-protocol-v1.json" --freeze "$archive/confirmation-freeze.json" --base $raw --output $report
if ($LASTEXITCODE -ne 0) { throw 'Archived formatter replay failed' }

$expected = @{
    'summary.json'    = 'formatter-summary.json'
    'formatted.jsonl' = 'formatter-predictions.jsonl'
    'scored.jsonl'    = 'formatter-paired.jsonl'
}
foreach ($name in $expected.Keys) {
    $actualHash = (Get-FileHash "$report/$name" -ErrorAction Stop).Hash
    $archiveHash = (Get-FileHash (Join-Path $archive $expected[$name]) -ErrorAction Stop).Hash
    if ($actualHash -ne $archiveHash) { throw "Archived replay differs for $name" }
}
$summary = Get-Content "$report/summary.json" -Raw -ErrorAction Stop | ConvertFrom-Json
if (-not $summary.eligible_for_release) { throw 'Archived release gates failed' }
```

预期结果为三份输出逐字节一致，`eligible_for_release` 为 `true`，严格正确 42/48。完整的模型加载和真机生成沿用上面的复现说明。

## 12 月 14 日差值复盘与复现

先复盘首轮 16 道差值，用 32 条独立单点提问检查两个读数。旧基座和旧 LoRA 各读对 32/32，差值分别答对 11/16 和 7/16。有标注组从 8/8 降至 5/8，贡献了四题净退化中的三题。两个读数在单独提问时正确，仍无法确定模型直接答差值时取了哪两个数。[首轮诊断](results/2026-12-14/diagnosis/score/summary.json) · [逐题结果](results/2026-12-14/diagnosis/score/paired.jsonl)

本轮按 [v2 协议](difference-protocol-v2.json) 进行，保留原 9 项门槛的原始输出口径。基座与候选再共用已发布的格式化器，另外要求无标注差值和全部差值严格正确数各至少多一题，单点题的数值、严格正确数及数字题单位正确数均不下降，额外探针的数值与单位也各自不下降。主问题直接使用模型回答，单点相减只用于诊断。换配色的两题属于同一组，分数按题统计，另附配对变化。

### 离线复核

从仓库根目录运行，先把 `$renderPython` 设为带 Pillow 的 Python 解释器路径。首轮错例复盘需要导入原始绘图模块，v2 重算只用 Python 标准库。每次运行选择新的临时目录。

```powershell
$project = 'practice/chart-vlm'
$day = Join-Path $project 'results/2026-12-14'
$archive = Join-Path $day 'v2'
$check = Join-Path ([IO.Path]::GetTempPath()) ('chart-review-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $check -ErrorAction Stop | Out-Null
& $renderPython "$project/diagnose_difference.py" --runs "$day/diagnosis" --output "$check/diagnosis"
if ($LASTEXITCODE -ne 0) { throw 'First holdout replay failed' }
foreach ($name in @('summary.json', 'paired.jsonl')) {
    if ((Get-FileHash "$check/diagnosis/$name" -ErrorAction Stop).Hash -ne (Get-FileHash "$day/diagnosis/score/$name" -ErrorAction Stop).Hash) {
        throw "Diagnosis replay differs for $name"
    }
}
python "$project/verify_difference_v2.py" --root $archive --output "$check/selection.json"
if ($LASTEXITCODE -ne 0) { throw 'Selection replay failed' }
python "$project/verify_difference_v2.py" --root $archive --selection "$archive/selection.json" --output "$check/decision.json"
if ($LASTEXITCODE -ne 0) { throw 'Independent evaluation replay failed' }
foreach ($name in @('selection.json', 'decision.json')) {
    if ((Get-FileHash "$check/$name" -ErrorAction Stop).Hash -ne (Get-FileHash "$archive/$name" -ErrorAction Stop).Hash) {
        throw "Replay differs for $name"
    }
}
```

### 重新生成与训练

- 首轮复盘沿用 [首轮训练与发布复现](#首轮训练与发布复现) 的图像和冻结权重。用 `diagnose_difference.py --holdout <原始 holdout 目录> --output <工作目录>/inputs` 生成探针，分别用 `run_baseline.py` 对这份清单运行基座和原候选，输出到工作目录的 `base` 与 `candidate`。再按上方命令将 `--runs` 指向工作目录。
- v2 用渲染环境运行 `build_difference_v2.py --font <msyh.ttc 路径> --output <工作目录>/data`。对照 [数据记录](results/2026-12-14/v2/data/data-receipt.json) 和 [冻结指纹](results/2026-12-14/v2/input-freeze.json)。训练使用 `train_lora.py`，原 96 图和补强 96 图各跑两种预算，种子 608，32 步使用 `5e-5`，96 步使用 `2.5e-5`，其余参数沿用首轮。按协议中的四个名称分别保存在 `train/<名称>`。
- 对开发集和留出集，各自在原目录将 `manifest.jsonl` 和 `probes.jsonl` 的字节按此顺序拼接为推理清单。保留图像相对路径。开发集运行基座和四组 adapter，输出到 `dev/base` 与 `dev/<名称>`。执行上方筛选命令生成选择记录，锁定候选后，留出集只运行基座和该候选，输出到 `holdout/base` 与 `holdout/candidate`。重算时 `--root` 指向含冻结记录的工作目录。独立重训的权重与原始训练收据分别核对。
- 复查某组逐题结果时，运行 `score_difference_v2.py --manifest <分组目录>/manifest.jsonl --protocol <项目目录>/release-protocol-v1.json --base <基座输出> --candidate <候选输出> --output <新目录>`。它自动读取同目录的 `probes.jsonl`。最终数值门槛由 `decision.json` 的 `quality_passed` 给出，发布还需完成独立重载验证。

## v3 数据冻结与复核

目标是检验额外读数练习是否应该对准直接差值题中的两个点。训练组共用 96 张图和 96 道主问题。每张差值图有两道辅助题，对照组读两个无关点，实验组读两个操作数。每组共 192 条训练输入。开发和留出按主问题与探针分开评分。三组均包含刻度间中点、非中点、数值交换和配色替换。

| 入口 | 用途 |
| --- | --- |
| [生成脚本](build_difference_v3.py) · [清单指纹](results/2026-12-14/v3/data/data-receipt.json) | 渲染图像，分别生成主问题、附加题及按顺序拼接的完整输入 |
| [训练模板预检](preflight_difference_v3.py) · [预检记录](results/2026-12-14/v3/preflight.json) | 只读训练清单，核对两组样本顺序、来源图、监督掩码和 token 数。只加载本地处理器 |
| [交叉检查](verify_data_v3.py) · [冻结记录](results/2026-12-14/v3/input-freeze.json) | 核对两次生成、图中点位、配对变化、目标读数及历史交叉情况。复用评分器的输入检查，不产生模型分数 |
| [反例测试](test_data_v3.py) | 在训练与开发记录的内存副本中注入六类错误，验证检查能拒绝错误输入 |

从仓库根目录执行，沿用[本地复现](#本地复现)的两个 Python 环境、字体与固定模型快照，模型环境还需 PEFT 0.17.1。将 `$runRoot` 指向新的输出目录。若视觉依赖安装在单独的目录，将 `$visionDeps` 指向该目录，仅在预检时加载，避免替换渲染环境的 Pillow。若已安装在模型环境内，设 `$visionDeps = $null`。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-14/v3"
$font = Join-Path $env:WINDIR 'Fonts\msyh.ttc'
foreach ($name in @('data', 'rebuild')) {
    & $renderPython "$project/build_difference_v3.py" --font $font --output "$runRoot/$name"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $name" }
}
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython "$project/preflight_difference_v3.py" --data "$runRoot/data" --model-snapshot $snapshot --output "$runRoot/preflight.json"
    if ($LASTEXITCODE -ne 0) { throw 'Template check failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
& $renderPython "$project/test_data_v3.py" --data "$runRoot/data"
if ($LASTEXITCODE -ne 0) { throw 'Negative checks failed' }
& $renderPython "$project/verify_data_v3.py" --data "$runRoot/data" --rebuild "$runRoot/rebuild" --preflight "$runRoot/preflight.json" --output "$runRoot/input-freeze.json"
if ($LASTEXITCODE -ne 0) { throw 'Input verification failed' }
$frozen = @(Get-Item "$archive/input-freeze.json", "$archive/preflight.json") + @(Get-ChildItem "$archive/data" -Recurse -File)
foreach ($f in $frozen) {
    $relative = $f.FullName.Substring((Get-Item $archive).FullName.Length + 1)
    if ((Get-FileHash "$runRoot/$relative" -ErrorAction Stop).Hash -ne (Get-FileHash $f.FullName).Hash) {
        throw "Archive mismatch in $relative"
    }
}
```

仓库保留七份分项清单和三份记录，图像和四份合并输入在本地生成。复核时比较的是同一环境生成的字节，字体、软件版本和分词器文件也会影响指纹。历史对照使用 12 份归档清单，旧清单缺失的字段计数保存在 `history.rows_missing_field`。三个新集合另核对有序数列、实际画布和绘图区、标题、横轴标签及提问模板。

## v3 训练与开发筛选

[预先登记的方案](difference-protocol-v3.json) 在[启动训练前提交](https://github.com/YueranCao2001/learning-record/commit/dbb8a9f5bea83336eb8a0830bc08dfb2bc43e475)。固定 Qwen3-VL-2B-Instruct、种子 608、192 步、学习率 `1.25e-5` 和相同的语言侧注意力 LoRA。每组从同一基座重新初始化。

| 组别 | 训练清单 | 遍历次数 | 对照目的 |
| --- | --- | ---: | --- |
| original | 12 月 8 日原始 96 题 | 2 | 原训练池参照 |
| reinforced | v2 补强 96 题 | 2 | 与原始池比较整套数据调整 |
| control | v3 的 `train/control.jsonl` | 1 | 直接差值题外，练习同图另外两个点 |
| operands | v3 的 `train/operands.jsonl` | 1 | 将附加读数题对准差值题的两个操作数 |

开发推理使用 `dev/combined.jsonl`。24 道主问题和 24 道探针由 [v2 评分器](score_difference_v2.py) 分别判分。[v3 筛选脚本](select_difference_v3.py) 先逐项比较候选与基座的 7 个指标，再从满足条件的候选中按预定顺序选择。所有候选均未达到要求时，`selected` 为 `null`。原有 9 项独立验收门槛不在开发集上计分。

**只复核已归档的结果。** 在仓库根目录用 Python 3.12 执行下列命令。重算将核对清单、训练顺序、逐步监督量、四组训练与推理收据中的指纹，并从原始输出重算[逐题判分](results/2026-12-14/v3/scores/dev/paired.jsonl)和[筛选结果](results/2026-12-14/v3/scores/dev/selection.json)。该步骤不加载模型，无法代替二进制权重重载。

```powershell
$project = 'practice/chart-vlm'
python "$project/test_selection_v3.py" -v
if ($LASTEXITCODE -ne 0) { throw 'Selection tests failed' }
python "$project/select_difference_v3.py" --root "$project/results/2026-12-14/v3" --replay
if ($LASTEXITCODE -ne 0) { throw 'Development replay failed' }
```

**重新训练。** 先按上节重建 v3 输入，再将 `$original` 和 `$reinforced` 指向按首轮与 v2 生成步骤得到的两份 `train/manifest.jsonl`，保留各自同目录的图像。[批量复现脚本](run_development_v3.py) 串行调用原训练和推理脚本。加 `--check-only` 仅核验依赖及数据指纹。完整执行需要 GPU，训练目录和开发输出目录须尚未创建。

```powershell
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython "$project/run_development_v3.py" --root $runRoot --model-snapshot $snapshot --original $original --reinforced $reinforced
    if ($LASTEXITCODE -ne 0) { throw 'Training or development inference failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
python "$project/select_difference_v3.py" --root $runRoot
if ($LASTEXITCODE -ne 0) { throw 'Adapter verification or development selection failed' }
```

首次筛选会读取四组本地 adapter 配置和权重，核对实际字节与训练和推理时的 SHA-256。重新训练产生的新收据含计时，须与当次运行的结果配套使用。新留出集不在上述运行入口内。

## v3 学习率对照

[追加方案](lr-study-v3.json) 在[新训练前登记](https://github.com/YueranCao2001/learning-record/commit/279106bd2becf6a047cb80977983099da4b9063f)。只变更学习率，在非目标点组和操作数组内分别比较 `1.25e-5`、`2e-6`、`5e-7`。最高一档和基座直接复用上一轮开发记录。其余四次训练都从同一基座开始，每组按种子 608 遍历 192 条训练样本一次。当前开发题已经用于选模，本次结果只能用于诊断。

| 文件 | 复核内容 |
| --- | --- |
| [逐题对照](results/2026-12-14/v3-lr/scores/dev/paired.jsonl) | 用 `case_id` 对齐基座及六组 LoRA，按 `probe` 区分主问题和额外读数题 |
| [筛选与变化明细](results/2026-12-14/v3-lr/scores/dev/selection.json) | 对基座执行原 7 项检查。另与同组旧学习率逐题比较，列出改善、退化及涉及的图对 |
| [权重增量](results/2026-12-14/v3-lr/updates.json) | 用保存的 A、B 矩阵计算缩放后权重增量的 Frobenius 范数，按相同训练组的旧学习率归一化。仅用于分析 |

**离线重算。** 在仓库根目录运行。此过程读取归档的训练和推理收据、原始回复及固定清单，不需要 GPU 或本机权重。它不重新计算权重范数。

```powershell
$project = 'practice/chart-vlm'
python "$project/test_selection_v3.py" -v
if ($LASTEXITCODE -ne 0) { throw 'Selection tests failed' }
python "$project/test_lr_study.py" -v
if ($LASTEXITCODE -ne 0) { throw 'Comparison tests failed' }
python "$project/select_lr_study.py" --root "$project/results/2026-12-14/v3-lr" --replay
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }
```

**重新训练。** 按上文重建 v3 数据，将 `$data` 指向含训练和开发清单的 `data` 目录，`$lrRoot` 指向尚不存在的目录。使用前述离线模型环境，运行 [训练入口](run_lr_study.py) 后由 [筛选脚本](select_lr_study.py) 对照本地 adapter 与训练、推理收据。仅需核对输入时，在第一条命令末尾加 `--check-only`，无需执行第二条。

```powershell
& $modelPython "$project/run_lr_study.py" --data $data --model-snapshot $snapshot --root $lrRoot
if ($LASTEXITCODE -ne 0) { throw 'Training or development inference failed' }
python "$project/select_lr_study.py" --root $lrRoot
if ($LASTEXITCODE -ne 0) { throw 'Selection failed' }
```

**单独核对权重增量。** [CPU 诊断脚本](measure_lr_updates.py) 需要本轮四份本地 adapter 和上轮两份原始 adapter。`$referenceRoot` 下应保留 `train/control` 与 `train/operands` 目录，以及与归档完全一致的训练收据。只有 Git 归档时可核对已记录的数字与指纹，无法还原二进制权重。

```powershell
& $modelPython "$project/measure_lr_updates.py" --reference $referenceRoot --root $lrRoot --output "$lrRoot/updates.json"
if ($LASTEXITCODE -ne 0) { throw 'Weight diagnostics failed' }
```

## v3 短差值对照

[训练前的提交](https://github.com/YueranCao2001/learning-record/commit/9f542fc184c02c03c991d211e2e4e70da404cfb8) 固定了[方案](short-gap-protocol.json)、[数据](results/2026-12-14/v3-gap/data/data-receipt.json)和[预算](results/2026-12-14/v3-gap/preflight.json)。每一组都和自己上轮的 `5e-7` 权重比较。原开发集继续用 7 项门槛筛选，新场景只做诊断。两套题各自的分母和用途如下。

| 入口 | 内容 | 读法 |
| --- | --- | --- |
| [原开发集](results/2026-12-14/v3-gap/scores/dev.jsonl) | 24 道主问题和 24 道读数探针 | `base` 是基座。`prior-control` 与 `prior-operands` 是上一轮非目标点组与操作数组。`control` 与 `operands` 是本轮两组 |
| [新场景](results/2026-12-14/v3-gap/scores/fresh.jsonl) | 8 对差值、4 对单点及 32 道读数探针 | 同一 `pair_id` 内按 `gap` 找到短差值和常规差值。a、b 的先后顺序不代表差值大小 |
| [筛选结果](results/2026-12-14/v3-gap/scores/selection.json) | 原开发集与新增诊断分开汇总 | `checks` 只来自原开发集。`short_to_regular` 按常规减短差值记录方向和变化量，属于事后分析 |
| [逐位诊断](results/2026-12-14/v3-gap/scores/digits.json) | 基座数值答错的主问题和探针 | 固定基座回答中首个不同数字之前的内容，再比较正确位与误答位的 logit。此项需要模型前向计算，不能替代自然生成 |

**离线复核。** 以下命令用标准库从归档回复重算两份逐题表和筛选结果。测试还会检查逐位诊断的脚本指纹和错题覆盖，不重新计算 GPU 输出。

```powershell
$project = 'practice/chart-vlm'
$gapArchive = "$project/results/2026-12-14/v3-gap"
python -B -m unittest discover -s $project -p 'test_gap*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Gap study tests failed' }
python -B "$project/select_gap_study.py" --root $gapArchive --replay
if ($LASTEXITCODE -ne 0) { throw 'Gap study replay failed' }
```

**重新训练和诊断。** 沿用前文的模型快照、视觉依赖与字体。`$renderPython` 使用与数据收据一致的 Python 和 Pillow。`$data` 指向原 v3 数据，`$lrRoot` 下应保留上轮两组低学习率的 adapter。训练所需权重和渲染图均不入库。将 `$trial` 设为一个新的工作目录，先重建清单并逐字节核对预检结果。训练入口的 `--check-only` 只核对输入，不写入训练结果。

```powershell
$gapData = "$trial/data"
$gapRoot = "$trial/run"
& $renderPython "$project/build_gap_data.py" --font $font --output $gapData
if ($LASTEXITCODE -ne 0) { throw 'Data build failed' }
& $modelPython "$project/preflight_difference_v3.py" --data $gapData --model-snapshot $snapshot --output "$trial/preflight.json"
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
if ((Get-FileHash "$trial/preflight.json").Hash -ne (Get-FileHash "$gapArchive/preflight.json").Hash) { throw 'Preflight differs' }
$inputs = @('--data', $gapData, '--prior-data', $data, '--reference', $lrRoot, '--root', $gapRoot, '--model-snapshot', $snapshot)
& $modelPython "$project/run_gap_study.py" @inputs
if ($LASTEXITCODE -ne 0) { throw 'Training or inference failed' }
python -B "$project/select_gap_study.py" --root $gapRoot
if ($LASTEXITCODE -ne 0) { throw 'Selection failed' }
& $modelPython "$project/measure_gap_digits.py" @inputs --output "$gapRoot/scores/digits.json"
if ($LASTEXITCODE -ne 0) { throw 'Digit comparison failed' }
```

[训练入口](run_gap_study.py) 只调用原开发集和新场景。首次[评分](select_gap_study.py)核对本轮本地权重，重放时沿用训练与推理收据中的指纹。[逐位诊断](measure_gap_digits.py)独立加载五组模型配置，先复核筛选输出，再对相同的回答前缀做前向计算。重新运行的计时及 GPU 浮点结果应与当次收据一起保存。

## v3 目标点与干扰点对照

[预先登记的方案](point-protocol.json)和[输入提交](https://github.com/YueranCao2001/learning-record/commit/21f98693777c2846f0ff9bb286e2da621f07b1cb)固定了基座和两份短差值 LoRA。本次不更新参数，只验证对图中数值变化的反应。配对数据来自 8 个开发场景，每个场景的四图共用题目、横轴标签、颜色和坐标轴范围。高低两个目标各自单问一次，与直接差值分开生成。

| 复核入口 | 解释 |
| --- | --- |
| [输入清单](results/2026-12-14/v3-points/data/manifest.jsonl) | `variant` 的第一位表示是否移动目标点，第二位表示是否移动干扰点。沿用原评分器时 `pair_id` 对应固定干扰点的两张图 |
| [像素校验](results/2026-12-14/v3-points/render.json) | 32 张图共 160 个点。柱图允许柱体及标注变化，折线图同时允许相邻线段变化。未做文字识别 |
| [逐题输出](results/2026-12-14/v3-points/scores/paired.jsonl) | 32 条直接回答和 64 条单点探针对齐三种配置。按 `probe` 分开，`raw` 是原始文本判分 |
| [逐对结果](results/2026-12-14/v3-points/scores/edges.jsonl) | 每种配置 16 对只改干扰点，16 对只改目标点。两次都对记作 `both_correct`，变化量正确另计。同一图参与两次对照 |
| [诊断汇总](results/2026-12-14/v3-points/scores/summary.json) | `direct` 使用直接回答。`computed` 由两道探针单独读数后相减，遇到无效输入会拒算，不计作 LoRA 的直接回答 |
| [倒序复跑](results/2026-12-14/v3-points/repeat/summary.json) | 事后选择场景 02、07，各含 4 道差值、8 道探针。每种配置重新加载模型，按原顺序的逆序执行，再按题号逐字比较 |

**只用 Git 归档复核。** 在仓库根目录运行。脚本核对回复、收据、场景配对和统计结果，不能从归档重建未发布的权重。

```powershell
$project = 'practice/chart-vlm'
$points = "$project/results/2026-12-14/v3-points"
python -B -m unittest discover -s $project -p 'test_point*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Point tests failed' }
python -B "$project/score_point_dev.py" --root $points --replay
if ($LASTEXITCODE -ne 0) { throw 'Panel replay failed' }
python -B "$project/repeat_point_dev.py" --root $points --replay
if ($LASTEXITCODE -ne 0) { throw 'Reverse replay failed' }
```

**重建图像和重跑模型。** 使用前述渲染环境、字体与模型环境。将 `$pointWork` 指向一个新的工作目录。`$gapRoot` 是上一节保留两份本地 adapter 的运行目录，启动时会核对权重指纹。可先在 `run_point_dev.py` 命令末尾加 `--check-only` 检查环境。

```powershell
$panel = "$pointWork/data"
$pointRun = "$pointWork/run"
& $renderPython "$project/build_point_dev.py" --font $font --output $panel
if ($LASTEXITCODE -ne 0) { throw 'Point build failed' }
& $renderPython "$project/check_point_render.py" --data $panel --output "$pointWork/render.json"
if ($LASTEXITCODE -ne 0) { throw 'Render audit failed' }
if ((Get-FileHash "$pointWork/render.json").Hash -ne (Get-FileHash "$points/render.json").Hash) { throw 'Pixel evidence differs' }
$inputs = @('--data', $panel, '--model-snapshot', $snapshot, '--reference', $gapRoot, '--root', $pointRun)
& $modelPython "$project/run_point_dev.py" @inputs
if ($LASTEXITCODE -ne 0) { throw 'Point inference failed' }
python -B "$project/score_point_dev.py" --root $pointRun
if ($LASTEXITCODE -ne 0) { throw 'Point scoring failed' }
& $modelPython "$project/repeat_point_dev.py" @inputs
if ($LASTEXITCODE -ne 0) { throw 'Reverse inference failed' }
```

## v3 换色和干扰点训练对照

[训练前的版本](https://github.com/YueranCao2001/learning-record/commit/49c7c63345a6de1f669d307f40fe516b1dbe82f8)固定了[方案](point-training-protocol.json)、两组清单、[监督预算](results/2026-12-14/v3-point-train/preflight.json)和上一轮基座输出的指纹。16 个新训练场景各有四张图。两组共用原图和目标变化图，另外两张分别只换色或只移动无关点。模型始终回答直接差值及两个目标的单点读数。

| 文件 | 复核方法 |
| --- | --- |
| [输入收据](results/2026-12-14/v3-point-train/data/data-receipt.json) | 每组清单按编号归档为四段，每段 48 行。直接拼接字节即可恢复训练清单，每组前 64 行是差值，后 128 行是单点 |
| [原开发集逐题表](results/2026-12-14/v3-point-train/scores/dev.jsonl)与[选模报告](results/2026-12-14/v3-point-train/scores/selection.json) | `base`、`palette`、`distractor` 分别表示原基座、换色组、干扰点组。原 7 项门槛只用原 v3 开发题计算 |
| [配对场景逐题表](results/2026-12-14/v3-point-train/scores/points.jsonl)与[两种变动的逐对结果](results/2026-12-14/v3-point-train/scores/edges.jsonl) | 复用上轮的 8 个开发场景，按有无标注拆分。该组数据已用于设计实验，不能当作独立验收 |
| [权重对照](results/2026-12-14/v3-point-train/updates.json) | 以 CPU 双精度计算缩放后的 LoRA 权重增量，逐个投影显式展开核对。重算需要两份本地 adapter |
| [答案词元损失](results/2026-12-14/v3-point-train/loss/summary.json) | 事后诊断。对相同图和相同正确前缀，分开记录第一个输出词元、答案数字及其余监督词元的负对数似然。每项按词元数加权，不参与选模 |
| [加载顺序复核](results/2026-12-14/v3-point-train/loading.json) | 对照独立加载、追加第二份权重、在同名位置再次加载。核对 224 个张量并用模型原生损失抽查每种配置的 4 道题 |

**从 Git 归档复核。** 在仓库根目录运行。无需 GPU。离线复核会从逐题回复计算筛选和配对统计，从逐题损失表恢复各分组均值，并检查权重对照的指纹和数值关系。模型前向计算与矩阵乘法需要下方的模型环境。

```powershell
$project = 'practice/chart-vlm'
$contrast = "$project/results/2026-12-14/v3-point-train"
python -B -m unittest discover -s $project -p 'test_training_contrast.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Contrast tests failed' }
python -B "$project/score_point_training.py" --root $contrast --replay
if ($LASTEXITCODE -ne 0) { throw 'Selection replay failed' }
python -B "$project/point_answer_loss.py" --root $contrast --replay
if ($LASTEXITCODE -ne 0) { throw 'Loss replay failed' }
```

**重跑训练。** 先按上文重建 v3 的 `$data/dev` 与目标点对照的 `$panel`，二者都应有 `combined.jsonl` 和对应 PNG。沿用同一模型环境和本地快照，设 `$contrastWork` 为新的工作目录。训练入口会在第一次优化器更新前核对初始化指纹。仅检查数据和快照时，可给训练入口加 `--check-only` 并停在该步。

```powershell
$trainData = "$contrastWork/data"
$trainRun = "$contrastWork/run"
& $renderPython "$project/build_point_train.py" --font $font --output $trainData
if ($LASTEXITCODE -ne 0) { throw 'Training data build failed' }
& $modelPython "$project/preflight_point_train.py" --data $trainData --model-snapshot $snapshot --output "$contrastWork/preflight.json"
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
if ((Get-FileHash "$contrastWork/preflight.json").Hash -ne (Get-FileHash "$contrast/preflight.json").Hash) { throw 'Preflight differs' }
$inputs = @('--data', $trainData, '--points', $panel, '--model-snapshot', $snapshot, '--root', $trainRun)
& $modelPython "$project/run_point_training.py" @inputs --dev "$data/dev"
if ($LASTEXITCODE -ne 0) { throw 'Matched training failed' }
python -B "$project/score_point_training.py" --root $trainRun
if ($LASTEXITCODE -ne 0) { throw 'Selection failed' }
& $modelPython "$project/compare_point_updates.py" --root $trainRun --output "$trainRun/updates.json"
if ($LASTEXITCODE -ne 0) { throw 'Update comparison failed' }
& $modelPython "$project/point_answer_loss.py" @inputs
if ($LASTEXITCODE -ne 0) { throw 'Loss analysis failed' }
& $modelPython "$project/audit_point_loading.py" @inputs --output "$trainRun/loading.json"
if ($LASTEXITCODE -ne 0) { throw 'Adapter loading audit failed' }
```

正式评测始终采用独立加载。当前环境中，第二份 adapter 的追加加载可能导致精度变化。需要复用同一实例时，先检查活动权重和磁盘文件的张量值，再确认原生损失与基准一致。详见[核对脚本](audit_point_loading.py)。

新运行产生的训练和推理收据含计时，按当次结果成套保留。两份权重都留在本机，Git 中仅记录指纹。

## v3 回答前缀对照

[主实验登记](https://github.com/YueranCao2001/learning-record/commit/60daecad80af7b156f07a0a2c005e9b4ecba62b9)固定了[三种前缀](prefix-protocol.json)、生成设置和评分代码。使用第 13 节的 32 张配对开发图、三种既有权重和相同问题，不更新权重。自由生成基线的原始文本、模型版本和数据指纹沿用[训练对照](results/2026-12-14/v3-point-train/scores/selection.json)。不调用独立留出集，不改变候选排序。

| 证据 | 如何解释 |
| --- | --- |
| [基座](results/2026-12-14/v3-prefix/scores/base.json) · [换色组](results/2026-12-14/v3-prefix/scores/palette.json) · [干扰点组](results/2026-12-14/v3-prefix/scores/distractor.json) | 每份结果分别按全部、无标注、有标注统计。首位数字、完整数值、单位、严格正确和原始格式分开计数。`strict_changes` 记录答对与答错之间翻转的题号 |
| [干扰点组差值](results/2026-12-14/v3-prefix/scores/distractor-difference.jsonl) · [干扰点组读数](results/2026-12-14/v3-prefix/scores/distractor-read.jsonl) | 每行是同一题的四种回答。原始文本保存在各模型和前缀子目录的 `predictions.jsonl`。每条 `output` 含预填部分，`first_token` 只记录首个续写词元 |
| [空格对照](results/2026-12-14/v3-prefix/space/summary.json) · [逐题判分](results/2026-12-14/v3-prefix/space/paired.jsonl) | 事后补充，仅复核 4 个无标注场景的 32 次单点提问。复用两种纯 JSON 的主实验结果，补齐另外两个条件。两位目标的提问共享图片 |
| [紧凑加空格的全题复查](results/2026-12-14/v3-prefix/complete/summary.json) | 看到无标注读数结果后补测。每组复用 32 条已有回复，补跑 32 道带标注读数和 32 道直接差值，按题号与自由、紧凑和换行条件比较 |
| [基座词元回放](results/2026-12-14/v3-prefix/trace.json) | 事后复查基座在已有相同可见开头、补全结果却变化时的实际词元序列。仅覆盖被选中的差异样本 |

**离线重放。** 在仓库根目录执行。归档包含完整回答、计数、权重指纹和复查样本的词元编号。无需安装视觉库。以下命令不生成新回复。

```powershell
$project = 'practice/chart-vlm'
$prefixArchive = "$project/results/2026-12-14/v3-prefix"
python -B -m unittest discover -s $project -p 'test_prefix*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Prefix tests failed' }
foreach ($script in @('score_prefix_dev', 'cross_prefix_spacing', 'trace_prefix_tokens', 'complete_prefix_panel')) {
    python -B "$project/$script.py" --root $prefixArchive --replay
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $script" }
}
```

**重新生成。** 按上节准备两份本地 adapter（`$trainRun`）、开发图片目录（`$panel`）和离线模型环境。将 `$prefixRun` 指向新目录，首次运行前目录须不存在。预检只核对输入和分词。正式运行时每组独立加载，并检查 LoRA 张量与文件逐一相等。所有模式按单图贪心生成，预填与续写合计最多 64 个词元。

```powershell
$prefixArgs = @('--model-snapshot', $snapshot, '--data', $panel, '--root', $prefixRun)
& $modelPython "$project/run_prefix_dev.py" @prefixArgs --reference $trainRun --check-only
if ($LASTEXITCODE -ne 0) { throw 'Prefix preflight failed' }
& $modelPython "$project/run_prefix_dev.py" @prefixArgs --reference $trainRun
if ($LASTEXITCODE -ne 0) { throw 'Prefix generation failed' }
python -B "$project/score_prefix_dev.py" --root $prefixRun
if ($LASTEXITCODE -ne 0) { throw 'Prefix scoring failed' }
& $modelPython "$project/trace_prefix_tokens.py" @prefixArgs
if ($LASTEXITCODE -ne 0) { throw 'Base trace failed' }
& $modelPython "$project/cross_prefix_spacing.py" @prefixArgs --reference $trainRun
if ($LASTEXITCODE -ne 0) { throw 'Spacing diagnostic failed' }
& $modelPython "$project/complete_prefix_panel.py" @prefixArgs --reference $trainRun
if ($LASTEXITCODE -ne 0) { throw 'Full panel diagnostic failed' }
```

补全评测将模型续写接回预填内容再评分。输出格式合规仅说明拼接后的文本符合结构约定。上线前仍需按原始提示验证模型自行生成的完整回答。

## 12 月 15 日刻度密度对照

[当天笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md) · [预先固定的方案](tick-protocol.json) · [输入指纹与像素检查](results/2026-12-15/ticks/images.json) · [总分与复跑](results/2026-12-15/ticks/scores/summary.json)

在 12 月 14 日的 32 张配对开发图上做三种自由生成。原图记作 `original`，只加中间网格线记作 `grid`，在线的左侧补上刻度值记作 `ticks`。三个版本的题号、问题及真值共用[差值清单](results/2026-12-14/v3-points/data/manifest.jsonl)和[读数清单](results/2026-12-14/v3-points/data/probes.jsonl)。所有坐标均以原图左上角为原点。

| 要核查的内容 | 复核入口 |
| --- | --- |
| 每张图上两个单问和直接差值 | [基座](results/2026-12-15/ticks/scores/base-charts.jsonl) · [换色组](results/2026-12-15/ticks/scores/palette-charts.jsonl) · [干扰点组](results/2026-12-15/ticks/scores/distractor-charts.jsonl)。按高点、低点、直接差值排列，`status` 用固定格式化器评分，`raw` 保留原始判定 |
| 哪些题得分，哪些题退步 | [基座](results/2026-12-15/ticks/scores/base-changes.json) · [换色组](results/2026-12-15/ticks/scores/palette-changes.json) · [干扰点组](results/2026-12-15/ticks/scores/distractor-changes.json)。先选条件对，再看 `axis` 或 `labelled`，误差只比较两边都有效的题 |
| 哪些场景贡献了差异 | [逐场景结果](results/2026-12-15/ticks/scores/scenes.json) · [事后检查](results/2026-12-15/ticks/scores/sensitivity.json)。后者按三版共同有效题统计刻度位置，并逐场景剔除后重算严格正确数 |
| 原始输出和权重指纹 | [正式生成](results/2026-12-15/ticks/run) · [倒序抽查](results/2026-12-15/ticks/recheck)。每份 `predictions.jsonl` 在同目录中都有对应的 `run-receipt.json` |

### 仅用仓库复核

在仓库根目录运行。用 Python 标准库重算，不下载模型、图片或权重。复核脚本依次校验登记文件、输入清单、模型与运行记录、原图回答、倒序抽样和每份评分文件。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/ticks"
python -B -m unittest discover -s $project -p 'test_tick*.py'
if ($LASTEXITCODE -ne 0) { throw 'Tick tests failed' }
python -B "$project/score_tick_dev.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Tick replay failed' }
```

### 重建输入与逐图查看

使用新的工作目录。渲染环境为 Python 3.12.16、Pillow 13.0.0 和与原开发图相同的微软雅黑。渲染收据记录 Python 补丁版本，逐字节核验时也要匹配。预先指定 `$renderPython`、`$font` 和 `$tickWork`，并在加载模型依赖前渲染。查看页只含本地生成的图和已经核验的结果，不联网。

```powershell
& $renderPython -B "$project/build_tick_dev.py" --output "$tickWork/panel" --font $font
if ($LASTEXITCODE -ne 0) { throw 'Rendering failed' }
python -B "$project/make_tick_view.py" --fixtures "$tickWork/panel" --root $archive --output "$tickWork/ticks.html"
if ($LASTEXITCODE -ne 0) { throw 'Viewer verification failed' }
```

### 用本地权重复跑

沿用[训练对照](#v3-换色和干扰点训练对照)的原图目录 `$panel`、训练输出 `$trainRun`、离线快照 `$snapshot` 和模型环境。原图目录须有原始 `combined.jsonl` 与图片。推理使用 Python 3.12.14、Pillow 11.3.0 和 PEFT 0.17.1，其余版本由运行收据逐项核对。每次启动时校验基座及 adapter，生成时只接收问题和图片。若原图复跑与归档不一致，程序立即停止。

```powershell
$common = @('--data', $panel, '--fixtures', "$tickWork/panel", '--reference', $trainRun, '--model-snapshot', $snapshot)
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/run_tick_dev.py" @common --root "$tickWork/run"
    if ($LASTEXITCODE -ne 0) { throw 'Tick generation failed' }
    & $modelPython -B "$project/run_tick_dev.py" @common --root "$tickWork/recheck" --recheck
    if ($LASTEXITCODE -ne 0) { throw 'Reverse replay failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
Copy-Item -LiteralPath "$tickWork/panel/images.json" -Destination "$tickWork/images.json"
python -B "$project/score_tick_dev.py" --root $tickWork
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

## 12 月 15 日提供读数的差值对照

[当日分析](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#5-把两个数写进问题后差值能算对吗) · [运行前固定的条件](https://github.com/YueranCao2001/learning-record/commit/3234354b380a5502963c67c714aeb8e39db5619e) · [问题原文](results/2026-12-15/operands/prompts.jsonl) · [汇总](results/2026-12-15/operands/scores/summary.json)

固定上一节的原图与三个模型。复用每组 32 条原始差值回复和 64 条单问，保留原来两个目标的先后顺序。所有新增输入只改变用户问题的第一句，助手端不预填。本实验只做开发诊断，带真值的条件不进入候选筛选。

| 条件 | 输入与评分 |
| --- | --- |
| `original` | [原图归档](results/2026-12-15/ticks/run)中每个模型的 `original` 目录。读入前核对运行收据和输出指纹 |
| `names` | 原问前重述两个目标名，用于检查额外提示本身是否改变回答 |
| `given` | 在名称后附上真实读数及单位。衡量在图像仍存在、两数已明确给出的条件下能否答对差值 |
| `self_read` | 按同样句式写入该模型两次独立读数，保持顺序，不校正数值。若任一读数无效或单位错误，跳过生成，记作 `invalid_upstream` 并保留在总分母内 |

在下表中，`derived` 是读数相减的离线参照，`predictions.self_read` 才是回填后模型直接生成的差值。`cancellation` 标出两次误读相互抵消的图。`wrong_equal_high` 与 `wrong_equal_low` 按真实图中两个数判定，仅记录数值碰巧相等的错答。

| 模型 | 逐图明细 | 两种输入之间的变化 |
| --- | --- | --- |
| 基座 | [答案与读数](results/2026-12-15/operands/scores/base-charts.jsonl) | [配对统计](results/2026-12-15/operands/scores/base-changes.json) |
| 换色 LoRA | [答案与读数](results/2026-12-15/operands/scores/palette-charts.jsonl) | [配对统计](results/2026-12-15/operands/scores/palette-changes.json) |
| 干扰点 LoRA | [答案与读数](results/2026-12-15/operands/scores/distractor-charts.jsonl) | [配对统计](results/2026-12-15/operands/scores/distractor-changes.json) |

**事后追加的无图对照。** 发现基座在 `03-00/01` 的同文问题上给出不同答案后，保留系统和用户的文字，移除图像与图像占位符。每两幅图对应相同文字，只保留一条纯文本输入。每组实际只有 16 条，其中 8 条来自无点值标注场景。另复跑 4 道带图题，不追加到主实验分母。[文本与带图逐对结果](results/2026-12-15/operands/text/summary.json)

**只用标准库重算。** 从仓库根目录运行。保留上轮的归档目录结构。

```powershell
$project = 'practice/chart-vlm'
$op = "$project/results/2026-12-15/operands"
python -B -m unittest discover -s $project -p 'test_operand*.py'
if ($LASTEXITCODE -ne 0) { throw 'Operand tests failed' }
python -B "$project/score_operand_dev.py" --root $op --replay
if ($LASTEXITCODE -ne 0) { throw 'Operand replay failed' }
python -B "$project/check_operand_text.py" --root "$op/text" --manifest "$op/prompts.jsonl" --replay
if ($LASTEXITCODE -ne 0) { throw 'Text replay failed' }
```

**本地重新生成。** 令 `$opWork` 指向空工作目录。沿用原开发图片目录 `$panel`、训练输出 `$trainRun`、离线快照 `$snapshot` 和上一节模型环境，使用新的输出路径。下列命令不会训练模型。

```powershell
Copy-Item -LiteralPath "$op/prompts.jsonl" -Destination "$opWork/prompts.jsonl"
$opArgs = @('--data', $panel, '--manifest', "$opWork/prompts.jsonl", '--reference', $trainRun, '--model-snapshot', $snapshot)
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/run_operand_dev.py" @opArgs --root "$opWork/run"
    if ($LASTEXITCODE -ne 0) { throw 'Operand run failed' }
    & $modelPython -B "$project/run_operand_dev.py" @opArgs --root "$opWork/recheck" --recheck
    if ($LASTEXITCODE -ne 0) { throw 'Recheck failed' }
    & $modelPython -B "$project/check_operand_text.py" @opArgs --root "$opWork/text"
    if ($LASTEXITCODE -ne 0) { throw 'Text control failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
python -B "$project/score_operand_dev.py" --root $opWork
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

## 12 月 15 日等尺寸图像对照

[当日记录](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#8-等尺寸空白图能复现原来的错误吗) · [运行前的方案](https://github.com/YueranCao2001/learning-record/commit/2523309da3546846cf751c257e17b739852c6c0e) · [像素与文本输入](results/2026-12-15/context/inputs.json) · [逐题结果](results/2026-12-15/context/summary.json)

16 条问题已给出两个真值。三组模型在纯背景图上均为 16/16，仅保留静态图表元素时均为 14/16。后者的两道错误与完整原图的错误没有重合。四张配图的文本词元、掩码和网格逐题相同。这个实验能检验加入图像内容会不会影响已有数字的计算，不能估计模型自行读图的准确率。

## 12 月 15 日数字监督对照

[当日记录](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#9-把空格和数字监督带回训练) · [训练方案](numeric-protocol.json) · [训练脚本](train_numeric_context.py) · [原开发筛选](results/2026-12-15/numeric/scores/selection.json) · [额外图逐题对照](results/2026-12-15/numeric/scores/points.jsonl) · [错题数字分数](results/2026-12-15/numeric/digit-trace.json)

以 12 月 14 日的干扰点组为紧凑 JSON 对照。新建两份同初始化的语言注意力 LoRA。每题只插入一个空格词元，`space` 监督完整回答到结束符，`digits` 只监督答案数字。两组在原开发题均通过 5/7。额外无标注图的单点严格正确分别为 8/32 和 6/32，直接差值都是 2/16。两项同时超过基座的条件未满足。

### 从仓库复核两项实验

在仓库根目录运行。标准库能重算分数、核对预测与回执、重算已存的数字分差。图像绘制测试需要 Pillow。离线检查不重新计算模型权重或图像张量。

```powershell
$project = 'practice/chart-vlm'
$day = "$project/results/2026-12-15"
foreach ($group in @('context','numeric')) {
    python -B -m unittest discover -s $project -p "test_$group*.py"
    if ($LASTEXITCODE -ne 0) { throw "Tests failed for $group" }
}
python -B "$project/score_context_dev.py" --root "$day/context" --replay
if ($LASTEXITCODE -ne 0) { throw 'Context replay failed' }
python -B "$project/score_numeric_context.py" --root "$day/numeric" --replay
if ($LASTEXITCODE -ne 0) { throw 'Numeric replay failed' }
python -B "$project/trace_numeric_errors.py" --root "$day/numeric" --replay
if ($LASTEXITCODE -ne 0) { throw 'Digit replay failed' }
```

### 重新生成对照图并训练

沿用[换色和干扰点训练](#v3-换色和干扰点训练对照)的 `$trainData`、`$trainRun`、`$panel`、`$data/dev`、离线快照与两套 Python 环境。使用新的 `$study` 目录，先渲染，再加载视觉依赖。图像对照需要旧的两份 adapter。新训练生成的权重只保存在本地。训练参数、样本顺序、推理输入与旧对照的指纹均须匹配。

```powershell
$c = "$study/context"
$n = "$study/numeric"
& $renderPython -B "$project/build_context_dev.py" --output "$c/data" --font $font
if ($LASTEXITCODE -ne 0) { throw 'Control rendering failed' }
Copy-Item -LiteralPath "$c/data/images.json" -Destination "$c/images.json" -ErrorAction Stop
$control = @('--data', $panel, '--fixtures', "$c/data", '--model-snapshot', $snapshot)
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/verify_context_tokens.py" @control --output "$c/inputs.json"
    if ($LASTEXITCODE -ne 0) { throw 'Processor audit failed' }
    & $modelPython -B "$project/run_context_dev.py" @control --reference $trainRun --root "$c/run"
    if ($LASTEXITCODE -ne 0) { throw 'Control run failed' }
    & $modelPython -B "$project/run_context_dev.py" @control --reference $trainRun --root "$c/recheck" --recheck
    if ($LASTEXITCODE -ne 0) { throw 'Control repeat failed' }
    & $modelPython -B "$project/score_context_dev.py" --root $c
    if ($LASTEXITCODE -ne 0) { throw 'Control score failed' }
    $arms = @('space','digits')
    foreach ($arm in $arms) {
        & $modelPython -B "$project/train_numeric_context.py" --arm $arm --model-snapshot $snapshot --manifest "$trainData/distractor.jsonl" --output "$n/train/$arm" --steps 192 --lr 5e-7 --seed 608
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $arm" }
    }
    foreach ($split in @('dev','points')) {
        $source = if ($split -eq 'dev') { "$data/dev" } else { $panel }
        foreach ($arm in $arms) {
            & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$source/combined.jsonl" --adapter "$n/train/$arm/adapter" --output "$n/$split/$arm"
            if ($LASTEXITCODE -ne 0) { throw "Generation failed for $split $arm" }
        }
    }
    & $modelPython -B "$project/score_numeric_context.py" --root $n
    if ($LASTEXITCODE -ne 0) { throw 'Numeric score failed' }
    & $modelPython -B "$project/trace_numeric_errors.py" --root $n --data "$data/dev" --reference $trainRun --model-snapshot $snapshot
    if ($LASTEXITCODE -ne 0) { throw 'Digit trace failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
```

最后的追踪只适用于四组产生相同 12 道数值错题的本次结果。如果新训练改变了错误集合或对应词元序列，脚本会停止。应先独立检查新筛选结果，再定义可比样本。

## 12 月 15 日单点移动一个单位

[当天笔记](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#12-只移动一个目标点) · [预先登记的方案](https://github.com/YueranCao2001/learning-record/commit/c9fa1095ad878f78f95364217af7115ce37a1f36) · [原开发筛选](results/2026-12-15/unit-shift/scores/selection.json) · [小位移汇总](results/2026-12-15/unit-shift/scores/micro.json)

### 如何复核

在仓库根目录执行。只核对训练日志、图像指纹、回执和评分时，Python 标准库即可。重建真值所需的场景说明、题目和原始预测均已归档。仓库中不包含模型权重或 PNG 文件。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-15/unit-shift"
python -B -m unittest discover -s $project -p 'test_unit_shift*.py'
if ($LASTEXITCODE -ne 0) { throw 'Unit shift tests failed' }
python -B "$project/score_unit_shift.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Score replay failed' }
```

| 要检查的内容 | 入口与判断 |
| --- | --- |
| 训练只改变哪些图 | [生成器](build_unit_shift.py)从原场景重建 64 张训练图与 48 张诊断图。每个点都在 PNG 上核对柱顶或圆心坐标，原始锚点另核对整图 SHA-256。[坐标与清单](results/2026-12-15/unit-shift/inputs.json) 中的 `dy` 按屏幕坐标记录，负数表示上移 |
| 目标读数、另一读数、直接差值 | 分别查看[基座](results/2026-12-15/unit-shift/scores/base-pairs.jsonl)、[大步长](results/2026-12-15/unit-shift/scores/space-pairs.jsonl)、[小步长](results/2026-12-15/unit-shift/scores/unit-pairs.jsonl)。每行的 `truth` 和 `observed` 各有前后两行，每行三列依次按这三个量排列，无效值为 `null` |
| 题号与对照关系 | `unit-dev` 末两位的首位为 0、1、2 时分别表示锚点、差值扩大 1、缩小 1。第二位标识无关点是否已移动。按 [EDGES](unit_shift_metrics.py) 配对。通用评分器使用的 `pair_id` 仅为满足每组两题的结构检查，不用于计算上述对照 |
| 是否能选权重 | [原开发题](results/2026-12-15/unit-shift/scores/dev.jsonl)按照原有 7 项规则筛选。旧的[大位移图](results/2026-12-15/unit-shift/scores/points.jsonl)与小位移的[差值](results/2026-12-15/unit-shift/scores/micro-main.jsonl)、[单点](results/2026-12-15/unit-shift/scores/micro-probes.jsonl)只用于诊断 |

### 逐图查看

沿用[渲染环境](#重建输入与逐图查看)，指定 `$font`、`$renderPython` 及新的工作目录 `$study`。查看全部 56 对图只需要重绘输入，无需 GPU。页面直接嵌入原始 PNG、同位置放大区域和三组真实回答。运行前会核对每幅图的指纹及全部评分文件。

```powershell
& $renderPython -B "$project/build_unit_shift.py" --font $font --output "$study/data"
if ($LASTEXITCODE -ne 0) { throw 'Failed to reconstruct charts' }
if ((Get-FileHash "$study/data/inputs.json").Hash -ne (Get-FileHash "$archive/inputs.json").Hash) { throw 'Image receipt mismatch' }
python -B "$project/make_unit_view.py" --root $archive --fixtures "$study/data/micro" --output "$study/compare.html"
if ($LASTEXITCODE -ne 0) { throw 'View check failed' }
```

### 本地训练与推理

保持上一节的 `$data/dev`、`$panel`、离线快照和模型环境。此处 `$n/train/space` 为已通过指纹验证的上轮完整回答监督对照，重跑无需训练第二份对照。使用上述新建目录，先训练，再按三个面板生成。训练脚本会在首次更新前校验初始化，并逐题检查顺序、输入长度和监督标签。

```powershell
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    & $modelPython -B "$project/audit_unit_pixels.py" --data "$study/data/micro" --model-snapshot $snapshot --output "$study/pixels.json"
    if ($LASTEXITCODE -ne 0) { throw 'Processor audit failed' }
    & $modelPython -B "$project/train_unit_shift.py" --model-snapshot $snapshot --manifest "$study/data/train/combined.jsonl" --output "$study/train/unit"
    if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
    foreach ($split in @('dev','points','micro')) {
        $src = if ($split -eq 'dev') { "$data/dev" } elseif ($split -eq 'points') { $panel } else { "$study/data/micro" }
        $models = if ($split -eq 'micro') { @('unit','base','space') } else { 'unit' }
        foreach ($model in $models) {
            $extras = @()
            if ($model -eq 'unit') { $extras = @('--adapter', "$study/train/unit/adapter") }
            if ($model -eq 'space') { $extras = @('--adapter', "$n/train/space/adapter") }
            & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$src/combined.jsonl" --output "$study/$split/$model" @extras
            if ($LASTEXITCODE -ne 0) { throw "Failed on $split $model" }
        }
    }
} finally {
    $env:PYTHONPATH = $previousPath
}
python -B "$project/score_unit_shift.py" --root $study
if ($LASTEXITCODE -ne 0) { throw 'Run verification failed' }
```

重算归档只验证已保存的证据。重新训练时另检查本地 adapter 文件与推理回执是否一致。小位移图和原面板共用 16 张锚点图，三组模型每组 48 条回答都要在两个面板完全一致，才接受配对统计。

## 首阶段原定计划

| 日期 | 验收目标 |
| --- | --- |
| 12 月 8 日 | 跑通 16 道开发题基线，归档逐题预测、评分和显存 |
| 12 月 9 日 | 准备训练样本，冻结 48 道独立测试题及发布门槛 |
| 12 月 10 日 | 验证单步、完成一轮固定预算 LoRA、保存并重载 |
| 12 月 11 日 | 运行配对验收、同步 GitHub 阶段报告，达标产物发布到 Hugging Face 后回读 |

## 下一轮 LoRA 计划

下表保留 12 月 14 日至 18 日的原定安排。12 月 14 日已完成 v2 复盘、训练与独立验收，原 48 张留出图转为已见回归输入。v3 数据、开发筛选及追加的学习率对照也已完成。12 月 16 日追加两轮开发筛选，冻结通过七项的候选，提前完成 17 日的独立评测和 18 日的本地重载复核。同日追加 v4 格式修复与 v5 移动点训练，均完成回归、独立验收和本地重载。三批已见题转为回归与诊断用途。v6、v7 与 v8 分别做了监督范围、停训时机和半格数值对照，均未进入新独立验收。v9 增加了 480 次[读数与求差对照](operand-v9.md)，只用于诊断。v10 用两批图[比较两种问法](prompt-v10.md)，未达到加入训练的条件。v11 完成[三点求差、像素核验和混合复习](triangle-v11.md)。模型停在迁移检查，后续 [v12 四组对照](density-v12.md)仅在一题上实现净增，随后用 [v13 起点对照](origin-v13.md)复查增益来源。[v14 训练比例与换图实验](ratio-v14.md)完成。[v15 同图双问](dual-v15.md)未改善训练外的四问通过数。[v16 标注切换](views-v16.md)只在一道沿用训练问句的题目上增加了双版正确。[v17 移动目标点](step-v17.md)完成。[v18 单点读数](point-v18.md)发现整图平移会改变同一题的回答。12 月 17 日完成[平移训练、标注复习和分层缩放](transfer-v21.md)和[同图三问对照](triad-v23.md)。追加[v24 首位保护与 v25 纵轴对照](guard-v24-v25.md)和[v26 跨纵轴训练](axis-v26.md)。[v27 末位保护](digit-v27.md)通过迁移和重载，在 v5 回归停止。[v28 四色对照](palette-v28.md)中有 12/24 个场景换四种颜色都答错。[v29 文字教师](teacher-v29.md)未带来额外正确答案，历史回归仍停在 v5。[v30 配对差值训练](margin-v30.md)完成三档差值对照，开发 7/7，新图迁移 1/3。[v31 平移与刻度翻倍对照](shift-v31.md)完成同图三问检查，[v32 半格训练与同图验收](half-v32.md)在全标注求差处停止。[v33 借位、列式与历史回归](borrow-v33.md)通过全部迁移检查，停在 v5 回归。12 月 18 日完成 [v34 无标注读数与配色一致性](paired-v34.md)实验，v5 仍未通过。同日补充 [v37 投影移植](splice-v37.md) · [v36 注意力投影校准](balance-v36.md) · [v35 纵轴与求差](ruler-v35.md)。v35 恢复 v5 总分，无标注求差仍为 3/8，底模为 5/8。v37 开发 7/7、迁移 2/3。项目继续，权重未发布。[v38 局部刻度对照](ticks-v38.md)已完成，格内读数未改善，未进入迁移。同日追加 [v40 视觉投影](vision-v40.md) · [v39 连续点位](sequence-v39.md)。v40 开发 7/7，新图诊断通过，迁移 2/3。无标注求差 1/48，低于底模的 2/48。项目继续，权重未发布。

| 日期 | 工作 | 验收证据 |
| --- | --- | --- |
| 12 月 14 日 | 复盘首轮差值错题，区分单点误读、计算错误和单位错误。固定基座、格式化器和原有 9 项发布门槛，提前定义差值提升的判定 | 错例表与评测协议 |
| 12 月 15 日 | 补充无标注图、刻度中点和非中点、同题换数值及同数据换配色。按模板和来源隔离训练、开发与新留出集，冻结清单并检查重叠 | 12 月 14 日提前完成。[清单指纹](results/2026-12-14/v3/data/data-receipt.json) · [交叉检查](results/2026-12-14/v3/input-freeze.json) |
| 12 月 16 日 | 在相同训练预算下比较原训练数据与补强数据。只用开发集评估单点、差值、单位及格式，根据预先确定的规则筛选候选 | 12 月 14 日完成原对照。12 月 16 日完成[相邻读数训练](adjacent-training.md)、[四种分布](short-contrast-study.md)及[缩放筛选](strength-study.md)。[逐题评分](results/2026-12-14/v3/scores/dev/paired.jsonl) · [四组权重指纹与筛选结果](results/2026-12-14/v3/scores/dev/selection.json) |
| 12 月 17 日 | 在新留出集上用同一格式化器比较基座和候选 LoRA。报告原有 9 项门槛、差值变化、单点退化和读数误差抵消 | 12 月 16 日完成[v3 验收](independent-v3.md)、[v4 复验](response-v4.md)、[v5 复验](motion-v5.md)、[图对分析](results/2026-12-16/independent/pairs.json)和[误差抵消复核](results/2026-12-16/independent/differences.jsonl) |
| 12 月 18 日 | 独立复跑关键结果并更新 GitHub。达到预定标准后发布 adapter 和模型卡，从 Hugging Face 固定版本下载并重载 | 三份候选均在 12 月 16 日完成本地重载，各 80/80 一致。[最近一次独立验收未通过](results/2026-12-16/motion-v5/independent/decision.json)，未触发发布与下载验证 |

原定 12 月 18 日的阶段验收已提前完成。LoRA 须先在新冻结的独立留出集上达到预定标准，再发布 adapter 和模型卡。通过 Hugging Face 固定版本的下载重载验证后，项目才结项。候选未达标时，项目继续进行。验收报告按错题类型记录差距和数据补强效果，后续针对失败项继续迭代，并用新的独立留出集复验。[现有阶段证据](stage-report.md) · [原有发布协议](release-protocol-v1.json)
