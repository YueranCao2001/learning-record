# 工业设备维修工单与手册助手

项目第一阶段使用挖掘机的英文维修工单，验证小模型能否提取可回查的部件、现象、告警码和历史维修动作。第二阶段加入型号和版本明确的手册检索，验证答案与证据是否相符。工单里的 A–E 是匿名设备编号，型号、告警码释义和手册对应关系需要来自独立资料。[NIST 数据字段](https://pages.nist.gov/nestor/nestor/datasets/)

12 月 8 日完成工单权重的补充验收与私有模型发布，核心通过 10/10，发布门槛 4/4。原设备 E 的结果及另取真实公开工单的独立告警覆盖分别报告。[权重发布报告和复现](work-order-release-report.md)

2026 年 12 月 7 日完成本地学习项目结项复核。工单独立验收和双版次手册问答验收均已重新运行，复现结果、发布门槛与适用范围汇总在结项报告中。[结项报告](stage-report.md)

## 工单抽取

- 输入 JSON 包含外部提供的 `asset` 和工单文本 `text`。输出的 `asset` 原样复制。其余四个字段使用工单原文的连续片段，缺失填 `null`。
- `historical_action` 只记录原文明确写出的已完成动作。计划、建议和约定的未来工作不计入此字段。缺少已完成动作时填 `null`。
- `PMType`、成本和日期不进入模型。标注只根据模型可见的数据，避免把后台维修分类隐式当成已执行的动作。
- 数据清单按设备切分，并剔除跨集合的重复或近重复描述。开发标注保存原文字符偏移。原始工单和完整模型输出留在本地，仓库归档来源指纹、参考偏移和逐条判分。

[抽取协议](contract.json) · [数据清单](results/2026-12-02/data_manifest.json) · [开发集标注](results/2026-12-02/development_labels.json)

## 模型对照

抽取基线复用 4-bit NF4、BF16 计算的 Qwen3-4B-Instruct-2507 固定权重。严格 JSON、字面来源和字段匹配各自统计。字段匹配按冻结参考允许的边界比较，只统一大小写和空白。实体微平均 F1 汇总四个抽取字段的非空命中、预测和参考。整条正确还要求设备代号原样复制，所有非空抽取字段逐字来自工单原文。

首轮 48 条主开发工单的 JSON 与来源检查均为 48/48，整条正确 2/48，非空实体微 F1 为 2.06%。另外 8 条真实历史动作诊断中，5 个动作正例答对 2 个。部件字段是当前主要缺口，主集与诊断集一共 48 个正例，基座均输出空值。[基线摘要](results/2026-12-02/baseline_summary.json) · [开发集逐条判分](results/2026-12-02/development_scores.jsonl)

首轮 QLoRA 权重搭配原系统提示，报告中记为 `pilot`，保留为抽取基线。加 V2 路由与角色证据复核的方案记为 `role_verified`。七组开发记录覆盖设备 D 的 248 条工单。设备 E 的 64 条主样本和 16 条诊断已完成独立验收。角色版通过 8/10 项门槛，未达到误报改善条件，暂缓发布权重。[独立验收报告](results/2026-12-02/phase1-acceptance/acceptance-summary.json)

第二阶段的手册问答从同一裸基座的有无检索对照开始。题目单独标注型号、版次、充分证据和拒答条件。抽取与引用各自保存逐题结果和分母。[手册问答基线](#第二阶段手册问答基线)

## 复现

在仓库根目录打开 PowerShell，先运行下面的变量设置，再在同一会话运行所需的复现段。示例路径以当前工作区为准。下载 NIST 仓库固定提交的 CSV 并保留下载字节，SHA-256 为 `9f788e2ef393e9f98595b4dfa40c3b75e5f4b4ec8e91d44fcfb6c4302a34890e`。输出参数使用新目录。基座从本地缓存加载，权重修订和三个分片的 SHA-256 已固定。[固定版本原始 CSV](https://raw.githubusercontent.com/usnistgov/nestor/d5928c312e072760e39d1b1b2d24f37c32166756/nestor/datasets/excavators.csv) · [基座环境与缓存入口](../intent-routing/README.md#11-月-30-日复跑入口)

在新的 Windows 检出中保留 Git 中的 LF 字节，例如克隆命令使用 `git -c core.autocrlf=false clone`。归档验证会按字节检查共用的意图路由模型协议和训练脚本。`$pilotReference` 和 `$hardReference` 默认指向本机历史训练产物，各目录包含 `train_summary.json` 和 `adapter/`。使用重训输出时，评估器仍要求两个 adapter 文件的 SHA-256 匹配对应的历史版本。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$project = 'practice/industrial-maintenance'
$record = "$project/results/2026-12-02"
$work = '..\tmp\industrial-maintenance-20261202'
$source = "$work\nestor-raw.csv"
$cache = '..\.hf-cache\intent-routing'
$python = '..\.venv-intent\Scripts\python.exe'
$pilotReference = "$work\component-train-01"
$hardReference = "$work\component-hard-train-01"
```

```powershell
$out = "$work\baseline-repro"
$manifest = "${out}-manifest.json"
& $python -B "$project/prepare_data.py" --source $source --manifest $manifest
if ($LASTEXITCODE -ne 0) { throw '重建数据清单失败' }
& $python -B "$project/run_extraction_baseline.py" --source $source --manifest $manifest --labels "$record/development_labels.json" --cache-dir $cache --output $out
```

[本地运行入口](run_extraction_baseline.py) · [12 月 2 日笔记](../../daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)

## 部件抽取小规模对照

同一批 56 条开发数据分别用于基座和训练后 adapter，每份权重都比较原提示和仅附加三个合成示例的提示。测试设备 E 留到独立验收。训练样本来自 A/B/C，使用原提示和助手答案到 EOS 的监督。重新训练和比较时为每次运行使用新的输出目录。

64 条真实工单、1,961 个监督 token 及 8 步 QLoRA 已实跑。主集在原提示下的整条正确由 2/48 提高到 22/48，部件命中由 0/40 提高到 23/40，无部件误报由 0/8 增至 4/8。三示例叠加 adapter 时，部件命中为 28/40，误报增至 6/8，整条正确为 17/48。优先复核误报和字面来源退化，再决定用于独立测试的候选。[训练报告](results/2026-12-02/component-pilot/train_summary.json) · [基座对照](results/2026-12-02/component-pilot/base-comparison.json) · [Adapter 对照](results/2026-12-02/component-pilot/adapter-comparison.json) · [逐条复核汇总](results/2026-12-02/component-pilot/paired-readback.json)

```powershell
$pilotRepro = "$work\component-train-repro"
& $python -B "$project/run_component_comparison.py" --source $source --cache-dir $cache --output "$work\component-base-repro"
if ($LASTEXITCODE -ne 0) { throw '基座对照失败' }
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-pilot/training_labels.json" --cache-dir $cache --output $pilotRepro
if ($LASTEXITCODE -ne 0) { throw '首轮训练失败' }
& $python -B "$project/run_component_comparison.py" --source $source --cache-dir $cache --adapter "$pilotRepro\adapter" --training-summary "$pilotRepro\train_summary.json" --output "$work\component-adapter-repro"
```

## 无部件负例替换

从原 64 条训练工单换出 16 条部件正例，补进 16 条真实无部件工单。固定训练步数并用原提示对照裸基座、原试训版和替换版。判断主要依据是另行冻结的设备 D 平衡面板，原 56 条开发工单用于回放复核。[对照协议](null_ablation_protocol.json)

新面板上两版均为 0/20 部件误报，部件正例命中由原试训版的 15/20 降到替换版的 4/20。替换版通过 1/4 项开发门槛。原开发集中的误报改善另行归档。[冻结新面板](results/2026-12-02/component-null-ablation/fresh_dev_labels.json) · [替换训练报告](results/2026-12-02/component-null-ablation/replacement-train-summary.json) · [配对与门槛](results/2026-12-02/component-null-ablation/ablation-summary.json)

```powershell
$repair = "$work\component-null-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-null-ablation/replacement_training_labels.json" --cache-dir $cache --output $repair
if ($LASTEXITCODE -ne 0) { throw '负例替换训练失败' }
& $python -B "$project/evaluate_component_null.py" --source $source --cache-dir $cache --pilot $pilotReference --replacement $repair --output "$work\component-null-eval-repro"
```

## 保留部件正例的难负例对照

52 条部件正例原样保留，只替换无部件训练工单。难负例覆盖含义不明确的编号、位置词和液体名称，开发正例提供相近上下文中的明确部件。两版使用同一原提示评分，原试训版在前两组的判分须与归档逐条一致。[难例协议](hard_boundary_protocol.json)

实跑 11 条空值替换和 8 步训练。在另行冻结的 32 条难例上，误报由 5/16 降至 0/16，部件正例命中由 14/16 降至 10/16。难负例版通过 3/5 项开发门槛。[难例标注](results/2026-12-02/component-hard-boundary/hard_dev_labels.json) · [训练报告](results/2026-12-02/component-hard-boundary/hard-train-summary.json) · [配对判定](results/2026-12-02/component-hard-boundary/hard-summary.json)

```powershell
$hardRepro = "$work\component-hard-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-hard-boundary/hard_training_labels.json" --cache-dir $cache --output $hardRepro
if ($LASTEXITCODE -ne 0) { throw '难负例训练失败' }
& $python -B "$project/evaluate_component_hard_boundary.py" --source $source --cache-dir $cache --pilot $pilotReference --candidate $hardRepro --output "$work\component-hard-eval-repro"
```

## 相似上下文的部件有无配对

在难负例版的训练样本中保留全部空值，再用有明确部件的近邻上下文替换部分正例。输入与判分沿用原协议。两份历史模型分别复现首批 8 条并核对归档判分指纹，新增 D 组配对由三份权重现场评分。[配对协议](paired_context_protocol.json)

实跑 10 条正例替换、8 步训练和 216 次生成。在另行留出的 12 对中，配对版的部件命中 6/12、误报 2/12、整对命中 5/12。原试训版分别为 8/12、5/12、4/12。配对版通过 3/6 项门槛。[冻结配对](results/2026-12-02/component-paired-context/holdback_dev_labels.json) · [训练报告](results/2026-12-02/component-paired-context/paired-train-summary.json) · [比较结果](results/2026-12-02/component-paired-context/paired-context-summary.json)

```powershell
$paired = "$work\component-paired-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-paired-context/paired_training_labels.json" --cache-dir $cache --output $paired
if ($LASTEXITCODE -ne 0) { throw '配对版训练失败' }
& $python -B "$project/evaluate_component_paired_context.py" --source $source --cache-dir $cache --pilot $pilotReference --hard $hardReference --paired $paired --output "$work\component-paired-eval-repro"
```

## 部件字段的选择性复核

固定原试训版，只把含编号或液体名等歧义形态的部件输出交给裸基座复核。复核通过且否定证据逐字匹配原候选时清空该字段。其余响应保留原值。对照包括直接按形态清空，用于判断额外调用是否减少误伤。运行时使用新输出目录。[复核协议](component_verifier_protocol.json)

184 条生成触发 8 次，复核修复 6 个旧误报。新开发组有 5 个误报，触发 0 次，说明当前规则的主要缺口是覆盖。复核通过 3/5 项开发门槛，原试训版继续作为开发候选。[逐条判分与触发记录](results/2026-12-02/component-verifier/paired-scores.jsonl) · [模型结果](results/2026-12-02/component-verifier/verifier-summary.json) · [漏触发分类](results/2026-12-02/component-verifier/coverage-audit.json)

```powershell
& $python -B "$project/evaluate_component_verifier.py" --source $source --cache-dir $cache --pilot $pilotReference --output "$work\component-verifier-repro"
```

## 上下文复核路由

V2 在原形态条件之外加入编号、告警、测量、位置和运动语境。两种路由共用同一份裸基座复核输出，分别比较覆盖、误报修复和正确部件保留。逐条核对已归档的 184 条原试训版判分，再独立评分新冻结的设备 D 开发组。[上下文协议](component_context_protocol.json)

V2 将新组误报触发覆盖从 1/6 提高到 2/6，两条复核均保留原值，最终误报仍为 6/16。旧 24 条配对组有一条正确部件被 V2 触发，并由复核保留。V2 通过 4/6 项开发门槛，原试训版继续作为候选。[冻结新组](results/2026-12-02/component-context-router/fresh_labels.json) · [对照报告](results/2026-12-02/component-context-router/router-summary.json) · [逐条路由与判分](results/2026-12-02/component-context-router/paired-scores.jsonl)

```powershell
& $python -B "$project/evaluate_component_context_router.py" --source $source --cache-dir $cache --pilot $pilotReference --output "$work\component-context-router-repro"
```

## 部件角色证据复核

固定 V2 路由，比较旧复核和角色证据复核。实际流程只比较同一批触发样本。直接诊断在 32 个预先标注的原文候选上比较清空、保留及回退行为，单独计分。[冻结协议](component_role_protocol.json)

新组共有 16 个部件正例和 16 个空值参考。相对旧复核，实际流程误报从 5/16 降至 3/16，部件命中均为 14/16，整条正确均为 22/32。旧 216 条回放的部件误报增加一条，已命中部件全数保留。直接诊断正确清空由 11/16 增至 12/16，角色版保留全部 16 个真实部件，其中 10 个有有效证据、6 个因证据校验失败而保留。候选通过 7/7 项预定开发门槛，设备 E 用于独立验收。[结果摘要](results/2026-12-02/component-role-verifier/role-summary.json) · [实际配对](results/2026-12-02/component-role-verifier/paired-scores.jsonl) · [直接诊断](results/2026-12-02/component-role-verifier/verifier-probes.jsonl)

```powershell
& $python -B "$project/evaluate_component_role_verifier.py" --source $source --cache-dir $cache --pilot $pilotReference --output "$work\component-role-verifier-repro"
```

## 第一阶段独立验收

从设备 E 的 833 条去重工单中哈希抽取 64 条作为主样本，另设 16 条告警码与已完成动作边界诊断。三组共享原试训抽取和固定的 V2 路由候选。冻结协议分别给出流程验收门槛和四字段权重发布门槛。复现使用新的输出目录。[独立验收协议](work_order_acceptance_protocol.json) · [冻结标注](results/2026-12-02/phase1-acceptance/frozen_labels.json)

主样本部件误报按原试训版、V2 路由＋旧复核、V2 路由＋角色复核的顺序分别是 3/9、2/9、3/9，整条正确分别是 38/64、39/64、38/64。三组部件和现象命中均为 38/55 和 21/34。发布检查中，唯一告警码被抽出，但诊断另有 5 条告警码误报，主样本有 2 条。已完成动作命中 1/4。独立验收保留逐条配对及失败原因。[验收报告](results/2026-12-02/phase1-acceptance/acceptance-summary.json) · [逐条判分](results/2026-12-02/phase1-acceptance/paired-scores.jsonl)

```powershell
& $python -B "$project/evaluate_work_order_acceptance.py" --source $source --cache-dir $cache --pilot $pilotReference --output "$work\phase1-acceptance-repro"
```

项目复现代码、日志指标和笔记在公开 GitHub 归档。适配权重保留在本地。独立发布门槛通过后，再准备模型卡并同步到 Hugging Face 私有模型仓库。

## 第二阶段手册问答基线

12 月 3 日用官方 MOVITRAC® LTE‑B+ 英文手册 `31965865/EN` 的 03/2024 版建立首个对照。14 个片段、18 道题冻结后完成 36 次本地生成。检索组 10/10 道可答题答对且引用充分，8 道证据不足题中有 3 道合法拒答，通过 3/6 项预定门槛。PDF、片段正文和模型完整回复留在本地。仓库归档题目、来源坐标、指纹与枚举判分。[厂商手册](https://download.sew-eurodrive.com/download/pdf/31965865.pdf) · [冻结题集](results/2026-12-03/manual-qa/cases.json) · [结果](results/2026-12-03/manual-qa/summary.json) · [12 月 3 日笔记](../../daily/2026/12/2026-12-03-industrial-maintenance-manual-qa-baseline.md)

沿用上文的 `$project`、`$cache`、`$python` 和离线环境变量。提取脚本使用 pdfplumber 0.11.9。已有对应的解释器时，可以预先把路径赋给 `$pdfPython`。示例也会查找 Codex 工作区 Python，再使用 PATH 上的 Python。把厂商 PDF 下载到本地实验目录，保留原始字节。复跑使用新的输出文件和目录。

```powershell
if (-not $pdfPython) {
    $bundledPdfPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    $pdfPython = if (Test-Path -LiteralPath $bundledPdfPython) { $bundledPdfPython } else { (Get-Command python -ErrorAction Stop).Source }
}
& $pdfPython -B -c 'import pdfplumber, sys; sys.exit(0 if pdfplumber.__version__ == "0.11.9" else 1)'
if ($LASTEXITCODE -ne 0) { throw '请将 $pdfPython 指向装有 pdfplumber 0.11.9 的 Python' }
$manual = "$project/results/2026-12-03/manual-qa"
$manualWork = '..\tmp\industrial-manual-20261203'
$manualText = "$manualWork\passages-repro.json"
$manualRun = "$manualWork\trial-repro"
& $pdfPython -B "$project/prepare_manual_passages.py" --pdf "$manualWork\31965865.pdf" --protocol "$manual/protocol.json" --output $manualText
if ($LASTEXITCODE -ne 0) { throw '手册片段重建失败' }
& $python -B "$project/run_manual_qa_baseline.py" --protocol "$manual/protocol.json" --cases "$manual/cases.json" --passages $manualText --cache-dir $cache --output $manualRun
if ($LASTEXITCODE -ne 0) { throw '手册问答基线生成失败' }
$archivedRaw = (Get-Content -Encoding utf8 -Raw "$manual/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$manualRun/outputs-local.jsonl").Hash -ne $archivedRaw) { throw '完整输出有变化，需重新核对作答与引用' }
& $python -B "$project/review_manual_qa_baseline.py" --protocol "$manual/protocol.json" --cases "$manual/cases.json" --passages $manualText --run $manualRun --review "$manual/review.json" --output "$manualWork\scored-repro"
```

## 手册问答拒答格式

12 月 4 日固定基座、原检索与输入片段，比较原版、补写拒答模板与约束拒答解码。沿用 18 道历史题，另有 16 道新措辞题。批次诊断复现了同一条输入在宽度 238 和 732 下的拒答格式差异。[实验协议](results/2026-12-04/manual-refusal/refusal-protocol.json) · [批次诊断](results/2026-12-04/manual-refusal/batch-diagnostic.json) · [12 月 4 日笔记](../../daily/2026/12/2026-12-04-industrial-maintenance-manual-qa-refusal.md)

两种修复都使 16 道负例合法拒答，并保留历史题 10/10 的有据正确。新题有据正确为原版 5/8、模板版 8/8、受约束版 6/8。受约束版在一题中多拒答，在另一题中加入未获引用支持的细节。两版均通过开发门槛，受约束版按预设规则成为拒答序列化候选。[结果摘要](results/2026-12-04/manual-refusal/summary.json) · [逐题判分](results/2026-12-04/manual-refusal/scores.jsonl)

复用上节重建的 `$manualText` 与基线输出 `$manualRun`。评分入口要求历史归档的运行记录和相同的原始回复，因此先把通过指纹校验的基线回复和仓库中归档的运行记录配成参考目录。当天复跑回复如有字节差异，需重新核对每条作答的事实及实际引用。

```powershell
$refusal = "$project/results/2026-12-04/manual-refusal"
$refusalWork = '..\tmp\industrial-manual-20261204'
$refusalRun = "$refusalWork\trial-repro"
$historicalReference = "$refusalWork\historical-reference-repro"
$priorRaw = (Get-Content -Encoding utf8 -Raw "$manual/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$manualRun/outputs-local.jsonl").Hash -ne $priorRaw) { throw '历史原始回复指纹与归档不符' }
New-Item -ItemType Directory -Path $historicalReference -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$manual/run-receipt.json" -Destination $historicalReference
Copy-Item -LiteralPath "$manualRun/outputs-local.jsonl" -Destination $historicalReference
& $python -B "$project/diagnose_manual_qa_batch.py" --protocol "$manual/protocol.json" --cases "$manual/cases.json" --passages $manualText --cache-dir $cache --output "$refusalWork\batch-repro"
if ($LASTEXITCODE -ne 0) { throw '同题批次复现失败' }
& $python -B "$project/run_manual_qa_refusal.py" --base-protocol "$manual/protocol.json" --cases "$manual/cases.json" --fresh "$refusal/fresh-cases.json" --passages $manualText --protocol "$refusal/refusal-protocol.json" --cache-dir $cache --output $refusalRun
if ($LASTEXITCODE -ne 0) { throw '拒答格式生成失败' }
$archivedRaw = (Get-Content -Encoding utf8 -Raw "$refusal/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$refusalRun/outputs-local.jsonl").Hash -ne $archivedRaw) { throw '完整输出有变化，需重新核对作答与引用' }
& $python -B "$project/review_manual_qa_refusal.py" --base-protocol "$manual/protocol.json" --cases "$manual/cases.json" --fresh "$refusal/fresh-cases.json" --passages $manualText --protocol "$refusal/refusal-protocol.json" --run $refusalRun --review "$refusal/review.json" --previous-run $historicalReference --output "$refusalWork\scored-repro"
```

### 同宽批次的模板与约束组合

复用 16 道 `f` 题，再加入 16 道 `g` 题。模板版、受约束版和组合版同题共享检索结果及批次成员，均左填充至 864 token。组合版与模板版输入逐 token 一致，只切换拒答约束。负例、重点失败与新题正确性均按冻结协议逐条判分。[补测协议](results/2026-12-04/manual-refusal-composition/composition-protocol.json) · [新题集](results/2026-12-04/manual-refusal-composition/targeted-cases.json)

三组各生成 32 条，20 道可答题都收到完整证据。组合版修复 `f04` 与 `f08`，新题有据正确 11/12，12/12 道负例合法拒答。它在 `g11` 的外壳类别与帮助卡位置关联题上达到 160 token 上限，严格 JSON 为 31/32，未通过 6 项预定门槛中的格式检查。[补测结果](results/2026-12-04/manual-refusal-composition/summary.json) · [逐题判分](results/2026-12-04/manual-refusal-composition/scores.jsonl)

沿用 `$manualText`、`$manual`、`$refusal`、`$refusalWork`、`$python`、`$cache` 和离线环境变量。使用新的运行和评分目录，回复指纹相同才能复用归档的语义判定。

```powershell
$composition = "$project/results/2026-12-04/manual-refusal-composition"
$compositionRun = "$refusalWork\composition-repro"
& $python -B "$project/run_manual_qa_composition.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --refusal-protocol "$refusal/refusal-protocol.json" --regression "$refusal/fresh-cases.json" --targeted "$composition/targeted-cases.json" --passages $manualText --protocol "$composition/composition-protocol.json" --cache-dir $cache --output $compositionRun
if ($LASTEXITCODE -ne 0) { throw '同宽组合对照生成失败' }
$compositionRaw = (Get-Content -Encoding utf8 -Raw "$composition/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$compositionRun/outputs-local.jsonl").Hash -ne $compositionRaw) { throw '完整输出有变化，需重新核对作答与引用' }
& $python -B "$project/review_manual_qa_composition.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --refusal-protocol "$refusal/refusal-protocol.json" --regression "$refusal/fresh-cases.json" --targeted "$composition/targeted-cases.json" --passages $manualText --protocol "$composition/composition-protocol.json" --run $compositionRun --review "$composition/review.json" --output "$refusalWork\composition-scored-repro"
```

### 跨片段类别匹配回归

用上一轮 16 道 `g` 题做回放，新增 12 道 `b` 题，包括 4 对只切换外壳选项的配对题。三组共用检索片段和解码条件，依次比较原组合版、只限定最终答案篇幅、再强调按同一类别匹配证据。每对两侧都答对才算一对通过。[配对题集](results/2026-12-04/manual-qa-binding/binding-cases.json) · [冻结协议](results/2026-12-04/manual-qa-binding/binding-protocol.json)

实跑 84 条，直接版逐字复现此前 16 条回归输出。简答版与类别匹配版均恢复到了 28/28 条合法 JSON。新题两侧都正确的题对分别为 2/4 和 3/4，但两版都在 `g11` 给错了 IP66 的帮助卡位置，并在缺外壳选项的 `b11` 使用了作答状态。两版各通过 3/6 和 4/6 项门槛，暂缓晋级。[评分摘要](results/2026-12-04/manual-qa-binding/summary.json) · [逐条判分](results/2026-12-04/manual-qa-binding/scores.jsonl)

沿用上述变量和新输出目录。复跑前先将经指纹核验的组合版回复和仓库归档的运行记录配成参考目录。当前回复如果与归档指纹不同，重新审核每条作答和引用后再评分。

```powershell
$binding = "$project/results/2026-12-04/manual-qa-binding"
$bindingRun = "$refusalWork\binding-repro"
$bindingReference = "$refusalWork\binding-previous-repro"
$prior = (Get-Content -Encoding utf8 -Raw "$composition/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$compositionRun/outputs-local.jsonl").Hash -ne $prior) { throw '组合版原始回复指纹与归档不符' }
New-Item -ItemType Directory -Path $bindingReference -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$composition/run-receipt.json" -Destination $bindingReference
Copy-Item -LiteralPath "$compositionRun/outputs-local.jsonl" -Destination $bindingReference
& $python -B "$project/run_manual_qa_binding.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --refusal-protocol "$refusal/refusal-protocol.json" --refusal-cases "$refusal/fresh-cases.json" --composition-protocol "$composition/composition-protocol.json" --regression "$composition/targeted-cases.json" --targeted "$binding/binding-cases.json" --passages $manualText --protocol "$binding/binding-protocol.json" --cache-dir $cache --output $bindingRun
if ($LASTEXITCODE -ne 0) { throw '类别匹配对照生成失败' }
$bindingRaw = (Get-Content -Encoding utf8 -Raw "$binding/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$bindingRun/outputs-local.jsonl").Hash -ne $bindingRaw) { throw '完整输出有变化，需重新核对作答与引用' }
& $python -B "$project/review_manual_qa_binding.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --refusal-protocol "$refusal/refusal-protocol.json" --refusal-cases "$refusal/fresh-cases.json" --composition-protocol "$composition/composition-protocol.json" --regression "$composition/targeted-cases.json" --targeted "$binding/binding-cases.json" --passages $manualText --protocol "$binding/binding-protocol.json" --run $bindingRun --review "$binding/review.json" --previous-run $bindingReference --output "$refusalWork\binding-scored-repro"
```

### 带来源的帮助卡查表

对 MOVITRAC LTE-B+ 英文手册 03/2024 版中的单设备帮助卡位置请求，先用外壳选项查出类别，再对同一类别查位置。只有两个证据片段均在检索上下文中才输出带引用的答案。缺少唯一外壳选项或现场位置超出手册时使用结构化拒答，其他问答交给模型。评估回放 28 条历史模型回复，并在 16 道新题上实跑同一模型对照。[来源映射](results/2026-12-04/manual-help-card/source-table.json) · [新题与路由标注](results/2026-12-04/manual-help-card/lookup-cases.json) · [验收协议](results/2026-12-04/manual-help-card/lookup-protocol.json)

历史组全流程通过数从 25/28 提升到 28/28，新题组从 10/16 提升到 16/16。25 条命中查表或拒答路径，19 条模型回复逐字保留，7/7 项预定门槛通过。安排在同型号真实双版本资料入库时再验证适用范围。[结果](results/2026-12-04/manual-help-card/summary.json) · [逐条判分](results/2026-12-04/manual-help-card/scores.jsonl)

复用上文变量，先把指纹匹配的绑定版本回复与归档的绑定运行记录拷到新的参考目录。新题回复指纹发生变化时，重新审核回答与引用。

```powershell
$lookup = "$project/results/2026-12-04/manual-help-card"
$lookupRun = "$refusalWork\lookup-control-repro"
$lookupPrevious = "$refusalWork\lookup-binding-reference-repro"
$priorBindingRaw = (Get-Content -Encoding utf8 -Raw "$binding/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$bindingRun/outputs-local.jsonl").Hash -ne $priorBindingRaw) { throw '历史绑定回复指纹与归档不符' }
New-Item -ItemType Directory -Path $lookupPrevious -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$binding/run-receipt.json" -Destination $lookupPrevious
Copy-Item -LiteralPath "$bindingRun/outputs-local.jsonl" -Destination $lookupPrevious
& $python -B "$project/run_manual_help_card_control.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --refusal-protocol "$refusal/refusal-protocol.json" --refusal-cases "$refusal/fresh-cases.json" --composition-protocol "$composition/composition-protocol.json" --regression "$composition/targeted-cases.json" --targeted "$binding/binding-cases.json" --binding-protocol "$binding/binding-protocol.json" --cases "$lookup/lookup-cases.json" --passages $manualText --protocol "$lookup/lookup-protocol.json" --cache-dir $cache --output $lookupRun
if ($LASTEXITCODE -ne 0) { throw '查表的新题模型对照失败' }
$lookupRaw = (Get-Content -Encoding utf8 -Raw "$lookup/run-receipt.json" | ConvertFrom-Json).raw_outputs_sha256
if ((Get-FileHash -Algorithm SHA256 "$lookupRun/outputs-local.jsonl").Hash -ne $lookupRaw) { throw '完整输出有变化，需重新核对作答与引用' }
& $python -B "$project/review_manual_help_card_lookup.py" --base-protocol "$manual/protocol.json" --base-cases "$manual/cases.json" --binding-protocol "$binding/binding-protocol.json" --regression "$composition/targeted-cases.json" --targeted "$binding/binding-cases.json" --cases "$lookup/lookup-cases.json" --passages $manualText --table "$lookup/source-table.json" --protocol "$lookup/lookup-protocol.json" --run $lookupRun --previous-run $lookupPrevious --review "$lookup/review.json" --output "$refusalWork\lookup-scored-repro"
```

### 同型号双版次隔离

将 MOVITRAC LTE-B+ 01/2018 版的 3 个片段与 03/2024 版的 14 个片段同时入库。BM25 排序前按型号和版次过滤，查表和交回模型前再校验上下文的片段归属。查表要求外壳选项和帮助卡位置两个同版证据均已送达。冻结索引记录厂商来源、PDF 指纹和抽取页节。将 PDF 和正文片段保存在本地实验目录。[版次索引](results/2026-12-04/manual-help-card-editions/edition-index.json) · [冻结题集](results/2026-12-04/manual-help-card-editions/edition-cases.json) · [验收协议](results/2026-12-04/manual-help-card-editions/edition-protocol.json)

CPU 复跑中，20/20 道新题符合预期，44/44 道归档题的检索顺序、路由与查表层回复一致，5/5 次手工上下文注入被拒绝。3 组同问题切换版次后全部引用各自手册，实际回复的跨版引用为 0。对照中，异版片段送达从未过滤时的 8/8 降至过滤后的 0/8。LT Shell 两道题通过检索与指定段落的器件名称核验，模型生成留待接入后验证。[结果](results/2026-12-04/manual-help-card-editions/summary.json) · [逐条判分](results/2026-12-04/manual-help-card-editions/scores.jsonl)

从手册问答基线一节取得 `$manualText`，沿用 `$pdfPython`、`$python`、`$project` 和 `$refusalWork`。将厂商旧版 PDF 下载到 `$refusalWork`，保留原始字节。此次 CPU 评测直接读取仓库中的历史评分，无需先重跑模型。[厂商 01/2018 英文 PDF](https://download.sew-eurodrive.com/download/pdf_u/24802948.pdf)

```powershell
$lookup = "$project/results/2026-12-04/manual-help-card"
$editionRoot = "$project/results/2026-12-04/manual-help-card-editions"
$olderText = "$refusalWork\passages-2018-repro.json"
& $pdfPython -B "$project/prepare_manual_edition_passages.py" --pdf "$refusalWork\24802948.pdf" --index "$editionRoot/edition-index.json" --output $olderText
if ($LASTEXITCODE -ne 0) { throw '旧版证据片段重建失败' }
& $python -B "$project/run_manual_help_card_editions.py" --index "$editionRoot/edition-index.json" --archive-table "$lookup/source-table.json" --archive-passages $manualText --older-passages $olderText --cases "$editionRoot/edition-cases.json" --protocol "$editionRoot/edition-protocol.json" --output "$refusalWork\editions-scored-repro"
if ($LASTEXITCODE -ne 0) { throw '双版次隔离验收失败' }
```

### 双版次模型问答与引用校验

复用已验证的两版手册索引，问答入口在模型调用前验证型号和版次，模型返回后检查 JSON、证据是否送达与引文版次。8 道模型题和 4 道确定性控制先冻结，另做 13 条回复注入。评测对答案事实和引文支持独立打分。首轮生成和固定宽度复跑的原提示结果均为 6/8，候选提示在相同 864 token 批宽下达到 7/8。两者引用均为 8/8，旧版“是否唯一”仍失败，候选暂缓晋级。[用例](results/2026-12-04/manual-qa-edition-runtime/cases.json) · [固定宽度协议](results/2026-12-04/manual-qa-edition-runtime/uniqueness-protocol.json) · [候选结果](results/2026-12-04/manual-qa-edition-runtime/uniqueness/summary.json)

沿用上节重建的两版片段 `$manualText`、`$olderText`，以及本机已缓存的 Qwen 模型 `$cache`。每次使用新输出目录。入口以退出码 1 表示模型开发门槛未通过，照常写入逐题分和摘要供复核。固定宽度比较使用同一协议和解码配置，`--condition` 只决定是否添加唯一性规则。

```powershell
$runtimeRoot = "$project/results/2026-12-04/manual-qa-edition-runtime"
foreach ($condition in @('baseline', 'uniqueness')) {
    $runtimeOutput = "$refusalWork\runtime-matched-$condition-repro"
    if (Test-Path -LiteralPath $runtimeOutput) { throw "请为 $condition 使用新的输出目录" }
    & $python -B "$project/run_manual_qa_edition_runtime.py" --protocol "$runtimeRoot/uniqueness-protocol.json" --condition $condition --archive-passages $manualText --older-passages $olderText --cache-dir $cache --output $runtimeOutput
    if ($LASTEXITCODE -notin @(0, 1) -or -not (Test-Path -LiteralPath "$runtimeOutput/summary.json")) {
        throw "双版次模型对照未生成评分，条件为 $condition"
    }
}
```

### 用完整列表判断 LT Shell 适配器是否唯一

通过 `prepare_request(..., lt_shell_lookup=...)` 启用确定性路径。将同版实际检索到的段落与审核清单核对，校验文号、片段、页节、整段指纹和列表字符区间。目标恰好是已验证列表的唯一项时返回 Yes。22/22 道新题通过，其中包含 9 个证据异常拒答，两轮模型归档回放的混合路径均为 8/8。每轮复用六道模型输出，另外两道由同版证据直接计算。[来源](results/2026-12-04/manual-qa-lt-shell-uniqueness/sources.json) · [协议](results/2026-12-04/manual-qa-lt-shell-uniqueness/protocol.json) · [结果](results/2026-12-04/manual-qa-lt-shell-uniqueness/summary.json)

复用两版已验证的片段文件和上一节两次固定宽度对照的本地 `outputs-local.jsonl`。回放会先核对原始回复的 SHA-256。环境差异导致字节变化时先复核输出，再生成新的对照记录。

```powershell
$onlyRoot = "$project/results/2026-12-04/manual-qa-lt-shell-uniqueness"
& $python -B "$project/run_manual_qa_lt_shell_uniqueness.py" --protocol "$onlyRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --matched-baseline-run "$refusalWork\runtime-matched-baseline-repro" --uniqueness-run "$refusalWork\runtime-matched-uniqueness-repro" --output "$refusalWork\complete-list-repro"
if ($LASTEXITCODE -ne 0) { throw '完整列表唯一性验收失败' }
```

### 混合问答真实 GPU 验收

复用双版次检索、帮助卡查表和完整列表判断，用 12 条新请求实跑本地混合入口。6 条进入模型且都通过答案与引用检查，实际进行一次 6 × 864 的批量生成。另有 3 条直接查表、3 条在调用前拒答。独立接入同一入口的 9 条证据注入均正确拒答。两次运行原始模型回复和逐题评分的 SHA-256 一致。[题集](results/2026-12-04/manual-qa-live-mixed/cases.json) · [协议](results/2026-12-04/manual-qa-live-mixed/protocol.json) · [首轮摘要](results/2026-12-04/manual-qa-live-mixed/summary.json)

沿用已验证的 `$manualText`、`$olderText` 和本机模型缓存 `$cache`。实跑直接生成新回复，使用新的输出目录。原始模型回复留在本地目录。公开运行记录包含指纹，逐题分记录实际路由、引用与判分。

```powershell
$liveRoot = "$project/results/2026-12-04/manual-qa-live-mixed"
& $python -B "$project/run_manual_qa_live_mixed.py" --protocol "$liveRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --cache-dir $cache --output "$refusalWork\live-mixed-repro"
if ($LASTEXITCODE -ne 0) { throw '混合问答实跑未通过，检查运行目录的摘要与逐题评分' }
```

### 两版故障诊断证据与多批次验收

从 2018 和 2024 两版手册各增加两个已核对的故障诊断片段，区分实时显示、故障前历史和现场读数。两轮各向模型送入 18 条自然请求，实际生成三批，大小为 8、8、2。只启用已有的拒答格式约束后，新题从 6/12 提至 10/12，跨片段实时显示仍有两条误拒答，旧题回归为 11/12。独立重放的 9 条证据异常均通过。[来源清单](results/2026-12-04/manual-qa-multibatch-sources/sources.json) · [基础结果](results/2026-12-04/manual-qa-multibatch-sources/summary.json) · [约束结果](results/2026-12-04/manual-qa-multibatch-sources/constrained/summary.json)

沿用 `$pdfPython`、`$python`、`$manualText`、`$olderText` 和 `$cache`。本地保存前面两节已经核验的原始 PDF，解析器会按来源清单重新提取 4 个片段并核对字节。实跑退出码 1 时检查输出目录的评分，原始模型回复仅用于本地复核。

```powershell
$multiRoot = "$project/results/2026-12-04/manual-qa-multibatch-sources"
$extensionText = "$refusalWork\fault-history-repro.json"
& $pdfPython -B "$project/prepare_manual_service_extension.py" --older-pdf "$refusalWork\24802948.pdf" --current-pdf "$manualWork\31965865.pdf" --manifest "$multiRoot/sources.json" --output $extensionText
if ($LASTEXITCODE -ne 0) { throw '故障诊断片段重建失败' }
foreach ($condition in @('original', 'constrained')) {
    $output = "$refusalWork\fault-history-$condition-repro"
    if (Test-Path -LiteralPath $output) { throw "请为 $condition 使用新的输出目录" }
    $extra = @()
    if ($condition -eq 'constrained') { $extra = @('--refusal-comparison', "$multiRoot/refusal-comparison.json") }
    & $python -B "$project/run_manual_qa_multibatch_sources.py" --protocol "$multiRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --extension-passages $extensionText --cache-dir $cache --output $output @extra
    if ($LASTEXITCODE -notin @(0, 1) -or -not (Test-Path -LiteralPath "$output/summary.json")) {
        throw "多批次验收未生成评分，条件为 $condition"
    }
}
```

### 显示与历史参数绑定及旧题诊断

复用已校验的故障诊断片段，根据明确问法分别解析实时显示与历史参数。配对问法要求每个故障都有同版、未变更的证据。适配器列举题复用完整列表做成员查询。故障诊断和上轮混合题各 12/12，2 道现场读数题仍由模型正确拒答。旧题 `l03` 的四批固定形状对照显示，两种同批样本下加入同一无关片段均从正确回答变成拒答。[配置](results/2026-12-04/manual-qa-display-binding/protocol.json) · [对照](results/2026-12-04/manual-qa-display-binding/l03-diagnostic.json) · [验收结果](results/2026-12-04/manual-qa-display-binding/summary.json)

沿用上节提取的 `$extensionText`、两版片段及本地模型缓存。先运行四个固定形状的诊断批次，再运行启用证据绑定的候选。实际模型回复保存在本地输出目录，公开结果包含判分与回复字节指纹。

```powershell
$bindingRoot = "$project/results/2026-12-04/manual-qa-display-binding"
& $python -B "$project/run_manual_qa_display_binding.py" --protocol "$bindingRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --extension-passages $extensionText --cache-dir $cache --output "$refusalWork\display-binding-repro"
if ($LASTEXITCODE -ne 0) { throw '显示参数绑定或回归验收未通过，检查摘要和逐题评分' }
```

### 独立留出验收与同版无关证据配对

留出 18 个新用例，共覆盖 8 项验收门槛。10 条查表、2 条缺证据调用前拒答均通过。固定 8 × 864 的两个 GPU 批次中，两道适配器问法在只提供已检索参考片段与额外追加同版无关片段时均回答正确。两道现场读数题使用固定重复槽位，12 次模型回复均为合法拒答。完整旧套件重新生成后，原始输出和逐题评分与归档字节一致。[冻结题集](results/2026-12-04/manual-qa-binding-holdout/cases.json) · [协议](results/2026-12-04/manual-qa-binding-holdout/protocol.json) · [结果](results/2026-12-04/manual-qa-binding-holdout/summary.json)

使用上一节在本机重新运行的 `display-binding-repro` 目录作为历史回归凭据。脚本核对真实生成文件的指纹，再运行两种留出上下文，使用新的输出目录。提交结果时公开评分、摘要与运行指纹。

```powershell
$holdoutRoot = "$project/results/2026-12-04/manual-qa-binding-holdout"
& $python -B "$project/run_manual_qa_binding_holdout.py" --protocol "$holdoutRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --extension-passages $extensionText --cache-dir $cache --regression-run "$refusalWork\display-binding-repro" --output "$refusalWork\binding-holdout-repro"
if ($LASTEXITCODE -ne 0) { throw '留出验收未通过，检查对照摘要和逐题评分' }
```

### 安全提示与人员资格的章节扩展

新增两版手册的安全提示词和电气作业人员资格片段各 2 个。原 21 个片段与扩展后 25 个片段以相同的 top-3 检索对照，12 条模型题的相关同版证据由 0/12 到 12/12。扩展索引实跑 14 条新题，通过 8 条。扩展后重跑旧故障诊断题、旧自然问答、入口异常和旧留出组均通过。[来源](results/2026-12-04/manual-qa-new-chapter/sources.json) · [检索](results/2026-12-04/manual-qa-new-chapter/retrieval.json) · [结果](results/2026-12-04/manual-qa-new-chapter/summary.json)

继续使用先前两个官方 PDF、两个基础片段文件和已生成的故障历史扩展 `$extensionText`。验收先生成新章节回复，再重新生成旧自然组和留出组。退出码 1 表示预定门槛未全部通过，运行目录仍保留逐题分与摘要。

```powershell
$chapterRoot = "$project/results/2026-12-04/manual-qa-new-chapter"
$chapterText = "$refusalWork\safety-chapter-repro.json"
& $pdfPython -B "$project/prepare_manual_service_extension.py" --older-pdf "$refusalWork\24802948.pdf" --current-pdf "$manualWork\31965865.pdf" --manifest "$chapterRoot/sources.json" --output $chapterText
if ($LASTEXITCODE -ne 0) { throw '安全说明片段重建失败' }
$chapterRun = "$refusalWork\new-chapter-repro"
if (Test-Path -LiteralPath $chapterRun) { throw '多批次评测需要新的输出目录' }
& $python -B "$project/run_manual_qa_new_chapter.py" --protocol "$chapterRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --extension-passages $extensionText --chapter-passages $chapterText --cache-dir $cache --output $chapterRun
if ($LASTEXITCODE -notin @(0, 1) -or -not (Test-Path -LiteralPath "$chapterRun/summary.json")) {
    throw '章节扩展评测未生成摘要'
}
```

### 安全说明逐项引用与现场记录拒答

使用 25 个已核对的双版次手册片段。识别明确的安全提示词和目标人员问法后，逐项检查来源文号、页节及正文指纹，并按问题顺序返回答案与引文。缺一条必要片段或明确询问未提供的现场记录时，在模型调用前拒答。术语复核使用同一条已知引用中的表格标题和正文称谓。[规则](manual_safety_evidence.py) · [12 月 7 日笔记](../../daily/2026/12/2026-12-07-industrial-maintenance-manual-qa-evidence.md)

本轮 22 道独立题全部通过，旧安全章节 14 道题通过候选规则复验。历史自然题和留出组重新生成并通过。术语校准要求读取上一节生成的 `chapter-outputs-local.jsonl`，字节指纹须与 12 月 4 日的运行记录匹配。其余变量沿用上一节复现配置。[题集](results/2026-12-07/manual-qa-safety-evidence/cases.json) · [协议](results/2026-12-07/manual-qa-safety-evidence/protocol.json) · [结果](results/2026-12-07/manual-qa-safety-evidence/summary.json)

```powershell
$safetyRoot = "$project/results/2026-12-07/manual-qa-safety-evidence"
$safetyRun = '..\tmp\industrial-manual-20261207\safety-evidence-repro'
& $python -B "$project/run_manual_qa_safety_evidence.py" --protocol "$safetyRoot/protocol.json" --archive-passages $manualText --older-passages $olderText --extension-passages $extensionText --chapter-passages $chapterText --archived-chapter-run $chapterRun --cache-dir $cache --output $safetyRun
if ($LASTEXITCODE -ne 0) { throw '安全说明验收未通过，检查逐题记录和摘要' }
```
