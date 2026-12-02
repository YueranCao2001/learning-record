# 工业设备维修工单与手册助手

项目第一阶段使用挖掘机的英文维修工单，验证小模型能否提取可回查的部件、现象、告警码和历史维修动作。第二阶段加入型号和版本明确的手册检索，验证答案与证据是否相符。工单里的 A–E 是匿名设备编号，型号、告警码释义和手册对应关系需要来自独立资料。[NIST 数据字段](https://pages.nist.gov/nestor/nestor/datasets/)

## 工单抽取

- 输入 JSON 包含外部提供的 `asset` 和工单文本 `text`。输出的 `asset` 原样复制。其余四个字段使用工单原文的连续片段，缺失填 `null`。
- `historical_action` 记录原文中已完成的动作。计划更换、建议检查和约定未来工作都保留为待办语义。
- `PMType`、成本和日期不进入模型。标注只根据模型可见的数据，避免把后台维修分类隐式当成已执行的动作。
- 数据清单按设备切分，并剔除跨集合的重复或近重复描述。开发标注保存原文字符偏移。原始工单和完整模型输出留在本地，仓库归档来源指纹、参考偏移和逐条判分。

[抽取协议](contract.json) · [数据清单](results/2026-12-02/data_manifest.json) · [开发集标注](results/2026-12-02/development_labels.json)

## 模型对照

抽取基线复用 4-bit NF4、BF16 计算的 Qwen3-4B-Instruct-2507 固定权重。用原始回复判严格 JSON，再判断字段是否有原文依据，最后按冻结标注核对语义。复制设备代号和识别空值的表现单独统计。实体微平均 F1 汇总四个抽取字段的非空预测与非空参考，防止缺失字段占比高时掩盖漏抽。

首轮 48 条主开发工单的 JSON 与来源检查均为 48/48，整条正确 2/48，非空实体微 F1 为 2.06%。另外 8 条真实历史动作诊断中，5 个动作正例答对 2 个。部件字段是当前主要缺口，主集与诊断集一共 48 个正例，基座均输出空值。[基线摘要](results/2026-12-02/baseline_summary.json) · [开发集逐条判分](results/2026-12-02/development_scores.jsonl)

后续对照采用相同输入和判分，比较基座、基座加检索、微调、微调加检索。手册问答另建样本，覆盖型号匹配、手册版本冲突与资料不足。缺少依据时输出待补信息或转人工。判断实体抽取和证据引用时分别保存失败分母和逐题记录。

## 复现

在仓库根目录执行。原始 CSV 使用 NIST 仓库的固定发布提交，SHA-256 为 `9f788e2ef393e9f98595b4dfa40c3b75e5f4b4ec8e91d44fcfb6c4302a34890e`。保存源文件时保留下载字节。输出参数使用新目录。基座从本地缓存加载，前一项目的模型协议锁定了权重修订和三个分片的 SHA-256。[固定版本原始 CSV](https://raw.githubusercontent.com/usnistgov/nestor/d5928c312e072760e39d1b1b2d24f37c32166756/nestor/datasets/excavators.csv)

```powershell
$env:HF_HUB_OFFLINE = '1'
$source = '..\tmp\industrial-maintenance-20261202\nestor-raw.csv'
$cache = '..\.hf-cache\intent-routing'
$record = 'practice/industrial-maintenance/results/2026-12-02'
$out = '..\tmp\industrial-maintenance-20261202\baseline-repro'
$manifest = "${out}-manifest.json"
& '..\.venv-intent\Scripts\python.exe' -B practice/industrial-maintenance/prepare_data.py --source $source --manifest $manifest
& '..\.venv-intent\Scripts\python.exe' -B practice/industrial-maintenance/run_extraction_baseline.py --source $source --manifest $manifest --labels "$record/development_labels.json" --cache-dir $cache --output $out
```

[本地运行入口](run_extraction_baseline.py) · [12 月 2 日笔记](../../daily/2026/12/2026-12-02-industrial-maintenance-work-order-baseline.md)

## 部件抽取小规模对照

同一批 56 条开发数据分别用于基座和训练后 adapter，每份权重都比较原提示和仅附加三个合成示例的提示。测试设备 E 留到独立验收。训练样本来自 A/B/C，使用原提示和助手答案到 EOS 的监督。重新训练和比较时为每次运行使用新的输出目录。

64 条真实工单、1,961 个监督 token 及 8 步 QLoRA 已实跑。主集在原提示下的整条正确由 2/48 提高到 22/48，部件命中由 0/40 提高到 23/40，无部件误报由 0/8 增至 4/8。三示例叠加 adapter 时，部件命中为 28/40，误报增至 6/8，整条正确为 17/48。优先复核误报和字面来源退化，再决定用于独立测试的候选。[训练报告](results/2026-12-02/component-pilot/train_summary.json) · [基座对照](results/2026-12-02/component-pilot/base-comparison.json) · [Adapter 对照](results/2026-12-02/component-pilot/adapter-comparison.json) · [逐条复核汇总](results/2026-12-02/component-pilot/paired-readback.json)

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$project = 'practice/industrial-maintenance'
$record = "$project/results/2026-12-02"
$work = '..\tmp\industrial-maintenance-20261202'
$source = "$work\nestor-raw.csv"
$cache = '..\.hf-cache\intent-routing'
$trained = "$work\component-train-repro"
$python = '..\.venv-intent\Scripts\python.exe'
& $python -B "$project/run_component_comparison.py" --source $source --cache-dir $cache --output "$work\component-base-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-pilot/training_labels.json" --cache-dir $cache --output $trained
& $python -B "$project/run_component_comparison.py" --source $source --cache-dir $cache --adapter "$trained\adapter" --training-summary "$trained\train_summary.json" --output "$work\component-adapter-repro"
```

## 无部件负例替换

从原 64 条训练工单换出 16 条部件正例，补进 16 条真实无部件工单。固定训练步数并用原提示对照裸基座、原 pilot 和替换版。判断主要依据是另行冻结的设备 D 平衡面板，原 56 条开发工单用于回放复核。`$trained` 指向上一轮本地训练产物，评估会检查原 pilot 权重指纹。[对照协议](null_ablation_protocol.json)

新面板上两版均为 0/20 部件误报，部件正例命中由原版的 15/20 降到替换版的 4/20。替换版通过 1/4 项开发门槛，保留原 pilot。原开发集中的误报改善另行归档。[冻结新面板](results/2026-12-02/component-null-ablation/fresh_dev_labels.json) · [替换训练报告](results/2026-12-02/component-null-ablation/replacement-train-summary.json) · [配对与门槛](results/2026-12-02/component-null-ablation/ablation-summary.json)

```powershell
$repair = "$work\component-null-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-null-ablation/replacement_training_labels.json" --cache-dir $cache --output $repair
& $python -B "$project/evaluate_component_null.py" --source $source --cache-dir $cache --pilot $trained --replacement $repair --output "$work\component-null-eval-repro"
```

## 保留部件正例的难负例对照

52 条部件正例原样保留，只替换无部件训练工单。难负例覆盖含义不明确的编号、位置词和液体名称，开发正例提供相近上下文中的明确部件。原 pilot 与难负例版使用同一原提示，逐条回放前两组开发记录后再比较新增难例。[难例协议](hard_boundary_protocol.json)

实跑 11 条空值替换和 8 步训练。在另行冻结的 32 条难例上，误报由 5/16 降至 0/16，部件正例命中由 14/16 降至 10/16。候选通过 3/5 项开发门槛，保留原 pilot。[难例标注](results/2026-12-02/component-hard-boundary/hard_dev_labels.json) · [训练报告](results/2026-12-02/component-hard-boundary/hard-train-summary.json) · [配对判定](results/2026-12-02/component-hard-boundary/hard-summary.json)

```powershell
$hard = "$work\component-hard-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-hard-boundary/hard_training_labels.json" --cache-dir $cache --output $hard
& $python -B "$project/evaluate_component_hard_boundary.py" --source $source --cache-dir $cache --pilot $trained --candidate $hard --output "$work\component-hard-eval-repro"
```

## 相似上下文的部件有无配对

在难负例版的训练样本中保留全部空值，再用有明确部件的近邻上下文替换部分正例。输入与判分沿用原协议。两份历史模型复现固定审计批次并核对历史判分哈希，新增 D 组配对由三份权重现场评分。`$trained` 和 `$hard` 指向此前两轮本地 adapter。设备 E 保留独立验收。[配对协议](paired_context_protocol.json)

实跑 10 条正例替换、8 步训练和 216 次生成。在另行留出的 12 对中，配对版的部件命中 6/12、误报 2/12、整对命中 5/12。原版分别为 8/12、5/12、4/12。配对版通过 3/6 项门槛，保留原 pilot。[冻结配对](results/2026-12-02/component-paired-context/holdback_dev_labels.json) · [训练报告](results/2026-12-02/component-paired-context/paired-train-summary.json) · [比较结果](results/2026-12-02/component-paired-context/paired-context-summary.json)

```powershell
$paired = "$work\component-paired-train-repro"
& $python -B "$project/train_component_pilot.py" --source $source --manifest "$record/data_manifest.json" --labels "$record/component-paired-context/paired_training_labels.json" --cache-dir $cache --output $paired
& $python -B "$project/evaluate_component_paired_context.py" --source $source --cache-dir $cache --pilot $trained --hard $hard --paired $paired --output "$work\component-paired-eval-repro"
```

项目复现代码、日志指标和笔记在公开 GitHub 归档。完成微调验收后，再把适配权重与模型卡发布到独立的 Hugging Face 私有模型仓库。
