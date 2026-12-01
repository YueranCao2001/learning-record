# 客服意图路由微调计划

原计划周期为 2026 年 11 月 30 日至 12 月 4 日，实际于 12 月 1 日完成发布与回读。项目使用公开英语客服查询进行单卡 QLoRA 对照，检查 adapter 能否提升银行与信用卡意图识别，同时保留范围外拒识能力。Hugging Face 提供私有实验版 adapter，GitHub 归档训练、评估和回读记录。

## 任务与数据

输入是一条用户查询，输出是只含 `intent` 键的 JSON。目标范围包括查询余额、查询账单、转账、报告欺诈等 11 个意图。范围外返回 `out_of_scope`。例如，`I lost my card yesterday.` 对应 `{"intent":"report_lost_card"}`。

意图词表固定为 `balance`、`bill_balance`、`bill_due`、`pay_bill`、`transfer`、`transactions`、`report_fraud`、`report_lost_card`、`card_declined`、`credit_limit`、`credit_limit_change`。原始 `oos` 映射为 `out_of_scope`。数据来自 CLINC150 的作者仓库，采用原始全量 JSON 的官方拆分。数据许可为 CC BY 3.0，数据清单记录作者、许可证和本项目的筛选与标签映射。[论文](https://aclanthology.org/D19-1131/) · [固定版本的原始数据](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json) · [数据许可](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE)

| 拆分 | 目标条数 | 用途 |
| --- | ---: | --- |
| 训练 | 650 | 各意图抽 50 条，另用 100 条原始 OOS |
| 验证 | 320 | 各意图 20 条，另用 100 条原始 OOS，记录基座和候选 |
| 固定测试 | 530 | 各意图 30 条，另从官方 OOS 测试抽 200 条 |
| 同域拒识测试 | 40 | 从 `freeze_account`、`pin_change`、`new_card`、`damaged_card` 的测试拆分各抽 10 条，按本项目范围标为 `out_of_scope`，单独报告 |

11 月 27 日用固定版 `data_full.json` 做了抽样预查。原文件 SHA-256 为 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`。对候选样本做 Unicode NFKC、忽略大小写和折叠空白后，未发现重复或标签冲突。四组试抽数量分别为 650、320、530、40，均达到上表目标。本次证据来自数据文件的离线统计。

周一按相同口径生成正式清单。样本 ID 用 `原始拆分:零起始行号`，各类内按 `SHA-256(20261130:样本ID)` 排序后截取目标数量，方便重建完全相同的抽样。存在重复时按固定测试、同域拒识、验证、训练的优先级保留，同组重复保留首条，标签冲突排除并记录。正式指标以清单中的实际分母为准。原始 OOS 衡量数据集已有的范围外查询，同域拒识衡量本项目特有的业务边界。

## 模型与训练配置

基座选 `Qwen/Qwen3-4B-Instruct-2507`，固定 HF revision `cdbee75f17c01a7cc42f958dc650907174af0554`。该版本直接输出答案，适合检验短 JSON 序列。预计使用 4-bit NF4 基座、BF16 计算、LoRA `r=8`、`alpha=16`、梯度检查点和助手回复监督。起跑参数为每步一条、梯度累积 8 次，序列上限 384 token，学习率 `1e-4`，计划训练一轮。批量、截断和显存预算以周一模板检查及周二实测确认的配置为准。[固定基座](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [PEFT 量化训练](https://huggingface.co/docs/peft/developer_guides/quantization) · [bitsandbytes 安装与 CUDA 支持](https://huggingface.co/docs/bitsandbytes/installation)

预查已确认 RTX 5070 有约 12 GiB 显存，现有训练环境的 PyTorch 2.7.1+cu128 能识别 CUDA 和 BF16。`bitsandbytes` 尚未在原训练环境安装，周一在新项目的独立环境验证 Windows 量化加载与基础前向。周二用真实样例验证有限 loss、梯度和 adapter 更新、峰值显存、保存与重载。若常用提示都能在更短的上限内完整保留，可先缩短训练序列再复验。若 4B 仍因显存或后端兼容性走不通，则用 `Qwen/Qwen3-1.7B` 做 BF16 LoRA，关闭思考输出并重新冻结基线和版本名。[备选基座](https://huggingface.co/Qwen/Qwen3-1.7B)

## 五天的验收

| 日期 | 阶段目标 | 完成条件 |
| --- | --- | --- |
| 11 月 30 日，周一 | 冻结数据和评估协议 | 生成样本清单与标签规则，核验跨拆分重复、输出校验和模板长度。确认量化前向可运行，归档验证集基线和逐条判分。 |
| 12 月 1 日，周二 | 跑通可重载的一步训练 | 确认监督仅覆盖助手答案，loss 与梯度有限，adapter 参数更新。记录峰值显存，从新进程加载保存的 adapter，用固定探针生成可校验的 JSON。 |
| 12 月 1 日，周二 | 形成一个候选 adapter | 完成一次固定预算训练并记录步数、监督 token 和显存，在同一验证集对比基座与候选，冻结 adapter。 |
| 12 月 1 日，周二 | 完成固定测试对照 | 同一基座修订、精度、提示、解码和判分器下评估两组，归档 570 条配对。候选通过 3 项门槛，官方 OOS 召回退化超限，定位为实验版本。 |
| 12 月 1 日，周二 | 完成双平台发布和回读 | 将实验 adapter 发布到私有 Hugging Face，从固定提交下载 4 个文件并复现 16 条验证输出。GitHub 归档两平台版本指针及回读结果。 |

### 每天的笔记证据

日期笔记沿用六栏模板。开头写当天的验收状态，练习部分记录运行编号、固定条件、命令与退出码并引用可回查的产物，结尾交接下一天要继承的版本或文件指纹。表里的文件名用于约定归档入口，日期笔记在当天实做后填写。[每日模板](../../templates/daily-template.md)

| 日期与拟用标题 | 应留的证据 | 写入下一步的条件 |
| --- | --- | --- |
| 11 月 30 日 · 数据契约与基座 | `data_manifest.json` 记录数据版本、SHA-256、逐类计数、样本 ID、去重规则和排除数。`baseline-dev.jsonl` 记录基座、固定提示、判分器版本与验证集逐条结果。 | 清单可重建，验证集基线已归档，量化前向通过后进入一步训练。 |
| 12 月 1 日 · 一步训练与重载 | `smoke.json` 保存包版本、GPU 和精度、实际序列长度、助手监督 token 数、loss、梯度、adapter 参数变化、显存峰值及新进程重载结果。 | 监督位置正确，loss 与梯度为有限值，adapter 有更新并能重载后确认正式配置。 |
| 12 月 1 日 · 固定预算训练与验证 | `train_summary.json` 记录基座、配置、实际更新数、监督 token、耗时、显存和 adapter 哈希。`candidate-dev-summary.json` 留下同一验证集上的配对结果。 | 候选、样本清单、提示、解码及评分规则冻结后开启两组测试。 |
| 12 月 1 日 · 固定测试评估 | `eval_summary.json` 记录各指标分母、达标情况和配对变化。`fixed-paired.jsonl` 留下 570 条样本的真实标签及两组回复与判分。 | 模型卡采用实验版本定位并引用固定测试结果。 |
| 12 月 1 日 · 双平台回读 | `release.json` 记录 GitHub 固定评估与模型卡 commit、HF repo 与 commit、4 个文件的 SHA-256 及重载结果。 | 两平台可定位同一实验，实验版状态沿用固定测试结论。 |

如果某天的验收条件没有满足，笔记记录实际失败和定位证据。下一次更新继续同一个目标。固定测试和同域拒识测试都留到候选、提示、解码及判分器冻结后。看过测试预测后产生的新方案，需要新的锁定确认集才能给出确认结果。

## 如何判定结果

11 月 28 日用 39 条合成回复通过逐条判分预检，再用两组各 15 条的合成提交通过指标分母和同题配对预检。周一可复用这套入口输出验证集逐题结果与汇总。[预检笔记](../../daily/2026/11/2026-11-28-intent-routing-judge-preflight.md) · [判分代码](judge.py) · [汇总与配对](evaluate.py) · [逐条判分用例](test_judge.py) · [汇总用例](test_evaluate.py)

- 结构合法率以全部提交为分母。仅去除首尾空白，整个输出须解析为 JSON 对象、恰好出现一次 `intent` 键，值为词表内的字符串。重复键、代码围栏和额外说明都计为结构错误，同时计入任务错误。
- 宏平均 F1 在固定测试的范围内样本上计算，固定 11 类等权平均。误判为 `out_of_scope` 或格式错误时，给真实意图记一次漏判。官方 OOS 召回率与同域拒识通过率分别以各自全部题目为分母。范围内样本分别报告只误判为 `out_of_scope` 的比例，以及误拒或格式错误的合计比例。保留两组同题从错到对和从对到错的计数。
- 首版工程目标设为固定测试结构合法率至少 98%、范围内宏平均 F1 比基座提升至少 2 个百分点、官方 OOS 召回与范围内误拒率的退化各不超过 2 个百分点。同域拒识用于定位边界。指标照实记录，达到目标和完成实验发布分别验收。质量目标未达到的候选标注为实验版本，保留基座作为对照。
- 这次使用公开的英语单意图数据。报告把基座与候选的同题差异限定在本次评估协议内。模型在其他语言、多意图输入或实际工单上的表现需要对应数据验证。[数据集说明](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/README.md)

## 11 月 30 日复跑入口

使用固定的 CLINC150 数据版本和 Qwen 权重。生成清单和运行基线都在仓库根目录执行。本机 Python 3.12 独立环境复用了 PyTorch 2.7.1+cu128、Transformers 4.57.1、Accelerate 1.10.1 和 Hugging Face Hub 0.35.3，量化使用 bitsandbytes 0.48.2。命令里的数据文件和模型缓存位于工作区。

```powershell
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
& '..\.venv-hf\Scripts\hf.exe' download 'Qwen/Qwen3-4B-Instruct-2507' --revision 'cdbee75f17c01a7cc42f958dc650907174af0554' --cache-dir $cache --include '*.json' --include '*.safetensors' --include 'merges.txt' --include '*.jinja'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/build_manifest.py --source $source --output practice/intent-routing/data_manifest.json
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/run_baseline.py --source $source --cache-dir $cache --output practice/intent-routing/results/2026-11-30
```

基线入口从本地缓存加载，完整运行会校验三个模型权重分片的 SHA-256。用 `--preflight-only` 可单独检查模板长度，验证集生成的每条结果都保留样本 ID、原始回复、结束原因和严格判分状态。首次生成发现模型采样默认值能覆盖库默认设置，正式协议显式关闭模型默认值，使用贪心解码。[运行笔记](../../daily/2026/11/2026-11-30-intent-routing-data-and-base.md) · [锁定清单](data_manifest.json) · [锁定协议](protocol.json) · [逐条预测](results/2026-11-30/baseline-dev.jsonl) · [基线摘要](results/2026-11-30/baseline-dev-summary.json)

## 12 月 1 日复跑入口

一步训练使用已锁定的 NF4 基座、数据清单和模板。训练脚本选取 8 个固定训练样本，逐条累计梯度后执行一次 AdamW 更新。脚本保存 adapter 后启动一个独立的 Python 进程读取文件，按周一解码协议复现三条固定验证探针。每次复跑给 `--work-dir` 使用新的目录。

```powershell
$env:HF_HUB_OFFLINE = '1'
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
$run = '..\tmp\intent-routing-20261201\smoke-repro'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/run_qlora_smoke.py --source $source --cache-dir $cache --work-dir $run --report "$run\smoke.json"
```

运行清单记录实际 loss、梯度、LoRA 张量变化、CUDA 峰值及独立进程结果。一步 adapter 保存在运行目录。后续固定预算训练从锁定基座新建候选。[运行笔记](../../daily/2026/12/2026-12-01-intent-routing-qlora-smoke-and-reload.md) · [实测报告](results/2026-12-01/smoke.json)

分别运行两次并保留各自的 `smoke.json` 和 `adapter` 目录后，可用下面的命令复核权重指纹与 assistant/EOS 的 NLL。

```powershell
$first = '..\tmp\intent-routing-20261201\smoke-01'
$repeat = '..\tmp\intent-routing-20261201\smoke-02-audit'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/audit_qlora_smoke.py --source $source --cache-dir $cache --first-report 'practice/intent-routing/results/2026-12-01/smoke.json' --repeat-report "$repeat\smoke.json" --adapter "$first\adapter" --repeat-adapter "$repeat\adapter" --output "$repeat\smoke-audit.json"
```

复核报告记录错例在实际贪心前缀处的标签 token 分数、名次和保留空格的续写 NLL，也保存一轮训练的候选顺序 SHA-256、累计窗口数和尾批监督 token。[独立复跑与数值复核报告](results/2026-12-01/smoke-audit.json)

## 固定预算候选复跑入口

候选训练、验证配对和误差复盘均归入 12 月 1 日。选用同一冻结基座，新建 LoRA，按预检的全局 SHA-256 顺序消费一轮训练清单。使用同一个 AdamW，处理完 81 个完整累计窗口和两条尾批后保存 candidate adapter。验证脚本从新进程加载该 adapter，以周一锁定的 320 条验证集和逐条结果作为对照。

```powershell
$env:HF_HUB_OFFLINE = '1'
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
$run = '..\tmp\intent-routing-20261201\candidate-repro'
$out = "$run\reports"
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/train_candidate.py --source $source --cache-dir $cache --work-dir $run --report "$out\train_summary.json"
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/evaluate_candidate.py --source $source --cache-dir $cache --adapter "$run\adapter" --train-summary "$out\train_summary.json" --output $out
```

每次复跑使用新的 `--work-dir`。实跑 82 步、4,700 个监督 token。验证准确率由 308/320 提升到 313/320，范围内宏 F1 提升 3.13 个百分点，官方 OOS 召回下降 4 个百分点。候选权重按训练报告中的 SHA-256 冻结，供固定测试复核。[候选训练报告](results/2026-12-01/candidate/train_summary.json) · [验证集对照](results/2026-12-01/candidate/candidate-dev-summary.json) · [候选逐条结果](results/2026-12-01/candidate/candidate-dev.jsonl)

对原候选的验证集 OOS 误接可单独复核。脚本按归档校验 adapter 和预测文件指纹，在紧凑与带空格前缀上分别比较标签首 token 分数。

```powershell
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
$originalAdapter = '..\tmp\intent-routing-20261201\candidate-epoch-01\adapter'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/audit_candidate_oos.py --source $source --cache-dir $cache --adapter $originalAdapter --output '..\tmp\intent-routing-20261201\oos-regression-audit-repro.json'
```

[OOS 误接复核报告](results/2026-12-01/candidate/oos-regression-audit.json)

## 固定测试复跑入口

固定测试实际运行于 12 月 1 日。先校验冻结候选、数据清单及协议，并复现基座、候选在已归档验证集各 8 条结果。复跑用独立输出目录。

```powershell
$env:HF_HUB_OFFLINE = '1'
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
$adapter = '..\tmp\intent-routing-20261201\candidate-epoch-01\adapter'
$out = '..\tmp\intent-routing-20261201\fixed-repro'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/evaluate_fixed_test.py --source $source --cache-dir $cache --adapter $adapter --output $out
```

候选范围内宏 F1 提升 2.67 个百分点，官方 OOS 召回下降 3.50 个百分点，超过原定 2 个百分点的退化上限。固定测试 4 项门槛通过 3 项，候选保留为实验版本。[验收汇总](results/2026-12-01/fixed-test/eval_summary.json) · [逐题配对](results/2026-12-01/fixed-test/fixed-paired.jsonl)

可在 CPU 上从归档结果复跑分层配对区间。每条抽样同时保留两组预测，范围内按真实标签分层，官方 OOS 和同域类别保留各自的样本数。

```powershell
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/review_fixed_evaluation.py --output '..\tmp\intent-routing-20261201\post_eval_review_repro.json'
```

[配对区间与复核数据](results/2026-12-01/fixed-test/post_eval_review.json)

## v2 拒识补训与确认

补训以原 650 条加入 160 条训练拆分中的 OOS，固定保留第 60、85、102 步，按原验证集选择第 85 步。新确认集按 SHA-256 预先锁定，330 条范围内、200 条官方 OOS、40 条同域拒识与原训练、验证及固定测试均无 ID 或归一化文本重叠。

范围内宏 F1 从 95.60% 提升到 98.34%，官方 OOS 由 198/200 变为 196/200，范围内误拒由 6/330 降为 1/330，JSON 合法 530/530。原四项验收门槛全部通过，同域拒识由 27/40 提升到 32/40。[冻结清单](results/2026-12-01/rejection-v2/confirmation_manifest.json) · [开发集选择](results/2026-12-01/rejection-v2/selection.json) · [确认报告](results/2026-12-01/rejection-v2/confirmation/confirmation-summary.json)

本地复跑需要下载 v2 发布版本，将 `$adapter` 指向下载目录，并为 `--output` 使用新目录。确认运行会检查已归档的训练、选择和开发集指纹，并先复现基座与候选各 8 条原始输出。

```powershell
$env:HF_HUB_OFFLINE = '1'
$source = '..\tmp\intent-routing-20261130\data_full.json'
$cache = '..\.hf-cache\intent-routing'
$adapter = '..\tmp\intent-routing-20261201\rejection-v2-release-02\download'
$record = 'practice/intent-routing/results/2026-12-01/rejection-v2'
$out = '..\tmp\intent-routing-20261201\rejection-v2-confirmation-repro'
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/build_confirmation_manifest.py --source $source --output "$out\manifest.json"
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/evaluate_rejection_confirmation.py --source $source --cache-dir $cache --adapter $adapter --training-summary "$record/selected_training_summary.json" --candidate-dev "$record/development" --manifest "$out\manifest.json" --selection "$record/selection.json" --output "$out\results"
```

## GitHub 与 Hugging Face 同步

[实验模型卡源文件](model-card-draft.md)经核对后按原字节用于 Hugging Face 发布。[固定提交上的模型卡](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/blob/359c05578cbe0d1e123afc8a0e234c7336a5331d/README.md)

- **GitHub** 使用现有公开仓库 `learning-record`。`practice/intent-routing/` 收录复现脚本、配置、数据来源及样本索引、评估摘要和发布记录。日记写到对应的 `daily/2026/11/` 与 `daily/2026/12/`，沿用六个栏目。逐条评估用样本 ID、真实标签、模型预测和判分原因关联源数据。
- **Hugging Face** 已发布 `YueranCao2001/qwen3-4b-clinc-intent-qlora` 私有实验版，提交为 `359c05578cbe0d1e123afc8a0e234c7336a5331d`。四个文件从该提交重新下载并通过 SHA-256 检查。[私有实验版](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/tree/359c05578cbe0d1e123afc8a0e234c7336a5331d)
- HF 模型卡引用仓库里的固定评估与训练证据。GitHub 发布记录保存 HF 提交、4 个文件的 SHA-256、16 条独立重载探针及未达标的拒识门槛。[发布与回读记录](results/2026-12-01/release.json)
- 通过确认的 v2 发布到同一私有仓库的 `rejection-v2` 分支。四个文件按提交重新下载，哈希全部一致，新进程重载逐条复现 16 条开发集探针。[v2 私有版本](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/tree/86119ee629bcddd4b324961185a239e02cbdc8cd) · [v2 模型卡](model-card-rejection-v2.md) · [v2 发布与回读](results/2026-12-01/rejection-v2/release.json)

在新目录复跑首版发布回读，脚本检查私有仓库身份、当前文件树和候选指纹。完整发布已经存在时，使用其提交重新下载。重载用离线基座缓存运行，输出另存到复跑目录。

```powershell
$release = '..\tmp\intent-routing-20261201\hf-release-repro'
$adapter = '..\tmp\intent-routing-20261201\candidate-epoch-01\adapter'
& '..\.venv-hf\Scripts\python.exe' -B practice/intent-routing/publish_hf_release.py --adapter $adapter --work-dir $release
& '..\.venv-intent\Scripts\python.exe' -B practice/intent-routing/verify_hf_release.py --source '..\tmp\intent-routing-20261130\data_full.json' --cache-dir '..\.hf-cache\intent-routing' --downloaded "$release\downloaded" --receipt "$release\receipt.json" --work-dir "$release\probe-work" --output "$release\release.json"
```
