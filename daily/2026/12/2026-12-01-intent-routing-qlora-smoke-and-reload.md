# 2026-12-01：客服意图路由微调：一步 QLoRA 与独立进程重载

## 今日目标

一步 QLoRA 验收通过。在锁定的 Qwen3-4B NF4 基座上，用 8 个训练样本执行 1 次 AdamW 参数更新。有效监督共 57 个 token，加权 loss 为 2.5584，252 个 LoRA B 张量发生更新。adapter 从独立进程重载，3 条固定探针与保存前逐条一致，均通过严格 JSON 校验。独立复跑得到了逐字节相同的 adapter 权重，启用 adapter 后，8 条训练样本参考续写的平均 NLL 从 2.5724 降到 2.1382。[实测报告](../../../practice/intent-routing/results/2026-12-01/smoke.json) · [数值复核](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

同日完成一轮固定预算候选训练和验证对照。候选在 320 条验证样本上修复 9 条、退化 4 条。范围内宏 F1 提升 3.13 个百分点，官方 OOS 召回下降 4.00 个百分点。[候选验证对照](../../../practice/intent-routing/results/2026-12-01/candidate/candidate-dev-summary.json)

原定 12 月 3 日的固定测试也在 12 月 1 日完成。候选的范围内宏 F1 提升 2.67 个百分点，官方 OOS 召回下降 3.50 个百分点。4 项门槛通过 3 项，OOS 召回退化超限，候选定位为实验版本。[固定测试结论](../../../practice/intent-routing/results/2026-12-01/fixed-test/eval_summary.json)

私有实验版发布与回读同日完成。按固定的 Hugging Face 提交下载 4 个文件，SHA-256 全部一致，独立进程复现 16 条验证输出。[Hugging Face 固定提交](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/tree/359c05578cbe0d1e123afc8a0e234c7336a5331d) · [发布和回读记录](../../../practice/intent-routing/results/2026-12-01/release.json)

针对拒识退化补训后，第 85 步的 v2 adapter 在另行冻结的 570 条确认样本上通过全部四项门槛。范围内宏 F1 提升 2.74 个百分点，官方 OOS 召回下降 1.00 个百分点，同域拒识增加 5 条。[v2 独立确认报告](../../../practice/intent-routing/results/2026-12-01/rejection-v2/confirmation/confirmation-summary.json)

## 核心概念

监督从助手 JSON 的第一个 token 到结束符 `151645`。系统提示、用户输入、助手起始标记及结束符后的模板换行均用 `-100` 屏蔽。causal LM 按下一 token 对齐，答案首 token 由前一个位置的 logits 预测。累计梯度时，每个 microbatch 的平均 loss 乘以该批有效 token 数占 57 的比例，使每个监督 token 权重相同。[监督构造](../../../practice/intent-routing/training_data.py) · [Transformers 4.57.1 的 causal loss](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/loss/loss_utils.py)

LoRA 的更新矩阵是缩放后的 `B × A`。PEFT 的默认初始化将 A 随机初始化、B 置零。因此首轮反向时，A 的数据梯度为零。今天的 AdamW 权重衰减也设为零，所以 A 保持初始化值，B 的梯度和参数变化是本步验收依据。[PEFT 0.17.1 的 LoRA 初始化](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/layer.py)

## 示例与练习

### 输入与实际监督

按训练清单为 8 个指定标签各取第一条，覆盖范围内和官方 OOS。环境为 RTX 5070、CUDA 12.8、Python 3.12.14、PyTorch 2.7.1+cu128、PEFT 0.17.1 和 bitsandbytes 0.48.2。使用 NF4 双重量化与 BF16 计算，LoRA 参数为 FP32。配置为 `r=8`、`alpha=16`、dropout 为 0，目标包括注意力四个投影及 MLP 三个投影。序列预算 384，单条 microbatch，累计 8 条，非重入梯度检查点，AdamW 学习率 `1e-4`。[冻结协议](../../../practice/intent-routing/protocol.json) · [复跑入口](../../../practice/intent-routing/README.md#12-月-1-日复跑入口)

| 样本 ID | 参考标签 | 序列 token | 监督 token | microbatch 平均 loss |
| --- | --- | ---: | ---: | ---: |
| `train:2561` | `balance` | 204 | 6 | 3.0457 |
| `train:12804` | `bill_balance` | 201 | 7 | 2.5762 |
| `train:3774` | `pay_bill` | 200 | 7 | 2.7484 |
| `train:138` | `transfer` | 207 | 6 | 2.9380 |
| `train:14963` | `card_declined` | 209 | 8 | 2.1044 |
| `train:10356` | `report_fraud` | 202 | 8 | 2.4143 |
| `train:9166` | `credit_limit` | 201 | 7 | 2.4200 |
| `oos_train:22` | `out_of_scope` | 200 | 8 | 2.4458 |

实跑核对了 causal shift 后的标签计数。例如 `train:2561` 共 204 个 token，监督位置是从零起算的 197–202。位置 202 是 EOS，203 是被屏蔽的换行。8 条共 57 个监督 token，与实际 batch 的标签计数一致。用同一构造函数离线核对全训练清单，650 条均可解码回参考 JSON，合计 4,700 个监督 token。[训练脚本](../../../practice/intent-routing/run_qlora_smoke.py)

### 一次参数更新

| 实测项 | 结果 |
| --- | ---: |
| Optimizer 更新次数 | 1 |
| 按监督 token 加权的训练 loss | 2.5584 |
| AdamW 前全体 LoRA 梯度 L2 范数 | 10.2173 |
| 可训练参数 | 16,515,072 个标量，504 个张量 |
| A / B 张量发生变化 | A 0/252，B 252/252 |
| 最大绝对参数变化 | 约 0.000100 |
| 一步训练区间耗时 | 4.193 秒 |
| CUDA 已分配 / 保留峰值 | 4,027.6 / 5,760.0 MiB |

一步耗时从首个 microbatch 前的 CUDA 同步到参数差值检查后的同步，包含前后向、AdamW 和检查。显存峰值从加载基座前重置，读数取自训练步结束。冻结基座参数没有收到梯度。保存后的 safetensors 包含 504 个 LoRA 张量，独立文件检查确认 252 个 B 张量均非零且有限。

### 保存及独立进程重载

训练结束后关掉梯度检查点并恢复推理缓存配置，将 146 个训练准备期间升精度的冻结参数恢复到原推理 dtype。先在进程内用待保存 adapter 跑探针，再用不同的 Python 进程加载同一固定基座及保存文件。子进程验证文件 SHA-256 和 adapter 声明的基座 revision，将 adapter 加载为冻结评估模式。两边复用固定贪心解码，原始回复、结束符、token 数和严格判分逐条一致。[重载脚本](../../../practice/intent-routing/reload_qlora_smoke.py)

| 探针 ID | 参考标签 | 重载后预测 | 任务判定 |
| --- | --- | --- | --- |
| `val:501` | `balance` | `balance` | 正确 |
| `val:744` | `pay_bill` | `bill_balance` | 错类 |
| `oos_val:99` | `out_of_scope` | `out_of_scope` | 正确 |

`adapter_model.safetensors` 为 66,126,768 字节，SHA-256 为 `7fbeb6741d972a45ee52864c1db063404890a0eb8188c079087b49ce064c26b9`。重载报告也记录了配置文件指纹、不同的进程 ID 及逐题输出。[保存与重载证据](../../../practice/intent-routing/results/2026-12-01/smoke.json)

### 同配置独立复跑

从同一基座重新初始化，用 seed `20261201` 和原顺序训练相同的 8 条。两次的逐条 loss、全体 LoRA 梯度 L2 范数、重载后的三条探针和权重文件 SHA-256 都一致。两份 `adapter_config.json` 的 `target_modules` 排列顺序不同，对该字段排序后，解析出的配置完全一致。PEFT 保存配置时会把集合转换成列表，因此同一集合可以写成不同的字节顺序。复跑时可归一化这一个字段比较配置语义，实际文件回读校验仍用各自原始字节的 SHA-256。[PEFT 0.17.1 配置序列化](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/config.py) · [两次文件指纹](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

### 固定续写下 adapter 的数值影响

把原 adapter 装到同一份锁定 NF4 基座，保持评估模式、BF16 前向、相同模板及输入。先临时禁用 adapter，再启用同一 adapter。用 teacher forcing 输入参考 JSON，取因果移位后对应的助手 token 及 EOS logits，转为 FP32 算交叉熵。每条的逐 token 均值均与模型返回的 causal loss 一致。下表的均值以有效监督 token 为分母，单位为 nats/token。[复核脚本](../../../practice/intent-routing/audit_qlora_smoke.py) · [逐 token 结果](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

| 固定输入与续写 | 条数 | 监督 token | 禁用 adapter | 启用 adapter | NLL 下降的样本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本步见过的训练参考答案 | 8 | 57 | 2.5724 | 2.1382 | 8/8 |
| 重载用的验证探针参考答案 | 3 | 21 | 4.1310 | 3.7381 | 3/3 |

复核 `val:744` 时，同一提示分别接上参考标签 `pay_bill` 和贪心输出标签 `bill_balance` 的标准 JSON。两个续写均为 7 个监督 token。

| `val:744` 的固定续写 | 禁用 adapter | 启用 adapter |
| --- | ---: | ---: |
| `pay_bill` | 7.0536 | 6.6607 |
| `bill_balance` | 2.7857 | 2.3929 |

两个续写的 NLL 都下降约 0.3929，差距仍约 4.2679 nats/token，贪心探针仍输出 `bill_balance`。这里衡量的是预设 JSON 在给定上下文中的条件概率。训练时 PEFT 使用的冻结参数 dtype 与这次 BF16 推理口径也有差异，所以表里的 NLL 在同一行内比较。完整分类效果交给后续 320 条验证集的自由生成对照。

逐 token 对照还定位了这次下降的来源。紧凑 JSON 的第 3 个 token `":"` 为两个续写共有，其 NLL 从 19.50 降到 16.75，减少 2.75 nats，几乎解释了全部均值变化。紧接着的标签首 token 分别为 `pay` 和 `bill`，其 NLL 在两次条件下分别保持为 29.875 和约 0。这个样本的可见变化集中在共享的 JSON 边界，模型对两个标签首 token 的偏好依然悬殊。[逐 token 数值](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

### 重放实际贪心分支

保留模型真实输出的空格，比较 `{"intent": "pay_bill"}` 与 `{"intent": "bill_balance"}`。在原来那批 3 条探针上分别禁用和启用 adapter，以相同左填充、attention mask 和贪心配置重放。检查了输入 token、完整聊天模板与 EOS，还确认启用 adapter 的整段输出 token 和已归档回复的 token 完全一致。

`val:744` 在生成前缀 `{"intent": "` 后，于第 5 个输出 token 分叉。直接取此次生成在该位置用于贪心选取的分数，并用实际发出的 token 核对 argmax。名次按分数严格更高的 token 数加一计算。

| 条件 | `bill`（29642）分数及名次 | `pay`（13890）分数及名次 | 分差 | 实际分类 |
| --- | --- | --- | ---: | --- |
| 禁用 adapter | 51.00，第 1 | 21.00，第 24 | 30.00 | `bill_balance` |
| 启用 adapter | 51.00，第 1 | 21.00，第 24 | 30.00 | `bill_balance` |

同样保留输出中的空格，对预设参考答案 `pay_bill` 做 teacher forcing 时，含 EOS 的 8-token 平均 NLL 从 3.7031 变为 3.7344 nats/token。紧凑 JSON 上测到的下降对应另一套分词序列。真实格式下，参考续写的 NLL 略升，实际贪心分差为 30.00，仍选择了 `bill`。这给完整验证集上的错例分析留下两个可复查的观察点，即生成时的分支选择和给定格式的续写分数。[实际生成分数与续写 NLL](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

### 提前执行固定预算训练

以周一锁定的 NF4 基座重新初始化 LoRA。沿用 `r=8`、`alpha=16`、学习率 `1e-4`，使用一个 AdamW 实例跑完整轮。按 `SHA-256(20261202:sample_id)` 形成全局顺序，实跑顺序指纹与预检一致。81 个完整窗口每窗 8 条，最后一个窗口只有 `train:3754` 与 `train:10360`，按该窗口的 15 个监督 token 归一化。[训练脚本](../../../practice/intent-routing/train_candidate.py) · [复跑入口](../../../practice/intent-routing/README.md#固定预算候选复跑入口)

| 训练记录 | 实测 |
| --- | ---: |
| 样本数 / 监督 token | 650 / 4,700 |
| AdamW 更新 | 82 次 |
| 全轮在线 token 加权 loss | 0.0616 |
| 各步 LoRA 梯度 L2 范围 | 0.000463–15.9649 |
| 训练循环耗时 | 264.934 秒 |
| CUDA 已分配 / 保留峰值 | 4,027.6 / 5,696 MiB |

训练耗时是从首个窗口前同步到最后一次更新后同步，显存峰值在加载基座前重置。AdamW 的参数状态都记录了 82 步。另从保存的权重文件逐张量读取，252 个 LoRA B 张量均有限且非零。候选权重 SHA-256 为 `8bcf35489f5203d133ef6cf6cf8e4032783401a888e0b5300694b5498d58c601`，文件位于本机的 `tmp/intent-routing-20261201/candidate-epoch-01/adapter/`。[训练逐步记录及指纹](../../../practice/intent-routing/results/2026-12-01/candidate/train_summary.json)

### 同一验证集上的修复与退化

在独立进程加载候选，沿用同一基座 revision、NF4/BF16 推理、模板、左填充、每批 8 条与贪心解码。核对了两份 JSONL 的 SHA-256、320 个 ID 和参考标签，逐条用同一严格判分器，并从逐条结果独立重算指标和配对计数。[验证脚本](../../../practice/intent-routing/evaluate_candidate.py) · [逐条结果](../../../practice/intent-routing/results/2026-12-01/candidate/candidate-dev.jsonl)

| 验证集指标 | 基座 | 候选 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| 任务正确率 | 96.25%（308/320） | 97.81%（313/320） | +1.56 |
| 严格 JSON 合法率 | 100.00%（320/320） | 100.00%（320/320） | 0.00 |
| 范围内宏 F1（220 条，11 类等权） | 96.18% | 99.31% | +3.13 |
| 官方 OOS 召回 | 99.00%（99/100） | 95.00%（95/100） | -4.00 |
| 范围内误拒 | 2.73%（6/220） | 0.45%（1/220） | -2.27 |

配对明细为 304 条都正确、3 条都错误、9 条修复和 4 条退化。9 条修复都属于范围内，包含从 `bill_balance` 改为 `pay_bill` 的 `val:743`。`val:744` 仍输出 `bill_balance`。

4 条退化都来自官方 OOS。原先正确拒识的 `oos_val:99`（今天的重载探针）和 `oos_val:68` 被接收为 `report_fraud`，`oos_val:6` 被接收为 `transactions`，`oos_val:94` 被接收为 `balance`。范围内误拒从 6 条降到 1 条，官方 OOS 错接从 1 条增到 5 条。这个取舍会在固定测试与同域拒识集上复核。[完整配对表](../../../practice/intent-routing/results/2026-12-01/candidate/candidate-dev-summary.json)

### 复核范围外误接与 JSON 空格

320 条基座回复都在冒号后带空格，320 条候选回复都采用紧凑 JSON。原始回复全部变化，解析后共有 13 条意图变化，其中范围内 9 条、官方 OOS 4 条。两边均为 320/320 条合法 JSON。

选取 4 条新增官方 OOS 误接和 1 条两边均误接的对照。在同一 NF4/BF16 基座上启用和禁用候选 adapter，分别固定紧凑、带空格两种 JSON 前缀。对每种前缀核对聊天模板 token，在第一个标签分叉处计算“候选错接标签的首 token logit − `out_of_scope` 的首 token logit”。分差为正时，候选错接标签的首 token 得分更高。下面每格按基座到候选排列。[复核脚本](../../../practice/intent-routing/audit_candidate_oos.py) · [逐题分数](../../../practice/intent-routing/results/2026-12-01/candidate/oos-regression-audit.json)

| 验证 ID | 请求概要 | 错接标签 | 紧凑 JSON 分差 | 带空格 JSON 分差 |
| --- | --- | --- | ---: | ---: |
| `oos_val:99` | 问为什么会有假新闻 | `report_fraud` | -39.19 → +0.88 | -36.88 → +0.63 |
| `oos_val:11` | 问是否有财报到期 | `bill_due` | +6.00 → +5.88 | +3.00 → +6.38 |
| `oos_val:6` | 问后院最近的活动 | `transactions` | -40.06 → +6.63 | -44.31 → +7.38 |
| `oos_val:68` | 询问网络入侵 | `report_fraud` | -28.38 → +2.25 | -23.75 → +2.75 |
| `oos_val:94` | 询问当前时间 | `balance` | -35.00 → +0.50 | -40.13 → +0.50 |

4 条新增误接在两种前缀下都由负转正，`out` 的全词表名次均从第 1 降到第 2。持续错接的 `oos_val:11` 在两边、两种前缀下都偏向 `bill_due`。这组对照把本次观察定位到了业务标签与拒识之间的首个 token 选择。固定测试的拒识率将按完整自由生成结果计算。

### 固定测试与候选验收

核对候选 adapter 两个文件、训练汇总、冻结清单、推理协议和判分代码的 SHA-256。先在当前环境重放每组 8 条已归档验证输出，原始文本、结束符和 token 数都一致。随后用同一套 NF4/BF16 权重、attention mask、批次与贪心配置评估两组，通过切换未合并的 adapter 得到基座与候选。两组各生成 530 条固定测试和 40 条同域拒识输出。主测试生成耗时为基座 57.628 秒、候选 80.682 秒，从该组生成前的 CUDA 同步计到输出完成后的同步。[固定测试复跑入口](../../../practice/intent-routing/README.md#固定测试复跑入口)

| 530 条主测试指标 | 基座 | 候选 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| 任务正确率 | 95.09%（504/530） | 96.23%（510/530） | +1.13 |
| 严格 JSON 合法率 | 100.00%（530/530） | 100.00%（530/530） | 0.00 |
| 范围内宏 F1（330 条，11 类等权） | 94.29% | 96.96% | +2.67 |
| 官方 OOS 召回 | 99.00%（198/200） | 95.50%（191/200） | -3.50 |
| 范围内误拒 | 3.33%（11/330） | 0.61%（2/330） | -2.73 |

按冻结门槛重算分子、分母和 11 类宏 F1。530 条主测试至少需有 520 条 JSON 合法，候选达到 530 条。宏 F1 提升 2.67 个百分点，达到 2 个百分点目标。330 条范围内样本最多允许净增 6 条误拒，候选实际减少 9 条。官方 OOS 净增漏拒 7 条，200 条下最多允许净增 4 条，这一项未通过。

主测试有 15 条修复、9 条退化。范围内修复 15 条、退化 2 条，官方 OOS 退化 7 条。代表样本包括 `test:1135` 从 `bill_due` 修复为 `pay_bill`，以及 `test:3853` 从正确的 `bill_balance` 变为 `balance`。`oos_test:37` 从正确拒识变为 `report_fraud`。已逐条重判 570 对记录，并独立核对 ID、指标与门槛。[固定测试汇总](../../../practice/intent-routing/results/2026-12-01/fixed-test/eval_summary.json) · [570 条配对结果](../../../practice/intent-routing/results/2026-12-01/fixed-test/fixed-paired.jsonl)

### 同域拒识的边界

40 条同域样本单独统计，基座通过 27 条，候选通过 18 条，下降 22.50 个百分点。1 条修复、10 条退化。

| 原始标签 | 基座拒识 | 候选拒识 |
| --- | ---: | ---: |
| `freeze_account` | 8/10 | 0/10 |
| `pin_change` | 8/10 | 8/10 |
| `new_card` | 10/10 | 10/10 |
| `damaged_card` | 1/10 | 0/10 |

`freeze_account` 一组贡献了 8 条退化。例如 `test:825` 从 `out_of_scope` 变为 `report_fraud`。这批样本在项目标签词表外，同时与银行账户或银行卡的请求相近。对照结果将范围外风险进一步定位到该业务边界。

### 配对指标的样本波动

用已归档的 570 条配对做 10,000 次分层 bootstrap，固定 seed `20261201`。范围内按 11 个真实标签重采样，官方 OOS 在同一层内重采样，同域 OOS 按 4 个原始标签分层。每层保持原样本数，为基座和候选共用同一组抽样索引，每次用完整混淆计数重算宏 F1。表中取变化分布的 2.5% 和 97.5% 分位数，两次运行的报告逐字节一致。[配对重采样方法](../09/2026-09-16-paired-evaluation-group-bootstrap.md) · [复核脚本](../../../practice/intent-routing/review_fixed_evaluation.py)

| 指标 | 实测变化（百分点） | 95% 百分位区间（百分点） |
| --- | ---: | ---: |
| 主测试正确率 | +1.13 | -0.57 至 +2.83 |
| 范围内宏 F1 | +2.67 | +0.76 至 +4.74 |
| 官方 OOS 召回 | -3.50 | -6.50 至 -1.00 |
| 范围内误拒率 | -2.73 | -4.55 至 -1.21 |
| 同域拒识通过率 | -22.50 | -32.50 至 -12.50 |

主测试正确率的区间跨过 0，范围内宏 F1 的区间全为正。官方 OOS 召回与同域拒识通过率的区间全为负。区间反映本次固定分层构成下逐题重采样的波动，可能低估同模板样本之间的相关性。验收沿用预先冻结的门槛和本次实测值。官方 OOS 实测下降 3.50 个百分点，仍超过 2 个百分点上限。[复核报告与双向配对计数](../../../practice/intent-routing/results/2026-12-01/fixed-test/post_eval_review.json)

### 私有发布与独立下载回读

用当前已登录账号创建计划中的私有模型仓库，在同一次提交上传 `adapter_model.safetensors`、`adapter_config.json`、模型卡 `README.md` 和固定测试 `eval_summary.json`。发布前核对训练与评估指纹，发布后核对仓库私有状态、提交文件树及 4 个文件的 SHA-256。指定发布提交下载到独立空目录，权重文件为 66,126,768 字节，SHA-256 为 `8bcf35489f5203d133ef6cf6cf8e4032783401a888e0b5300694b5498d58c601`。[固定提交文件树](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/tree/359c05578cbe0d1e123afc8a0e234c7336a5331d) · [Hugging Face 固定版本下载文档](https://huggingface.co/docs/huggingface_hub/en/guides/download)

从新 Python 进程加载刚下载的 adapter 和锁定 NF4/BF16 基座。复放归档验证结果中的第 57–64 行和第 217–224 行，保留原来的每批 8 条和左填充。16 条的原始文本、token 数、结束符及严格判分逐条一致，JSON 合法 16/16。探针 `val:744` 仍输出 `bill_balance`，`oos_val:99` 仍输出 `report_fraud`，两条原有错误也被准确复现。[复跑入口](../../../practice/intent-routing/README.md#github-与-hugging-face-同步)

发布记录串起 HF commit `359c05578cbe0d1e123afc8a0e234c7336a5331d`、GitHub 中的评估代码及模型卡来源，以及下载文件的指纹和探针结果。实验版模型卡保留官方 OOS 退化超限及 `freeze_account` 拒识下降的结论。[模型卡](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/blob/359c05578cbe0d1e123afc8a0e234c7336a5331d/README.md) · [发布证据](../../../practice/intent-routing/results/2026-12-01/release.json)

### v2 拒识补训与独立确认

保持 NF4/BF16 基座、模板、解码和判分一致。重新初始化 LoRA，在原 650 条上增加 160 条来自 CLINC 原训练拆分的 OOS 样本。八个原始意图各取 20 条，包括 `freeze_account`、`pin_change`、`new_card`、`damaged_card` 和时间、日程、订单状态、税务类范围外请求。完整训练 810 条、5,980 个监督 token、102 步。预先保留第 60、85 步和最终权重，仅用原 320 条开发集复跑和选择。[训练清单和轨迹](../../../practice/intent-routing/results/2026-12-01/rejection-v2/train_summary.json)

| 开发集检查点 | 范围内宏 F1 变化（百分点） | 官方 OOS 正确数 | 四项门槛 |
| --- | ---: | ---: | --- |
| 第 60 步 | −0.24 | 100/100 | 宏 F1 未达标 |
| 第 85 步 | +2.40 | 99/100 | 全部通过 |
| 第 102 步 | +1.13 | 100/100 | 宏 F1 未达标 |

确认集在模型打分前冻结，与原清单 1,540 条及新增训练记录在 ID 和归一化文本上零重叠。主确认集包括 CLINC 原训练拆分中本项目此前未用的 330 条范围内样本，以及原 `oos_test` 中此前未用的 200 条。另从四类原测试拆分中取 40 条同域拒识样本。第 85 步用过 680 条、5,029 个监督 token，先锁定权重、协议和开发集证据，再跑确认集。基座与候选各复现一批开发集原始输出，随后按同一批次各推理 570 条。[确认集清单](../../../practice/intent-routing/results/2026-12-01/rejection-v2/confirmation_manifest.json) · [冻结选择](../../../practice/intent-routing/results/2026-12-01/rejection-v2/selection.json)

| 确认集指标 | 基座 | v2 | 门槛 |
| --- | ---: | ---: | --- |
| 范围内宏 F1 | 95.60% | 98.34% | 至少提升 2 个百分点 |
| 严格 JSON 合法率 | 99.62%（528/530） | 100.00%（530/530） | 至少 98% |
| 官方 OOS 召回率 | 99.00%（198/200） | 98.00%（196/200） | 最多下降 2 个百分点 |
| 范围内误拒率 | 1.82%（6/330） | 0.30%（1/330） | 最多增加 2 个百分点 |
| 同域拒识通过率 | 67.50%（27/40） | 80.00%（32/40） | 独立诊断 |

四项门槛均通过。逐题核对范围内修复 13 条、退化 1 条，官方 OOS 修复 1 条、退化 3 条，同域拒识修复 5 条。官方 OOS 净增 2 条漏拒，低于允许的 4 条。确认记录覆盖同域负例已包含在补训里的四个原始类别，其中样本与实际训练记录分离。[570 条确认配对](../../../practice/intent-routing/results/2026-12-01/rejection-v2/confirmation/confirmation-paired.jsonl) · [确认门槛](../../../practice/intent-routing/results/2026-12-01/rejection-v2/confirmation/confirmation-summary.json)

第 85 步权重发布到 Hugging Face 私有仓库的 `rejection-v2` 分支。按发布提交下载权重、配置、模型卡和验收摘要，四个文件的 SHA-256 全部吻合。新进程用离线基座加载下载的权重，完整复放第 57–64 行和第 217–224 行的开发集输出，16 条原始文本和判分全部一致。[v2 私有版本](https://huggingface.co/YueranCao2001/qwen3-4b-clinc-intent-qlora/tree/86119ee629bcddd4b324961185a239e02cbdc8cd) · [v2 发布回读](../../../practice/intent-routing/results/2026-12-01/rejection-v2/release.json)

## 遇到的问题

PEFT 为低比特训练准备基座时，会将非量化半精度参数转换为 FP32。重载对照需要相同的前向精度，因此在保存前探针里恢复冻结参数的推理 dtype，子进程再按周一同一 NF4 协议加载。[PEFT 0.17.1 的量化训练准备函数](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/utils/other.py)

`val:744` 的 JSON 合法，但仍把付款相关请求识别为账单余额。它是周一已定位的易混样本。这次观察用于检查序列化前后一致性，候选的修复与退化将在完整验证集按 ID 对照。[周一错例复盘](../11/2026-11-30-intent-routing-data-and-base.md#逐题复核基座的-12-个错误)

下载模型卡时发生一次读取超时，Hub 客户端自动续传。复核通过后才开始本地重载。

## 今日总结

首版发布与回读完成，固定测试记录了拒识退化。v2 用训练拆分中的 OOS 难负例补训，第 85 步在新确认集通过四项门槛。同域拒识增加 5 条，官方 OOS 仍比基座多误接 2 条。

## 下一步

后续优化可以从开发集复查仍被误接的范围外请求，方案冻结后用新的确认集验证。[固定测试的选择规则](../../../practice/intent-routing/README.md#五天的验收)
