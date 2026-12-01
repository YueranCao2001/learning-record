# 2026-12-01：客服意图路由微调：一步 QLoRA 与独立进程重载

## 今日目标

一步 QLoRA 验收通过。在锁定的 Qwen3-4B NF4 基座上，用 8 个训练样本执行 1 次 AdamW 参数更新。有效监督共 57 个 token，加权 loss 为 2.5584，252 个 LoRA B 张量发生更新。adapter 从独立进程重载，3 条固定探针与保存前逐条一致，均通过严格 JSON 校验。独立复跑得到了逐字节相同的 adapter 权重，启用 adapter 后，8 条训练样本参考续写的平均 NLL 从 2.5724 降到 2.1382。[实测报告](../../../practice/intent-routing/results/2026-12-01/smoke.json) · [数值复核](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json)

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

## 遇到的问题

PEFT 为低比特训练准备基座时，会将非量化半精度参数转换为 FP32。重载对照需要相同的前向精度，因此在保存前探针里恢复冻结参数的推理 dtype，子进程再按周一同一 NF4 协议加载。[PEFT 0.17.1 的量化训练准备函数](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/utils/other.py)

`val:744` 的 JSON 合法，但仍把付款相关请求识别为账单余额。它是周一已定位的易混样本。这次观察用于检查序列化前后一致性，候选的修复与退化将在完整验证集按 ID 对照。[周一错例复盘](../11/2026-11-30-intent-routing-data-and-base.md#逐题复核基座的-12-个错误)

## 今日总结

助手监督计数、有限 loss 和梯度、LoRA 实际更新、文件校验和独立进程重载全部通过。独立复跑复现了权重与探针结果。`val:744` 已定位到贪心解码的首个标签 token，后续可在完整候选训练后回查同一位置。

## 下一步

12 月 2 日从同一锁定基座新建候选，按计划训练一轮。650 条、每 8 条累计一次，预期为 81 个完整窗口和 1 个两条尾批，共 82 个 optimizer step、4,700 个监督 token。尾批要按该批实际有效 token 数归一化。

排序预检发现，按 manifest 原顺序有 72/81 个完整窗口只包含一个标签。拟按 `SHA-256(20261202:sample_id)` 排序，全量保留 650 条，预检的同标签完整窗口数为 0，尾批 `train:3754` 与 `train:10360` 合计 15 个监督 token。正式训练归档顺序指纹、实际步数、监督 token、耗时与显存。用同一 320 条验证集和解码协议对比，再冻结用于周四的 adapter。[排序与预算预检](../../../practice/intent-routing/results/2026-12-01/smoke-audit.json) · [周三验收要求](../../../practice/intent-routing/README.md#五天的验收)
