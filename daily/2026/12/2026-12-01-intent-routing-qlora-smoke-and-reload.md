# 2026-12-01：客服意图路由微调：一步 QLoRA 与独立进程重载

## 今日目标

一步 QLoRA 验收通过。在锁定的 Qwen3-4B NF4 基座上，用 8 个训练样本执行 1 次 AdamW 参数更新。有效监督共 57 个 token，加权 loss 为 2.5584，252 个 LoRA B 张量发生更新。adapter 从独立进程重载，3 条固定探针与保存前逐条一致，均通过严格 JSON 校验。[实测报告](../../../practice/intent-routing/results/2026-12-01/smoke.json)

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

## 遇到的问题

PEFT 为低比特训练准备基座时，会将非量化半精度参数转换为 FP32。重载对照需要相同的前向精度，因此在保存前探针里恢复冻结参数的推理 dtype，子进程再按周一同一 NF4 协议加载。[PEFT 0.17.1 的量化训练准备函数](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/utils/other.py)

`val:744` 的 JSON 合法，但仍把付款相关请求识别为账单余额。它是周一已定位的易混样本。这次观察用于检查序列化前后一致性，候选的修复与退化将在完整验证集按 ID 对照。[周一错例复盘](../11/2026-11-30-intent-routing-data-and-base.md#逐题复核基座的-12-个错误)

## 今日总结

助手监督计数、有限 loss 和梯度、LoRA 实际更新、文件校验和独立进程重载全部通过。三条探针确认了保存前后的输出一致性。

## 下一步

12 月 2 日从同一锁定基座新建候选，按计划训练一轮并记录实际 optimizer 步数、有效监督 token、耗时与显存。用周一的同一 320 条验证集和解码协议对比候选与基座，归档指标、逐题修复和退化，再冻结用于周四的 adapter。[周三验收要求](../../../practice/intent-routing/README.md#五天的验收)
