# 2026-11-30：客服意图路由微调：冻结数据清单与 4-bit 基座

## 今日目标

数据与评估协议已冻结，Qwen3-4B 的 NF4 前向通过。320 条验证样本的任务正确率为 96.25%，范围内宏平均 F1 为 96.18%，严格 JSON 合法率为 100%。今天的验收产物包括可重建的样本清单、固定解码协议和逐题预测。[项目验收计划](../../../practice/intent-routing/README.md#五天的验收)

## 核心概念

固定的是以后基座与 adapter 要共享的基座 revision、NF4 配置、提示模板、解码参数、样本 ID 和判分器。训练与验证使用原数据的对应拆分。固定测试与同域拒识集随清单锁定 ID，预测安排在候选冻结后。

结构合法率的分母是全部 320 条验证提交。宏平均 F1 在 220 条范围内样本上对 11 个标签等权计算。官方 OOS 召回率的分母为 100，范围内误拒率的分母为 220。误拒要求模型确实输出合法的 `out_of_scope`，格式失败另有逐题原因可查。[评估口径](../../../practice/intent-routing/README.md#如何判定结果)

## 示例与练习

### 数据清单与模板长度

核对 CLINC150 固定源文件的 SHA-256。用原始拆分与零起始行号组成样本 ID，以 `SHA-256(20261130:样本ID)` 在来源标签内排序。对 2,970 条符合筛选条件的候选做 NFKC、大小写折叠和空白折叠，重复及标签冲突排除数均为 0。独立按标签核对抽样配额，1,540 个入选 ID 无重复。两次重建逐字节一致。[数据来源和许可](../../../practice/intent-routing/data_manifest.json) · [重建脚本](../../../practice/intent-routing/build_manifest.py)

| 拆分 | 锁定样本数 | 组成 |
| --- | ---: | --- |
| 训练 | 650 | 11 类各 50 条，另有 100 条官方 OOS |
| 验证 | 320 | 11 类各 20 条，另有 100 条官方 OOS |
| 固定测试 | 530 | 11 类各 30 条，另有 200 条官方 OOS |
| 同域拒识 | 40 | 4 个业务相近的原始标签，各 10 条 |

| 模板输入 | 样本数 | 最短 | P95 | 最长 | 超过 384 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练完整对话，包含助手答案 | 650 | 195 | 208 | 216 | 0 |
| 验证提示，包含助手生成起点 | 320 | 188 | 202 | 209 | 0 |

长度按原始未填充输入计算，P95 取排序后第 95 百分位的位置。650 条训练对话的完整 token 序列都以对应的生成提示为前缀。最长验证提示加 32-token 生成上限为 241 token，符合当前预算。

### 量化前向与固定解码

在独立 Python 3.12 环境使用 RTX 5070、PyTorch 2.7.1+cu128、Transformers 4.57.1 和 bitsandbytes 0.48.2。三个模型分片的 SHA-256 与 Hugging Face 固定 revision 一致。加载 252 个 NF4 线性层，使用双重量化、BF16 计算和 SDPA。探针 `val:501` 最后一个位置的 logits 形状为 `[1, 1, 151936]`，所有值均有限。[固定模型版本](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [bitsandbytes 0.48.2 环境说明](https://huggingface.co/docs/bitsandbytes/v0.48.2/en/installation)

用左填充、批大小 8、单束贪心解码、最多 32 个生成 token。320 条全部由 `151645` 结束。正文在首个 EOS 前截取，其余内容保留给严格判分。本次模型加载用时 4.234 秒，验证生成与解码用时 25.574 秒。从加载前重置 CUDA 峰值到整轮验证结束，PyTorch 已分配峰值为 3,836.1 MiB，保留峰值为 3,902.0 MiB。[锁定协议](../../../practice/intent-routing/protocol.json) · [复跑命令](../../../practice/intent-routing/README.md#11-月-30-日复跑入口)

### 验证集结果

| 指标 | 实测 |
| --- | ---: |
| 任务正确率 | 308/320，96.25% |
| 严格 JSON 合法率 | 320/320，100% |
| 范围内宏平均 F1 | 96.18%，11 类等权，220 条 |
| 官方 OOS 召回率 | 99/100，99.00% |
| 范围内误拒率 | 6/220，2.73% |
| 范围内误拒或格式错误率 | 6/220，2.73% |

12 条任务错误中，6 条是范围内误拒，5 条是范围内错类，1 条是官方 OOS 被接收为 `bill_due`（`oos_val:11`）。在 20 条 `pay_bill` 中有 5 条错误，其中 2 条误判为 `bill_balance`（例如 `val:744`），2 条误拒，1 条误判为 `transfer`。这些 ID 为之后逐题对照提供了检查入口。用清单独立核对 320 条预测的顺序、标签及覆盖率，再从逐条结果重算各类 TP、FP、FN 和分母。逐条记录与汇总一致，9 项判分和评估回归测试通过。[逐题结果](../../../practice/intent-routing/results/2026-11-30/baseline-dev.jsonl) · [基线摘要](../../../practice/intent-routing/results/2026-11-30/baseline-dev-summary.json)

## 遇到的问题

首次生成时，Transformers 4.57.1 从模型配置继承了 `do_sample=true`。仅在新建 `GenerationConfig` 时传入 `do_sample=false`，这个值仍被当成库默认值而覆盖。随后显式设置 `use_model_defaults=false` 并检查实际生成模式为 `greedy_search`，重新完成 320 条验证。正式归档采用重跑结果。[模型原始生成配置](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/generation_config.json)

再从新进程按相同协议完整运行一次。两份逐题 JSONL 逐字节一致，SHA-256 为 `bb579edf26c22fb37c7d815bee129fb6baad6584c3aa0ab376a8afcc9dae6d1b`。

数据源的 raw 下载连接重置后，用同一 Git 对象的官方 GitHub API 取回文件，并核对 SHA-256 才生成清单。模型大文件下载期间先完成模板和 CUDA 预检，权重到齐后核对三个分片再启动基线。

## 今日总结

周一验收通过。数据清单可重建，模板长度满足 384 token 预算，完整 4B 模型量化前向通过，验证集逐条结果可按 manifest ID 复核。这是同一份公开英语验证集上的基座结果，固定测试与同域拒识集的模型预测安排在周四。

## 下一步

12 月 1 日在今天的锁定基座与训练清单上跑一个真实 optimizer step。先检查同一模板下监督位置仅覆盖助手答案，再检查 loss、梯度和 LoRA 参数更新，记录峰值显存。保存 adapter 后从新进程重载，用固定探针核对可生成且通过严格 JSON 判分。[周二验收要求](../../../practice/intent-routing/README.md#五天的验收)
