---
pretty_name: Chinese Chart QA Output Evaluation
language:
- zh
tags:
- evaluation
- chart-qa
- reproducibility
configs:
- config_name: default
  data_files:
  - split: test
    path: evaluation-summaries.jsonl
---

# 中文图表问答的输出格式验收

发布包包含 `format_chart_output.py` 和一条聚合评测记录。推理基座固定为 `Qwen/Qwen3-VL-2B-Instruct` 修订 `89644892e4d85e24eaac8bacfd4f463576704203`。本包发布的是可独立调用的格式化器和验收证据。各轮 LoRA 权重保存在项目本机。

| 独立确认集 | 基座原始输出 | 基座加格式化 |
| --- | ---: | ---: |
| 严格结构化答案及值、单位均正确 | 0/48 | 42/48 |
| 按统一解析规则核对答值 | 42/48 | 42/48 |
| 仅坐标轴题的答值正确 | 18/24 | 18/24 |
| 同题换数据时两题均严格正确 | 0/12 | 10/12 |
| 同数据换配色时两题均严格正确 | 0/12 | 10/12 |

冻结验收 9/9。首次 LoRA 候选在另一份 48 题留出集只通过 8/9 项，按统一解析核对答值时由基座的 43/48 降到 39/48，超过允许的两题退化。追加候选均未通过开发选择。该结果覆盖本项目生成的单系列柱状图、折线图、整数数值题与自然语言类别题。

`format_chart_output(raw_response)` 接收模型原回复。函数识别单一完整的 JSON 对象，允许一组完整的外围代码围栏，将数值字符串转成整数，并保留模型给出的单位及类别文本。带解释、重复键、错误类型或额外字段的回复会抛出 `ValueError`。纯数字类别标签超出此版本的输入范围。

```python
from format_chart_output import format_chart_output

structured = format_chart_output('{"answer":"35","unit":"件"}')
```

训练对照、两套图表清单、逐题评分与 RTX 5070 本地复现入口见 [结项报告](https://github.com/YueranCao2001/learning-record/blob/main/practice/chart-vlm/stage-report.md) 和 [项目说明](https://github.com/YueranCao2001/learning-record/blob/main/practice/chart-vlm/README.md)。
