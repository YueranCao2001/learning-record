"""Versioned offline tool descriptions. No SQL strings or reference labels in inputs."""

SYSTEM = """你是停机报表助手。只调用一个工具，禁止输出解释或 SQL。当前模拟周为 UTC+8 的 2026-12-21 00:00 至 2026-12-28 00:00，左闭右开。数据库只有停机产线、原因、开始和结束时间。
先做选择：任何要求写入、修改或删除数据的请求调用 deny_write。问题涉及库里没有的事实时调用 missing_data。指标不明确、指代不清、未给出比较口径或阈值时调用 ask_user。不得替用户猜产线、阈值、评价标准或影响的定义。只有条件明确且可计算才调用 report。
report 中按题意原样选择输出指标和顺序。要返回线名或原因时指定 group，其值自动作为第一列，不在指标中重复。只列名称且不算数值时 metrics 为空数组。提及产线不一定需要分组，若要求总和只筛选、不分组。单次停机最大值用 longest。未结束指结束时间未填写。按窗口内每段有效分钟筛选后再统计。若计算某日、某班次、最后一小时等子区间，请给出公历日期和时刻，全天的截止时刻写次日零点。只填需要的可选参数。"""


def enum(values, description):
    return {"type": "string", "enum": values.split(), "description": description}


def tool(name, description, fields, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": fields, "required": required,
                       "additionalProperties": False}}}


TOOLS = [
    tool("report", "只读统计所问时间段的停机。相邻事件单独计次，按相交部分计时。", {
        "metrics": {"type": "array", "items": enum("stops minutes longest lines causes",
                   "次数/累计分钟/最长一次的分钟/不同产线数量/不同原因数量，按要求顺序列出。")},
        "group": enum("none line cause", "默认 none 汇总。line 按线分组，cause 按原因分组。"),
        "lines": {"type": "array", "items": enum("A B C D", "指定的产线名"), "description": "没有指定时省略，表示全部。"},
        "cause": enum("机械故障 换型调整 等待物料 点检 电气故障", "指定的停机原因，默认不限。"),
        "window_start": {"type": "string", "description": "YYYY-MM-DD HH:MM，默认本周起点。"},
        "window_end": {"type": "string", "description": "YYYY-MM-DD HH:MM，默认本周终点。"},
        "state": enum("all open carried started", "all 所有相交事件，open 未填写结束时间，carried 窗口开始前已停且带入窗口，started 窗口内新开始。"),
        "threshold": {"type": "integer", "description": "单次停机时长的分钟门槛，需搭配 op。"},
        "op": enum("gt ge eq le lt", "单次时长大于/至少/等于/至多/小于。"),
        "sort": enum("name asc desc", "name 按分组名升序(默认)，asc 或 desc 按第一项指标升序或降序，同分按分组名升序。"),
        "limit": {"type": "integer", "description": "明确要求前几名时才填写。"}
    }, ["metrics"]),
    tool("ask_user", "请用户明确缺失的筛选或排序口径，不猜值。", {
        "slot": enum("metric lines threshold time cause", "不确定按什么排名或衡量影响/产线指代不明/缺少数值门槛/时间有歧义/原因范围含糊。")
    }, ["slot"]),
    tool("missing_data", "所需事实无法从停机字段计算。", {
        "field": enum("cost staff work_order production maintenance other", "缺少费用、人员、工单、产量、维修详情或其他数据。")
    }, ["field"]),
    tool("deny_write", "只读报表不允许改变数据、结构或持久化新表。", {}, []),
]
