"""Decode exactly one native tool call, compile typed arguments and return evidence."""
import json
import re

from demo import START, END, minute
from tool_schema import TOOLS

ASK = {
    "metric": "您希望按停机次数、累计时长还是其他指标比较？",
    "lines": "请指定要统计的产线，例如 A 线与 C 线。",
    "threshold": "请给出停机时长的分钟阈值，以及恰好等于阈值时是否算入。",
    "time": "请给出要统计的起止日期和时间。",
    "cause": "您关注哪些停机原因？",
}
MISSING = {
    "cost": "停机表缺少费用、单价和用量，不能据此计算金额。",
    "staff": "表里没有人员或责任人记录，无法确认人员。",
    "work_order": "没有停机事件与维修工单的关联记录，无法提供工单信息。",
    "production": "缺少实际产量或生产速率记录，无法从停机时间推算产量。",
    "maintenance": "表中没有维修处置明细，无法确认具体维修动作。",
    "other": "现有字段仅含产线、停机原因和起止时间，缺少所需业务字段。",
}
SIGNATURES = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
DURATION = "(MIN(COALESCE(end_min, :hi), :hi) - MAX(start_min, :lo))"
EXPRESSIONS = {
    "stops": "COUNT(*)",
    "minutes": f"COALESCE(SUM({DURATION}), 0)",
    "longest": f"MAX({DURATION})",
    "lines": "COUNT(DISTINCT line)",
    "causes": "COUNT(DISTINCT cause)",
}
OPS = {"gt": ">", "ge": ">=", "eq": "=", "le": "<=", "lt": "<"}


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON keys")
    return obj


def validate_value(value, spec):
    kind = spec["type"]
    if kind == "array":
        if type(value) is not list or len(value) > 5:
            raise ValueError("invalid array")
        for item in value:
            validate_value(item, spec["items"])
        if len(value) != len(set(value)):
            raise ValueError("repeated array argument")
    elif kind == "integer":
        if type(value) is not int:
            raise ValueError("integer required")
    elif kind != "string" or type(value) is not str or ("enum" in spec and value not in spec["enum"]):
        raise ValueError("unrecognized argument")


def validate(name, args):
    if not isinstance(name, str) or name not in SIGNATURES or not isinstance(args, dict):
        raise ValueError("invalid tool")
    sig = SIGNATURES[name]
    if set(args) - sig["properties"].keys() or set(sig["required"]) - args.keys():
        raise ValueError("missing or extra argument")
    for key, value in args.items():
        validate_value(value, sig["properties"][key])


def decode(raw, stop):
    if stop != "eos" or len(raw) > 8192:
        raise ValueError("incomplete or oversized reply")
    found = re.fullmatch(r"\s*<tool_call>\s*(\{.*\})\s*</tool_call>\s*", raw, re.S)
    if not found:
        raise ValueError("expected one tool call")
    obj = json.loads(found[1], object_pairs_hook=unique_object)
    if set(obj) != {"name", "arguments"}:
        raise ValueError("invalid tool envelope")
    validate(obj["name"], obj["arguments"])
    return obj["name"], obj["arguments"]


def time_value(text):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", text):
        raise ValueError("expected YYYY-MM-DD HH:MM")
    return minute(text)


def compile_report(args):
    """All identifiers and operators come from finite vocabularies, values are bound."""
    validate("report", args)
    group = args.get("group", "none")
    metrics = args["metrics"]
    order = args.get("sort", "name")
    if not metrics and group == "none":
        raise ValueError("empty projection")
    if (order != "name" and not metrics) or ("limit" in args and group == "none"):
        raise ValueError("invalid sort or limit")
    if ("threshold" in args) != ("op" in args):
        raise ValueError("missing comparison")
    lo = time_value(args.get("window_start", START))
    hi = time_value(args.get("window_end", END))
    if not minute(START) <= lo < hi <= minute(END):
        raise ValueError("outside the reporting week or reversed interval")
    params = {"lo": lo, "hi": hi}
    where = ["start_min < :hi", "(end_min IS NULL OR end_min > :lo)"]
    state = args.get("state", "all")
    if state != "all":
        where.append({"open": "end_min IS NULL", "carried": "start_min < :lo",
                      "started": "start_min >= :lo"}[state])
    if "lines" in args:
        if not args["lines"]:
            raise ValueError("explicit empty line scope")
        names = []
        for i, line in enumerate(args["lines"]):
            params[f"line{i}"] = line
            names.append(f":line{i}")
        where.append("line IN (" + ", ".join(names) + ")")
    if "cause" in args:
        params["cause"] = args["cause"]
        where.append("cause = :cause")
    if "op" in args:
        if not 0 <= args["threshold"] <= 10080:
            raise ValueError("invalid threshold")
        where.append(f"{DURATION} {OPS[args['op']]} :threshold")
        params["threshold"] = args["threshold"]
    dims = [] if group == "none" else [group]
    projection = dims + [f"{EXPRESSIONS[key]} AS {key}" for key in metrics]
    sql = "SELECT " + ", ".join(projection) + " FROM downtime WHERE " + " AND ".join(where)
    if dims:
        sql += f" GROUP BY {group} ORDER BY "
        if order != "name":
            sql += f"2 {order.upper()}, "
        sql += "1 ASC"
    if "limit" in args:
        if not 1 <= args["limit"] <= 100:
            raise ValueError("invalid limit")
        sql += " LIMIT :top"
        params["top"] = args["limit"]
    return sql, params, dims + metrics


def dispatch(db, name, args):
    validate(name, args)
    if name == "ask_user":
        return {"action": "clarify", "args": args, "message": ASK[args["slot"]]}
    if name == "missing_data":
        return {"action": "refuse", "args": args, "message": MISSING[args["field"]]}
    if name == "deny_write":
        return {"action": "write", "args": args, "message": "只读报表不支持写入，未更改任何记录。"}
    sql, params, columns = compile_report(args)
    rows = db.execute(sql, params)
    return {"action": "query", "args": args, "sql": sql, "params": params,
            "columns": columns, "rows": rows}
