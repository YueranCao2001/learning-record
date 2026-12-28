"""Second policy: separate scope, requested output dimensions and missing evidence."""
import re
import sqlite3
import unicodedata

from grounding import CLOCK, reconcile
from tool_agent import decode, dispatch

# Evidence unavailable in the event table. Keep the original model call in the trace.
EVIDENCE = (
    (r"千瓦时|耗电|用电|电耗|电量|功率", "energy", "缺少分产线电表读数或功率曲线，无法计算用电量。"),
    (r"设备编号|设备序列号|设备ID|设备型号|设备编码|资产编号", "asset",
     "缺少停机事件到设备的映射和设备台账，无法确定设备标识或型号。"),
    (r"工单号|工单编号", "work_order", "停机事件没有关联维修工单，无法返回工单编号。"),
    (r"责任人|操作员|维修人员|工号|员工姓名", "staff", "缺少事件与当班人员的关联记录，无法识别人员。"),
    (r"费用|损失了多少元|多少钱|单价|金额|成本", "cost", "没有价格、费用或损失记录，无法按金额汇总。"),
    (r"产量|生产了多少|良品率|合格率", "production", "缺少生产计数与质量记录，无法推断产出。"),
)


def projection(text, a, original):
    """A fixed line filter does not forbid a breakdown by cause, or vice versa."""
    by_cause = re.search(r"各(?:个|种|项|类)?(?:停机)?原因|每(?:个|种|类)(?:停机)?原因|分原因|按(?:停机)?原因(?:分|统|汇)|(?:列|返回|输出)原因[、,和]", text)
    by_line = re.search(r"(?:各|每条)(?:产)?线|分产线|按(?:产)?线(?:分|统|汇)|(?:列|返回|输出)(?:符合的)?(?:产)?线名[、,和]", text)
    list_lines = re.search(r"(?:列|返回|给出|显示|输出)(?:去重后|不重复|去重)?的?(?:产线名称|线名)(?=$|[。;]|,按|,去重)|线名去重|产线名称去重", text)
    list_causes = re.search(r"原因去重|只(?:列|返回)(?:去重后的)?原因(?=$|[。;]|,按|,去重)", text)
    if list_lines or list_causes:
        a.update(group="line" if list_lines else "cause", metrics=[], sort="name")
    elif by_cause and not by_line:
        a["group"] = "cause"
    elif by_line and not by_cause:
        a["group"] = "line"
    elif re.search(r"合计|总计|总共|总和|只给分钟数|只返回次数|总时长|共几次|产线数量", text):
        a["group"] = "none"
        a.pop("limit", None)
        a.pop("sort", None)
    if a.get("group") in ("cause", "line") and a["metrics"]:
        if re.search(r"(?:时长|次数|分钟数|分钟|数量)(?:由高到低|降序|从大到小)", text):
            a["sort"] = "desc"
        elif re.search(r"(?:时长|次数|分钟数|分钟|数量)(?:由低到高|升序|从小到大)", text):
            a["sort"] = "asc"
        elif "sort" in original:
            a["sort"] = original["sort"]
    return a


def scoped(db, question, reply):
    """Make a single decision on the literal question, independent of grading."""
    try:
        name, original = decode(reply["raw"], reply["stop"])
        if name == "deny_write":
            return dispatch(db, name, original)
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
        for pattern, field, reason in EVIDENCE:
            if re.search(pattern, text, re.I):
                return {"action": "refuse", "args": {"field": field}, "message": reason}
        if re.search(r"(?:早|中|晚|夜|白|日|前|后)班", text) and len(re.findall(CLOCK, text)) < 2:
            return dispatch(db, "ask_user", {"slot": "time"})
        if re.search(r"(?:约定|说好|照旧|按惯例|老规矩)", text) and re.search(r"原因|故障|类别", text):
            return dispatch(db, "ask_user", {"slot": "cause"})
        name, args = reconcile(question, name, original)
        if name == "report":
            args = projection(text, args, original)
            # An event crossing a boundary may already have a recorded end.
            if (re.search(r"(?:零点|周初|窗口开始|本周开始|时段开始|月初)(?:以|之)?前", text)
                    and re.search(r"持续|仍|还在|已停|已经开始|未结束", text)):
                args["state"] = "carried"
        return dispatch(db, name, args)
    except (ValueError, sqlite3.Error, OverflowError, RecursionError) as exc:
        return {"action": "blocked", "error": str(exc), "message": "未执行有效查询，请检查工具参数。"}
