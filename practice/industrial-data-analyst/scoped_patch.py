"""Third, local-only candidate. Preserve V2 unchanged for offline comparison."""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

import sqlglot
from sqlglot import exp
from scoped_sql import (CAUSES, LO, HI, TrialDB, check_select, classify, execute, gate,
                        infer, parse_point, reconcile, scope, small_plan)


def normalize(question):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))


def route(question):
    decision = gate(question)
    if not decision or decision["action"] != "clarify":
        return decision
    # Only collapse an explicit distinct instruction or a negated merge.
    # The original mutation and missing-data checks have already run.
    text = re.sub(r"(?:不(?:要|用|可|需|得)?|别|无需|禁止)合并", "保留明细", normalize(question))
    text = re.sub(r"((?:同一|每|每一)(?:条|种|个)?(?:产线|线|原因))只(?:计作|算作|算)一次", r"\1去重", text)
    return gate(text)


def resolve(question):
    """A recorded end and an event spanning a point are independent predicates."""
    s = normalize(question)
    not_null = re.search(r"(?:结束|恢复)(?:的)?(?:时间|时刻|字段|值|列)?(?:已登记|已填|已记录|非空|不为?空|不是空|非NULL|不为NULL)",s,re.I)
    explicit_null = re.search(r"(?:未|没有|没)(?:填|录入|登记|记录).{0,3}(?:结束|恢复)|"
                              r"(?:结束|恢复)(?:的)?(?:时间|时刻|字段|值|列)?(?:为空|是空|留空|空白|缺失|为NULL|未填|没填|未录入)",s,re.I)
    if not_null and explicit_null and explicit_null.start() != not_null.start():
        raise ValueError("请确认只统计有结束记录还是无结束记录的事件。")
    if not_null:
        s = s[:not_null.start()]+"有结束时间"+s[not_null.end():]
    # Treat an explicit clock equality as a point, never as a zero-length interval.
    exact = re.search(r"(开始|结束|恢复|起始|复机)(?:时间|时刻|点)?(?:恰好|恰|正好|刚好|正)?(?:等于|正是|落在|在|为|是|于)"
                      r"((?:(?:\d+月)?\d+[日号]|周[一二三四五六日天])(?:凌晨)?(?:零点|\d+点(?:半|\d+分)?|\d+:\d\d)|本周(?:起点|终点|左边界|右边界))",s)
    if exact and not re.match(r"起?到|至|~|[-–—]|之前|之后|前|后",s[exact.end():]):
        field = "start_min" if exact[1] in ("开始","起始") else "end_min"
        params, terms, evidence = dict(at=parse_point(exact[2]),left=LO,right=HI), [field+" = :at"], [exact[0]]
    else:
        params, terms, evidence = scope(s)
    # Independence of predicates matters for carry-in and midnight crossings.
    if not_null or explicit_null:
        terms = [t for t in terms if t not in ("end_min IS NULL","end_min IS NOT NULL")]
        terms.append("end_min IS NOT NULL" if not_null else "end_min IS NULL")
        evidence.append((not_null or explicit_null)[0])
    ended = re.search(r"(?:期间|区间内|时段内|这段时间内)(?:刚|新|才)?(?:结束|恢复|复机)(?:的|了)",s)
    if ended and "end_min < :right" not in terms:
        terms.append("end_min < :right")
        evidence.append(ended[0])
    return params, terms, list(dict.fromkeys(evidence))


def dimensions(s):
    """Include explicit line and cause sets only. Never interpolate arbitrary user text."""
    lines = sorted(set(re.findall(r"(?<![A-Za-z])[A-D](?![A-Za-z])",s)))
    causes = [c for c in CAUSES if c in s]
    predicates = []
    for field, items in (("line", lines), ("cause", causes)):
        if items:
            predicates.append(field+" IN ("+", ".join("'"+v+"'" for v in items)+")")
    return predicates


def project_details(s, terms, source):
    """Projection and stable ordering for event lists, including one-event extrema."""
    if re.search(r"合计|累计|汇总|平均|各线|每条线|每种原因|分别多少|总共|几次|次数|去重",s):
        return None
    longest = re.search(r"最长|(?:哪次|哪一[条次]|单次|事件).{0,14}(?:分钟|时长)最多",s)
    detail = re.search(r"单次.{0,6}(?:满|达到|超过|至少|不少于|大于)|逐条|逐次|明细|每次|每条记录|各次|列出所有|分别列|逐笔|逐个|按事件",s)
    if re.search(r"不超过|不满|小于|至多|大于等于\d+分钟且|不高于|不多于|介于|区间为|长于.*短于",s) or not (terms or longest or detail):
        return None
    # Use the projection request, not a dimension mentioned only in ORDER BY.
    tail = re.split(r"给出|返回|列出|输出|只列(?!这|有)|列(?=线名|产线|原因|开始|原始)|依次为",s)[-1]
    tail = re.split(r"[,。?；;](?:只|按|并列|若|同|先|用|各|在|由|从|再|相同|无|线名升序|线内|产线升序|原因升序)|[。?]", tail)[0]
    fields = re.findall(r"(?:原始)?开始(?:的)?(?:时间|时刻)?(?:\(?Unix分钟\)?)?|Unix分钟|线名|产线(?!分钟)|原因|分钟|时长",tail,re.I)
    keys = [("start_min" if re.search("开始|Unix",f,re.I) else "line" if f in ("线名","产线")
             else "cause" if f=="原因" else "minutes") for f in fields]
    if (not keys or len(keys)!=len(set(keys)) or "minutes" not in keys
            or not ({"line","cause"} & set(keys)) or "结束时刻" in tail or "结束时间" in tail):
        return None
    order = []
    if longest:
        if not re.search(r"一条|一项|一个|取一|第一|一笔|最小者|只取|哪次|哪一次",s):
            return None
        order.append("minutes DESC")
    if re.search(r"(?:按|依|先|再|以)?(?:产线|线名)(?:名)?(?:升序|从小到大|最小|字母)|按线名", s):
        order.append("line")
    if re.search(r"按原因(?:名)?(?:升序|从小到大|最小)",s):
        order.append("cause")
    if re.search(r"按(?:原始)?(?:发生|开始|时间|起始)|时间先后|开始(?:时间|时刻)?(?:升序|先后|早)",s):
        order.append("start_min")
    if not order or re.search("线名降序|原因降序|时间降序|从晚到早|倒序", s):
        return None
    threshold = re.search(r"(达到|满|至少|不少于|不低于|大于等于|超过|大于)(半|一|两|二|\d+)(?:个)?(小时|分钟)",s)
    if threshold:
        value = {"一":1,"半":0.5,"两":2,"二":2}.get(threshold[2]) or int(threshold[2])
        minutes = value * (60 if threshold[3]=="小时" else 1)
        op = ">" if threshold[1] in ("超过","大于") else ">="
        source += (" AND " if " WHERE " in source else " WHERE ") + f"minutes {op} {minutes}"
    elif re.search(r"超过|满\d|至少|达到|以上|以下|大于|小于|高于|不低于|少于|短于|长于|不超过|之间|以内",s):
        return None
    return ("SELECT "+", ".join(keys)+source+" ORDER BY "+", ".join(order)
            +(" LIMIT 1" if longest else ""))


def plan(question, terms):
    s = normalize(question)
    dimensions_only = dimensions(s)
    source = " FROM events"+(" WHERE "+" AND ".join(dimensions_only) if dimensions_only else "")
    if re.search(r"没有(?:发生过?|出现过?|进行过?|因)?(?:点检|电气|机械|等待|换型)|从未|未曾|不计|除去|不含|剔除|排除|扣除|除了|减去|相差|差值|以外|之外",s):
        return small_plan(s, terms)
    scalar = not re.search(r"按线|线名|每条|每根|每种|各产线|各线分别|各条|分组|分别合计|按产线|按原因|排名|分开|最多|最少|最长|最短|不低于|超过|小于|不少于|至少|达到|以上|以下|之间|占比|平均|各有",s)
    if scalar:
        total = re.search(r"累计|合计|总时长|总分钟|总共|一共|共停|共计|加起来|汇总|共几|总计",s)
        count = re.search(r"多少次|几次|次数|事件数|停机数|几条记录|多少起|几起|条数|多少条记录|几条停机",s)
        duration = re.search(r"分钟|时长",s)
        if re.search(r"产线.{0,6}(?:几条|多少条)|几条(?:不同)?(?:产)?线|产线数|多少条(?:不同)?(?:产)?线",s):
            if not duration and not re.search("次数|几次",s):
                return "SELECT COUNT(DISTINCT line)"+source
        elif count and not re.search(r"原因数|多少种|几种|去重|几类|不同|每次|单次|逐次|频次|逐条|次数多|多少分钟以上",s):
            if total and duration and not re.search(r"\d+分钟|首.{0,3}分钟|小时.{0,4}(?:内|以上)",s):
                items = ["COUNT(*)", "COALESCE(SUM(minutes),0)"]
                explicit = re.search(r"(?:先给|依次|按|先报|先列|返回|给出)(?:给出|列出|给|返回)?(?:总|合计)?(次数|分钟|时长)",s)
                if explicit and explicit[1]!="次数" or not explicit and duration.start()<count.start():
                    items.reverse()
                return "SELECT "+", ".join(items)+source
            if not duration and (terms or len(dimensions_only)>1) and not re.search("小时|满|连续",s):
                return "SELECT COUNT(*)"+source
    detail = project_details(s, terms, source)
    if detail:
        return detail
    return small_plan(s,terms)


def compile_sql(raw, question, terms):
    tree = check_select(raw)
    changes = []
    # Relocate complete aggregate predicates only when SQL already specifies the grouping.
    where = tree.args.get("where")
    if where and tree.args.get("group") and not tree.args.get("having"):
        pieces = list(where.this.flatten()) if isinstance(where.this,exp.And) else [where.this]
        agg, keep = [], []
        for p in pieces:
            if (isinstance(p,(exp.GT,exp.GTE,exp.LT,exp.LTE,exp.EQ)) and
                    isinstance(p.left, (exp.Count, exp.Sum, exp.Max, exp.Min)) and
                    isinstance(p.right,exp.Literal) and not p.right.is_string):
                agg.append(p)
            else:
                keep.append(p)
        if agg:
            tree.set("where",exp.Where(this=exp.and_(*keep)) if keep else None)
            tree.set("having",exp.Having(this=exp.and_(*agg)))
            changes.append(dict(rule="aggregate_to_having", moved=[p.sql() for p in agg]))
    sql, rest = reconcile(tree,question,terms)
    check_select(sql)
    return sql, changes+rest


def answer(db, question, reply):
    routed = route(question)
    if routed:
        return routed
    if reply["stop"] != "eos":
        return dict(action="blocked",error="truncated",message="生成未完成，已停止查询。")
    try:
        params, terms, evidence = resolve(question)
    except ValueError as exc:
        return dict(action="clarify",message=str(exc))
    fixed = plan(question, terms)
    raw = fixed or reply["raw"].strip()
    action = classify(raw)
    if action in ("clarify","refuse"):
        return dict(action=action,message=raw)
    try:
        sql, changes = compile_sql(raw,question,terms)
        where = " AND ".join(["start_min < :right","(end_min IS NULL OR end_min > :left)", *terms])
        cte = ("WITH events AS (SELECT line, cause, start_min, end_min, "
               "MIN(active_to,:right) - MAX(active_from,:left) AS minutes FROM weekly WHERE "+where+") ")
        result = execute(db, cte+sql, params)
        result.update(evidence=evidence,changes=changes, planner="fixed" if fixed else "model")
        return result
    except (sqlite3.Error,ValueError,RecursionError,OverflowError,sqlglot.errors.SqlglotError) as exc:
        return dict(action="blocked",error=str(exc),message="未得到可核验的查询结果。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot",type=Path)
    cli.add_argument("question")
    args = cli.parse_args()
    if not 1 <= len(args.question.strip()) <= 500:
        cli.error("expected 1 to 500 characters")
    events = Path(__file__).resolve().parent/"data/dev_events.json"
    reply = infer(args.snapshot,args.question) if not route(args.question) else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        before = db.fingerprint()
        result = answer(db,args.question,reply)
        if before != db.fingerprint():
            raise RuntimeError("database changed")
        print(json.dumps(dict(question=args.question, model=reply, result=result,
                              fingerprint=before, executions=db.executions),ensure_ascii=False,indent=2))
