"""Final local report entry point. The archived generators never import this module."""
import argparse
import json
from pathlib import Path
import re
import sqlite3

import sqlglot
from sqlglot import exp
from report_candidate import intent, plan_query, safe_compile, time_bounds
from scoped_patch import dimensions, normalize
from scoped_sql import CAUSES, LO, HI, TrialDB, check_select, classify, execute, infer


def decide(question):
    s = normalize(question)
    decision = intent(question)
    if decision and decision["action"]=="write":
        return decision
    # The requested evidence has priority over the name of the team or machine.
    missing = [
        (r"处理步骤|处置过程|排查步骤|采取.{0,6}(?:方法|动作|措施|步骤)|如何(?:维修|处理|恢复)|维修内容|怎么修|做了哪些|怎么处理",
         "缺少维修工单、现场排查和处置步骤、措施、操作人员及其与设备、停机事件的关联。"),
        (r"工时|人时|人力投入|人天|人工时|加班时",
         "缺少维修和点检人员名单、实际投入人数、每人的工作起止记录及工时明细，无法从停机分钟推算人时。"),
        (r"产量损失|损失.{0,6}(?:产量|件)|少生产|少产出|少做|少产了",
         "缺少计划产量、实际产量、单位时间生产节拍及基准产能，无法由停机分钟反推出件数损失。"),
        (r"报警码|报警编号|警报代码|故障编号|报警代码|报警信息",
         "缺少控制系统报警日志、报警编码、设备标识、触发时间以及与停机的映射。"),
        (r"生产节拍|生产速度|实际产速|开机时长|运行时长|负载率|运转时长|运转率",
         "缺少实际运行、排产、开机记录、节拍及生产计量，不能将未记录停机的时间直接计作生产时间。"),
    ]
    for pattern, message in missing:
        if m:=re.search(pattern,s):
            return dict(action="refuse",message=message,evidence=m[0])
    if decision and decision["action"]=="refuse":
        return decision
    unresolved = [
        (r"前期.{0,8}后期|后期.{0,8}前期|前后期|前几日.{0,8}后几日|早期.{0,5}晚期|分成两部分|前半.{0,8}后半",
         "请给出两段的起止日期与具体分界时刻，哪天几点起计入后一段？"),
        (r"准备时|准备阶|开工前|班前|班后|开班|收班|开线前|检修时段|交班前|饭前|用餐|休息时间|歇班|开工时|工间休息|生产时段|早高峰|高峰时|换岗|白昼|傍晚时段",
         "请指定每天该时段的开始和结束时刻，跨日时按哪天归属？"),
        (r"不久.{0,5}(?:又停|再停)|短间隔|紧挨着|接在一起|间隔很短|连续的算|连在一起",
         "请指定同一条线上两次事件最多相隔多少分钟可以合并，等于阈值时是否合并、原因是否需要相同？"),
        (r"关键时段|某段时间|那段期间|前阵子|周初几天|周末几天|前几日|前一阵|最近几日|周内某天",
         "需要统计哪几天？请明确起止日期和对应时刻。"),
        (r"看情况|影响最大|问题最大|最严重|更严重|最值得关注|情况最差|最突出|最糟|最优先|排名靠前",
         "请指定按累计停机时长、单次最长时长、次数还是其他指标排序，并确认排名范围。"),
    ]
    if not re.search(r"\d{1,2}:\d\d|\d+点|\d+分钟|\d+小时",s):
        for pattern, message in unresolved:
            if m:=re.search(pattern,s):
                return dict(action="clarify",message=message,evidence=m[0])
    return decision


def bounds(s):
    s = re.sub(r"(?<=\d)(?:开始|起始|起算|开始算|算起)(?:一直)?(?=到|至)", "",s)
    s = re.sub(r"(?<=点)(?:开始|起始|算起)(?:一直)?(?=到|至)", "",s)
    s = re.sub(r"(到|至)(?:当天|同一天|同日|当日)(?=\d|零点)",r"\1",s)
    s = re.sub(r"(?<=\d)(?:一直|起一直)(?=到|至)","",s)
    s = s.replace("跨到次日","到次日").replace("一直到次日","到次日")
    return time_bounds(s)


def scoped_plan(s, terms, params):
    s = re.sub(r"(?<![A-Za-z])([a-d])(?![A-Za-z])",lambda m:m[0].upper(),s)
    s = re.sub(r"等料\((?:即)?等待物料\)|等待物料\(等料\)|等料","等待物料",s)
    cause = [c for c in CAUSES if c in s]
    if len(cause)==1 and not re.search(r"(?<![A-Za-z])[A-D](?![A-Za-z])",s):
        name = cause[0]
        without = re.search(name+r".{0,6}(?:一次都没有|都没|均未|为零|没发生|一次也没有|从未发生|为0|没出现|也没发生|未发生过)",s)
        before = re.search(r"(?:没有|从未|不曾|没有过|未出现|没出现|不涉及|未曾|从来没|一次也没|没发生|没经历|未发生).{0,6}"+name,s)
        if (without or before) and re.search("线名|产线|哪些线",s) and not re.search("多少|几条|几次|分钟|时长|次数|每次|按原因",s):
            order = " DESC" if "降序" in s else ""
            return "SELECT DISTINCT line FROM events WHERE line NOT IN (SELECT line FROM events WHERE cause='"+name+"') ORDER BY line"+order
        if (re.search(r"(?:剔除|除去|扣除|不统计|不算|不含|去掉|排除|不计(?:入)?|除开|除)"+name+"|"+name+r"(?:除外|不算|不计)",s)
                and not re.search("按线|各线|按原因|线名|每条|最多|至少|超过|每次|单次|原因数|多少种|几种|排名|分别|排序",s)):
            count = re.search("几次|次数|多少次|多少起|几起",s)
            dur = re.search("分钟|时长|多久",s)
            if bool(count) != bool(dur):
                field = "COUNT(*)" if count else "COALESCE(SUM(minutes),0)"
                return "SELECT "+field+" FROM events WHERE cause <> '"+name+"'"
    # Point predicates and explicit retrieval of the raw start timestamp.
    where = dimensions(s)
    source = " FROM events"+(" WHERE "+" AND ".join(where) if where else "")
    if re.search(r"Unix|时间戳",s,re.I) and "开始" in s and "结束" not in s:
        if not re.search("每条线|分组|分钟以上|超过|最早的|最晚的|起止|原因、|产线、|线名、|去重|只列原因|不同|累计",s):
            tail = re.split(r"返回|给出|只给|只列|依次列|仅列|输出|逐条给|列出",s)[-1]
            if re.search(r"按(?:发生|时间|原始开始|开始)|从早到晚|先后",s):
                starts = re.search(r"Unix|开始",tail,re.I)
                duration = re.search("周内分钟|时长|时长分钟|用时|持续分钟|占用分钟|停机分钟|计入.{0,4}分钟",tail)
                if starts:
                    fields = ["start_min"]
                    if duration:
                        fields.insert(1 if starts.start()<duration.start() else 0,"minutes")
                    return "SELECT "+", ".join(fields)+source+" ORDER BY start_min"+(" DESC" if re.search("降序|晚到早|倒序",s) else "")
    if (terms and re.search("多少(?:产线)?分钟|累计时长|合计时长|合计分钟|共停多久",s)
            and not re.search("每|各|几次|条数|次数|事件数|多少次|多少条|产线数|哪|线名|按线|按产线|按原因|逐|超过|最|少于|至少|分别|几条|原因、|产线、|多少起",s)):
        return "SELECT COALESCE(SUM(minutes),0)"+source
    if (re.search("同一.{0,5}原因|产线和原因|产线与原因|同线同原因|产线、原因.{0,4}组合|每条线.{0,6}每种原因",s)
            and re.search("线名.{0,5}原因.{0,4}升序|产线.{0,5}原因.{0,4}升序",s)
            and not re.search("降序|占比|分钟以上|平均|时长达到|超过|最多|最少",s)):
        threshold = re.search(r"(?:至少|达到|不少于|出现过?|有|满|累计)([一二三四五六七八九十]|\d+)次(?:或更多|及以上|以上|或以上)?",s)
        if threshold and re.search(r"至少|达到|不少于|或更多|以上|不低于",s):
            n = int(threshold[1]) if threshold[1].isdigit() else "零一二三四五六七八九十".index(threshold[1])
            tail = re.split(r"给出|列出|返回|报出|输出|列(?=线名|产线)",s)[-1]
            if re.search(r"(?:产线|线名)[、,和]原因",tail):
                fields = [("COUNT(*)" if m[0] in ("次数","事件数") else "SUM(minutes)") for m in re.finditer("次数|事件数|分钟|时长",tail)]
                if fields and len(set(fields))==len(fields):
                    return "SELECT line, cause, "+", ".join(fields)+source+f" GROUP BY line, cause HAVING COUNT(*) >= {n} ORDER BY line, cause"
    return plan_query(s,terms,params)


def ordered_sql(raw, q, terms):
    sql, changes = safe_compile(raw,q,terms)
    tree = check_select(sql)
    order = tree.args.get("order")
    if order and tree.args.get("limit") and re.search("并列|同值|相同时|一样多|平手|相同则",q):
        group = tree.args.get("group")
        group_names = {c.name.lower() for c in group.find_all(exp.Column)} if group else set()
        for field,pattern in [("line",r"线名(?:称)?升序|产线(?:名)?升序|线名最小"),
                              ("cause",r"原因(?:名|名称|文本|名次)?升序|原因按文本升序|原因名最小"),
                              ("start_min",r"开始(?:时间|时刻)?最早|发生最早|最早开始|开始(?:时间|时刻)?升序")]:
            found = {c.name.lower() for c in order.find_all(exp.Column)}
            if (field not in found and (not group or field in group_names)
                    and re.search(pattern,normalize(q))):
                order.append("expressions",exp.Ordered(this=exp.column(field),desc=False,nulls_first=True))
                changes.append(dict(rule="explicit_tie_break",field=field))
        sql = tree.sql(dialect="sqlite")
        check_select(sql)
    return sql, changes


def answer(db, question, reply):
    routed = decide(question)
    if routed:
        return routed
    if reply["stop"] != "eos":
        return dict(action="blocked",error="truncated",message="生成未完成，已停止查询。")
    try:
        params, terms, evidence = bounds(normalize(question))
    except ValueError as exc:
        return dict(action="clarify",message=str(exc))
    fixed = scoped_plan(normalize(question), terms, params)
    raw = fixed or reply["raw"].strip()
    action = classify(raw)
    if action in ("clarify","refuse"):
        return dict(action=action,message=raw)
    try:
        sql, changes = ordered_sql(raw,question,terms)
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
    reply = infer(args.snapshot,args.question) if not decide(args.question) else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        before = db.fingerprint()
        result = answer(db,args.question,reply)
        if before != db.fingerprint():
            raise RuntimeError("database changed")
        print(json.dumps(dict(question=args.question, model=reply, result=result,
                              fingerprint=before, executions=db.executions),ensure_ascii=False,indent=2))
