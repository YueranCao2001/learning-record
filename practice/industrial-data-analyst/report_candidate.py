"""Local report assistant. Keep earlier snapshots unchanged for controlled replay."""
import argparse
import json
from pathlib import Path
import re
import sqlite3

import sqlglot
from scoped_patch import compile_sql, normalize, dimensions, plan, resolve, route
from scoped_sql import CAUSES, HI, LO, TrialDB, classify, execute, infer


def intent(question):
    initial = route(question)
    if initial and initial["action"] == "write":
        return initial
    s = normalize(question)
    missing = [
        (r"生产订单|生产任务单|生产工单|生产批号|生产单号|排产|制造工单",
         "缺少生产订单或工单编号、产品批次、各线排产及实际加工起止记录，以及与停机事件的关联。"),
        (r"首批|第一批|次品|不良品|合格率|报废|返工|废品|良率|质检|不合格",
         "缺少停机结束与复产批次的对应关系、各批次产量、首批及后续批次的质检记录、合格与不合格件数、报废及返工数量。"),
        (r"物料.{0,5}(?:价值|花费|料费)|备件费|材料费|零件费|配件费",
         "缺少维修工单与事件的关联、材料及备件明细、用量、单价和实际费用记录。"),
        (r"订单编号|订单号|订单.*(?:产线|生产)",
         "缺少订单编号、生产加工起止记录、计划和实际交付时刻，以及订单与产线、停机事件的映射。"),
        (r"上周(?:的|一共|合计|总共|相比|有几次|分别)|上个星期|前一周|上个月|去年同期",
         "只有本周合成快照，缺少所请求的其他周期完整事件和可比范围。"),
    ]
    for pattern, message in missing:
        if m := re.search(pattern,s):
            return dict(action="refuse", message=message, evidence=m[0])
    if initial and initial["action"]=="refuse":
        return initial
    if (m:=re.search("前后两段|前后两部分|前段.{0,10}后段|后段.{0,10}前段|分成两段|分成两半|上半周|下半周",s)):
        if not re.search(r"(?:周[一二三四五六日天]|\d+日).{0,8}(?:界|切开|分开|划分)",s):
            return dict(action="clarify",message="请指定前后两段以哪一天的哪个时刻为界，分界日及跨界停机如何计入？",evidence=m[0])
    if (m:=re.search("不合在一起|不作合并|不能合并|不做合并|不要合在一起|无需合并|不重复计|每条线算一次",s)):
        return route(s.replace(m[0],"逐条" if "合" in m[0] else "去重"))
    return initial


def time_bounds(s):
    """Resolve an explicit boundary, or normalize connectors before V3 parsing."""
    s = re.sub(r"(?<=点)(?:算|一直|开始算|起算|起一直)(?=[至到])", "", s)
    s = re.sub(r"(?<=\d)(?:算|一直|开始算|起算|起一直)(?=[至到])", "", s)
    s = s.replace("一直持续到","持续到").replace("号当天","号").replace("的这一天","当天")
    s = re.sub(r"上周(?:开始|发生)?(?:后)?(?:带入|延续|延伸|带过来)(?:的)?(?:不计|不算|除外|排除|不要)", "仅本周新开始", s)
    s = re.sub(r"(?:不计入?|排除|不含|不算|剔除)上周(?:开始的?|发生的?)?(?:带入|延续|延伸|带过来)", "仅本周新开始",s)
    s = re.sub(r"(?:结束|恢复)(?:的)?(?:时间|时刻)(?:仍|还是|依然|至今)(?=为空|未填|没填)", "结束时间", s)
    match = re.search(r"(结束|恢复|开始|起始)(?:时间|时刻|点)?(?:刚好|恰好|正好|恰|刚)?(?:等于|是|为|在|卡在|落在|于)"
                      r"(本周末边界|周末边界|本周右边界|本周终点|本周起点|本周左边界|周初边界|周报终点|本周结束时刻)", s)
    if match:
        at = LO if re.search("初|起点|左",match[2]) else HI
        field = "start_min" if match[1] in ("开始","起始") else "end_min"
        return dict(left=LO,right=HI,at=at), [field+" = :at"], [match[0]]
    return resolve(s)


def detail_plan(s, terms):
    """A narrow grammar for per-event rows. Use the requested sorting and never guess ties."""
    if re.search(r"每条线|每种原因|分组|各产线|各线|按原因统计|按线统计|平均|合计|总计|最短|几次|次数|多少次|每条产线|分别统计|Unix|时间戳", s,re.I):
        return None
    is_max = re.search(r"最长|(?:哪次|单次|哪一[条次]|事件).{0,12}(?:分钟|时长)最多",s)
    if not (terms or is_max or re.search("逐条|每次|逐笔|逐次|每一笔|每一次|明细|逐个|单次",s)):
        return None
    if re.search("减去|剔除|扣除|排除|除去|不含|不计|以外|不超过|不满|不足|小于|至多|大于等于.+且|不高于|不多于|介于|少于|以下|之间|短于|以内|高于|长于", s):
        return None
    tail = re.split(r"列出|返回|给出|输出|只列(?!这|有)|列(?=线名|产线|原因)|依次为|报出|给(?=线名|产线|原因)",s)[-1]
    tail = re.split(r"[。，,?;](?=按|只|若|并列|再|相同|同|从|由|先|线名升序|线内|产线升序|原因升序|时长降序)|[。?]",tail)[0]
    keys = re.findall(r"线名|产线(?!分钟)|原因|分钟|时长",tail)
    fields = [dict(线名="line",产线="line",原因="cause",分钟="minutes",时长="minutes")[key] for key in keys]
    if (len(set(fields))!=len(fields) or len(fields)<2 or re.search("开始时|结束时|条数|总数|累计次数|时间点|起止",tail)):
        return None
    if ("minutes" not in fields and not terms) or re.search("去重|不重复|汇总|降序的前|倒序的前",s):
        return None
    if is_max and not re.search(r"一条|一项|一个|取一|第一|一笔|最小者|只取|哪次|哪一次|最早的",s):
        return None
    sort = ["minutes DESC"] if is_max else []
    for m in re.finditer(r"(线名|产线名?|原因名?|开始(?:时间|时刻)?|起始时刻|发生|时长|分钟(?:数)?|时间)(?:按文本|按字母|从|由)?"
                         r"(升序|降序|先后|从早到晚|早到晚|从晚到早|晚到早|最早|最小|小到大|大到小|高到低|低到高|多到少|少到多|降序|倒序)",s):
        k = m[1]
        field = ("line" if "线" in k else "cause" if "原因" in k else
                 "minutes" if k.startswith(("时长","分钟")) else "start_min")
        direction = " DESC" if re.search("降|倒序|晚到早|大到小|高到低|多到少",m[2]) else ""
        if not any(x.split()[0]==field for x in sort):
            sort.append(field+direction)
    if not sort or is_max and len(sort)==1 and "并列" in s:
        return None
    conditions = dimensions(s)
    threshold = re.search(r"(达到|满|至少|不少于|不低于|大于等于|超过|大于)(半|一|两|二|\d+)(?:个)?(小时|分钟)",s)
    if threshold:
        n = {"一":1, "半":0.5, "两":2, "二":2}.get(threshold[2]) or int(threshold[2])
        op = ">" if threshold[1] in ("超过","大于") else ">="
        size = n*(60 if threshold[3]=="小时" else 1)
        conditions.append(f"minutes {op} {size}")
    elif re.search("至少|超过|达到|不少于|以上|大于|不低于|满[一二三四五六七八九十0-9]",s):
        return None
    return ("SELECT "+", ".join(fields)+" FROM events"+
            (" WHERE "+" AND ".join(conditions) if conditions else "")+
            " ORDER BY "+", ".join(sort)+(" LIMIT 1" if is_max else ""))


def aggregate_plan(s, terms, params):
    """Only take over totals whose grain, dimensions and output order are explicit."""
    causes = [c for c in CAUSES if c in s]
    if (len(causes)==1 and re.search(r"从未|未曾|没有出现|没有发生|未出现|未发生",s)
            and not re.search(r"多少|次数|几|时长|分钟|还有|同时|[A-D]",s)
            and re.search(r"产线|线名|哪些线",s)):
        order = "DESC" if "降序" in s else "ASC"
        return ("SELECT DISTINCT line FROM events WHERE line NOT IN "
                "(SELECT line FROM events WHERE cause='"+causes[0]+"') ORDER BY line "+order)
    if re.search(r"最[大高多少低短长小]|最低|排(?:行|名|在)|超过|高于|超过|不少|大于|不满|满\d|不足|不低|"
                 r"至多|小于|少于|达到|至少|多于|高于|不超|以上|以下|阈值|前[一二三四五]|每次|单次|"
                 r"平均|占比|百分|减|相差|不含|不计|只计.*次数|排除|除去|剔除|除了|扣除|"
                 r"去重|种类|多少种|几种|多少类|几类|几条|多少条|不同|产线数|线数|名称数|逐条|明细|"
                 r"按时间|按开始|开始时刻|Unix|涉及的.*数|不重复|不包含|从未|仅要|总数之差", s, re.I):
        return None
    dims = dimensions(s)
    source = " FROM events"+(" WHERE "+" AND ".join(dims) if dims else "")
    day = (params["left"],params["right"])!=(LO,HI)
    if not (day or terms or re.search("合起来|加起来|一共|合计|累计|共停|总计|总共",s)):
        return None
    by_line = re.search(r"按(?:产线|线名|线分)|每条线|每条产线|各(?:条产线|线|产线|条线)|哪些线|哪些产线|有停机的线|线名|分产线",s)
    by_cause = re.search(r"按(?:停机)?原因|分原因|各(?:个|类|种)?(?:停机)?原因|每(?:个|种|类)(?:停机)?原因|原因名",s)
    if by_line and by_cause or re.search("分组|分类|每天|每日|分日|逐日|小时分|按日|按天|分别列出.*[A-D]|并列|从高|从低|降序|时长升序|分钟升序|次数升序|各自|时间升序|多少天|第几",s):
        return None
    dim = "line" if by_line else "cause" if by_cause else None
    if dim=="line" and "原因" in s or dim=="cause" and "线名" in s:
        return None
    if not dim and re.search("分别|有哪些|哪几|哪些|各停|分别累计|各有",s):
        return None
    # Calendar lengths are not requested output columns.
    core = re.sub(r"(?:前|末|最初|最后|头|第一个|首|后|这|该|起始|开头)(?:的)?(?:\d+|[一二三四五六七八九十半]+)(?:个)?(?:小时|分钟)", "", s)
    count = re.search(r"几次|次数|多少次|多少起|几起|多少笔|几笔|事件数|记录数",core)
    minutes = re.search(r"分钟|时长|多长时间|多久",core)
    if not minutes or (not count and not re.search("几分钟|多少.{0,4}分钟|分钟数|合计|累计|总分钟|时长|总共|加起来|共停|共计",core)):
        return None
    if not day and not count and not (len(dims)>=2 or re.search("合起来|加起来",s)):
        return None
    items = ["COALESCE(SUM(minutes),0)"]
    if count:
        order = re.search(r"(?:列|给出|依次|顺序|先给|先报|按|返回|输出|先)(?:为|是|列|给|给出|返回|输出)?(?:产线|线名|原因)?[、,]?(?:总|累计|合计)?(次数|分钟|时长)",core)
        first = order[1]=="次数" if order else count.start()<minutes.start()
        items.insert(0 if first else 1, "COUNT(*)")
    if dim:
        items.insert(0,dim)
        source += " GROUP BY "+dim+" ORDER BY "+dim
    return "SELECT "+", ".join(items)+source


def plan_query(question, terms, params):
    s = normalize(question)
    s = re.sub(r"各(?:条产)?线(?:独立|分别)?(?:相加|加总|累加|加在一起)","全厂合计",s)
    s = re.sub(r"(?:按|从)?A到D(?:排|顺序|排序)?","升序",s)
    s = re.sub(r"等料\((?:即)?等待物料\)|等待物料\(等料\)|等料", "等待物料",s)
    s = re.sub(r"上周(?:开始|发生)?(?:后)?(?:带入|延续|延伸|带过来)(?:的)?(?:不计|不算|除外|排除|不要)", "", s)
    return detail_plan(s,terms) or aggregate_plan(s,terms,params) or plan(s,terms)


def safe_compile(raw, question, terms):
    from sqlglot import exp
    from scoped_sql import check_select
    tree = check_select(raw)
    changes = []
    # Compare an aggregate alias only after grouping, never as a row filter.
    where = tree.args.get("where")
    if where and tree.args.get("group") and not tree.args.get("having"):
        p = where.this
        if (isinstance(p,(exp.GT,exp.GTE,exp.LT,exp.LTE,exp.EQ)) and isinstance(p.left,exp.Column)
                and isinstance(p.right,exp.Literal) and not p.right.is_string
                and p.left.name.lower() not in {"line","cause","start_min","end_min","minutes"}):
            matches = [item for item in tree.expressions if isinstance(item,exp.Alias)
                       and item.alias.lower()==p.left.name.lower() and item.find(exp.AggFunc)]
            if len(matches)==1:
                changes.append(dict(rule="aggregate_alias_to_having",moved=p.sql()))
                tree.set("where",None)
                tree.set("having",exp.Having(this=p.copy()))
                raw = tree.sql(dialect="sqlite")
    sql, rest = compile_sql(raw,question,terms)
    return sql, changes+rest


def answer(db, question, reply):
    routed = intent(question)
    if routed:
        return routed
    if reply["stop"] != "eos":
        return dict(action="blocked",error="truncated",message="生成未完成，已停止查询。")
    try:
        params, terms, evidence = time_bounds(normalize(question))
    except ValueError as exc:
        return dict(action="clarify",message=str(exc))
    fixed = plan_query(question, terms, params)
    raw = fixed or reply["raw"].strip()
    action = classify(raw)
    if action in ("clarify","refuse"):
        return dict(action=action,message=raw)
    try:
        sql, changes = safe_compile(raw,question,terms)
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
    reply = infer(args.snapshot,args.question) if not intent(args.question) else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        before = db.fingerprint()
        result = answer(db,args.question,reply)
        if before != db.fingerprint():
            raise RuntimeError("database changed")
        print(json.dumps(dict(question=args.question, model=reply, result=result,
                              fingerprint=before, executions=db.executions),ensure_ascii=False,indent=2))
