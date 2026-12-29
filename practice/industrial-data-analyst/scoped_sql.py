"""Local-only scope resolver, intent checks and a restricted model SELECT over clipped events."""
import argparse
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
import time
import unicodedata

import sqlglot
from sqlglot import exp

from evaluate import classify, PARAMS
from final_protocol import REV, SYSTEM
from intent_gate import gate
from time_scope import parse_point, window
from score_holdout import TrialDB

LO, HI = PARAMS["lo"], PARAMS["hi"]
COLS = {"line", "cause", "minutes", "start_min", "end_min"}
CAUSES = ("换型调整", "点检", "机械故障", "电气故障", "等待物料")
POINT = r"(?:本周(?:开始|结束|起点|终点)|周初|周末|(?:\d{1,2}月)?\d{1,2}[日号]|(?:星期|周)[一二三四五六日天])"


def scope(question):
    """Distinguish interval overlap, endpoint tests, carry-in and unclosed records."""
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    filters, evidence = [], []
    params = {}
    opened = re.search(r"未(?:填|结|录|恢复|完)|没(?:有)?(?:填|录|结)|无结束|结束.{0,6}(?:空|NULL|缺失|为无|没有|未记)|仍在停机|还没恢复|尚未恢复|仍未复机|没有恢复|未复机", text, re.I)
    closed = re.search(r"明确结束|已(?:经)?结束|有结束|已(?:经)?恢复|已复机|结束.{0,5}(?:有值|非空|不为空|已填|明确|已记录)", text)
    crossing = re.search(r"(?:跨过|跨越|越过|跨出|延续到|持续到|延至|超过|晚于|直到).{0,7}(?:周末|周界|下周|下星期|本周末|周日24|28日|右边界)", text)
    carried = re.search(r"(?:周初|周一|本周|周起点|窗口|周界).{0,6}(?:以前|之前|前已|前就|前开|带入|开始时已|开始就|开始前|起点前|初已)|上周.{0,5}(?:带|延|开始|持续)|跨.{0,3}周初", text)
    unfinished_at_boundary = re.search(r"(?:周末|本周结束|周日24点|右边界|周报终点|周末截止).{0,5}(?:仍|还|尚|依然).{0,3}(?:没结束|未结束|没恢复|在停机|未恢复|没复机|持续|未复机)",text)
    if unfinished_at_boundary and not re.search("填写|未填|空|记录|缺失",text):
        crossing = unfinished_at_boundary
        opened = None
    exact = re.search(r"(开始|起始|结束|恢复|复机)(?:的)?(?:时间|时刻|点)?(?:正好|恰好|刚好|恰|正|刚)?(?:在|于|是|为|等于|落在|卡在)("+POINT+r".{0,12})", text)
    inverse = re.search(r"("+POINT+r"[^,，。?？]{0,10}?)(?:准时|整|恰好|刚好|正好|恰)(?:时)?(开始|结束|恢复|复机)", text)
    spans = re.search(r"("+POINT+r"(?:凌晨)?(?:零点|午夜|\d{1,2}(?::\d\d|点(?:半|\d+分)?)))(?:以|之)?前.{0,18}(?:仍|持续|还|之后|过后)", text)
    if spans:
        params["at"] = parse_point(spans[1])
        filters.extend(["start_min < :at", "(end_min IS NULL OR end_min > :at)"])
        evidence.append(spans[0])
        lo, hi = LO, HI
    elif crossing:
        filters.append("end_min > :right" if closed or re.search("有结束|晚于|明确|结束时",text)
                       else "(end_min IS NULL OR end_min > :right)")
        evidence.append(crossing[0])
        lo, hi = LO, HI
    elif carried and re.search(r"持续|已停|带入|已开|延|还在|跨|发生|仍|已经|开始的|就停", text):
        filters.append("start_min < :left")
        evidence.append(carried[0])
        lo, hi = LO, HI
    elif (exact or inverse) and (inverse or re.search(r"恰|刚好|正好|等于|正是|正为|零点|午夜|00:00整",text)):
        verb, phrase = (exact[1], exact[2]) if exact else (inverse[2], inverse[1])
        field = "start_min" if verb in ("开始", "起始") else "end_min"
        params["at"] = parse_point(phrase)
        filters.append(field+" = :at")
        evidence.append((exact or inverse)[0])
        lo, hi = LO, HI
    else:
        lo, hi, phrase = window(question)
        if phrase:
            evidence.append(phrase)
        started = re.search(r"新(?:增|开|发|启)|起始于|(?:本周|周内|当天|本日|期间|[日天])(?:才|刚)?发起|(?:按|看|查|以|根据|统计|算|计).{0,3}(?:开始|起始|起点)|(?:周内|这周|本周|间|[日天]|时段|当天|周末|周[一二三四五六])(?:才|新|刚|内|之内|期间|哪些线|哪些产线)?开始(?:的|发生|过)|起点落|开始.{0,6}(?:落在|位于|在本周|算入)|开始于", text)
        if started and not re.search(r"按(?:照)?(?:发生|开始)(?:时间|时刻)?(?:先后|升序|降序|排|顺序|从早|由早)", started[0]+text[started.end():started.end()+4]):
            filters.extend(["start_min >= :left", "start_min < :right"])
            evidence.append(started[0])
        ended = re.search(r"(?:这周|本周|周内|[日天]|时段|当天|周末|周[一二三四五六])(?:才|内|之内|期间)?(?:结束|复机|恢复)(?:的|了|有)|(?:结束|恢复|复机)(?:时间|时刻)?(?:落在|发生在|在本周|位于)",text)
        if ended and not opened:
            filters.extend(["end_min > :left", "end_min < :right"])
            evidence.append(ended[0])
    if opened and not spans and not carried:
        filters.append("end_min IS NULL")
        evidence.append(opened[0])
    elif closed and not crossing:
        filters.append("end_min IS NOT NULL")
        evidence.append(closed[0])
    if not LO <= lo < hi <= HI:
        raise ValueError("请确认周内的统计起止时刻。")
    params.update(left=lo, right=hi)
    return params, filters, evidence


def check_select(sql):
    """Reject side effects and access outside the single scoped relation."""
    if len(sql.encode()) > 7000 or not re.match(r"(?i)^\s*SELECT\b", sql):
        raise ValueError("expected SELECT")
    statements = sqlglot.parse(sql, read="sqlite")
    if len(statements)!=1 or type(statements[0]) is not exp.Select:
        raise ValueError("one SELECT required")
    tree = statements[0]
    tables = list(tree.find_all(exp.Table))
    if not tables or any(t.name.lower()!="events" or len(t.parts)!=1 for t in tables):
        raise ValueError("only events is visible")
    if any(isinstance(n, (exp.With, exp.Join, exp.Into, exp.Placeholder, exp.Parameter))
           or (isinstance(n, exp.Star) and not isinstance(n.parent, exp.Count)) for n in tree.walk()):
        raise ValueError("unsupported query shape")
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    if any(c.name.lower() not in COLS | aliases for c in tree.find_all(exp.Column)):
        raise ValueError("unexpected column")
    return tree


def small_plan(question, filters):
    """Closed forms for set difference, boundary details and unambiguous counts.

    Identifiers come only from constants. Unknown shapes go to the model.
    This decision cannot inspect the reply, the data or the answer key.
    """
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    causes = [c for c in CAUSES if c in text]
    if (len(causes) > 1 or re.search(r"(?<![a-zA-Z])[A-D](?![a-zA-Z])|至少|超过\d|少于|大于|高于|"
                                   r"不超|不低|达到|不少|最长|最短|最多|最少|平均|比例|占比|扣除|降序|"
                                   r"分钟以上|小时以上|分钟以下|小时以下|不含|排除|除了|不计|去掉", text)):
        return None
    lines = r"(?:产线|线名|哪[些几]条?线)"
    if causes and re.search(r"(?:没有|未曾|从未|无|未)(?:发生过?|出现过?|进行过?|因)?"+causes[0], text):
        if re.search(lines, text) and not re.search(r"几次|多少|分钟|次数|总数|几条|产线数|时长|几种",text):
            return "SELECT DISTINCT line FROM events WHERE line NOT IN (SELECT line FROM events WHERE cause='"+causes[0]+"') ORDER BY line"
        return None
    source = " FROM events" + (" WHERE cause='"+causes[0]+"'" if causes else "")
    # A number of affected lines and a sum, with no grouping.
    line_count = re.search(r"(?:不同|去重)?产线(?:数|有几条)|多少条(?:产)?线|几条(?:产)?线", text)
    total = re.search(r"(?:累计|合计|总共|总).{0,8}(?:分钟|时长)", text)
    if line_count and total and not re.search(r"(?<!依)次|分组|各|每|按|分别|原因数",text):
        items = ["COUNT(DISTINCT line)", "COALESCE(SUM(minutes),0)"]
        if line_count.start() > total.start():
            items.reverse()
        return "SELECT "+", ".join(items)+source
    if not filters or re.search(r"时长超过|单次超过|大于等于|之间|合并|合计|累计|总时长|总分钟|总产线分钟|小时以上|Unix|时间戳",text,re.I):
        return None
    count = re.search(r"次数|多少次|几次|多少条记录|几条记录|事件数", text)
    if count and not re.search(r"分钟|时长|几条线|几种|产线数|去重",text):
        if re.search(r"每条线|各线|各产线|按(?:照)?(?:产线|线名)|列出产线",text) and "原因" not in text:
            return "SELECT line, COUNT(*)"+source+" GROUP BY line ORDER BY line"
        if re.search(r"按原因|每种原因|各原因",text) and not re.search(lines,text):
            return "SELECT cause, COUNT(*)"+source+" GROUP BY cause ORDER BY cause"
        if not re.search(r"各|分组|分别|哪些|线名|按线|按产线|按原因|每",text):
            return "SELECT COUNT(*)"+source
    if not count and re.search(r"去重|不重复|哪些",text) and not re.search(r"时长|分钟|多少|几条|几种|明细|起止",text):
        if re.search(lines,text) and "原因" not in text:
            return "SELECT DISTINCT line"+source+" ORDER BY line"
        if "原因" in text and not re.search(lines,text):
            return "SELECT DISTINCT cause"+source+" ORDER BY cause"
    if count or not re.search(r"逐条|每次|事件|明细|未填|无结束|未结束|没填|为空",text):
        return None
    tail = re.split(r"返回|给出|只列|列出|输出|依次给", text)[-1]
    tail = re.split(r"[,。?]按|按线名|按产线|按开始|按时间|按原因", tail)[0]
    names = re.findall(r"产线(?!分钟)|线名|原因|分钟|时长", tail)
    fields = [dict(产线="line",线名="line",原因="cause",分钟="minutes",时长="minutes")[x] for x in names]
    if len(fields) != len(set(fields)) or "minutes" not in fields or len(fields) < 2:
        return None
    order = re.findall(r"(?:按|再按|依|以)(线名|产线|原因|开始|发生|时间)", text)
    keys = [dict(线名="line",产线="line",原因="cause",开始="start_min",发生="start_min",时间="start_min")[x] for x in order]
    if keys:
        return "SELECT "+", ".join(fields)+source+" ORDER BY "+", ".join(keys)
    return None


def reconcile(tree, question, filters):
    """Keep the model's projection. The program exclusively owns time and event-state selection."""
    changes = []
    for select in tree.find_all(exp.Select):
        where = select.args.get("where")
        if not where:
            continue
        predicates = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
        keep = []
        for predicate in predicates:
            columns = {c.name.lower() for c in predicate.find_all(exp.Column)}
            if columns & {"start_min","end_min"} or any(
                    t in predicate.sql().upper() for t in ("STRFTIME(", "CURRENT_DATE", "UNIXEPOCH(")):
                if columns & {"cause","line","minutes"}:
                    raise ValueError("mixed filters cannot be safely separated")
                changes.append(dict(rule="scope_already_applied",removed=predicate.sql(dialect="sqlite")))
            else:
                keep.append(predicate)
        if len(keep) != len(predicates):
            select.set("where", exp.Where(this=exp.and_(*keep)) if keep else None)

    # A scalar count or sum over a single explicitly constrained group needs
    # one result even when the input relation is empty.
    group = tree.args.get("group")
    where = tree.args.get("where")
    if group and where and not tree.args.get("having"):
        fixed = {x.left.name.lower() for x in where.find_all(exp.EQ)
                 if isinstance(x.left, exp.Column) and isinstance(x.right, exp.Literal)}
        if (not where.find(exp.Or) and all(isinstance(g,exp.Column) and g.name.lower() in fixed
                                          for g in group.expressions)
                and all(item.find(exp.AggFunc) for item in tree.expressions)):
            changes.append(dict(rule="single_fixed_group", removed=group.sql()))
            tree.set("group",None)
    if not tree.args.get("group") and re.search(r"没有.{0,5}(?:0|零)|无则|无记录|没有记录",question):
        for node in list(tree.find_all(exp.Sum)):
            if node.find_ancestor(exp.Coalesce) is None:
                changes.append(dict(rule="explicit_empty_sum_zero", before=node.sql()))
                node.replace(exp.Coalesce(this=node.copy(),expressions=[exp.Literal.number(0)]))
    return tree.sql(dialect="sqlite"), changes


def execute(db, sql, params):
    deadline = time.monotonic() + db.timeout_ms/1000
    steps = 0

    def stop():
        nonlocal steps
        steps += 100
        return int(steps >= db.max_steps or time.monotonic() >= deadline)

    db._db.set_progress_handler(stop,100)
    try:
        db.executions += 1
        with closing(db._db.execute(sql,params)) as cur:
            rows = [list(row) for row in cur.fetchmany(db.max_rows+1)]
            if len(rows)>db.max_rows or time.monotonic() >= deadline:
                raise ValueError("row or time budget exceeded")
            return dict(action="query", width=len(cur.description), columns=[d[0] for d in cur.description],
                        rows=rows, sql=sql, params=params)
    finally:
        db._db.set_progress_handler(None,0)


def answer(db, question, reply):
    """Replay the local response with the original text, never a case ID or a label."""
    routed = gate(question)
    if routed:
        return routed
    if reply["stop"] != "eos":
        return dict(action="blocked",error="truncated")
    try:
        params, filters, evidence = scope(question)
    except ValueError as exc:
        return dict(action="clarify", message=str(exc))
    plan = small_plan(question, filters)
    raw = plan or reply["raw"].strip()
    action = classify(raw)
    if action in ("clarify","refuse"):
        return dict(action=action,message=raw)
    try:
        tree = check_select(raw)
        sql, changes = reconcile(tree, question, filters)
        check_select(sql)
        where = " AND ".join(["start_min < :right","(end_min IS NULL OR end_min > :left)", *filters])
        cte = ("WITH events AS (SELECT line, cause, start_min, end_min, "
               "MIN(active_to,:right) - MAX(active_from,:left) AS minutes FROM weekly WHERE "+where+") ")
        result = execute(db, cte+sql, params)
        result.update(evidence=evidence,changes=changes, planner="fixed" if plan else "model")
        return result
    except (sqlite3.Error,ValueError,RecursionError,OverflowError,sqlglot.errors.SqlglotError) as exc:
        return dict(action="blocked",error=str(exc),message="未得到可核验的查询结果。")


def infer(snapshot, question):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    import torch
    if snapshot.name != REV or not torch.cuda.is_available():
        raise ValueError("a local pinned snapshot and CUDA are required")
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True,padding_side="left")
    prompt = tokenizer.apply_chat_template(
        [{"role":"system","content":SYSTEM},{"role":"user","content":question}],
        tokenize=False,add_generation_prompt=True)
    x = tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
    model = AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,device_map={"":0},
                                                dtype=torch.bfloat16,attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos,int) else set(eos)
    config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=320,eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id)
    with torch.inference_mode():
        y = model.generate(**x,generation_config=config,use_model_defaults=False)
    ids = y[0,x.input_ids.shape[1]:].tolist()
    n = next((i for i,t in enumerate(ids) if t in stops),len(ids))
    return dict(raw=tokenizer.decode(ids[:n],skip_special_tokens=False,clean_up_tokenization_spaces=False),
                stop="eos" if n<len(ids) else "length")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot",type=Path)
    cli.add_argument("question")
    args = cli.parse_args()
    if not 1 <= len(args.question.strip()) <= 500:
        cli.error("expected 1 to 500 characters")
    events = Path(__file__).resolve().parent/"data/dev_events.json"
    reply = infer(args.snapshot,args.question) if gate(args.question) is None else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        payload = answer(db,args.question,reply)
        print(json.dumps(dict(model=reply,result=payload,executions=db.executions),ensure_ascii=False,indent=2))
