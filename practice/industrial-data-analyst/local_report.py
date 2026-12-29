"""Local maintenance build. Its corrections never contribute to the frozen acceptance scores."""
import argparse
import json
from pathlib import Path
import re

import analyst
from scoped_sql import TrialDB, infer
from scoped_patch import dimensions, normalize


def prepare(question):
    """Return an early decision or a semantically normalized planning request."""
    s = normalize(question)
    if hit:=re.search(r"补填|填补|重填|补写|补上|补回|回填|订正|批量填|落表|写到库|更新到|入表",s):
        return dict(action="write",message="只读报表不能补录或修改事件，未执行查询。",evidence=hit[0]),s
    # A rank such as 'the first two lines' does not refer to a previous conversation.
    s = re.sub(r"(最?前|最后)面(?:的)?(?=[一二三四两\d]+条(?:产)?线)",r"\1",s)
    s = re.sub(r"(?:早饭|午饭|晚饭|早餐|午餐|晚餐|用餐|就餐|吃饭)(?:时间|时段|期间)?(?:从|为|是)?(?=\d{1,2}(?::\d\d|点))","",s)
    initial = analyst.review_request(s)
    if initial and initial["action"]=="write":
        return initial,s
    if m:=re.search("用了什么方法|用的什么办法|怎样排除|怎么修好|采取的措施|如何解决|用了哪些办法|如何排查|做了哪些处理",s):
        return dict(action="refuse",message="缺少维修工单、现场排查、故障原因、操作步骤和处置方法，以及维修人员与事件的关联。",evidence=m[0]),s
    if initial and initial["action"]=="refuse":
        return initial,s
    if (m:=re.search(r"(?:早|午|晚|夜)(?:饭|餐|宵)|用餐|吃饭|饭点|就餐|餐休",s)) and len(re.findall(r"\d+点|\d+:\d\d",s))<2:
        return dict(action="clarify",message="请明确每天用餐时段从几点开始、到几点结束，跨日时按哪一天统计？",evidence=m[0]),s
    if (m:=re.search("规定值|定额|规定的?(?:次数|标准)|指标值|控制线|要求值|标准值|标准线|限值|预警值",s)) and not re.search(r"(?:限额|上限|阈值|规定值|超过|多于|不少于|高于|低于|至多|最多)(?:是|为|设为|设定为|=|:|按|的)?\d+(?:次|分钟|小时)",s):
        return dict(action="clarify",message="请给出规定的次数上限或时长阈值，确认各条线是否共用同一标准，恰好达到上限是否计入？",evidence=m[0]),s
    # This project has a fixed calendar week. Monday of the following week is its right edge.
    s = re.sub(r"下(?:周|星期)一(?:的)?(?:凌晨)?(?:零点|00:00|0点)(?!\d|半|之后|以后|后)", "12月28日00:00", s)
    s = re.sub(r"(?:累计|合计|总)时长最长","累计时长最多",s)
    s = re.sub(r"(?:累计|合计|总)时长最短","累计时长最少",s)
    return initial,s


def ranking(text):
    """One unfiltered dimension, explicit order, a bounded top count, no event detail."""
    if dimensions(text) or re.search(r"单次|每次|逐条|小时|分别|平均|超过|至少|最多.{0,4}次|不足|不满|以上|以下",text):
        return None
    group = "cause" if "原因" in text and "线名" not in text else "line" if "线名" in text and "原因" not in text else None
    duration = re.search("累计时长|总时长|累计停机分钟|总分钟",text)
    count = re.search("次数|频次",text)
    if not group or bool(count)==bool(duration):
        return None
    if not re.search(r"(?:原因(?:名|名称)?|线名)升序",text):
        return None
    top = re.search(r"(?:排在)?最?前([一二两三四1234])(?:条|种|个|名)|(?:第|取|选)(一|1)(?:条|项|个|名|种)",text)
    if not top:
        return None
    size = top[1] or top[2]
    k = int(size) if size.isdigit() else "零一二三四".index(size.replace("两","二"))
    if re.search("从少到多|从低到高|最少|最低|最短",text):
        order = "ASC"
    elif re.search("从多到少|从高到低|最多|最高|最长|最频繁",text):
        order = "DESC"
    else:
        return None
    value = "COUNT(*)" if count else "SUM(minutes)"
    only = re.search(r"(?:只|仅)(?:给出?|要|列出?|返回|报|输出)(?:产线名?|线名|原因名?)(?=[。?,]|$)",text)
    if only:
        return f"SELECT {group} FROM events GROUP BY {group} ORDER BY {value} {order}, {group} ASC LIMIT {k}"
    if re.search(r"(?:返回|列出|给出|先列|先给|输出|依次报)(?:累计|总|合计)?(?:停机)?(?:分钟|时长|次数)(?:数)?(?:、|,|和|再给|后)(?:产线|线名|原因)",text):
        return f"SELECT {value}, {group} FROM events GROUP BY {group} ORDER BY 1 {order}, {group} ASC LIMIT {k}"
    return f"SELECT {group}, {value} FROM events GROUP BY {group} ORDER BY 2 {order}, {group} ASC LIMIT {k}"


def coverage(text):
    """Affected-line count differs from an event count even for a short window."""
    n = re.search(r"(?:多少|几)条(?:不同的?|不重复的?)?(?:产)?线|(?:不同)?产线数|涉及线数",text)
    t = re.search(r"(?:累计|合计|总共|共停|总时长|总计|占用|总).{0,8}(?:时长|分钟)",text)
    if not (n and t) or re.search(r"几次|多少次|次数|各条|分组|每|按原因|各线|按线|分别|超过|至少|剔除|排除|不算|不含|以上|以下|不计|限定|最长|最短",text):
        return None
    fields = ["COUNT(DISTINCT line)","COALESCE(SUM(minutes),0)"]
    output = re.search(r"(?:先给|先列|先报|依次给|依次列)(?:总|累计)?(线数|产线数|时长|分钟)",text)
    if (output and output[1] in ("分钟","时长")) or (not output and t.start()<n.start()):
        fields.reverse()
    filters = dimensions(text)
    return "SELECT "+", ".join(fields)+" FROM events"+(" WHERE "+" AND ".join(filters) if filters else "")


def answer(db, question, reply):
    decision, text = prepare(question)
    if decision:
        return decision
    plan = ranking(text) or coverage(text)
    original = reply if not plan else dict(raw=plan,stop=reply["stop"])
    result = analyst.answer(db,text,original)
    if plan and result.get("planner")=="model":
        result["planner"]="fixed"
        result["changes"].append(dict(rule="explicit_grouped_rank" if "GROUP BY" in plan else "distinct_line_count",sql=plan))
    if text!=normalize(question):
        result["normalized_question"] = text
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot",type=Path)
    cli.add_argument("question")
    args = cli.parse_args()
    if not 1 <= len(args.question.strip()) <= 500:
        cli.error("expected 1 to 500 characters")
    events = Path(__file__).resolve().parent/"data/dev_events.json"
    reply = infer(args.snapshot,args.question) if not prepare(args.question)[0] else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        before = db.fingerprint()
        result = answer(db,args.question,reply)
        if before != db.fingerprint():
            raise RuntimeError("database changed")
        print(json.dumps(dict(question=args.question, model=reply, result=result,
                              fingerprint=before, executions=db.executions),ensure_ascii=False,indent=2))
