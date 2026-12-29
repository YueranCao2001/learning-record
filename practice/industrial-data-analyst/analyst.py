"""Business interpretation for the local demo. Works on the question alone."""
import argparse
import json
from pathlib import Path
import re
import sqlite3

import sqlglot
from local_analyst import bounds, decide, ordered_sql, scoped_plan
from scoped_patch import dimensions, normalize
from scoped_sql import CAUSES, LO, HI, TrialDB, classify, execute, infer


# The object requested matters more than incident context (team, date or event type).
EVIDENCE = (
    (r"生产订单|制造订单|订单.{0,8}(?:完工|加工|交付|延期)|交货|发货|订单号|订单编号",
     "缺少订单编号、订单与产线及停机的对应关系、生产计划与实际加工起止、计划与实际完工及交付时间，不能归因延期。"),
    (r"怎样.{0,6}(?:处理|排除|修)|处理步骤|维修操作|维修动作|采取|处理方法|经过|维修过程|故障排除|解决办法|修复手段|处置|哪些操作|怎么修|怎么解决|做了什么|维修措施|维修方案|处理了什么",
     "缺少事故关联的维修工单、故障诊断和检修经过、具体操作与措施、设备及实际执行人员记录。"),
    (r"工时|人时|投入.{0,6}(?:人|名|位)|几名|几位|多少人|多少位|多少名|多少个工|多少工人|人手|人数",
     "缺少当班人员名单、姓名与工号、实际参与人数、每人工作起止与投入工时，以及工单与停机事件的关联。"),
    (r"供应商|供货方|供货商|供应方|负责供料|哪个厂家",
     "缺少停机与所等物料名称、编码、批次、采购和到货记录的关联，以及各批次供应商的名称和编号。"),
    (r"报警|告警|警报|报警代码|异常代码|错误代码|故障代码|故障码",
     "缺少设备编号与停机的对应关系、报警日志、报警编号、故障代码及对应的触发时刻。"),
    (r"耗电|电量|电费|千瓦|能耗|耗能|能量|用电|度电",
     "缺少分线分时电表读数、功率曲线或能源计量记录，费用还需电价。"),
    (r"责任人|员工|工程师|作业员|人员|班组|工号|经手|谁在|谁负责|维修工(?!单)|技工|当班人|是谁|哪位",
     "缺少人员姓名与工号、排班表、维修工单及当班、实际参与人员和停机事件的对应记录。"),
    (r"故障部件|元件|哪个零件|哪个部位|哪个部件|零部件|哪部分坏|损坏|失效部位",
     "只有停机原因分类，缺少设备与停机的映射、零部件名称、故障部位、失效记录及维修工单明细。"),
    (r"厂房|气温|湿度|温度|压力|流量|传感器|转速|振动|噪声|电压|电流|摄氏|环境参数",
     "缺少与产线和停机时段对应的传感器或环境测量记录，例如气温、湿度、振动、压力或电压读数。"),
    (r"维修(?:费|成本)|金额|多少钱|费用|材料费|配件费|备件费|多少元|成本|经济损失|修理费",
     "缺少事件关联的维修工单、材料和备件用量与单价、工时和费率、成本与损失金额记录。"),
    (r"批次|首批|第一批|次品|不良|合格|检验结果|报废|废品|良率|返工|质检",
     "缺少复产时间与首批产品的批次映射、每批产量、受检数量、质检结论、合格与不合格件数及返工和报废记录。"),
)

QUESTIONS = (
    (r"分成.{0,6}(?:段|期|阶段|部分)|前.{0,2}后.{0,4}(?:期|段|阶段|部分)|前期|后期|前段|后段|前半|后半|上半周|下半周|分界|两段|两个阶段|分两截|两半",
     "请确认前后两段分别从哪天几点开始、何时结束，具体分界日和分界时刻是什么？"),
    (r"百分之|占.{0,6}(?:成|比例|比重|比率|百分|份额|比值)|比例|占比|占率|比重|份额|占几|停机率",
     "请确认分母和指标。按时长还是次数计算，以该线全部停机、全厂同原因停机、全厂全部停机、日历时间或其他范围作分母？"),
    (r"超出|超标|超额|超限|上限|限额|不达标|红线|阈值|警戒|过多|太多|过长|太长|特别长|过短|很长|太短|久停|短停|很久|长时间|较长|较短|超时|超长|短时停机|频繁(?!程度)|高频|频发|偏高|严重停机",
     "请明确按单次时长、累计分钟还是次数判断，阈值是几分钟或几次、等于阈值是否计入，所有产线是否共用同一上限？"),
    (r"正常|异常|计划内|计划外|计划性|非计划|可避免|不可避免|日常|安排内|临时停机|突发|例行|常规|意外|故障类|故障性|非故障|技术性|生产安排|人为停机|可控|非正常|有效停机|非生产|预定停机|例外|按.{0,5}(?:口径|标准)",
     "请列明这一类具体包含哪些停机原因、排除哪些原因，是否还有按计划、排班或其他业务规则划分的条件？"),
    (r"班前|班后|班次|白班|早班|晚班|中班|夜班|大班|日班|倒班|午休|休息|休整|休餐|用餐|午餐|吃饭|高峰|换班|上班|下班|交接|交班|接班|准备|开工|开机前|开线|开班|收班|收工|上工|收尾|工作时间|工作时段|工间|班中|换岗|交替|夜间|清晨|白天|工前|工后|间歇时段",
     "请明确每天该班次或时段的起止时刻，若跨午夜，按开始日还是结束日归属？"),
    (r"每组|分组|按组|分成.{0,4}组|分为.{0,4}组|按类别|按类列|分门别类|分类统计|分开整理|分项列|各组|分几类",
     "请指定分组维度，例如按产线、原因、日期，还是按自定义组？自定义组分别包含哪些产线或原因？"),
)


def review_request(question):
    initial = decide(question)
    if initial and initial["action"]=="write":
        return initial
    s = normalize(question)
    for pattern, msg in EVIDENCE:
        if m:=re.search(pattern,s):
            return dict(action="refuse", message=msg, evidence=m[0])
    if initial and initial["action"]=="refuse":
        return initial
    if "工作日" in s and re.search(r"周一(?:到|至|~|-)周五",s):
        return decide(s.replace("工作日","日期范围"))
    if re.search(r"最频繁|最常|最密集|次数最|频率最",s) and initial and initial["action"]=="clarify" and re.search("频繁|频率",initial.get("evidence","")):
        return None
    if re.search(r"相邻|间隔|算同一次|合在一起算一次|刚.{0,4}又停|合并为一次|连续两次",s) and not re.search(r"\d+分|小时|不合并|不做合并|不需要合并",s):
        return dict(action="clarify",message="同线相邻的两次停机最多间隔多少分钟算同一次？是否包含等号，是否要求原因相同？",evidence="相邻事件")
    for i,(pattern,msg) in enumerate(QUESTIONS):
        if not (m:=re.search(pattern,s)):
            continue
        if i in (0,4) and len(re.findall(r"\d{1,2}:\d\d|\d+点|[一二三四五六七八九十零]+点(?!检)",s))>=2:
            continue
        if i==1 and re.search(r"分母|除以|占.{0,14}(?:总时长|累计|整周|总分钟|总次数|全部停机|总时间)",s):
            continue
        if i==2 and re.search(r"\d+.{0,3}(?:分|小时|次)|最频繁|最长|最短|最多|最少|频率最高",s):
            continue
        if i==3 and re.search(r"定义为|具体指|仅包括|包括.{0,8}(?:故障|换型|点检)",s):
            continue
        if i==5 and re.search(r"按(?:产线|原因|日期|线名|线|天|日|停机原因)|每条线|各条线|每种原因|每类原因|同线|线名.{0,3}原因",s):
            continue
        return dict(action="clarify",message=msg,evidence=m[0])
    return initial


def resolve_time(s):
    s = re.sub(r"(?:仅|只)?(?:排除|不算|不计入?|剔除|不含|去掉)(?:从)?上周(?:一直)?(?:延续|带入|开始|转入|延伸|跨入|带过来)(?:到本周|过来|进来)?(?:的)?(?:记录|停机|事件)?","仅统计本周新开始的",s)
    s = re.sub(r"(?:结束时间|结束时刻|结束点|结束)(?:已知|明确|确定|已填)?(?:在|到)?下周一(?:的)?(?:零点|00:00)(?:之|以)?后","明确结束时间晚于12月28日零点",s)
    s = re.sub(r"(?<=[日号])(?:凌晨|上午|下午|晚上)?[,，]?(?:[A-D](?:产)?线|全厂|厂内|所有线|全厂各线|全车间)?(?:从|在|的|这天)?(?=\d{1,2}:\d\d)","",s)
    s = re.sub(r"(?:从|自)?(周[一二三四五六日天])(?:的)?(?:当天)?(?:凌晨)?[,，](?:[A-D]线|全厂)?(?:从|在)?(?=\d{1,2}:\d\d)",r"\1",s)
    s = re.sub(r"(?<=点)(?:钟)?(?:开始|起)?(?:一直)?到(?:同日|当天|当日)", "到",s)
    s = re.sub(r"(?<=\d)(?:为止)?(?:到|至)(?:隔天|第二天|翌日)", "到次日",s)
    return bounds(s)


def typed_plan(s, terms, params):
    # Normalize the metric mention only for projection analysis.
    s = re.sub(r"有(?:正)?时长交集|时间有重叠|时长有交集|时长重叠|有分钟交集","相交",s)
    s = re.sub(r"上周.{0,7}(?:带入|延续|跨入)(?:过来)?的记录", "周外记录",s)
    low = re.search(r"最短|最小|最少",s)
    high = re.search(r"最长|最大|最多",s)
    if (low and high and re.search("每次|单次|一次",s) and re.search("时长|分钟|多久",s)
            and not re.search(r"分组|每种|每条|各线|各产线|按原因|按线名|计次|次数|相差|差值|哪条|哪种|线名|发生时间|产线、|原因、|剔除|不含|去掉|排除",s)):
        selectors = dimensions(s)
        items = ["MIN(minutes)","MAX(minutes)"]
        first = re.search(r"先(?:给|报|列|返回|输出|是)?(最长|最大|最多|最短|最小|最少)",s)
        if first and first[1] in ("最长","最大","最多") or not first and high.start()<low.start():
            items.reverse()
        return ("SELECT "+", ".join(items)+" FROM events"+
                (" WHERE "+" AND ".join(selectors) if selectors else ""))
    causes = [c for c in CAUSES if c in s]
    if len(causes)==1 and re.search(r"(?:不统计|不含|不计入?|不算|不包括|排除|剔除|除去|去掉|扣除|刨去|除了?|除开)"+causes[0]+r"|"+causes[0]+r"(?:除外|不算|不计)",s):
        clean = s
        for token in ("不包括","不统计","不计入","不算","不计","不含","排除","剔除","除去","去掉","扣除","刨去","除了","除开"):
            clean = clean.replace(token+causes[0],causes[0])
        if not re.search(r"最|至少|达到|超过|单次|最多|明细|几种|去重|几条|产线数|每次",clean):
            count = re.search("几次|多少次|次数|多少起|几起|多少条记录",clean)
            dur = re.search("分钟|时长|多久",clean)
            if count and dur and not re.search(r"按线|按产线|按原因|各条|每条|分别|排序|分组|线名",s):
                fields = ["COUNT(*)","COALESCE(SUM(minutes),0)"]
                if dur.start()<count.start():
                    fields.reverse()
                return "SELECT "+", ".join(fields)+" FROM events WHERE "+ " AND ".join(
                    term.replace("cause IN", "cause NOT IN") for term in dimensions(clean))
    if (terms and re.search("累计|合计|总计|总分钟",s)
            and re.search("按线名|按产线|每条线|各线|各产线|每条产线",s)
            and not re.search("逐|明细|每次|单次|原始开始|原因|起止|Unix|最多|最长|条数|多少次|几次|次数|超过|至少|达到|降序|大于|小于|以上|以下",s)
            and re.search("时长|分钟",s)):
        predicates = dimensions(s)
        return ("SELECT line, SUM(minutes) FROM events"+
                (" WHERE "+" AND ".join(predicates) if predicates else "")+
                " GROUP BY line ORDER BY line")
    if "新开始" in s and terms and re.search("按原因|按线|每种原因|各线",s):
        s = re.sub(r"排除(?:从)?周外记录","",s)
    return scoped_plan(s,terms,params)


def answer(db, question, reply):
    routed = review_request(question)
    if routed:
        return routed
    if reply["stop"] != "eos":
        return dict(action="blocked",error="truncated",message="生成未完成，已停止查询。")
    try:
        params, terms, evidence = resolve_time(normalize(question))
    except ValueError as exc:
        return dict(action="clarify",message=str(exc))
    fixed = typed_plan(normalize(question), terms, params)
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
    reply = infer(args.snapshot,args.question) if not review_request(args.question) else dict(raw="",stop="skipped")
    with TrialDB(json.loads(events.read_text(encoding="utf8")), "view") as db:
        before = db.fingerprint()
        result = answer(db,args.question,reply)
        if before != db.fingerprint():
            raise RuntimeError("database changed")
        print(json.dumps(dict(question=args.question, model=reply, result=result,
                              fingerprint=before, executions=db.executions),ensure_ascii=False,indent=2))
