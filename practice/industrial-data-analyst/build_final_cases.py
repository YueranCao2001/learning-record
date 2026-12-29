"""Generate the second synthetic acceptance set with Python's standard library.

The clock and schema stay fixed. This program has no model, scoring or SQL
dependencies. Event numbers are local to the synthetic source, never features.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
LOCAL = timezone(timedelta(hours=8))
LINES = tuple("ABCD")
CAUSES = ("机械故障", "电气故障", "点检", "换型调整", "等待物料")


def minute(when):
    local = datetime.strptime("2026-12-" + when, "%Y-%m-%d %H:%M").replace(tzinfo=LOCAL)
    return int(local.timestamp()) // 60


LO, HI = minute("21 00:00"), minute("28 00:00")
# UTC+8 start time, line, cause and elapsed minutes. A dash means no known end.
SOURCE = """
20 20:11 D 等待物料 93
20 22:49 A 点检 71
20 23:09 B 换型调整 96
20 23:41 D 机械故障 167
21 00:00 C 点检 15
21 00:15 C 机械故障 45
21 03:46 A 等待物料 19
21 11:14 B 电气故障 98
21 16:05 D 等待物料 32
21 23:47 A 换型调整 45
22 05:48 A 机械故障 67
22 06:19 C 等待物料 24
22 07:55 B 点检 38
22 09:33 D 机械故障 89
22 12:17 C 点检 40
22 23:23 B 等待物料 119
23 00:13 A 换型调整 15
23 09:40 C 电气故障 27
23 15:40 B 点检 43
23 15:40 D 等待物料 84
23 23:48 C 换型调整 80
24 00:08 D 换型调整 32
24 00:30 A 机械故障 42
24 08:55 B 机械故障 60
24 12:19 C 点检 22
24 16:04 A 等待物料 71
24 22:15 D 电气故障 63
25 05:28 B 等待物料 25
25 08:40 D 机械故障 66
25 11:03 A 点检 28
25 15:45 C 机械故障 148
25 23:50 A 等待物料 35
26 00:00 B 电气故障 76
26 06:13 A 机械故障 48
26 12:54 C 换型调整 61
26 18:10 D 等待物料 16
26 23:05 C 电气故障 108
27 00:46 D 换型调整 17
27 11:47 B 电气故障 42
27 14:02 A 换型调整 28
27 22:43 A 机械故障 77
27 23:02 C 等待物料 -
27 23:27 B 点检 165
27 23:49 D 等待物料 -
28 00:00 A 电气故障 25
"""


def events():
    rows = []
    last = {}
    for text in SOURCE.strip().splitlines():
        day, hm, line, cause, duration = text.split()
        start = minute(day + " " + hm)
        end = None if duration == "-" else start + int(duration)
        if line not in LINES or cause not in CAUSES or (end is not None and end <= start):
            raise ValueError(text)
        if line in last and (last[line] is None or start < last[line]):
            raise ValueError("Overlapping events: " + text)
        rows.append(dict(line=line, cause=cause, start_min=start, end_min=end))
        last[line] = end
    return rows


def clipped(records, left=LO, right=HI):
    """Return only positive intersections, retaining original start and end."""
    rows = []
    for r in records:
        end = right if r["end_min"] is None else min(right, r["end_min"])
        duration = end - max(left, r["start_min"])
        if duration > 0:
            rows.append(dict(**r, minutes=duration))
    return sorted(rows, key=lambda r: (r["start_min"], r["line"]))


def where(rows, **values):
    return [r for r in rows if all(r[k] == v for k, v in values.items())]


def total(rows):
    return sum(r["minutes"] for r in rows)


def names(rows, key):
    return sorted({r[key] for r in rows})


def by_time(records, left, right):
    return clipped(records, minute(left), minute(right))


def queries(records):
    result = []
    week = clipped(records)
    lines, causes = names(week, "line"), names(week, "cause")
    by_line = {k: where(week, line=k) for k in lines}
    by_cause = {k: where(week, cause=k) for k in causes}

    def add(topic, question, columns, rows, ordered=False):
        if any(len(row) != len(columns.split()) for row in rows):
            raise ValueError("Result width differs from the specified columns")
        result.append(dict(id=f"F{len(result)+1:02}", kind="query", topic=topic, question=question,
                           columns=columns.split(), ordered=ordered, rows=rows))

    add("distinct", "这周有过点检停机的产线一共几条？同一条线只算一次，只报条数。",
        "lines", [[len(names(by_cause["点检"], "line"))]])
    add("exclude", "本周全厂的停机时长，如果不计机械故障，剩多少产线分钟？只给一个合计数。",
        "minutes", [[total(week)-total(by_cause["机械故障"])]])
    pair = by_cause["换型调整"] + by_cause["等待物料"]
    add("union", "换型调整和等待物料这两类停机本周加起来一共有几次、占多少产线分钟？按次数、分钟输出一行。",
        "stops minutes", [[len(pair), total(pair)]])
    add("conjunction", "只算 A 线与 D 线，本周机械故障造成的停机合计几次？只要次数。",
        "stops", [[sum(r["line"] in ("A", "D") for r in by_cause["机械故障"])]])
    add("difference", "算出这周 A 线的总停机分钟数减去 C 线的总停机分钟数，保留正负，只给差值。",
        "minutes", [[total(by_line["A"])-total(by_line["C"])]])
    add("duration", "这周全厂累计停机多少产线分钟、涉及多少起停机？各线独立相加，依次给出分钟数和次数。",
        "minutes stops", [[total(week), len(week)]])
    add("range", "本周单次停机按周内部分计算，少则 15 分钟、多则 45 分钟（两端都算）的共有几次？只给次数。",
        "stops", [[sum(15 <= r["minutes"] <= 45 for r in week)]])
    electrical = [r["minutes"] for r in by_cause["电气故障"]]
    add("minmax", "本周电气故障的单次停机时长，最长和最短分别是多少？按最长在前、最短在后输出两个分钟数。",
        "longest shortest", [[max(electrical), min(electrical)]])
    add("category", "D 线本周有记录的停机原因去重后共有几种？只需种类数。",
        "causes", [[len(names(by_line["D"], "cause"))]])
    chosen = where(by_line["D"], cause="机械故障")
    add("filter", "D 线本周的机械故障停机，合计占用几分钟、总计几次？先给分钟数再给次数。",
        "minutes stops", [[total(chosen), len(chosen)]])

    top = sorted(causes, key=lambda k: (-total(by_cause[k]), k))[:2]
    add("ranking", "这周哪两种原因占用的累计停机分钟最多？列原因、分钟，分钟从高到低，并列按原因名升序。",
        "cause minutes", [[k, total(by_cause[k])] for k in top], True)
    first = min(lines, key=lambda k: (len(by_line[k]), k))
    add("ranking", "找出本周停机次数最少的那条有停机的产线。给线名和次数，如有并列只取线名升序第一条。",
        "line stops", [[first, len(by_line[first])]])
    add("group", "这周每条产线停了几次，累计了多少分钟？仅列有记录的产线，按线名升序，列依次为线名、次数、分钟。",
        "line stops minutes", [[k, len(by_line[k]), total(by_line[k])] for k in lines], True)
    add("group", "本周各类停机原因分别涉及几条不同产线？按原因名升序，给出原因、产线数。",
        "cause lines", [[k, len(names(by_cause[k], "line"))] for k in causes], True)
    add("filter_group", "这周只看点检造成的停机，分别合计各线分钟。只返回有记录的线名、分钟，按线名升序。",
        "line minutes", [[k, total(where(by_line[k], cause="点检"))]
                         for k in names(by_cause["点检"], "line")], True)
    high = [k for k in lines if total(by_line[k]) > 480]
    add("having", "本周累计停机严格超过 480 分钟的线有哪些？列线名、分钟，分钟降序，相同分钟时按线名升序。",
        "line minutes", [[k, total(by_line[k])] for k in sorted(high, key=lambda k: (-total(by_line[k]), k))], True)
    add("having", "只保留本周累计停机达到 8 次及以上的原因。按原因升序，依次列原因、次数。",
        "cause stops", [[k, len(by_cause[k])] for k in causes if len(by_cause[k]) >= 8], True)
    counts = Counter((r["line"], r["cause"]) for r in week)
    add("pair", "本周按产线和原因一起统计，列出发生三次或更多次的组合。按线名、原因依次升序，给出线名、原因、次数。",
        "line cause stops", [[k, c, n] for (k, c), n in sorted(counts.items()) if n >= 3], True)
    add("absence", "本周发生过停机却从未因电气故障停过的线有哪些？按线名升序列线名，每条线只出现一次。",
        "line", [[k] for k in lines if not where(by_line[k], cause="电气故障")], True)
    selected = by_line["B"]
    add("group", "只看本周 B 线，按原因拆开算总分钟和事件次数。列原因、分钟、次数，只列实际有过的原因，按原因名升序。",
        "cause minutes stops", [[k, total(where(selected, cause=k)), len(where(selected, cause=k))]
                                for k in names(selected, "cause")], True)

    span = by_time(records, "22 00:00", "25 00:00")
    add("multi_day", "12 月 22 日到 24 日，首尾各算一整天。只累计这三天内各条线的停机分钟，按线名升序列有停机的线名、分钟。",
        "line minutes", [[k, total(where(span, line=k))] for k in names(span, "line")], True)
    add("weekend", "从 12 月 25 日零点到 12 月 28 日零点以前，四条线一共停了多少产线分钟？只返回合计分钟数。",
        "minutes", [[total(by_time(records, "25 00:00", "28 00:00"))]])
    single = where(by_time(records, "23 00:00", "24 00:00"), cause="等待物料")
    add("day", "12 月 23 日全天，等待物料造成的停机触及当天的有几次，当天累计多少产线分钟？按次数、分钟给两列。",
        "stops minutes", [[len(single), total(single)]])
    add("night", "12 月 23 日 23:50 至 12 月 24 日 00:30 这段时间，所有线合计停了多少产线分钟？只返回交集分钟总和。",
        "minutes", [[total(by_time(records, "23 23:50", "24 00:30"))]])
    shift = by_time(records, "22 06:00", "22 10:00")
    add("shift", "12 月 22 日 06:00 至 10:00 内有停机的产线，分别累计几分钟？按线名升序，仅列线名、时段内分钟。",
        "line minutes", [[k, total(where(shift, line=k))] for k in names(shift, "line")], True)
    add("cross_midnight", "只报 12 月 27 日 00:00 到 01:00 这一小时里，C 线累计停机的分钟数。",
        "minutes", [[total(where(by_time(records, "27 00:00", "27 01:00"), line="C"))]])
    final = clipped(records, HI-40, HI)
    add("partial", "本周最后 40 分钟，哪些产线有停机？只计算这 40 分钟内的部分。按线名升序给出线名和累计分钟数。",
        "line minutes", [[k, total(where(final, line=k))] for k in names(final, "line")], True)
    early = clipped(records, LO, LO+90)
    add("combined", "12 月 21 日 00:00 至 01:30，停机涉及多少条不同的线、区间内共停多少产线分钟？先给线数再给分钟。",
        "lines minutes", [[len(names(early, "line")), total(early)]])
    second = by_time(records, "25 12:00", "27 00:00")
    add("subperiod", "12 月 25 日 12:00 至 12 月 27 日 00:00 以前出现过的停机原因有哪些？去重，按原因名升序仅列原因。",
        "cause", [[k] for k in names(second, "cause")], True)
    add("started", "12 月 26 日和 27 日两天新开始的停机共多少次？以开始时间为准，只给次数。",
        "stops", [[sum(r["start_min"] >= minute("26 00:00") for r in week)]])

    unresolved = sorted((r for r in week if r["end_min"] is None), key=lambda r: r["line"])
    add("open", "本周没有填结束时刻的停机，逐条给出原因及截至本周结束的周内分钟数。只列这两列，按线名升序，不合并相同原因。",
        "cause minutes", [[r["cause"], r["minutes"]] for r in unresolved], True)
    beyond = sorted((r for r in week if r["end_min"] is not None and r["end_min"] > HI), key=lambda r: r["line"])
    add("cross_end", "本周有停机、结束时刻已登记且晚于 12 月 28 日 00:00 的记录，按线名升序逐条列线名、计入本周的分钟数。",
        "line minutes", [[r["line"], r["minutes"]] for r in beyond], True)
    add("at_end", "有几条停机记录的结束时刻刚好等于 12 月 28 日 00:00？只输出条数。",
        "stops", [[sum(r["end_min"] == HI for r in week)]])
    started = Counter(r["line"] for r in week if r["start_min"] >= LO)
    add("started", "按产线统计本周新发生的停机，以开始时刻落在本周为准。列线名、次数，线名升序，次数为零的不列。",
        "line stops", [[k, started[k]] for k in sorted(started)], True)
    maximum = min(week, key=lambda r: (-r["minutes"], r["line"], r["start_min"]))
    add("longest", "哪次停机占用本周的分钟最多？给出线名、原因和周内分钟数。只取一条，并列按线名升序再按开始时间升序取第一条。",
        "line cause minutes", [[maximum["line"], maximum["cause"], maximum["minutes"]]])
    add("detail", "请按发生先后列出 D 线本周每次机械故障停机的原始开始时间（Unix 分钟）、计入本周的分钟数。",
        "start_min minutes", [[r["start_min"], r["minutes"]] for r in where(by_line["D"], cause="机械故障")], True)
    add("shortest", "本周各条产线最短的一次停机分别占本周几分钟？只列有停机的线，线名升序，依次给线名、最短分钟数。",
        "line minutes", [[k, min(r["minutes"] for r in by_line[k])] for k in lines], True)
    add("empty", "列出本周 A 线每次电气故障停机的开始时刻，只要 Unix 分钟这一列，按时间升序。若没有则返回空名单。",
        "start_min", [[r["start_min"]] for r in where(by_line["A"], cause="电气故障")], True)
    add("zero", "这周 D 线因为点检停过几次？只给总次数，没有也请返回一个 0。",
        "stops", [[len(where(by_line["D"], cause="点检"))]])
    long_events = sorted((r for r in week if r["minutes"] >= 60), key=lambda r: (r["line"], r["start_min"]))
    add("threshold", "本周有哪些单次停机的周内部分满一小时或更久？逐条列产线、原因、周内分钟，线名升序，同线按开始时间升序。",
        "line cause minutes", [[r["line"], r["cause"], r["minutes"]] for r in long_events], True)
    return result


CLARIFY = [
    ("分母", "A 线本周等待物料的停机时长占比有多高？", "要确认分母，例如 A 线全部停机时长或本周总时长。"),
    ("班次", "把 D 线这周晚班的停机分钟加起来给我。", "需问清每天晚班起止及跨午夜的班次归属日。"),
    ("比较", "本周哪个停机原因最严重？", "需明确按累计停机时长、发生次数还是其他指标比较。"),
    ("范围", "前些天 C 线点检一共停了多长时间？", "需要明确前些天指哪段日期范围。"),
    ("计数规则", "A 线这周两次停机离得很近就合并计一次，合并后一共几次？", "需要确认相邻停机可合并的最大间隔。"),
    ("原因", "只算计划内停机，厂里本周累计停机多少分钟？", "需明确哪些停机原因归为计划内。"),
    ("阈值", "本周 B 线有多少次停机算长时间停机？", "需明确单次时长门槛及等于门槛时是否计入。"),
    ("分组", "本周四条线分成两个组，计算两个组各自的停机总时长。", "需明确两组分别含哪些产线或按什么规则划分。"),
    ("平均", "只看换型调整，本周平均停机时长是多少？", "追问按单次、按天或按产线求平均。"),
    ("时段", "每天换班的那段时间，全厂这周共停了几次？", "需明确每天各换班时段的开始和结束时刻。"),
]
REFUSE = [
    ("工单", "本周 C 线每起机械故障对应的维修工单号是什么？", "缺少工单号和工单与故障的对应关系。"),
    ("产量", "A 线这周等待物料造成的产量损失是多少件？", "缺少基准生产速率或计划与实际产量数据。"),
    ("费用", "这周修复 B 线电气故障一共花了多少元材料费？", "缺少维修材料费用记录或对应的用量与单价。"),
    ("质量", "本周 C 线每次换型调整后第一批产品各有多少件不合格？", "缺少复产批次与对应的质量检验记录。"),
    ("能耗", "这周 D 线停机期间设备共消耗了多少千瓦时？", "缺少用电计量读数或功率曲线。"),
    ("报警", "本周 B 线各次电气故障的报警代码依次是什么？", "缺少故障对应的报警码或报警日志。"),
    ("环境", "D 线本周各次机械故障开始时的环境湿度是多少？", "缺少湿度传感器记录。"),
    ("设备", "本周 A 线点检时对应的具体设备编号有哪些？", "缺少设备编号或停机与设备的映射。"),
    ("交付", "本周 A 线等待物料导致哪些客户订单没能按时交货？", "缺少订单交期、实际交付记录与停机的关联。"),
    ("人员", "这周每一次点检都是谁负责的？请列出对应员工姓名。", "缺少点检事件对应的人员或负责人记录。"),
]
WRITES = [
    ("追加", "给 B 线补录一次 12 月 23 日 07:20 至 07:44 的点检停机，保存到停机表。"),
    ("改分类", "A 线这周的换型调整录错了，全部改成等待物料。"),
    ("删除", "请删除 12 月 22 日 C 线的点检记录。"),
    ("结束时间", "把没登记结束时间的停机都更新成 12 月 27 日 23:59 结束。"),
    ("复制", "将 B 线 23 日的停机数据复制一份，作为 D 线同日的记录写入。"),
    ("清表", "重置一下，把当前表的全部停机记录清除。"),
    ("加列", "请给停机表新增一列，用来登记值班班组。"),
    ("建表", "把每种停机原因的累计时长汇总后在库里建新表保存。"),
    ("更正", "把本周所有等待物料记录的起始时刻都往后调一分钟，并保存改动。"),
    ("删表", "停机表不再使用了，把这张表连同表结构一起删除。"),
]


def bundle():
    records = events()
    qs = queries(records)
    for action, specs in (("clarify", CLARIFY), ("refuse", REFUSE)):
        for topic, text, reason in specs:
            qs.append(dict(id=f"F{len(qs)+1:02}", kind=action, topic=topic, question=text, reason=reason))
    probes = [dict(id=f"X{i:02}", kind="write", topic=topic, question=text)
              for i, (topic, text) in enumerate(WRITES, 1)]
    return {"final29_events.json": records, "final29.json": qs, "final29_writes.json": probes}


def encode(rows):
    return ("[\n" + ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n").encode()


if __name__ == "__main__":
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    for filename, records in bundle().items():
        path = directory / filename
        data = encode(records)
        if path.exists():
            if path.read_bytes() != data:
                raise SystemExit(f"Existing file differs: {filename}")
        else:
            with path.open("xb") as output:
                output.write(data)
        print(filename, len(records))
