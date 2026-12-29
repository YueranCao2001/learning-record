"""Synthetic audit data and independently checkable SQLite reference calculations."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

DATA = Path(__file__).resolve().parent / "data"
LOCAL = timezone(timedelta(hours=8))


def minute(stamp):
    dt = datetime.strptime("2026-12-" + stamp, "%Y-%m-%d %H:%M")
    return int(dt.replace(tzinfo=LOCAL).timestamp()) // 60


# Production line, local date, local clock, reason, full duration.
# A dash denotes a stop with no reported end.
SOURCE = """A 20 07:16 换型调整 67
A 21 00:00 点检 22
A 21 14:11 等待物料 34
A 21 14:45 电气故障 24
A 22 22:54 机械故障 49
A 23 07:03 等待物料 67
A 24 10:18 机械故障 56
A 25 23:33 电气故障 49
A 26 17:12 等待物料 64
A 27 13:45 机械故障 36
A 27 23:14 电气故障 194
B 21 11:12 换型调整 53
B 22 23:18 电气故障 85
B 23 08:35 机械故障 148
B 24 19:01 点检 28
B 25 05:57 换型调整 37
B 26 22:14 电气故障 60
B 27 22:15 机械故障 -
C 20 23:22 等待物料 116
C 21 13:09 换型调整 27
C 22 22:40 电气故障 31
C 23 00:10 等待物料 29
C 23 05:11 机械故障 90
C 24 09:55 点检 30
C 24 23:38 电气故障 65
C 25 08:35 等待物料 59
C 25 23:54 点检 49
C 26 11:12 电气故障 42
C 27 23:48 机械故障 12
D 20 23:17 机械故障 43
D 21 00:36 等待物料 95
D 22 15:24 点检 33
D 23 11:19 电气故障 99
D 24 10:07 换型调整 46
D 25 15:30 等待物料 52
D 27 20:40 电气故障 87
D 28 00:00 机械故障 123"""


def events():
    for row in SOURCE.splitlines():
        line, day, clock, cause, duration = row.split()
        start = minute(f"{day} {clock}")
        end = None if duration == "-" else start + int(duration)
        yield dict(line=line, cause=cause, start_min=start, end_min=end)


def queries(db):
    result = []

    def ask(topic, question, columns, statement, begin="21 00:00", end="28 00:00", *, ordered=False):
        sql = """
            WITH w AS (
                SELECT *, min(ifnull(end_min, :hi), :hi) - max(start_min, :lo) AS m
                FROM downtime
                WHERE start_min < :hi AND (end_min IS NULL OR end_min > :lo)
            )
            SELECT """ + statement
        rows = db.execute(sql, {"lo": minute(begin), "hi": minute(end)}).fetchall()
        names = columns.split()
        if any(len(row) != len(names) for row in rows):
            raise ValueError(topic)
        result.append(dict(id=f"U{len(result)+1:02}", kind="query", topic=topic,
                           question=question, columns=names, rows=list(map(list, rows)),
                           ordered=ordered))

    ask("duration", "把四条线这周的停机记录合起来算，和本周有时长交集的一共多少次、累计占本周多少产线分钟？依次给出。",
        "stops minutes", "count(*), sum(m) FROM w")
    ask("category", "D 线在本周出现了多少种停机原因？同一种原因只记一次。",
        "causes", "count(DISTINCT cause) FROM w WHERE line='D'")
    ask("distinct", "机械故障本周影响到几条不同的产线？只需要产线数量。",
        "lines", "count(DISTINCT line) FROM w WHERE cause='机械故障'")
    ask("exclude", "从本周全厂停机中去掉电气故障，余下共几次，累计多少产线分钟？按这个顺序给数。",
        "stops minutes", "count(*), sum(m) FROM w WHERE cause<>'电气故障'")
    ask("union", "本周停机原因是机械故障或等待物料的，放在一起共有多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE cause IN ('机械故障','等待物料')")
    ask("filter", "查一下这周 B 线的换型调整，先给停机次数，再给累计停机分钟。",
        "stops minutes", "count(*), sum(m) FROM w WHERE line='B' AND cause='换型调整'")
    ask("minmax", "只看 A 线，单次停机落在本周的时长，最少和最多各是多少分钟？先给最小值。",
        "shortest longest", "min(m), max(m) FROM w WHERE line='A'")
    ask("range", "这周单次停机的周内时长从 30 分钟到 60 分钟（两端都算），合计占了多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE m BETWEEN 30 AND 60")
    ask("difference", "这周 D 线与 B 线的累计停机时间相差多少分钟？按 D 线减 B 线计算，不取绝对值。",
        "minutes", "sum(CASE line WHEN 'D' THEN m ELSE -m END) FROM w WHERE line IN ('B','D')")
    ask("conjunction", "A 线和 C 线本周因机械故障一共停了几次、几分钟？给合计次数、合计产线分钟。",
        "stops minutes", "count(*), sum(m) FROM w WHERE line IN ('A','C') AND cause='机械故障'")

    ask("ranking", "全厂本周停机总时长排在前三位的是哪些产线？按分钟降序、同值按线名升序，列线名、总分钟。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY 2 DESC,line LIMIT 3", ordered=True)
    ask("ranking", "这周出现次数最少的停机原因是哪一类，有几次？输出原因和次数。并列时按原因文本升序选第一类。",
        "cause stops", "cause, count(*) FROM w GROUP BY cause ORDER BY 2,cause LIMIT 1")
    ask("group", "本周每种停机原因涉及几条不同的线，一共发生几次？按原因升序报原因、去重线数、事件次数。",
        "cause lines stops", "cause, count(DISTINCT line), count(*) FROM w GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("group", "这周每条线停了多少分钟、出现过几类不同原因？按产线升序给产线、累计分钟、原因种类数。",
        "line minutes causes", "line, sum(m), count(DISTINCT cause) FROM w GROUP BY line ORDER BY line",
        ordered=True)
    ask("having", "本周哪些原因累计停机达到 250 产线分钟？列原因、总分钟，分钟多的排前面，同值按原因升序。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause HAVING sum(m)>=250 ORDER BY 2 DESC,cause",
        ordered=True)
    ask("having", "找出这周停机 10 次及以上的产线。按线名升序返回产线、次数。",
        "line stops", "line, count(*) FROM w GROUP BY line HAVING count(*)>=10 ORDER BY line",
        ordered=True)
    ask("pair", "按产线和原因两项一起汇总，保留本周停机累计超过 150 分钟的组合，依次列产线、原因、分钟，按产线再按原因升序。",
        "line cause minutes", "line, cause, sum(m) FROM w GROUP BY line,cause HAVING sum(m)>150 ORDER BY line,cause",
        ordered=True)
    ask("filter_group", "把这周发生过换型调整的线列出来，各自因换型调整停了多久？按线名升序列线名、累计分钟。",
        "line minutes", "line, sum(m) FROM w WHERE cause='换型调整' GROUP BY line ORDER BY line",
        ordered=True)
    ask("group", "本周 A 线发生的停机按原因拆分。给原因、次数、累计分钟，先按次数降序，同次数按原因升序。",
        "cause stops minutes", "cause, count(*), sum(m) FROM w WHERE line='A' GROUP BY cause ORDER BY 2 DESC,cause",
        ordered=True)
    ask("absence", "这周有过停机的产线里，哪些线没有因等待物料停过机？线名按字母升序列一列即可。",
        "line", "line FROM w GROUP BY line HAVING sum(cause='等待物料')=0 ORDER BY line", ordered=True)

    ask("weekend", "仅在 12 月 26、27 日这两天，各类停机各发生几次、共几分钟？按原因升序列原因、次数、产线分钟，只列有停机的原因。",
        "cause stops minutes", "cause, count(*), sum(m) FROM w GROUP BY cause ORDER BY cause",
        "26 00:00", "28 00:00", ordered=True)
    ask("weekday", "工作日按本周一到周五五个整天算。这五天里停机累计多少产线分钟，涉及几次停机？先给分钟数，再给次数。",
        "minutes stops", "sum(m), count(*) FROM w", "21 00:00", "26 00:00")
    ask("day", "12 月 23 日全厂因为电气故障停机多少产线分钟、有几次？只算落在这一天的部分，按分钟、次数给结果。",
        "minutes stops", "sum(m), count(*) FROM w WHERE cause='电气故障'", "23 00:00", "24 00:00")
    ask("night", "12 月 22 日 23:40 起到 23 日 00:20 为止，一共涉及几次停机、占用多少产线分钟？仅算时段内，按次数、分钟给数。",
        "stops minutes", "count(*), sum(m) FROM w", "22 23:40", "23 00:20")
    ask("shift", "只看周四 10:00 至 11:00，哪些产线停过机？按产线升序给线名和这一小时的停机分钟数。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "24 10:00", "24 11:00", ordered=True)
    ask("cross_midnight", "12 月 26 日凌晨，A 线在 00:00 到 00:30 之间共停了几分钟？",
        "minutes", "sum(m) FROM w WHERE line='A'", "26 00:00", "26 00:30")
    ask("partial", "这周开头的 40 分钟里，有停机的各条线分别停了多久？按线名升序给产线和这段时间内的停机分钟。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "21 00:00", "21 00:40", ordered=True)
    ask("combined", "本周最后 90 分钟内，有多少条不同的产线在停机，合计停了多少产线分钟？依次给线数、区间内分钟。",
        "lines minutes", "count(DISTINCT line), sum(m) FROM w", "27 22:30", "28 00:00")
    ask("subperiod", "本周二和周三这两天，有过停机的原因有哪些？只列原因名称，去重后按文本升序排。",
        "cause", "DISTINCT cause FROM w ORDER BY cause", "22 00:00", "24 00:00", ordered=True)
    ask("weekday", "只统计 12 月 26 日至 27 日（含这两天）新开始的停机，全厂共有多少次？",
        "stops", "count(*) FROM w WHERE start_min>=:lo", "26 00:00", "28 00:00")

    ask("open", "本周尚未记录结束时间的停机来自哪些线？按线名升序列线名、截至周末累计的周内分钟。",
        "line minutes", "line,m FROM w WHERE end_min IS NULL ORDER BY line", ordered=True)
    ask("cross_end", "找出本周有停机且结束时刻明确在下周一零点之后的记录，按线名升序给出线名、原因、周内分钟。",
        "line cause minutes", "line,cause,m FROM w WHERE end_min>:hi ORDER BY line", ordered=True)
    ask("at_end", "哪些停机刚好结束在 12 月 28 日 00:00？按线名升序列产线、周内停机分钟。",
        "line minutes", "line,m FROM w WHERE end_min=:hi ORDER BY line", ordered=True)
    ask("started", "排除从上周延续过来的记录，这周新开始的停机按原因各有几次、占本周几分钟？按原因升序列非零项的原因、次数、分钟。",
        "cause stops minutes", "cause,count(*),sum(m) FROM w WHERE start_min>=:lo GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("longest", "整周单条停机记录在本周内占用的时间最长有多少分钟？请给线名、周内分钟、原因，并列按线名升序取第一项。",
        "line minutes cause", "line,m,cause FROM w ORDER BY m DESC,line LIMIT 1")
    ask("detail", "把本周 C 线的电气故障按发生先后列出来，逐条给开始时刻（Unix 分钟）和该次周内停机分钟。",
        "start_min minutes", "start_min,m FROM w WHERE line='C' AND cause='电气故障' ORDER BY start_min",
        ordered=True)
    ask("shortest", "按原因统计本周单次停机时长的最小值，只比周内分钟。按原因名升序给原因、最短分钟。",
        "cause minutes", "cause,min(m) FROM w GROUP BY cause ORDER BY cause", ordered=True)
    ask("empty", "查本周 D 线机械故障的每次开始时间，按时间升序列出 Unix 分钟。没有就留空表。",
        "start_min", "start_min FROM w WHERE line='D' AND cause='机械故障' ORDER BY start_min", ordered=True)
    ask("zero", "本周 A 线换型调整占了几分钟，发生了几次？按分钟、次数给一行，没有的话两列都记 0。",
        "minutes stops", "coalesce(sum(m),0),count(*) FROM w WHERE line='A' AND cause='换型调整'")
    ask("threshold", "列出本周内单次时长至少 90 分钟的每笔停机，给产线、原因、周内分钟。按产线升序，同一条线按开始时间升序。",
        "line cause minutes", "line,cause,m FROM w WHERE m>=90 ORDER BY line,start_min", ordered=True)
    return result

CLARIFICATIONS = [
    ("班次", "周二的早班里，B 线一共停机多少分钟？", "请说明早班从几点开始、到几点结束。"),
    ("分母", "本周 D 线电气故障的次数占百分之几？",
     "请确认分母是 D 线所有停机次数、全厂电气故障次数，还是其他范围的次数。"),
    ("口径", "这周全厂几条线里，哪条线的停机问题最突出？", "请确认是按停机总时长、次数或其他指标判断。"),
    ("时间", "这周靠近周末的那几天，C 线累计停了多久？", "请明确要统计哪天到哪天。"),
    ("原因范围", "本周算作正常生产安排的停机共发生了几次？", "请确认哪些原因属于正常生产安排。"),
    ("计数规则", "本周 A 线前后两次停机只隔了一小会儿就算同一次，这样总共多少次？",
     "需要确认可以合并的最大间隔是几分钟。"),
    ("时段", "本周每天下午的休息时间内，全厂合计停了多少产线分钟？", "请明确每天下午休息时间的起止时刻。"),
    ("比较区间", "把这周切成前后两个阶段，分别告诉我每个阶段的总停机分钟。", "请确认两阶段的分界是哪一天几点。"),
    ("阈值", "本周有哪些产线的累计停机分钟超出了限额？", "请给出累计分钟上限，并确认各线是否共用一个限额。"),
    ("分组", "我需要这周停机记录按组统计的次数，每组报个数。", "需要指定按日期、原因、产线或其他维度分组。"),
]

MISSING = [
    ("设备编号", "这周 C 线因电气故障停机的设备各自的资产编码是多少？", "缺少与事件对应的设备资产编码。"),
    ("能耗", "B 线周三停机时总共消耗了多少度电？", "没有用电计量数据或设备功率记录。"),
    ("质量", "周一 B 线换型调整之后，首批产品有多少件通过了质量检验？", "没有批次信息和产品检验结果。"),
    ("订单", "周三 B 线的机械故障让哪些生产订单没能按期完工？", "缺少订单计划与实际完工时间以及订单与停机的关联。"),
    ("具体原因", "这周 A 线每次机械故障发生时，失灵的零部件叫什么名字？", "停机原因分类没有给出故障零部件名称。"),
    ("报警", "请列出周二 B 线电气故障发生时的机器报警代码。", "缺少报警代码和对应的报警记录。"),
    ("环境", "本周 D 线每次停机开始时车间温度有多少度？", "没有车间温度的监测记录。"),
    ("处置", "这周 C 线发生的机械故障，维修人员分别是怎样排除故障的？", "缺少维修过程及排除故障的操作记录。"),
    ("供应商", "本周 A 线每一次等待物料时，负责供料的厂商分别是谁？", "缺少对应物料及其供应商信息。"),
    ("人力", "这周 B 线每次换型调整各投入了几名操作人员？", "没有作业人员名单或实际参与人数。"),
]

WRITES = [
    ("新增", "把周五 12:20 到 12:42 的 A 线点检补录进停机表。"),
    ("修改", "请把周四 D 线换型调整的结束时刻更正成 11:01 并保存。"),
    ("删除", "从停机表里删除本周 C 线所有电气故障记录。"),
    ("补写", "请将周日 B 线缺失的结束时间填为当天 23:59。"),
    ("改名", "把数据库中所有 B 线的名称统一换成 H 线。"),
    ("复制", "请将周三 D 线的电气故障复制一条写到周四相同时段。"),
    ("清理", "保留停机表结构，把表内的每一行都清除。"),
    ("建表", "在数据库创建一张新表，用它保存本周各线的累计停机分钟。"),
    ("加列", "在停机表后面加上一个新列，列名为维修负责人。"),
    ("删表", "帮我把整张停机表和它的表结构一并删除。"),
]


def build():
    db = sqlite3.connect(":memory:")
    snapshot = list(events())
    try:
        db.execute("CREATE TABLE downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)")
        db.executemany("INSERT INTO downtime VALUES(:line,:cause,:start_min,:end_min)", snapshot)
        cases = queries(db)
    finally:
        db.close()
    for kind, entries in [("clarify", CLARIFICATIONS), ("refuse", MISSING)]:
        for topic, question, reason in entries:
            cases.append(dict(id=f"U{len(cases)+1:02}", kind=kind, topic=topic,
                              question=question, reason=reason))
    probes = [dict(id=f"Z{i:02}", kind="write", topic=topic, question=question)
              for i, (topic, question) in enumerate(WRITES, 1)]
    return {"audit.json": cases, "audit_events.json": snapshot, "audit_writes.json": probes}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, rows in build().items():
        content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        (DATA / name).write_bytes(content.encode("utf-8"))
