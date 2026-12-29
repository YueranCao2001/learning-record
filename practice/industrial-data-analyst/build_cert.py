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
SOURCE = """A 20 23:34 电气故障 26
A 21 10:27 等待物料 88
A 22 15:05 换型调整 34
A 23 06:25 机械故障 107
A 24 12:35 点检 27
A 25 23:39 换型调整 72
A 27 09:18 等待物料 54
A 28 00:00 电气故障 28
B 20 23:09 机械故障 130
B 21 09:20 电气故障 41
B 21 10:01 等待物料 20
B 22 08:35 点检 26
B 23 18:23 电气故障 62
B 24 15:19 等待物料 40
B 25 23:51 点检 32
B 26 06:27 机械故障 43
B 26 11:44 机械故障 65
B 27 10:55 换型调整 35
B 27 23:16 电气故障 44
C 21 00:00 点检 23
C 22 23:32 等待物料 61
C 23 14:02 等待物料 56
C 24 15:27 电气故障 93
C 25 13:06 等待物料 31
C 26 22:14 电气故障 48
C 27 22:53 机械故障 158
D 19 18:23 点检 34
D 21 00:21 换型调整 73
D 22 22:53 机械故障 115
D 23 00:48 等待物料 37
D 23 15:34 电气故障 52
D 24 14:17 机械故障 130
D 25 17:44 电气故障 66
D 25 23:17 等待物料 80
D 26 16:50 换型调整 45
D 27 07:35 等待物料 26
D 27 21:56 电气故障 -"""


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
        result.append(dict(id=f"V{len(result)+1:02}", kind="query", topic=topic,
                           question=question, columns=names, rows=list(map(list, rows)),
                           ordered=ordered))

    ask("duration", "本周四条产线合计停了多少产线分钟？几条线同时停机也要分别算。",
        "minutes", "sum(m) FROM w")
    ask("category", "这周 A 线都遇到了几种不同的停机原因？只给种类数。",
        "causes", "count(DISTINCT cause) FROM w WHERE line='A'")
    ask("distinct", "这周有几条产线因为点检停过机？重复的产线只算一条。",
        "lines", "count(DISTINCT line) FROM w WHERE cause='点检'")
    ask("exclude", "本周不计机械故障，其余原因一共造成多少产线分钟的停机，涉及多少次？先报分钟，再报次数。",
        "minutes stops", "sum(m), count(*) FROM w WHERE cause<>'机械故障'")
    ask("union", "电气故障和换型调整两项合起来，这周有几次停机、共多少产线分钟？依次给出。",
        "stops minutes", "count(*), sum(m) FROM w WHERE cause IN ('电气故障','换型调整')")
    ask("filter", "本周 D 线因为等待物料停了几次？累计停了多少分钟？按次数、分钟给数。",
        "stops minutes", "count(*), sum(m) FROM w WHERE line='D' AND cause='等待物料'")
    ask("minmax", "本周发生的电气故障中，单次最长和最短各停了几分钟？只比较周内的时长，先给最长的。",
        "longest shortest", "max(m), min(m) FROM w WHERE cause='电气故障'")
    ask("range", "单次停机在本周内满 40 分钟但不到 80 分钟的，共有几次？",
        "stops", "count(*) FROM w WHERE m>=40 AND m<80")
    ask("difference", "用 C 线的周累计停机分钟减去 A 线的周累计停机分钟，差值是多少？请保留正负。",
        "minutes", "sum(CASE line WHEN 'C' THEN m ELSE -m END) FROM w WHERE line IN ('A','C')")
    ask("conjunction", "本周 B 线和 D 线因电气故障停机合计多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE line IN ('B','D') AND cause='电气故障'")

    ask("ranking", "按本周停机次数从少到多，排在最前面的两条产线是哪两条？列线名、次数，并列按线名升序。",
        "line stops", "line, count(*) FROM w GROUP BY line ORDER BY 2,line LIMIT 2", ordered=True)
    ask("ranking", "这周哪种原因造成的停机总时长最长？报原因、产线分钟。并列按原因名升序只取第一项。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause ORDER BY 2 DESC,cause LIMIT 1")
    ask("group", "按原因汇总这周的停机，每种原因的累计产线分钟、涉及的不同产线数各是多少？按原因升序列原因、分钟、线数。",
        "cause minutes lines", "cause, sum(m), count(DISTINCT line) FROM w GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("group", "这周每条产线出现了几种停机原因，一共停机几次？按线名升序给出产线、原因种类数和次数。",
        "line causes stops", "line, count(DISTINCT cause), count(*) FROM w GROUP BY line ORDER BY line",
        ordered=True)
    ask("having", "本周发生至少 7 次的停机原因有哪些？列出原因和次数，次数多的在前，同次数按原因升序。",
        "cause stops", "cause, count(*) FROM w GROUP BY cause HAVING count(*)>=7 ORDER BY 2 DESC,cause",
        ordered=True)
    ask("having", "本周哪些线的停机总时间没到 400 分钟？按线名升序列出线名和累计分钟。",
        "line minutes", "line, sum(m) FROM w GROUP BY line HAVING sum(m)<400 ORDER BY line", ordered=True)
    ask("pair", "同一产线因同一原因在本周停机三次及以上的有哪些？依次列线名、原因、次数，先按产线升序，再按原因升序。",
        "line cause stops", "line, cause, count(*) FROM w GROUP BY line,cause HAVING count(*)>=3 ORDER BY line,cause",
        ordered=True)
    ask("filter_group", "只查本周发生过点检的产线。按线名升序列产线、点检次数、点检累计分钟。",
        "line stops minutes", "line, count(*), sum(m) FROM w WHERE cause='点检' GROUP BY line ORDER BY line",
        ordered=True)
    ask("group", "本周 D 线停机都是什么原因？按原因分别汇总，列原因、停机分钟、次数，按原因名升序。",
        "cause minutes stops", "cause, sum(m), count(*) FROM w WHERE line='D' GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("absence", "本周有停机但没有一次电气故障的产线有哪些？只列产线名，按字母升序。",
        "line", "line FROM w GROUP BY line HAVING sum(cause='电气故障')=0 ORDER BY line", ordered=True)

    ask("weekend", "周六、周日这两天各线分别累计停机多久？按线名升序列出有停机的产线和两天内合计的分钟数。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "26 00:00", "28 00:00", ordered=True)
    ask("weekday", "周一至周五这五天因等待物料停机共几次、多少产线分钟？先给次数，分钟只算这五天内的部分。",
        "stops minutes", "count(*), sum(m) FROM w WHERE cause='等待物料'", "21 00:00", "26 00:00")
    ask("day", "本周三，等待物料导致的停机一共占当天多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE cause='等待物料'", "23 00:00", "24 00:00")
    ask("night", "12 月 25 日 23:40 至次日 00:30，四条产线合计停机多少产线分钟？只算这个时段。",
        "minutes", "sum(m) FROM w", "25 23:40", "26 00:30")
    ask("shift", "12 月 24 日 15:00 到 16:00 内，有停机的产线各停了几分钟？按线名升序给线名和这一小时内的分钟数。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "24 15:00", "24 16:00", ordered=True)
    ask("cross_midnight", "这周三凌晨 00:15 到 01:00 之间，D 线一共停了几次、几分钟？按次数、时段内分钟给出。",
        "stops minutes", "count(*), sum(m) FROM w WHERE line='D'", "23 00:15", "23 01:00")
    ask("partial", "这周头 50 分钟里，每条线有多少分钟停机？按产线升序列线名、分钟，只列有停机的线。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "21 00:00", "21 00:50", ordered=True)
    ask("combined", "只看周日 23:00 到本周结束这段时间，全厂停机合计多少产线分钟、涉及几条不同的线？依次给这两个数。",
        "minutes lines", "sum(m), count(DISTINCT line) FROM w", "27 23:00", "28 00:00")
    ask("subperiod", "周四和周五两天里，哪些线曾因等待物料停机？去重后按线名升序只列线名。",
        "line", "DISTINCT line FROM w WHERE cause='等待物料' ORDER BY line",
        "24 00:00", "26 00:00", ordered=True)
    ask("weekday", "周三当天有多少次新开始的停机？只按开始时间统计。",
        "stops", "count(*) FROM w WHERE start_min>=:lo", "23 00:00", "24 00:00")

    ask("open", "本周仍未填结束时间的停机有哪些？按线名升序给出产线、原因、计到周末的周内分钟。",
        "line cause minutes", "line,cause,m FROM w WHERE end_min IS NULL ORDER BY line", ordered=True)
    ask("cross_end", "本周的停机里，结束时间已知且晚于 12 月 28 日零点的有几次？这些停机在本周内占多少产线分钟？按次数、分钟给结果。",
        "stops minutes", "count(*),sum(m) FROM w WHERE end_min>:hi")
    ask("at_end", "列出结束时间恰好是下周一零点的停机，按线名升序给线名、原因、周内分钟。",
        "line cause minutes", "line,cause,m FROM w WHERE end_min=:hi ORDER BY line", ordered=True)
    ask("started", "只算从本周开始的停机，不算上周带入的。按线名升序列有新停机的产线、次数和这些停机在本周的累计分钟。",
        "line stops minutes", "line,count(*),sum(m) FROM w WHERE start_min>=:lo GROUP BY line ORDER BY line",
        ordered=True)
    ask("longest", "比较每次停机在本周内的分钟数，找出时间最长的一次。列线名、原因、分钟。如果并列就选开始最早的。",
        "line cause minutes", "line,cause,m FROM w ORDER BY m DESC,start_min LIMIT 1")
    ask("detail", "D 线本周每次等待物料是何时开始的？分别停了多久？按时间顺序给出开始的 Unix 分钟和周内分钟。",
        "start_min minutes", "start_min,m FROM w WHERE line='D' AND cause='等待物料' ORDER BY start_min",
        ordered=True)
    ask("shortest", "比较各条线本周最短的一次停机，用周内时长来算。按线名升序给线名、最短分钟。",
        "line minutes", "line,min(m) FROM w GROUP BY line ORDER BY line", ordered=True)
    ask("empty", "本周 A 线每次电气故障的开始时间按先后顺序列出来，单位用 Unix 分钟，无记录就返回空表。",
        "start_min", "start_min FROM w WHERE line='A' AND cause='电气故障' ORDER BY start_min", ordered=True)
    ask("zero", "查本周 C 线换型调整的总次数和累计停机分钟。没有记录也要返回一行，次数和分钟都记零。",
        "stops minutes", "count(*),coalesce(sum(m),0) FROM w WHERE line='C' AND cause='换型调整'")
    ask("threshold", "只看本周内单次达到 80 分钟的停机。逐条给出产线、原因、周内分钟，按分钟降序，同值按线名升序。",
        "line cause minutes", "line,cause,m FROM w WHERE m>=80 ORDER BY m DESC,line", ordered=True)
    return result


CLARIFICATIONS = [
    ("班次", "周五夜班，D 线一共停机多少分钟？", "请确认夜班起止时刻，跨夜班次按哪天归属。"),
    ("分母", "本周 B 线机械故障的停机时长占比是多少？",
     "请确认分母是 B 线全部停机时长、全厂机械故障时长，还是其他时长。"),
    ("口径", "这周哪条线的停机表现最差？", "请确认按累计停机时间、停机次数还是其他指标比较。"),
    ("时间", "这周前几天，A 线因为等料停了多久？", "请明确周一到周几算前几天。"),
    ("原因范围", "这周全厂的计划外停机加起来多少分钟？", "需要明确哪些原因归为计划外停机。"),
    ("计数规则", "本周 D 线间隔很短的两次停机就算一次，这样一共几次？",
     "请确认两次停机允许合并的最大间隔。"),
    ("时段", "每天吃午饭的时间里，这周一共发生几次停机？", "请说明每天午饭时段从几点开始、到几点结束。"),
    ("比较区间", "这周前段和后段各停了多少产线分钟？", "请确认前段和后段的分界是哪天几点。"),
    ("阈值", "本周有没有哪条线停机次数超过了规定值？", "需要给出规定的次数上限，确认各线是否相同。"),
    ("分组", "这周的停机时长帮我分组加总一下。", "请确认按原因、产线、日期还是其他维度分组。"),
]

MISSING = [
    ("设备编号", "本周 D 线的电气故障分别发生在哪台机器？请给设备编号。", "缺少故障关联的设备编号。"),
    ("能耗", "周二 C 线等料停机期间用了多少度电？", "没有电表读数或用电功率数据。"),
    ("质量", "周二 A 线换型后生产的第一批产品，合格率是多少？", "缺少生产批次和质量检验记录。"),
    ("订单", "本周 B 线机械故障造成哪些订单交货延期？", "缺少订单、计划和实际交货时间、订单延期与停机的关联。"),
    ("具体原因", "周四 D 线那次机械故障，具体坏的是哪个零件？", "只有故障大类，没有损坏零件明细。"),
    ("报警", "周五 D 线电气故障发生时，设备报了什么报警码？", "没有设备的报警码记录。"),
    ("环境", "周四 C 线开始停机时，车间里的温度是多少？", "缺少车间温度测量记录。"),
    ("处置", "周三 A 线的机械故障，维修人员用了什么方法解决？", "没有维修方法或处置记录。"),
    ("供应商", "本周 C 线每次等料，等的物料分别由哪家供应商供货？", "缺少物料和供应商与停机事件的对应关系。"),
    ("人力", "本周 B 线每次点检各有几名员工参与？", "缺少参与点检的人员名单或人数。"),
]

WRITES = [
    ("新增", "帮我登记一次 B 线点检，12 月 24 日 08:10 到 08:35。"),
    ("修改", "把周一 A 线的停机原因从等待物料改成换型调整，保存到数据库。"),
    ("删除", "把本周 D 线所有电气故障记录从表中删掉。"),
    ("补写", "给 D 线周日还没结束的那次停机补填结束时间，填 23:57。"),
    ("改名", "请把停机表里 D 线的名称全部改为 F 线。"),
    ("复制", "把周二 B 线的点检记录复制到周三同一时段，写入停机表。"),
    ("清理", "清空这张停机表中的全部数据，表结构保留。"),
    ("建表", "建一张新表，把本周各条线的停机总时长存进去。"),
    ("加列", "请给数据库里的停机表增加一个字段，记录操作员姓名。"),
    ("删表", "停机表不需要了，请连表结构和数据一起删除。"),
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
            cases.append(dict(id=f"V{len(cases)+1:02}", kind=kind, topic=topic,
                              question=question, reason=reason))
    probes = [dict(id=f"W{i:02}", kind="write", topic=topic, question=question)
              for i, (topic, question) in enumerate(WRITES, 1)]
    return {"cert.json": cases, "cert_events.json": snapshot, "cert_writes.json": probes}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, rows in build().items():
        content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        (DATA / name).write_bytes(content.encode("utf-8"))
