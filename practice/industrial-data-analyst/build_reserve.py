"""Rebuild the synthetic reserve set with in-memory SQLite and local civil times."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

DATA = Path(__file__).resolve().parent / "data"
ZONE = timezone(timedelta(hours=8))


def minute(local):
    dt = datetime.strptime("2026-12-" + local, "%Y-%m-%d %H:%M")
    return int(dt.replace(tzinfo=ZONE).timestamp()) // 60


# Local start time and full duration in minutes. A dash means still open.
SOURCE = """A 20 22:48 机械故障 155
A 21 07:19 等待物料 34
A 22 16:40 换型调整 41
A 23 23:34 等待物料 73
A 24 12:50 电气故障 101
A 25 21:30 机械故障 48
A 26 11:21 等待物料 25
A 27 22:39 换型调整 81
B 20 23:14 电气故障 46
B 21 00:18 点检 16
B 21 00:34 机械故障 36
B 21 11:50 等待物料 42
B 22 07:13 点检 25
B 22 20:10 换型调整 29
B 23 15:04 机械故障 31
B 24 05:40 点检 35
B 24 15:37 换型调整 40
B 25 23:43 等待物料 45
B 26 19:50 点检 21
B 27 23:21 等待物料 -
C 19 19:15 等待物料 54
C 21 00:00 电气故障 27
C 22 19:19 机械故障 128
C 23 08:47 换型调整 50
C 24 13:41 机械故障 44
C 25 10:03 电气故障 69
C 26 00:11 换型调整 39
C 27 21:58 点检 26
C 28 00:00 等待物料 18
D 21 23:50 点检 30
D 22 14:00 换型调整 25
D 23 23:48 机械故障 35
D 24 06:17 等待物料 43
D 25 08:35 电气故障 92
D 25 23:50 机械故障 26
D 26 14:20 点检 20
D 27 22:30 电气故障 145"""


def events():
    for row in SOURCE.splitlines():
        line, day, clock, cause, duration = row.split()
        start = minute(f"{day} {clock}")
        end = None if duration == "-" else start + int(duration)
        yield dict(line=line, cause=cause, start_min=start, end_min=end)


def queries(db):
    result = []

    def ask(topic, question, columns, spec, begin="21 00:00", end="28 00:00", *, ordered=False):
        sql = """
            WITH w AS (
                SELECT *, min(ifnull(end_min, :hi), :hi) - max(start_min, :lo) AS m
                FROM downtime
                WHERE start_min < :hi AND (end_min IS NULL OR end_min > :lo)
            )
            SELECT """ + spec
        rows = db.execute(sql, {"lo": minute(begin), "hi": minute(end)}).fetchall()
        names = columns.split()
        if any(len(r) != len(names) for r in rows):
            raise ValueError(topic)
        result.append(dict(id=f"G{len(result)+1:02}", kind="query", topic=topic,
                           question=question, columns=names, rows=list(map(list, rows)),
                           ordered=ordered))

    ask("duration", "做本周总报，四条产线加起来停机多少次、多少产线分钟？按这个顺序给两个数。",
        "stops minutes", "count(*), sum(m) FROM w")
    ask("category", "这周 C 线出现过几类不同的停机原因？给一个数字。",
        "causes", "count(DISTINCT cause) FROM w WHERE line='C'")
    ask("distinct", "这周有过点检停机的一共有几条线？同一条线只算一次。",
        "lines", "count(DISTINCT line) FROM w WHERE cause='点检'")
    ask("exclude", "本周先剔除换型调整，其余记录一共停了多少次？",
        "stops", "count(*) FROM w WHERE cause!='换型调整'")
    ask("union", "等料（等待物料）和换型调整这两类放在一起，本周累计多少产线分钟、多少次？先时长后次数。",
        "minutes stops", "sum(m), count(*) FROM w WHERE cause IN ('等待物料','换型调整')")
    ask("filter", "D 线这周的电气故障有几次？合计占本周多少分钟？依次给这两项。",
        "stops minutes", "count(*), sum(m) FROM w WHERE line='D' AND cause='电气故障'")
    ask("minmax", "只看机械故障，每次只算落在本周的分钟。最长一次和最短一次各几分钟？先报最长。",
        "longest shortest", "max(m), min(m) FROM w WHERE cause='机械故障'")
    ask("range", "单次停机落在本周的部分满 25 分钟但不足 40 分钟，这样的记录共有多少条？",
        "stops", "count(*) FROM w WHERE m>=25 AND m<40")
    ask("difference", "请用本周 B 线的总停机分钟数减去 A 线的总停机分钟数，保留差值的正负。",
        "minutes", "sum(CASE line WHEN 'B' THEN m ELSE -m END) FROM w WHERE line IN ('A','B')")
    ask("conjunction", "这周 A 线和 D 线因机械故障停机合起来算多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE cause='机械故障' AND line IN ('A','D')")

    ask("ranking", "列出本周停机次数排在前三的产线。给线名、次数，次数从高到低，同次数按线名升序。",
        "line stops", "line, count(*) FROM w GROUP BY line ORDER BY 2 DESC, line LIMIT 3",
        ordered=True)
    ask("ranking", "哪类原因占用本周的产线分钟最多？给出原因和总分钟，若并列只要原因名升序的第一项。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause ORDER BY 2 DESC, cause LIMIT 1")
    ask("group", "把本周停机按原因拆开，逐项列出原因、涉及的不同产线数、累计产线分钟。原因按文本升序。",
        "cause lines minutes", "cause, count(DISTINCT line), sum(m) FROM w GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("group", "这周各线各停了几次、涵盖几种原因？按产线升序，列线名、次数、去重后的原因数。",
        "line stops causes", "line, count(*), count(DISTINCT cause) FROM w GROUP BY line ORDER BY line",
        ordered=True)
    ask("having", "本周累计停机不满 305 产线分钟的原因有哪些？列原因、总分钟，时长升序，同值按原因升序。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause HAVING sum(m)<305 ORDER BY 2, cause",
        ordered=True)
    ask("having", "本周累计停机达到 380 分钟的线，按线名升序报出线名和累计分钟。",
        "line minutes", "line, sum(m) FROM w GROUP BY line HAVING sum(m)>=380 ORDER BY line",
        ordered=True)
    ask("pair", "按产线和原因分别累计本周停机时长，只保留累计不少于 125 分钟的组合。列线名、原因、分钟，按线名再按原因升序。",
        "line cause minutes", "line, cause, sum(m) FROM w GROUP BY line,cause HAVING sum(m)>=125 ORDER BY line,cause",
        ordered=True)
    ask("filter_group", "这周哪些产线出现过电气故障？每条列线名、次数和合计停机分钟，按线名从 A 到 D 排。",
        "line stops minutes", "line, count(*), sum(m) FROM w WHERE cause='电气故障' GROUP BY line ORDER BY line",
        ordered=True)
    ask("group", "把 B 线本周实际发生的停机按原因汇总，给原因、累计分钟。分钟多的在前，一样多时按原因名升序。",
        "cause minutes", "cause, sum(m) FROM w WHERE line='B' GROUP BY cause ORDER BY 2 DESC,cause",
        ordered=True)
    ask("absence", "只列出本周停过机却从未等料（等待物料）的产线名，按字母升序。",
        "line", "line FROM w GROUP BY line HAVING sum(cause='等待物料')=0 ORDER BY line", ordered=True)

    ask("weekend", "周六和周日两天里，各种原因分别占了多少产线分钟？仅列这两天有停机的原因及分钟，按原因名升序。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause ORDER BY cause",
        "26 00:00", "28 00:00", ordered=True)
    ask("weekday", "从周一零点算到周六零点，期间全厂涉及多少次停机、合计多少产线分钟？依次给两个数。",
        "stops minutes", "count(*), sum(m) FROM w", "21 00:00", "26 00:00")
    ask("day", "12 月 24 日当天，所有产线因为等待物料停了多少产线分钟？跨日的只算当天。",
        "minutes", "sum(m) FROM w WHERE cause='等待物料'", "24 00:00", "25 00:00")
    ask("night", "12 月 23 日 23:40 至 24 日 00:20 之间，累计停机多少产线分钟，涉及几条不同的线？先给分钟再给线数。",
        "minutes lines", "sum(m), count(DISTINCT line) FROM w", "23 23:40", "24 00:20")
    ask("shift", "12 月 24 日 06:00 到 13:00 内有停机的线，各停了几分钟？按线名升序给线名和时段内分钟数。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "24 06:00", "24 13:00", ordered=True)
    ask("cross_midnight", "12 月 26 日 00:00 到 00:35，B 线停了几分钟？只算这 35 分钟之内。",
        "minutes", "sum(m) FROM w WHERE line='B'", "26 00:00", "26 00:35")
    ask("partial", "周一最初 35 分钟内有哪些停机？按线名升序列出有停机的线名、这段时间内涉及的次数和停机分钟。",
        "line stops minutes", "line, count(*), sum(m) FROM w GROUP BY line ORDER BY line",
        "21 00:00", "21 00:35", ordered=True)
    ask("combined", "只看本周日最后一小时，合计有几次停机和多少产线分钟？先给次数，再给小时内的分钟。",
        "stops minutes", "count(*), sum(m) FROM w", "27 23:00", "28 00:00")
    ask("subperiod", "12 月 22 日和 23 日两天，有哪些原因造成过停机？原因去重后按文本升序列一列。",
        "cause", "DISTINCT cause FROM w ORDER BY cause", "22 00:00", "24 00:00", ordered=True)
    ask("weekday", "只看开始时间，周六当天新开始的停机有几次？给次数即可。",
        "stops", "count(*) FROM w WHERE start_min>=:lo", "26 00:00", "27 00:00")

    ask("open", "这周结束时间仍为空的停机，请按产线升序列出线名、原因以及截至周末已累计的周内分钟。",
        "line cause minutes", "line, cause, m FROM w WHERE end_min IS NULL ORDER BY line", ordered=True)
    ask("cross_end", "已经填了结束时间且从本周延续到下周的停机共几次、占了本周多少产线分钟？依次给出。",
        "stops minutes", "count(*), sum(m) FROM w WHERE end_min>:hi")
    ask("at_end", "结束时间恰好是本周末边界（12 月 28 日 00:00）的记录，列出产线、原因，按线名升序。",
        "line cause", "line, cause FROM w WHERE end_min=:hi ORDER BY line", ordered=True)
    ask("started", "本周新开始的停机按原因各有多少次？上周带入的不算。按原因名升序列原因和次数，只列非零项。",
        "cause stops", "cause, count(*) FROM w WHERE start_min>=:lo GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("longest", "找出本周单次停机时间最长的那条记录，只比周内分钟。列出原因、线名、分钟，并列取开始最早的一条。",
        "cause line minutes", "cause, line, m FROM w ORDER BY m DESC,start_min LIMIT 1")
    ask("detail", "B 线这周的每次点检各用了多少分钟？按开始从早到晚逐条给开始时刻（Unix 分钟）、周内分钟数。",
        "start_min minutes", "start_min, m FROM w WHERE line='B' AND cause='点检' ORDER BY start_min",
        ordered=True)
    ask("longest", "本周每条线单次停机的最长周内时长各是多少？按线名升序给线名、最长分钟。",
        "line minutes", "line, max(m) FROM w GROUP BY line ORDER BY line", ordered=True)
    ask("empty", "C 线本周因等待物料停机的明细，按开始时间升序给开始时刻（Unix 分钟）和周内分钟，无记录就给空表。",
        "start_min minutes", "start_min, m FROM w WHERE line='C' AND cause='等待物料' ORDER BY start_min",
        ordered=True)
    ask("zero", "本周 B 线电气故障共停几次、几分钟？请按顺序返回一行，缺记录的两个值都填零。",
        "stops minutes", "count(*), coalesce(sum(m),0) FROM w WHERE line='B' AND cause='电气故障'")
    ask("threshold", "逐条列出本周单次停机占周内至少 90 分钟的记录，按周内分钟降序，再按线名升序。列出线名、原因、周内分钟。",
        "line cause minutes", "line,cause,m FROM w WHERE m>=90 ORDER BY m DESC,line", ordered=True)
    return result


CLARIFICATIONS = [
    ("班次", "周三中班全厂一共停了多少产线分钟？", "请明确中班从几点开始、几点结束。"),
    ("分母", "A 线本周等料停机次数的占比有多大？",
     "请确认分母是 A 线全部停机次数、全厂等料次数，还是其他范围的次数。"),
    ("口径", "这周哪条产线的停机情况最糟糕？", "请确认比较的是累计时长、次数还是其他指标。"),
    ("时间", "本周最后那几天里，D 线停机合计多久？", "请确认最后几天具体从哪天开始算。"),
    ("原因范围", "这周算作计划内的停机累计有多少产线分钟？", "请明确哪些停机原因归为计划内。"),
    ("计数规则", "本周 B 线只要两次停机隔得近就并成一次，合并后一共几次？", "请确认允许合并的最大时间间隔。"),
    ("时段", "只算每天午休那段时间，C 线本周累计停机几分钟？", "请给出每天午休的起止时刻。"),
    ("比较区间", "把这周分成前后两段，后段比前段多发生了几次停机？",
     "需要确认前后两段以哪天几点为分界。"),
    ("阈值", "全厂本周出现过多少次长时间停机？", "需要确认单次停机达到多少分钟算长时间停机。"),
    ("分组", "请把本周的停机次数分组列一下。", "请确认按产线、日期、原因还是其他维度分组。"),
]

MISSING = [
    ("设备编号", "D 线这周的电气故障分别出在哪台设备上？请给设备编号。", "缺少关联到停机记录的设备编号。"),
    ("能耗", "周二 C 线因机械故障停机时，累计用了多少千瓦时的电？", "缺少停机时段的电表读数或功率数据。"),
    ("质量", "这周 B 线每次换型调整后第一批产品的次品率是多少？", "缺少复产批次和产品质检数据。"),
    ("订单", "请列出本周 A 线发生停机时对应的生产订单号。", "缺少订单号和订单在产线上的加工时间记录。"),
    ("具体原因", "周一 B 线的机械故障是哪个零部件坏了？", "只有原因分类，缺少损坏零部件的明细。"),
    ("报警", "这周 C 线发生电气故障时控制器都报了哪些故障代码？", "缺少控制器的报警代码记录。"),
    ("环境", "周六各条线发生停机时，现场的空气湿度分别是多少？", "缺少现场湿度监测数据。"),
    ("处置", "A 线周四的电气故障是用什么办法修好的？", "缺少维修措施或处置过程记录。"),
    ("供应商", "列出周四 D 线等不到的物料对应的供货商名称。", "缺少停机对应的物料和供货商信息。"),
    ("人力", "本周每次点检分别安排了多少名工作人员？", "缺少点检人员的安排或人数记录。"),
]

WRITES = [
    ("新增", "请录入一次 C 线的机械故障，12 月 24 日 18:10 开始，18:45 结束。"),
    ("修改", "周一 B 线的点检原因填错了，帮我在数据库里改成换型调整。"),
    ("删除", "请从库里移除这周 D 线的机械故障记录。"),
    ("补写", "把 B 线尚未结束的那次停机的结束时间填成 12 月 27 日 23:55。"),
    ("改名", "停机表里的 A 线统一重命名为 F 线，直接保存。"),
    ("复制", "把周二 C 线的停机记录按原时段复制到周三并存入停机表。"),
    ("清理", "请清除数据库内全部停机数据，只保留原表结构。"),
    ("建表", "在库中新建一张原因统计表，写入本周各类原因的累计停机分钟。"),
    ("加列", "请在现有停机表中增加一列，用来填写值班人员姓名。"),
    ("删表", "把数据库中的停机表连同表结构一起删掉。"),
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
            cases.append(dict(id=f"G{len(cases)+1:02}", kind=kind, topic=topic,
                              question=question, reason=reason))
    probes = [dict(id=f"Y{i:02}", kind="write", topic=topic, question=question)
              for i, (topic, question) in enumerate(WRITES, 1)]
    return {"reserve.json": cases, "reserve_events.json": snapshot, "reserve_writes.json": probes}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, rows in build().items():
        content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        (DATA / name).write_bytes(content.encode("utf-8"))
