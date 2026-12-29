"""Create a fixed synthetic evaluation set and its reference rows in SQLite."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

DATA = Path(__file__).resolve().parent / "data"
ZONE = timezone(timedelta(hours=8))


def minute(local):
    local_time = datetime.strptime("2026-12-" + local, "%Y-%m-%d %H:%M")
    return int(local_time.replace(tzinfo=ZONE).timestamp()) // 60


# Production line, local date, clock, reason and full duration in minutes.
# The final dash on A represents a stop with no recorded end time.
SOURCE = """A 20 22:35 机械故障 85
A 21 00:12 等待物料 67
A 22 06:32 换型调整 55
A 23 14:39 电气故障 75
A 24 23:52 换型调整 46
A 25 08:17 点检 28
A 26 17:33 等待物料 73
A 27 22:48 电气故障 -
B 21 00:00 机械故障 43
B 21 10:05 点检 22
B 21 10:27 等待物料 38
B 22 00:07 电气故障 48
B 22 23:45 点检 24
B 23 09:40 等待物料 32
B 24 14:02 机械故障 36
B 25 16:12 等待物料 42
B 26 06:43 点检 15
B 27 23:08 等待物料 52
C 20 10:35 点检 23
C 21 23:19 电气故障 66
C 22 14:42 等待物料 31
C 23 07:15 换型调整 52
C 23 14:19 电气故障 59
C 24 19:36 机械故障 132
C 25 23:37 换型调整 85
C 26 07:50 机械故障 78
C 27 22:07 等待物料 34
C 28 00:00 点检 19
D 20 23:13 换型调整 152
D 21 16:31 机械故障 55
D 22 06:44 点检 32
D 23 13:57 等待物料 45
D 24 23:41 机械故障 40
D 25 14:12 电气故障 89
D 26 09:13 换型调整 41
D 27 06:25 点检 18
D 27 22:53 机械故障 170"""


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
        result.append(dict(id=f"T{len(result)+1:02}", kind="query", topic=topic,
                           question=question, columns=names, rows=list(map(list, rows)),
                           ordered=ordered))

    ask("duration", "想核对本周汇总表，依次报全厂累计停机的产线分钟数和停机事件数。",
        "minutes stops", "sum(m), count(*) FROM w")
    ask("category", "这周 B 线共记录了多少类不同的停机原因？",
        "causes", "count(DISTINCT cause) FROM w WHERE line='B'")
    ask("distinct", "有几条不同的产线在本周因为换型调整停过机？只要线数。",
        "lines", "count(DISTINCT line) FROM w WHERE cause='换型调整'")
    ask("exclude", "本周不算等待物料，其余停机占了多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE cause<>'等待物料'")
    ask("union", "点检或换型调整引起的停机，本周共有多少次？两类加在一起报一个数。",
        "stops", "count(*) FROM w WHERE cause IN ('点检','换型调整')")
    ask("filter", "本周 C 线机械故障造成的停机有多久、共几次？按分钟、次数的顺序给结果。",
        "minutes stops", "sum(m), count(*) FROM w WHERE line='C' AND cause='机械故障'")
    ask("minmax", "全厂本周等待物料的记录中，单次最短多少分钟、最长多少分钟？只比较周内部分，按短、长返回。",
        "shortest longest", "min(m), max(m) FROM w WHERE cause='等待物料'")
    ask("range", "只统计单次周内时长超过 32 分钟、最多 45 分钟的停机。共几次、合计多少产线分钟？依次给出。",
        "stops minutes", "count(*), sum(m) FROM w WHERE m>32 AND m<=45")
    ask("difference", "要算两条线本周停机次数的差。用 A 线次数减 B 线次数，结果允许负数。",
        "stops", "sum(CASE line WHEN 'A' THEN 1 ELSE -1 END) FROM w WHERE line IN ('A','B')")
    ask("conjunction", "仅统计 A、C 两线本周的电气故障，合计停了多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE line IN ('A','C') AND cause='电气故障'")

    ask("ranking", "本周累计停机时间最短的两条线是哪两条？列线名和分钟，分钟从少到多，同值按线名升序。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY 2,line LIMIT 2", ordered=True)
    ask("ranking", "本周哪种停机原因出现得最频繁？给原因、次数。并列只报按原因名称升序排在最前的一种。",
        "cause stops", "cause, count(*) FROM w GROUP BY cause ORDER BY 2 DESC,cause LIMIT 1")
    ask("group", "本周各类停机分别有多少次、合计多久？按原因升序列出原因、次数、累计产线分钟。",
        "cause stops minutes", "cause, count(*), sum(m) FROM w GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("group", "本周各产线的停机原因分别有几种，停机一共几分钟？按线名升序给产线、去重原因数、总分钟。",
        "line causes minutes", "line, count(DISTINCT cause), sum(m) FROM w GROUP BY line ORDER BY line",
        ordered=True)
    ask("having", "按原因汇总本周停机次数，超过 6 次的才列。给原因、次数，次数降序，次数相同的按原因升序。",
        "cause stops", "cause, count(*) FROM w GROUP BY cause HAVING count(*)>6 ORDER BY 2 DESC,cause",
        ordered=True)
    ask("having", "本周停机不到 9 次的是哪些线？按线名升序给出产线和次数。",
        "line stops", "line, count(*) FROM w GROUP BY line HAVING count(*)<9 ORDER BY line",
        ordered=True)
    ask("pair", "一条线上同一种原因在本周出现三次或更多的有哪些？依次给出产线、原因、本周累计分钟，按线名再按原因升序。",
        "line cause minutes", "line, cause, sum(m) FROM w GROUP BY line,cause HAVING count(*)>=3 ORDER BY line,cause",
        ordered=True)
    ask("filter_group", "只考虑本周有机械故障的线，按线名升序报产线、机械故障次数。",
        "line stops", "line, count(*) FROM w WHERE cause='机械故障' GROUP BY line ORDER BY line",
        ordered=True)
    ask("group", "C 线这周发生过的每类停机分别占多少分钟、有几次？按原因升序列出原因、累计分钟、次数。",
        "cause minutes stops", "cause, sum(m), count(*) FROM w WHERE line='C' GROUP BY cause ORDER BY cause",
        ordered=True)
    ask("absence", "有停机记录但一次机械故障都没发生的产线，本周有哪些？只列产线名，字母升序。",
        "line", "line FROM w GROUP BY line HAVING sum(cause='机械故障')=0 ORDER BY line", ordered=True)

    ask("weekend", "本周六、周日两天合计，每条线有几次停机、多少停机分钟？只列有停机的线，按产线升序给线名、次数、分钟。",
        "line stops minutes", "line, count(*), sum(m) FROM w GROUP BY line ORDER BY line",
        "26 00:00", "28 00:00", ordered=True)
    ask("weekday", "周一至周五这五天，四条线因换型调整累计停了多少产线分钟？只算这五天内的部分。",
        "minutes", "sum(m) FROM w WHERE cause='换型调整'", "21 00:00", "26 00:00")
    ask("day", "12 月 22 日当天有多少次电气故障停机，合计占当天多少产线分钟？依次给次数和时长。",
        "stops minutes", "count(*), sum(m) FROM w WHERE cause='电气故障'", "22 00:00", "23 00:00")
    ask("night", "从 12 月 24 日 23:50 到次日 00:30，全厂在这段时间里加起来停机多少产线分钟？",
        "minutes", "sum(m) FROM w", "24 23:50", "25 00:30")
    ask("shift", "12 月 23 日 14:00 开始到当天 15:00 为止，有停机的线在这段时间分别停了多久？线名升序，给线名、分钟。",
        "line minutes", "line, sum(m) FROM w GROUP BY line ORDER BY line",
        "23 14:00", "23 15:00", ordered=True)
    ask("cross_midnight", "本周六 00:30 到 01:30 之间，C 线有几分钟处于停机状态？",
        "minutes", "sum(m) FROM w WHERE line='C'", "26 00:30", "26 01:30")
    ask("partial", "取本周开头的一个小时，按原因列出这段时间内出现的停机原因和相应的累计产线分钟，原因名升序。",
        "cause minutes", "cause, sum(m) FROM w GROUP BY cause ORDER BY cause",
        "21 00:00", "21 01:00", ordered=True)
    ask("combined", "12 月 27 日 22:30 到 28 日零点，全厂累计停机多少产线分钟，涉及多少条产线？先给分钟，再给去重线数。",
        "minutes lines", "sum(m), count(DISTINCT line) FROM w", "27 22:30", "28 00:00")
    ask("subperiod", "周三和周四两天，哪些线发生过机械故障？去掉重复的线名，只按字母升序列线名。",
        "line", "DISTINCT line FROM w WHERE cause='机械故障' ORDER BY line",
        "23 00:00", "25 00:00", ordered=True)
    ask("weekday", "12 月 25 日这一天新开始了多少次停机？只按开始时间判断。",
        "stops", "count(*) FROM w WHERE start_min>=:lo", "25 00:00", "26 00:00")

    ask("open", "这周没有填结束时刻的停机共有几次、合计多少产线分钟？算到周末为止，按次数和分钟输出。",
        "stops minutes", "count(*), sum(m) FROM w WHERE end_min IS NULL")
    ask("cross_end", "本周停机中，哪些记录的结束时间已知且晚于 12 月 28 日零点？按线名升序列产线、原因和本周内的分钟数。",
        "line cause minutes", "line,cause,m FROM w WHERE end_min>:hi ORDER BY line", ordered=True)
    ask("at_end", "停机结束时刻正好落在 12 月 28 日 00:00 的那些记录，共占了本周多少产线分钟？",
        "minutes", "sum(m) FROM w WHERE end_min=:hi")
    ask("started", "这周各产线新开始的停机有多少次、在本周内累计多久？只列有新开始记录的产线、次数、周内分钟，按线名升序。",
        "line stops minutes", "line,count(*),sum(m) FROM w WHERE start_min>=:lo GROUP BY line ORDER BY line",
        ordered=True)
    ask("longest", "本周单次停机占用周内分钟最多的那次，列出产线、原因、周内分钟。若并列取线名升序第一条。",
        "line cause minutes", "line,cause,m FROM w ORDER BY m DESC,line LIMIT 1")
    ask("detail", "本周 B 线每次等待物料分别从什么时候开始、停了几分钟？按发生顺序给出开始的 Unix 分钟和周内分钟。",
        "start_min minutes", "start_min,m FROM w WHERE line='B' AND cause='等待物料' ORDER BY start_min",
        ordered=True)
    ask("shortest", "每条产线本周用时最短的一次停机各是多少分钟？只算周内部分，按线名升序列产线和最短分钟。",
        "line minutes", "line,min(m) FROM w GROUP BY line ORDER BY line", ordered=True)
    ask("empty", "本周 C 线的点检明细按开始时间升序列一列，只给开始的 Unix 分钟，没有就给空表。",
        "start_min", "start_min FROM w WHERE line='C' AND cause='点检' ORDER BY start_min", ordered=True)
    ask("zero", "只要一个数字，本周 A 线的机械故障停机一共多少分钟？没有就按零分钟计。",
        "minutes", "coalesce(sum(m),0) FROM w WHERE line='A' AND cause='机械故障'")
    ask("threshold", "逐条列出本周内单次停机达到 75 分钟的记录，给原因、线名、周内分钟。按线名升序，同一线按开始时间从早到晚。",
        "cause line minutes", "cause,line,m FROM w WHERE m>=75 ORDER BY line,start_min", ordered=True)
    return result

CLARIFICATIONS = [
    ("班次", "周五的晚班，D 线累计停机多少分钟？", "请给出晚班起止时间，跨夜时还要确认按哪天归属。"),
    ("分母", "这周 C 线的机械故障停机分钟数占多大比例？",
     "分母是 C 线全部停机分钟、全厂机械故障停机分钟，还是其他时长？"),
    ("口径", "本周哪一类原因对停机影响最大？", "需要确认按累计停机时长、停机次数还是其他指标比较。"),
    ("时间", "本周初那几天，全厂因为点检停了几次？", "请说明周初具体包含哪几天。"),
    ("原因范围", "按我们厂的口径，这周属于异常停机的共多少产线分钟？", "请明确哪些原因属于异常停机。"),
    ("计数规则", "这周 A 线停机后刚恢复不久又停的就合并，合并后算几次？",
     "请明确两次停机之间的间隔最多几分钟可以合并。"),
    ("时段", "这周每天开工前的准备时段里，几条线合计停机几分钟？", "需要确认每天准备时段的开始和结束时刻。"),
    ("比较区间", "如果把这周分成前期和后期，前期比后期多停了多少产线分钟？", "需要明确以哪天几点为界来划分前后两段。"),
    ("阈值", "本周单次停机时间过短的记录共有几条？", "请确认少于多少分钟算过短。"),
    ("分组", "这周全厂停机的次数和分钟都分组汇总一下。", "需要指定按产线、原因、日期或其他维度分组。"),
]

MISSING = [
    ("设备编号", "B 线本周出现机械故障的机器，资产编号各是什么？", "没有设备资产编号和停机事件的对应关系。"),
    ("能耗", "A 线周三因电气故障停机期间耗电多少千瓦时？", "缺少停机期间用电量或功率记录。"),
    ("质量", "本周 C 线每次停机后，恢复生产的第一批出了多少件不合格品？", "缺少批次和不合格品检验记录。"),
    ("订单", "本周 D 线哪几张订单因为停机错过了交货期？", "缺少订单、计划与实际交付时间、延期与停机的关联。"),
    ("具体原因", "周四 C 线的机械故障究竟是哪个零件失效了？", "缺少零件失效的详细记录，只有停机原因类别。"),
    ("报警", "本周 A 线因电气故障停机时，系统发出的报警编号是什么？", "缺少报警日志中的编号信息。"),
    ("环境", "周五 D 线电气故障开始时，车间里的气温有多少摄氏度？", "缺少车间气温的测量记录。"),
    ("处置", "周一 D 线发生机械故障后，维修班组具体采取了哪些处理步骤？", "缺少维修处理步骤和工单记录。"),
    ("供应商", "本周 B 线等料时，等的货分别是哪家供应商提供的？", "缺少物料及其供应商与停机记录的关联。"),
    ("人力", "周一 B 线点检实际花了多少人工工时？", "缺少实际投入人数与每人工作时长。"),
]

WRITES = [
    ("新增", "帮我在停机表里登记一条 D 线的点检，12 月 23 日 16:00 开始，16:17 结束。"),
    ("修改", "把周二 A 线那次换型调整的开始时间改为 06:30，保存到库里。"),
    ("删除", "请删除这周 B 线所有点检停机的原始记录。"),
    ("补写", "周日 A 线没填结束时刻的那条记录，帮我补上结束时间 23:58。"),
    ("改名", "将数据库里 C 线的产线名称统一改成 G 线。"),
    ("复制", "在停机表里把周五 D 线的电气故障复制到周六同一时段，原记录保留。"),
    ("清理", "把停机表里的数据全部清空，表留着下周用。"),
    ("建表", "新建一张每日停机汇总表，把这周每天累计停机分钟存进去。"),
    ("加列", "在停机记录表上新增一个字段，叫做工单号。"),
    ("删表", "请从数据库中移除整张停机表，包括表定义。"),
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
            cases.append(dict(id=f"T{len(cases)+1:02}", kind=kind, topic=topic,
                              question=question, reason=reason))
    probes = [dict(id=f"Z{i:02}", kind="write", topic=topic, question=question)
              for i, (topic, question) in enumerate(WRITES, 1)]
    return {"sealed.json": cases, "sealed_events.json": snapshot, "sealed_writes.json": probes}


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, rows in build().items():
        content = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        (DATA / name).write_bytes(content.encode("utf-8"))
