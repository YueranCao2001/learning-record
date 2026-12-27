"""合成产线停机记录的参考查询。只执行固定 SQL，不连接模型或外部数据库。"""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone


START = "2026-12-21 00:00"
END = "2026-12-28 00:00"
LOCAL = timezone(timedelta(hours=8))

# 产线、停机原因、开始、结束。所有时间均为 UTC+8，精确到分钟。
EVENTS = (
    ("A", "机械故障", "2026-12-20 23:30", "2026-12-21 02:00"),
    ("A", "换型调整", "2026-12-23 12:00", "2026-12-23 13:00"),
    ("A", "点检", "2026-12-28 00:00", "2026-12-28 00:30"),
    ("B", "点检", "2026-12-20 20:00", "2026-12-21 00:00"),
    ("B", "等待物料", "2026-12-22 08:00", "2026-12-22 08:30"),
    ("B", "点检", "2026-12-23 09:00", "2026-12-23 09:25"),
    ("B", "等待物料", "2026-12-24 10:00", "2026-12-24 10:20"),
    ("B", "换型调整", "2026-12-25 11:00", "2026-12-25 11:20"),
    ("C", "点检", "2026-12-22 08:00", "2026-12-22 08:15"),
    ("C", "换型调整", "2026-12-24 14:00", "2026-12-24 14:30"),
    ("C", "机械故障", "2026-12-27 22:30", None),
)


def minute(value):
    """以 Unix 分钟做整数运算，不依赖运行机器的本地时区。"""
    local_time = datetime.strptime(value, "%Y-%m-%d %H:%M").replace(tzinfo=LOCAL)
    return int(local_time.timestamp()) // 60


def validated(events):
    """同一产线不能重复计时。允许首尾相接，拒绝重叠与非正时长。"""
    previous_end = {}
    rows = [(line, cause, minute(s), None if e is None else minute(e))
            for line, cause, s, e in events]
    for line, cause, left, right in sorted(rows, key=lambda r: (r[0], r[2])):
        if right is not None and left >= right:
            raise ValueError(f"{line} 线事件时长必须为正")
        if line in previous_end and (previous_end[line] is None or left < previous_end[line]):
            raise ValueError(f"{line} 线事件重叠，请先核对原始记录")
        previous_end[line] = right
        yield line, cause, left, right


def report(events=EVENTS):
    """返回按时长排序的产线统计，以及首位产线按时长排序的原因明细。"""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE downtime (
            line TEXT NOT NULL, cause TEXT NOT NULL, start_min INTEGER NOT NULL, end_min INTEGER
        )""")
        db.executemany("INSERT INTO downtime VALUES (?, ?, ?, ?)", validated(events))
        # 只保留与窗口有正时长交集的事件。未结束的记录按窗口右端截断。
        db.execute("""
            CREATE TEMP TABLE clipped AS
            SELECT line, cause,
                   MIN(COALESCE(end_min, :hi), :hi) - MAX(start_min, :lo) AS minutes
            FROM downtime
            WHERE start_min < :hi AND (end_min IS NULL OR end_min > :lo)
        """, {"lo": minute(START), "hi": minute(END)})
        totals = db.execute("""
            SELECT line, SUM(minutes) AS duration, COUNT(*) AS stops
            FROM clipped GROUP BY line ORDER BY duration DESC, line
        """).fetchall()
        if not totals:
            return [], []
        causes = db.execute("""
            SELECT cause, SUM(minutes) AS duration
            FROM clipped WHERE line = ? GROUP BY cause ORDER BY duration DESC, cause
        """, (totals[0][0],)).fetchall()
        return totals, causes


if __name__ == "__main__":
    rows, breakdown = report()
    print(f"合成样例　[{START}, {END}) UTC+8")
    for line, minutes, stops in rows:
        print(f"{line} 线　{minutes} 分钟　{stops} 次")
    print(f"合计　{sum(r[1] for r in rows)} 产线分钟　{sum(r[2] for r in rows)} 次")
    print("次数排名　" + " > ".join(r[0] for r in sorted(rows, key=lambda r: (-r[2], r[0]))))
    print(f"{rows[0][0]} 线原因　" + "，".join(f"{c} {m} 分钟" for c, m in breakdown))
