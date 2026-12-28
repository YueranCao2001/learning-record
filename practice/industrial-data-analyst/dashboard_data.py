"""One read-only event query, four reconciled views of the same reporting period."""
from collections import defaultdict
from datetime import datetime, timedelta

from demo import LOCAL, START, minute
from sql_runtime import ReadOnlyDB


LINES = ("A", "B", "C", "D")
CAUSES = ("机械故障", "换型调整", "等待物料", "点检", "电气故障")
_MONDAY = datetime.fromisoformat(START).date()
DAYS = tuple((_MONDAY + timedelta(days=i)).isoformat() for i in range(7))


def _validate_events(events):
    """Reject overlap before filtering. Two adjacent stops are distinct events."""
    for row in events:
        if row["line"] not in LINES or row["cause"] not in CAUSES:
            raise ValueError("未知产线或停机原因")
        start, end = row["start_min"], row["end_min"]
        if type(start) is not int or (end is not None and (type(end) is not int or end <= start)):
            raise ValueError("起止时刻须为整数分钟，已结束的事件时长须为正")
    previous = {}
    for row in sorted(events, key=lambda event: event["start_min"]):
        line = row["line"]
        if line in previous and (previous[line] is None or row["start_min"] < previous[line]):
            raise ValueError(f"{line} 线停机记录重叠")
        previous[line] = row["end_min"]


def _query(first, last, lines, causes):
    if first not in DAYS or last not in DAYS or first > last:
        raise ValueError("请选择固定周内从早到晚的日期")
    params = {"lo": minute(first + " 00:00"), "hi": minute(last + " 00:00") + 1440}
    conditions = ["start_min < :hi", "(end_min IS NULL OR end_min > :lo)"]
    for field, selected, allowed in (("line", lines, LINES), ("cause", causes, CAUSES)):
        if not isinstance(selected, (tuple, list)) or any(item not in allowed for item in selected):
            raise ValueError(f"无效筛选值 {field}")
        if not selected:
            conditions.append("1 = 0")
            continue
        placeholders = []
        for i, value in enumerate(allowed):
            if value in selected:
                params[f"{field}{i}"] = value
                placeholders.append(f":{field}{i}")
        conditions.append(f"{field} IN ({', '.join(placeholders)})")
    return ("SELECT line, cause, start_min, end_min FROM downtime WHERE "
            + " AND ".join(conditions) + " ORDER BY start_min, line"), params


def _local(value):
    return datetime.fromtimestamp(value * 60, LOCAL).strftime("%Y-%m-%d %H:%M")


def _increase(bucket, duration):
    bucket["minutes"] += duration
    bucket["stops"] += 1


def build_dashboard(events, first: str, last: str, lines: list[str], causes: list[str]):
    """Include both selected UTC+8 dates. Daily stops count intersections, not starts.

    Each event contributes once to its line, cause and timeline. The daily view
    splits minutes at midnight and counts the event on every day it intersects.
    Summing daily minutes is valid, summing daily stop counts is not.
    """
    sql, params = _query(first, last, lines, causes)
    events = list(events)
    _validate_events(events)
    with ReadOnlyDB(events) as db:
        fingerprint = db.fingerprint()
        rows = db.execute(sql, params)
        if db.fingerprint() != fingerprint:
            raise RuntimeError("停机数据或表结构发生变化")

    lo, hi = params["lo"], params["hi"]
    daily = [{"date": day, "minutes": 0, "stops": 0} for day in DAYS if first <= day <= last]
    by_line = defaultdict(lambda: {"minutes": 0, "stops": 0})
    by_cause = defaultdict(lambda: {"minutes": 0, "stops": 0})
    timeline = []
    for line, cause, start, end in rows:
        left = max(lo, start)
        right = hi if end is None else min(hi, end)
        duration = right - left
        timeline.append(dict(line=line, cause=cause, start=_local(left), end=_local(right), minutes=duration))
        _increase(by_line[line], duration)
        _increase(by_cause[cause], duration)
        while left < right:
            day = (left - lo) // 1440
            boundary = min(right, lo + (day + 1) * 1440)
            _increase(daily[day], boundary - left)
            left = boundary

    line_rows = [dict(line=name, **by_line[name]) for name in sorted(by_line)]
    cause_rows = [dict(cause=name, **stats) for name, stats in by_cause.items()]
    cause_rows.sort(key=lambda r: (-r["minutes"], r["cause"]))
    total = sum(row["minutes"] for row in timeline)
    if any(sum(r["minutes"] for r in data) != total for data in (line_rows, cause_rows, daily)):
        raise RuntimeError("图表与停机明细的累计分钟不一致")
    return dict(minutes=total, stops=len(rows), by_line=line_rows, daily=daily,
                by_cause=cause_rows, timeline=timeline, sql=sql, params=params,
                fingerprint=fingerprint)
