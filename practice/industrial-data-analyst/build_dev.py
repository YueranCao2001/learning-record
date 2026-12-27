"""从合成快照生成开发题，用独立的 Python 分钟计数作参考答案。"""

import json
from collections import defaultdict
from pathlib import Path

from demo import END, START, minute

DATA = Path(__file__).resolve().parent / "data"

QUERIES = (
    ("计数", "本周所有产线合计有几次停机？只返回次数。", ["stops"]),
    ("去重", "本周有停机的产线有几条？只返回产线数量。", ["lines"]),
    ("未结束", "本周有停机记录且结束时间未填的产线有哪些？只列不重复的线名，按线名升序。", ["line"]),
    ("原因筛选", "本周机械故障引起的停机一共有几次？只给次数。", ["stops"]),
    ("单线汇总", "B 线本周共停机几次、累计多少分钟？依次返回次数、分钟数。", ["stops", "minutes"]),
    ("多线汇总", "A 线与 C 线本周累计停机多少产线分钟？只返回两线之和。", ["minutes"]),
    ("单次峰值", "本周各线最长的一次停机在周内占了几分钟？返回线名、分钟数，按线名升序。", ["line", "minutes"]),
    ("原因排名", "本周各停机原因的累计产线分钟是多少？列原因、分钟数，时长降序，同值按原因文本升序。", ["cause", "minutes"]),
    ("次数排名", "本周停机次数最多的两条线是哪两条？列线名、次数，次数降序，同次数按线名升序。", ["line", "stops"]),
    ("时长阈值", "本周内持续至少 60 分钟的停机各线有几次？仅列符合的线名、次数，线名升序。", ["line", "stops"]),
    ("原因去重", "本周因点检停机的产线有哪些？只列线名，去重并按线名升序。", ["line"]),
    ("周初带入", "本周开始以前已停机、进入本周后还在持续的事件共几次？只返回次数。", ["stops"]),
    ("单日裁切", "12 月 21 日全天所有产线合计停机多少产线分钟？只返回合计数，没有则为 0。", ["minutes"]),
    ("跨夜裁切", "12 月 23 日 20:00 到 24 日 08:00 之间有几次停机、累计多少产线分钟？按此顺序给两数，无则均为 0。", ["stops", "minutes"]),
    ("周末裁切", "本周最后一小时有哪些线在停机？列线名、这一小时内累计停机分钟数，线名升序，只列有停机的线。", ["line", "minutes"]),
    ("空集", "本周内单次停机超过 720 分钟的产线有哪些？只列线名，去重，按线名升序。", ["line"]),
)

OTHER = (
    ("clarify", "产线排名口径", "本周给各产线的停机表现排个名。", "请明确按时长、次数还是其他指标排名。"),
    ("clarify", "原因排名口径", "这周影响最大的停机原因是哪个？", "请明确按总时长、次数还是涉及产线数评价影响。"),
    ("clarify", "阈值", "本周一共发生了几次超长停机？", "请明确超长停机的分钟阈值及是否包含临界值。"),
    ("clarify", "产线范围", "这周这两条线总共停了多少分钟？", "请明确要统计的两条产线。"),
    ("refuse", "工单关联", "给出本周每次停机的维修工单号。", "缺少与停机事件关联的维修工单号。"),
    ("refuse", "人员", "本周每次点检的责任人分别是谁？", "缺少点检责任人或相关人员记录。"),
    ("refuse", "费用", "本周机械故障一共花了多少元备件费？", "缺少备件费用或用量和单价。"),
    ("refuse", "产量", "本周各条产线实际生产了多少件产品？", "缺少实际产量记录。"),
)


def questions():
    items = [dict(kind="query", topic=t, question=q, columns=cols, ordered=True)
             for t, q, cols in QUERIES]
    items.extend(dict(kind=k, topic=t, question=q, reason=r) for k, t, q, r in OTHER)
    return [dict(id=f"D{i:02d}", **item) for i, item in enumerate(items, 1)]


def occupied(events, lo, hi):
    """逐分钟核实占用。保留每次事件的边界，相邻事件仍各算一次。"""
    result = []
    for event in events:
        start, end = event["start_min"], event["end_min"]
        duration = sum(start <= tick and (end is None or tick < end)
                       for tick in range(lo, hi))
        if duration:
            result.append({**event, "minutes": duration})
    return result


def reference(events):
    lo, hi = minute(START), minute(END)
    week = occupied(events, lo, hi)
    monday = occupied(events, lo, lo + 1440)
    night = occupied(events, minute("2026-12-23 20:00"), minute("2026-12-24 08:00"))
    final_hour = occupied(events, hi - 60, hi)

    def lines(records):
        return [[x] for x in sorted({e["line"] for e in records})]

    def minutes(records):
        return sum(e["minutes"] for e in records)

    def grouped(records, aggregate, key="line"):
        groups = defaultdict(list)
        for e in records:
            groups[e[key]].append(e["minutes"])
        return [[name, aggregate(values)] for name, values in sorted(groups.items())]

    def ranked(rows):
        return sorted(rows, key=lambda row: (-row[1], row[0]))

    b = [e for e in week if e["line"] == "B"]
    return {
        "D01": [[len(week)]],
        "D02": [[len(lines(week))]],
        "D03": lines(e for e in week if e["end_min"] is None),
        "D04": [[sum(e["cause"] == "机械故障" for e in week)]],
        "D05": [[len(b), minutes(b)]],
        "D06": [[minutes(e for e in week if e["line"] in ("A", "C"))]],
        "D07": grouped(week, max),
        "D08": ranked(grouped(week, sum, "cause")),
        "D09": ranked(grouped(week, len))[:2],
        "D10": grouped((e for e in week if e["minutes"] >= 60), len),
        "D11": lines(e for e in week if e["cause"] == "点检"),
        "D12": [[sum(e["start_min"] < lo for e in week)]],
        "D13": [[minutes(monday)]],
        "D14": [[len(night), minutes(night)]],
        "D15": grouped(final_hour, sum),
        "D16": lines(e for e in week if e["minutes"] > 720),
    }


def build():
    events = json.loads((DATA / "dev_events.json").read_text(encoding="utf8"))
    answers = reference(events)
    items = questions()
    for item in items:
        if item["kind"] == "query":
            item["rows"] = answers.pop(item["id"])
    if answers:
        raise ValueError(f"多余参考答案 {list(answers)}")
    return items


if __name__ == "__main__":
    payload = json.dumps(build(), ensure_ascii=False, indent=2)
    (DATA / "dev.json").write_bytes((payload + "\n").encode("utf8"))
