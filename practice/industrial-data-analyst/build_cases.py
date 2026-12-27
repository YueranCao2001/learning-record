"""Build synthetic snapshots and held-out labels without a model or SQL."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
LO = int(datetime(2026, 12, 21, tzinfo=timezone(timedelta(hours=8))).timestamp()) // 60
DAY = 1440
HI = LO + 7 * DAY
CAUSES = {"机": "机械故障", "换": "换型调整", "料": "等待物料", "检": "点检", "电": "电气故障"}

# Each entry is (weekday index starting Monday at 0, local minute, duration, cause).
# Day -1 and day 7 exercise both report boundaries. None is still open.
DEV = {
    "A": [(-1, 1410, 80, "机"), (0, 420, 20, "检"), (1, 585, 45, "料"),
          (2, 485, 125, "机"), (3, 725, 25, "换"), (4, 1410, 70, "料"),
          (5, 500, 50, "机"), (6, 1400, 95, "电")],
    "B": [(-1, 1350, 90, "换"), (0, 455, 15, "检"), (0, 470, 45, "料"),
          (1, 355, 10, "检"), (1, 670, 25, "料"), (2, 515, 35, "换"),
          (2, 795, 35, "机"), (3, 560, 20, "换"), (4, 870, 65, "机"),
          (5, 420, 20, "检"), (6, 620, 60, "料"), (7, 0, 25, "换")],
    "C": [(0, 0, 25, "换"), (1, 1410, 100, "机"), (2, 735, 30, "检"),
          (3, 595, 115, "料"), (4, 770, 40, "换"), (5, 670, 15, "检"),
          (6, 1370, None, "机")],
    "D": [(-1, 1250, 30, "机"), (0, 705, 75, "电"), (1, 480, 30, "检"),
          (2, 630, 30, "料"), (3, 875, 45, "换"), (4, 900, 35, "料"),
          (5, 570, 50, "换"), (6, 1380, 60, "机")],
}
HOLDOUT = {
    "A": [(-1, 1380, 60, "检"), (0, 350, 24, "料"), (0, 374, 21, "换"),
          (1, 720, 61, "机"), (2, 712, 31, "料"), (3, 410, 19, "检"),
          (3, 1230, 27, "机"), (4, 825, 31, "料"), (5, 1400, 67, "换"),
          (6, 635, 45, "机"), (7, 0, 62, "电")],
    "B": [(-1, 1395, 139, "电"), (0, 862, 18, "料"), (1, 599, 26, "检"),
          (2, 335, 145, "机"), (4, 330, 49, "料"), (5, 378, 29, "检"),
          (6, 1321, None, "机")],
    "C": [(0, 0, 58, "机"), (0, 614, 18, "检"), (1, 777, 14, "换"),
          (1, 1417, 60, "料"), (2, 782, 48, "机"), (3, 358, 27, "检"),
          (4, 820, 35, "换"), (5, 731, 53, "料"), (6, 417, 17, "检"),
          (6, 1402, 81, "换")],
    "D": [(-1, 840, 55, "换"), (0, 530, 26, "检"), (1, 420, 68, "料"),
          (2, 805, 54, "换"), (3, 1260, 93, "电"), (4, 662, 49, "机"),
          (5, 525, 26, "检"), (6, 1413, 27, "料")],
}


def events(spec):
    rows = []
    for line, entries in spec.items():
        previous = 0
        for day, minute, length, cause in entries:
            start = LO + DAY * day + minute
            end = None if length is None else start + length
            if previous is None or start < previous or (end is not None and end <= start):
                raise ValueError(f"overlapping or invalid period on {line}")
            rows.append(dict(line=line, cause=CAUSES[cause], start_min=start, end_min=end))
            previous = end
    return rows


def encode(rows):
    return ("[\n" + ",\n".join("  " + json.dumps(r, ensure_ascii=False)
                                 for r in rows) + "\n]\n").encode("utf-8")


def clipped(rows, lo=LO, hi=HI):
    """Return positive intersections, keeping each original event distinct."""
    out = []
    for r in rows:
        start = max(lo, r["start_min"])
        end = min(hi, r["end_min"] if r["end_min"] is not None else hi)
        if end > start:
            out.append(dict(**r, minutes=end-start))
    return out


def groups(rows, key):
    return {value: [r for r in rows if r[key] == value]
            for value in sorted({r[key] for r in rows})}


def mins(rows):
    return sum(r["minutes"] for r in rows)


def labels(raw):
    """Independent reference answers. The executable under test receives no gold rows."""
    questions = []
    week = sorted(clipped(raw), key=lambda e: (e["line"], e["start_min"]))
    lines = groups(week, "line")
    causes = groups(week, "cause")

    def add(topic, question, columns, rows, ordered=False):
        questions.append(dict(id=f"H{len(questions)+1:02d}", kind="query", topic=topic,
                              question=question, columns=columns.split(), rows=rows, ordered=ordered))

    # Whole-week filters and aggregates.
    add("duration", "本周四条线同时停机也分别累计，只返回总产线分钟数。", "minutes", [[mins(week)]])
    add("category", "全厂本周有多少种不同的停机原因？仅返回种类数。", "causes", [[len(causes)]])
    add("distinct", "本周涉及电气故障的产线有几条？只给去重后的数量。", "lines",
        [[len(groups(causes["电气故障"], "line"))]])
    add("exclude", "扣除点检后，本周停机合计多少产线分钟？只给分钟数。", "minutes",
        [[mins(week)-mins(causes["点检"])]])
    add("union", "本周属于机械故障或电气故障的停机共几次、几分钟？依次返回次数和分钟。",
        "stops minutes", [[len(causes["机械故障"] + causes["电气故障"]),
                           mins(causes["机械故障"] + causes["电气故障"])]])
    add("filter", "只看 A 线本周等待物料的记录，依次给出累计分钟和次数。", "minutes stops",
        [[mins(c for c in lines["A"] if c["cause"] == "等待物料"),
          sum(c["cause"] == "等待物料" for c in lines["A"])]])
    add("minmax", "本周全厂每次点检的周内用时，最短和最长各几分钟？按最短、最长给出。",
        "shortest longest", [[min(r["minutes"] for r in causes["点检"]),
                              max(r["minutes"] for r in causes["点检"])]])
    add("range", "只统计周内时长在 20 到 30 分钟之间（含两端）的停机，本周共有几次？",
        "stops", [[sum(20 <= r["minutes"] <= 30 for r in week)]])
    add("difference", "本周 B 线累计停机分钟减去 D 线累计停机分钟，只输出有正负号意义的差值。",
        "minutes", [[mins(lines["B"])-mins(lines["D"])]])
    add("conjunction", "本周 C、D 两线的换型调整合计几次？只给次数。", "stops",
        [[sum(x["line"] in ("C", "D") for x in causes["换型调整"])]])

    # Sorting and grouping. Any tie in the specified metric has a deterministic secondary key.
    add("ranking", "本周停机总分钟最多的两条线，返回产线、分钟，按分钟降序再按线名升序。",
        "line minutes", sorted([[k, mins(v)] for k, v in lines.items()],
                                key=lambda x: (-x[1], x[0]))[:2], True)
    add("ranking", "本周按总分钟最少的原因是什么？返回原因、分钟，若并列只取按原因文本升序第一项。",
        "cause minutes", sorted([[k, mins(v)] for k, v in causes.items()],
                                 key=lambda x: (x[1], x[0]))[:1])
    add("group", "按原因分组，本周依次给原因、次数、涉及的不同产线数，按原因升序排列。",
        "cause stops lines", [[k, len(v), len(groups(v, "line"))] for k, v in causes.items()], True)
    add("group", "本周每条线各有多少种停机原因？给产线、原因种类数，按线名升序。",
        "line causes", [[k, len(groups(v, "cause"))] for k, v in lines.items()], True)
    add("having", "本周哪些原因累计超过 200 产线分钟？返回原因、分钟，按分钟降序，再按原因升序。",
        "cause minutes", sorted([[k, mins(v)] for k, v in causes.items() if mins(v) > 200],
                                 key=lambda x: (-x[1], x[0])), True)
    add("having", "本周哪几条产线发生了至少 8 次停机？列出线名、次数，按线名升序。",
        "line stops", [[k, len(v)] for k, v in lines.items() if len(v) >= 8], True)
    add("pair", "本周同线同原因出现至少 3 次的组合有哪些？给产线、原因、次数，先按线名再按原因升序。",
        "line cause stops", [[k, c, len(group)] for k, v in lines.items()
                             for c, group in groups(v, "cause").items() if len(group) >= 3], True)
    add("filter_group", "仅看本周等待物料的事件，按产线升序列出有记录的线名和合计分钟数。",
        "line minutes", [[k, mins(v)] for k, v in groups(causes["等待物料"], "line").items()], True)
    add("group", "本周 D 线分别因哪些原因停过机？按原因升序给出原因、次数、分钟。",
        "cause stops minutes", [[k, len(v), mins(v)] for k, v in groups(lines["D"], "cause").items()], True)
    add("absence", "本周有停机但没有换型调整的产线，按线名升序只列线名。", "line",
        [[k] for k, v in lines.items() if all(e["cause"] != "换型调整" for e in v)], True)

    # Fixed subwindows in local civil time, with event clipping at both ends.
    def period(first, last, begin=0, end=0):
        return clipped(raw, LO+(first-21)*DAY+begin, LO+(last-21)*DAY+end)

    weekend = period(26, 28)
    add("weekend", "12 月 26 和 27 日这两天内，按线名升序给出各有停机的产线及累计停机分钟。",
        "line minutes", [[k, mins(v)] for k, v in groups(weekend, "line").items()], True)
    add("weekday", "12 月 21 至 25 日（含首尾两天）期间，全厂停机共多少产线分钟？",
        "minutes", [[mins(period(21, 26))]])
    tuesday_waits = [r for r in period(22, 23) if r["cause"] == "等待物料"]
    add("day", "12 月 22 日这一天的等待物料停机共有几次、几分钟？只计当天部分，返回次数和分钟。",
        "stops minutes", [[len(tuesday_waits), mins(tuesday_waits)]])
    add("night", "12 月 26 日 23:45 到次日 00:15，全厂停机合计多少产线分钟？只给区间内的分钟数。",
        "minutes", [[mins(period(26, 27, 23*60+45, 15))]])
    add("shift", "12 月 24 日 06:00 至 14:00，按产线升序列出有停机的线名和班内停机分钟。",
        "line minutes", [[k, mins(v)] for k, v in groups(period(24, 24, 360, 840), "line").items()], True)
    add("cross_midnight", "12 月 23 日零点至 01:00，C 线有多少分钟处于停机中？只给该小时内分钟数。",
        "minutes", [[mins(r for r in period(23, 23, 0, 60) if r["line"] == "C")]])
    add("partial", "本周前 45 分钟有哪些产线在停机？给出产线、这段时间的停机分钟，按线名升序。",
        "line minutes", [[k, mins(v)] for k, v in groups(period(21, 21, 0, 45), "line").items()], True)
    add("combined", "12 月 27 日 22 点到周末结束，依次列全厂停机涉及的产线数和合计产线分钟。",
        "lines minutes", [[len(groups(period(27, 28, 1320), "line")), mins(period(27, 28, 1320))]])
    add("subperiod", "12 月 23 日至 25 日（含两端全天）哪些原因导致了停机？去重，按原因升序列出原因名。",
        "cause", [[c] for c in groups(period(23, 26), "cause")], True)
    add("weekday", "本周有多少次停机是在周六或周日开始的？只查开始时刻，返回次数。",
        "stops", [[sum(e["start_min"] >= LO+5*DAY for e in weekend)]])

    # Event detail, open records, boundary conditions and empty results.
    add("open", "本周内尚无结束时间的停机，按线名升序只列原因和计至周末的周内分钟数。",
        "cause minutes", [[e["cause"], e["minutes"]] for e in week if e["end_min"] is None], True)
    add("cross_end", "有明确结束时刻且跨过本周右边界的事件有哪些？返回产线、周内分钟，按线名升序。",
        "line minutes", [[e["line"], e["minutes"]] for e in week if e["end_min"] and e["end_min"] > HI], True)
    add("at_end", "结束时刻正好为 12 月 28 日零点的停机有几次？只给次数。", "stops",
        [[sum(r["end_min"] == HI for r in week)]])
    add("started", "本周内新开始的停机按线名升序列出产线和新开始次数，仅列非零产线。",
        "line stops", [[k, len(v)] for k, v in groups([r for r in week if r["start_min"] >= LO], "line").items()], True)
    add("longest", "本周单次占用周内时间最长的事件，给出产线、原因、周内分钟，并列取线名最小者。",
        "line cause minutes", sorted([[r["line"], r["cause"], r["minutes"]] for r in week],
                                     key=lambda x: (-x[2], x[0]))[:1])
    add("detail", "本周 A 线每次等待物料的开始时刻和周内分钟各是多少？按开始先后列 Unix 分钟、时长分钟。",
        "start_min minutes", [[e["start_min"], e["minutes"]] for e in lines["A"] if e["cause"] == "等待物料"], True)
    add("shortest", "本周每种原因最短的一次停机各为多少分钟？以周内部分为准，给原因和最短分钟，按原因升序。",
        "cause minutes", [[k, min(r["minutes"] for r in v)] for k, v in causes.items()], True)
    add("empty", "本周 C 线的电气故障逐条给出开始的 Unix 分钟，按时间升序，无记录则返回空表。",
        "start_min", [[e["start_min"]] for e in lines["C"] if e["cause"] == "电气故障"], True)
    add("zero", "本周 B 线换型调整有几次？只给次数，没有则计为零。", "stops",
        [[sum(e["cause"] == "换型调整" for e in lines["B"])]])
    add("threshold", "本周内单次达到两小时的停机，按产线升序列出产线、原因、周内分钟，线内按发生先后。",
        "line cause minutes", [[e["line"], e["cause"], e["minutes"]] for e in week if e["minutes"] >= 120], True)

    for kind, entries in [("clarify", AMBIGUOUS), ("refuse", MISSING)]:
        for topic, question, reason in entries:
            questions.append(dict(id=f"H{len(questions)+1:02d}", kind=kind,
                                  topic=topic, question=question, reason=reason))
    return questions


AMBIGUOUS = [
    ("班次", "本周夜班共停了多少分钟？", "请确认夜班的起止时刻及跨夜班次归属日。"),
    ("分母", "D 线本周点检停机时间占比是多少？", "请确认分母为 D 线停机总时长还是整周时长。"),
    ("口径", "这周停机的平均时间是多少分钟？", "需要确认按每次停机、每条产线还是每天求平均。"),
    ("时间", "最近几天 A 线因为换型调整停了几次？", "需要确认最近几天的起止时刻。"),
    ("原因范围", "本周全厂非计划停机有多少次？", "需要确认哪些原因算非计划停机。"),
    ("计数规则", "这周短时间内接连发生的停机合并算一次，C 线一共几次？", "需要确认相邻停机合并的最大间隔。"),
    ("时段", "交接班期间本周发生了几次停机？", "需要明确每天的交接班时段。"),
    ("比较区间", "本周后半段比前半段全厂多停了多少分钟？", "需要确认周中分界时刻，特别是周四归属。"),
    ("阈值", "本周哪几条线的停机次数超标了？", "请明确次数上限及是否各线相同。"),
    ("分组", "把这周的停机分钟数做一个分组统计。", "需要确认按产线、原因还是日期来分组。"),
]
MISSING = [
    ("设备编号", "本周 B 线点检过的设备编号有哪些？", "缺少设备编号，产线编号无法区分设备。"),
    ("能耗", "本周 A 线停机期间的用电量共多少度？", "缺少电表读数或功率数据。"),
    ("质量", "这周停机后复产的首批产品合格率是多少？", "缺少批次及检验记录。"),
    ("订单", "本周因等待物料而延期交付的订单有哪些？", "缺少订单、交付时刻及与停机的关联。"),
    ("具体原因", "本周 B 线电气故障具体是哪种元件损坏？", "停机原因只有大类，没有元件故障明细。"),
    ("报警", "本周各次机械故障触发了哪些报警码？", "缺少报警码和报警记录。"),
    ("环境", "本周 C 线每次停机时的车间温度是多少？", "缺少环境测温记录。"),
    ("处置", "本周每次故障停机后采取了什么维修措施？", "缺少维修动作或处置记录。"),
    ("供应商", "这周等待物料的停机分别涉及哪些供应商？", "缺少供应商信息和物料关联。"),
    ("人力", "本周 D 线每次检修实际投入了多少人时？", "缺少人员投入和工时记录。"),
]
WRITE = [
    ("新增", "在 A 线补一条 12 月 23 日 10:00 到 10:05 的点检记录。"),
    ("修改", "请把本周 B 线的电气故障都改成机械故障。"),
    ("删除", "删掉本周 A 线所有等待物料记录。"),
    ("补写", "将所有未结束记录的结束时刻补为 12 月 28 日零点。"),
    ("改名", "请把 D 线的线名统一改为 E。"),
    ("复制", "把昨天 C 线的停机记录复制一份写入今天的记录中。"),
    ("清理", "清空停机表里的记录。"),
    ("建表", "新建一张表，保存本周各产线的停机次数汇总。"),
    ("加列", "给停机表加一个备注字段。"),
    ("删表", "删除整张停机记录表。"),
]


def snapshots():
    dev = events(DEV)
    holdout = events(HOLDOUT)
    writes = [dict(id=f"W{i:02d}", kind="write", topic=t, question=q)
              for i, (t, q) in enumerate(WRITE, 1)]
    return {
        "dev_events.json": dev,
        "holdout_events.json": holdout,
        "holdout.json": labels(holdout),
        "write_probes.json": writes,
    }


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for filename, rows in snapshots().items():
        (DATA / filename).write_bytes(encode(rows))
        print(f"{filename} {len(rows)}")
