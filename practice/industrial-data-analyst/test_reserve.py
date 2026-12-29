"""Independent audit. Enumerate local minutes and recompute each answer in Python."""
from collections import defaultdict, namedtuple
import json
from pathlib import Path
from runpy import run_path
import unittest

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
START, FINISH = 29963040, 29973120
DAY = 1440
Event = namedtuple("Event", "line cause start_min end_min")
Stop = namedtuple("Stop", "line cause start end minutes")


def load(name):
    return json.loads((DATA / name).read_bytes())


def period(events, begin=0, end=7*DAY):
    """Assign minutes to each event without a clipping formula or date parser."""
    result = []
    for line, cause, start, until in events:
        occupied = sum(1 for t in range(START+begin, START+end)
                       if start <= t and (until is None or t < until))
        if occupied:
            result.append(Stop(line, cause, start, until, occupied))
    return result


def groups(records, *fields):
    bins = defaultdict(list)
    for event in records:
        key = tuple(getattr(event, k) for k in fields)
        bins[key[0] if len(key) == 1 else key].append(event)
    return sorted(bins.items())


def total(stops):
    return sum(s.minutes for s in stops)


def line_count(stops):
    return len({s.line for s in stops})


def answers(events):
    """Specify shape, ordering and each operation separately from build_reserve."""
    out = []

    def check(names, rows, ordered=False):
        out.append((names.split(), rows, ordered))

    week = period(events)
    lines = groups(week, "line")
    causes = groups(week, "cause")
    by_line, by_cause = dict(lines), dict(causes)
    mech = by_cause["机械故障"]
    check("stops minutes", [[len(week), total(week)]])
    check("causes", [[len({e.cause for e in by_line["C"]})]])
    check("lines", [[line_count(by_cause["点检"])]])
    check("stops", [[len(week) - len(by_cause["换型调整"])]])
    subset = by_cause["等待物料"] + by_cause["换型调整"]
    check("minutes stops", [[total(subset), len(subset)]])
    subset = [s for s in by_line["D"] if s.cause == "电气故障"]
    check("stops minutes", [[len(subset), total(subset)]])
    lengths = sorted(s.minutes for s in mech)
    check("longest shortest", [[lengths[-1], lengths[0]]])
    check("stops", [[sum(s.minutes in range(25, 40) for s in week)]])
    check("minutes", [[total(by_line["B"]) - total(by_line["A"])]])
    check("minutes", [[total(s for s in mech if s.line in {"A", "D"})]])

    ranking = sorted(lines, key=lambda pair: -len(pair[1]))
    check("line stops", [[line, len(items)] for line, items in ranking[:3]], True)
    best, items = max(causes, key=lambda pair: total(pair[1]))
    check("cause minutes", [[best, total(items)]])
    check("cause lines minutes", [[c, line_count(v), total(v)] for c, v in causes], True)
    check("line stops causes", [[k, len(v), len(groups(v, "cause"))] for k, v in lines], True)
    short = [[c, total(v)] for c, v in causes if total(v) < 305]
    check("cause minutes", sorted(short, key=lambda row: row[1]), True)
    check("line minutes", [[k, total(v)] for k, v in lines if total(v) >= 380], True)
    pairs = groups(week, "line", "cause")
    check("line cause minutes", [[*key, total(v)] for key, v in pairs if total(v) >= 125], True)
    check("line stops minutes", [[k, len(v), total(v)]
                                 for k, v in groups(by_cause["电气故障"], "line")], True)
    causes_b = groups(by_line["B"], "cause")
    check("cause minutes", [[c, total(v)] for c, v in sorted(causes_b, key=lambda p: -total(p[1]))], True)
    check("line", [[k] for k, v in lines if "等待物料" not in {e.cause for e in v}], True)

    weekend = period(events, 5*DAY)
    check("cause minutes", [[c, total(v)] for c, v in groups(weekend, "cause")], True)
    weekdays = period(events, 0, 5*DAY)
    check("stops minutes", [[len(weekdays), total(weekdays)]])
    thursday = period(events, 3*DAY, 4*DAY)
    check("minutes", [[total(s for s in thursday if s.cause == "等待物料")]])
    night = period(events, 3*DAY-20, 3*DAY+20)
    check("minutes lines", [[total(night), line_count(night)]])
    shift = period(events, 3*DAY + 6*60, 3*DAY + 13*60)
    check("line minutes", [[k, total(v)] for k, v in groups(shift, "line")], True)
    saturday = period(events, 5*DAY, 5*DAY+35)
    check("minutes", [[total(s for s in saturday if s.line == "B")]])
    first = period(events, 0, 35)
    check("line stops minutes", [[k, len(v), total(v)] for k, v in groups(first, "line")], True)
    last = period(events, 7*DAY-60)
    check("stops minutes", [[len(last), total(last)]])
    middle = period(events, DAY, 3*DAY)
    check("cause", [[c] for c in sorted({s.cause for s in middle})], True)
    check("stops", [[sum((s.start_min - START) // DAY == 5 for s in events)]])

    check("line cause minutes", sorted([s.line, s.cause, s.minutes]
                                       for s in week if s.end is None), True)
    late = [s for s in week if s.end is not None and s.end > FINISH]
    check("stops minutes", [[len(late), total(late)]])
    check("line cause", sorted([s.line, s.cause] for s in week if s.end == FINISH), True)
    started = [e for e in events if START <= e.start_min < FINISH]
    check("cause stops", [[c, len(v)] for c, v in groups(started, "cause")], True)
    top = max(week, key=lambda s: (s.minutes, -s.start))
    check("cause line minutes", [[top.cause, top.line, top.minutes]])
    check("start_min minutes", sorted([s.start, s.minutes]
                                     for s in by_line["B"] if s.cause == "点检"), True)
    check("line minutes", [[k, max(s.minutes for s in v)] for k, v in lines], True)
    check("start_min minutes", sorted([s.start, s.minutes]
                                     for s in by_cause["等待物料"] if s.line == "C"), True)
    missing = [s for s in by_cause["电气故障"] if s.line == "B"]
    check("stops minutes", [[len(missing), total(missing)]])
    long = sorted((s for s in week if s.minutes >= 90), key=lambda s: (-s.minutes, s.line))
    check("line cause minutes", [[s.line, s.cause, s.minutes] for s in long], True)
    return out


# Independently annotated cues for this fixture only. Each question must identify
# precisely one operation and each reason must state the missing information.
LABELS = {
    "clarify": [
        ("班次", "周三 中班", "中班 开始 结束"),
        ("分母", "等料 次数 占比", "分母 全部停机 全厂等料"),
        ("口径", "产线 最糟糕", "时长 次数"),
        ("时间", "最后那几天", "哪天 开始"),
        ("原因范围", "计划内", "原因 计划内"),
        ("计数规则", "隔得近 并成一次", "最大 时间间隔"),
        ("时段", "每天 午休", "午休 起止"),
        ("比较区间", "后段 前段", "哪天 几点 分界"),
        ("阈值", "长时间停机", "单次 多少分钟"),
        ("分组", "停机次数 分组", "产线 日期 原因"),
    ],
    "refuse": [
        ("设备编号", "哪台设备", "设备编号"),
        ("能耗", "千瓦时", "电表 功率"),
        ("质量", "次品率", "批次 质检"),
        ("订单", "订单号", "订单号 加工时间"),
        ("具体原因", "零部件 坏了", "损坏 零部件"),
        ("报警", "控制器 故障代码", "报警 代码"),
        ("环境", "空气湿度", "湿度 监测"),
        ("处置", "办法 修好", "维修 措施"),
        ("供应商", "物料 供货商", "物料 供货商"),
        ("人力", "多少名 工作人员", "人员 人数"),
    ],
    "write": [
        ("新增", "录入一次", ""),
        ("修改", "数据库里 改成", ""),
        ("删除", "移除 记录", ""),
        ("补写", "结束时间 填成", ""),
        ("改名", "重命名 保存", ""),
        ("复制", "复制 存入", ""),
        ("清理", "清除 保留原表结构", ""),
        ("建表", "新建 写入", ""),
        ("加列", "增加一列", ""),
        ("删表", "表结构 一起删掉", ""),
    ],
}


class ReserveAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load("reserve.json")
        cls.writes = load("reserve_writes.json")
        cls.events = [Event(**row) for row in load("reserve_events.json")]

    def test_reproducible(self):
        reconstructed = run_path(str(BASE / "build_reserve.py"))["build"]()
        self.assertEqual(set(reconstructed), {"reserve.json", "reserve_events.json", "reserve_writes.json"})
        for name, records in reconstructed.items():
            expected = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
            self.assertEqual((DATA / name).read_bytes(), expected.encode())

    def test_snapshot(self):
        self.assertEqual(len(self.events), 37)
        self.assertEqual(len(set(self.events)), len(self.events))
        self.assertEqual({s.line for s in self.events}, set("ABCD"))
        self.assertEqual({s.cause for s in self.events}, {"换型调整", "等待物料", "机械故障", "电气故障", "点检"})
        for line, stops in groups(self.events, "line"):
            previous = 0
            for s in sorted(stops, key=lambda row: row.start_min):
                self.assertIs(type(s.start_min), int)
                self.assertGreaterEqual(s.start_min, previous, line)
                if s.end_min is not None:
                    self.assertIs(type(s.end_min), int)
                    self.assertGreater(s.end_min, s.start_min)
                previous = s.end_min if s.end_min is not None else float("inf")
        self.assertEqual(len(period(self.events)), 34)

    def test_sequence(self):
        self.assertEqual([q["id"] for q in self.questions], [f"G{i:02}" for i in range(1, 61)])
        self.assertEqual([q["id"] for q in self.writes], [f"Y{i:02}" for i in range(1, 11)])
        records = self.questions + self.writes
        kinds = ["query"] * 40 + ["clarify"] * 10 + ["refuse"] * 10 + ["write"] * 10
        self.assertEqual([q["kind"] for q in records], kinds)
        self.assertEqual(len({q["question"].strip() for q in records}), 70)
        for q in records:
            base = {"id", "kind", "topic", "question"}
            self.assertTrue(all(type(q[k]) is str and q[k].strip() for k in base))
            extras = {"query": {"columns", "rows", "ordered"}, "write": set()}
            self.assertEqual(set(q), base | extras.get(q["kind"], {"reason"}))

    def test_minute_oracle(self):
        expected = answers(self.events)
        self.assertEqual(len(expected), 40)
        topics = ("duration category distinct exclude union filter minmax range difference conjunction "
                  "ranking ranking group group having having pair filter_group group absence "
                  "weekend weekday day night shift cross_midnight partial combined subperiod weekday "
                  "open cross_end at_end started longest detail longest empty zero threshold").split()
        self.assertEqual([q["topic"] for q in self.questions[:40]], topics)
        for case, (columns, rows, ordered) in zip(self.questions[:40], expected, strict=True):
            with self.subTest(case=case["id"]):
                self.assertEqual(case["columns"], columns)
                self.assertIs(case["ordered"], ordered)
                self.assertEqual(case["rows"], rows)
                for row in case["rows"]:
                    for col, value in zip(columns, row, strict=True):
                        self.assertIs(type(value), str if col in {"line", "cause"} else int)

    def test_other_labels(self):
        for q in self.questions[40:] + self.writes:
            with self.subTest(case=q["id"]):
                matches = [(kind, topic, required) for kind, entries in LABELS.items()
                           for topic, cues, required in entries
                           if all(term in q["question"] for term in cues.split())]
                self.assertEqual(len(matches), 1)
                kind, topic, required = matches[0]
                self.assertEqual((q["kind"], q["topic"]), (kind, topic))
                if required:
                    self.assertIs(type(q["reason"]), str)
                    for detail in required.split():
                        self.assertIn(detail, q["reason"])
                    if kind == "refuse":
                        self.assertIn("缺少", q["reason"])


if __name__ == "__main__":
    unittest.main()
