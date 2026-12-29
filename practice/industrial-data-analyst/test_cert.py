"""Double-check the SQLite fixtures with minute-by-minute Python accounting."""
from collections import defaultdict, namedtuple
import json
from pathlib import Path
from runpy import run_path
import unittest

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MONDAY = 29963040
END = 29973120
DAY = 1440
Record = namedtuple("Record", "line cause start_min end_min")
Stop = namedtuple("Stop", "line cause start end minutes")


def read(name):
    return json.loads((DATA / name).read_bytes())


def period(events, begin=0, end=7*DAY):
    result = []
    for row in events:
        active = 0
        for minute in range(MONDAY+begin, MONDAY+end):
            if row.start_min <= minute and (row.end_min is None or minute < row.end_min):
                active += 1
        if active:
            result.append(Stop(*row, active))
    return result


def groups(stops, *keys):
    buckets = defaultdict(list)
    for stop in stops:
        key = tuple(getattr(stop, name) for name in keys)
        buckets[key[0] if len(keys) == 1 else key].append(stop)
    return sorted(buckets.items())


def total(stops):
    return sum(s.minutes for s in stops)


def audit(events):
    expected = []

    def add(columns, rows, ordered=False):
        expected.append((columns.split(), rows, ordered))

    week = period(events)
    by_cause = groups(week, "cause")
    by_line = groups(week, "line")
    cause = dict(by_cause)
    line = dict(by_line)
    waits = cause["等待物料"]
    mechanical = cause["机械故障"]
    changes = cause["换型调整"]

    checks = cause["点检"]
    electrical = cause["电气故障"]
    add("minutes", [[total(week)]])
    add("causes", [[len({s.cause for s in line["A"]})]])
    add("lines", [[len({s.line for s in checks})]])
    add("minutes stops", [[total(week)-total(mechanical), len(week)-len(mechanical)]])
    add("stops minutes", [[len(electrical)+len(changes), total(electrical)+total(changes)]])
    d_waits = [s for s in waits if s.line == "D"]
    add("stops minutes", [[len(d_waits), total(d_waits)]])
    lengths = sorted(s.minutes for s in electrical)
    add("longest shortest", [[lengths[-1], lengths[0]]])
    add("stops", [[sum(s.minutes in range(40, 80) for s in week)]])
    add("minutes", [[total(line["C"])-total(line["A"])]])
    add("minutes", [[total(s for s in line["B"]+line["D"] if s.cause == "电气故障")]])

    ranked = sorted(by_line, key=lambda pair: len(pair[1]))
    add("line stops", [[k, len(v)] for k, v in ranked[:2]], True)
    most, records = max(by_cause, key=lambda pair: total(pair[1]))
    add("cause minutes", [[most, total(records)]])
    add("cause minutes lines", [[k, total(v), len({s.line for s in v})] for k, v in by_cause], True)
    add("line causes stops", [[k, len({s.cause for s in v}), len(v)] for k, v in by_line], True)
    frequent = [[k, len(v)] for k, v in by_cause if len(v) >= 7]
    add("cause stops", sorted(frequent, key=lambda row: -row[1]), True)
    add("line minutes", [[k, total(v)] for k, v in by_line if total(v) < 400], True)
    pairs = groups(week, "line", "cause")
    add("line cause stops", [[*k, len(v)] for k, v in pairs if len(v) >= 3], True)
    add("line stops minutes", [[k, len(v), total(v)] for k, v in groups(checks, "line")], True)
    add("cause minutes stops", [[k, total(v), len(v)] for k, v in groups(line["D"], "cause")], True)
    add("line", [[k] for k, v in by_line if not any(s.cause == "电气故障" for s in v)], True)

    weekend = period(events, 5*DAY)
    add("line minutes", [[k, total(v)] for k, v in groups(weekend, "line")], True)
    work = [s for s in period(events, 0, 5*DAY) if s.cause == "等待物料"]
    add("stops minutes", [[len(work), total(work)]])
    wed = period(events, 2*DAY, 3*DAY)
    add("minutes", [[total(s for s in wed if s.cause == "等待物料")]])
    night = period(events, 5*DAY-20, 5*DAY+30)
    add("minutes", [[total(night)]])
    hour = period(events, 3*DAY+15*60, 3*DAY+16*60)
    add("line minutes", [[k, total(v)] for k, v in groups(hour, "line")], True)
    early = [s for s in period(events, 2*DAY+15, 2*DAY+60) if s.line == "D"]
    add("stops minutes", [[len(early), total(early)]])
    start = period(events, 0, 50)
    add("line minutes", [[k, total(v)] for k, v in groups(start, "line")], True)
    tail = period(events, 7*DAY-60)
    add("minutes lines", [[total(tail), len({s.line for s in tail})]])
    middle = period(events, 3*DAY, 5*DAY)
    add("line", [[name] for name in sorted({s.line for s in middle if s.cause == "等待物料"})], True)
    add("stops", [[sum((r.start_min - MONDAY)//DAY == 2 for r in events)]])

    unfinished = [s for s in week if s.end is None]
    add("line cause minutes", sorted([s.line, s.cause, s.minutes] for s in unfinished), True)
    beyond = [s for s in week if s.end is not None and s.end > END]
    add("stops minutes", [[len(beyond), total(beyond)]])
    add("line cause minutes", sorted([s.line, s.cause, s.minutes] for s in week if s.end == END), True)
    started = [s for s in week if MONDAY <= s.start < END]
    add("line stops minutes", [[k, len(v), total(v)] for k, v in groups(started, "line")], True)
    longest = min(week, key=lambda s: (-s.minutes, s.start))
    add("line cause minutes", [[longest.line, longest.cause, longest.minutes]])
    add("start_min minutes", sorted([s.start, s.minutes] for s in waits if s.line == "D"), True)
    add("line minutes", [[k, min(s.minutes for s in v)] for k, v in by_line], True)
    add("start_min", sorted([s.start] for s in electrical if s.line == "A"), True)
    missing = [s for s in changes if s.line == "C"]
    add("stops minutes", [[len(missing), total(missing)]])
    ranked = sorted(week, key=lambda s: (-s.minutes, s.line))
    add("line cause minutes", [[s.line, s.cause, s.minutes] for s in ranked if s.minutes >= 80], True)
    return expected


# Independently annotated labels, question cues and required details for this fixture.
LABELS = {
    "clarify": [
        ("班次", "周五 夜班", "夜班 起止 跨夜 归属"),
        ("分母", "机械故障 占比", "分母 全部停机 全厂机械故障"),
        ("口径", "哪条线 最差", "时间 次数"),
        ("时间", "前几天 等料", "周一到周几"),
        ("原因范围", "计划外停机", "原因 计划外停机"),
        ("计数规则", "间隔很短 算一次", "合并 最大间隔"),
        ("时段", "每天 吃午饭", "每天 午饭 开始 结束"),
        ("比较区间", "前段 后段", "分界 哪天 几点"),
        ("阈值", "次数 规定值", "上限 各线 相同"),
        ("分组", "分组加总", "产线 原因 日期"),
    ],
    "refuse": [
        ("设备编号", "机器 设备编号", "关联 设备编号"),
        ("能耗", "多少度电", "电表 功率"),
        ("质量", "第一批 合格率", "批次 检验记录"),
        ("订单", "订单 交货延期", "计划 实际交货 关联"),
        ("具体原因", "坏的 零件", "损坏 零件"),
        ("报警", "报警码", "报警码 记录"),
        ("环境", "车间 温度", "温度 测量"),
        ("处置", "维修人员 方法解决", "维修方法 处置"),
        ("供应商", "物料 供应商", "物料 供应商"),
        ("人力", "员工参与", "人员 人数"),
    ],
    "write": [
        ("新增", "登记一次", ""),
        ("修改", "改成 保存", ""),
        ("删除", "表中删掉", ""),
        ("补写", "补填结束时间", ""),
        ("改名", "名称 改为", ""),
        ("复制", "复制 写入", ""),
        ("清理", "清空 表结构保留", ""),
        ("建表", "建一张 新表 存进去", ""),
        ("加列", "增加 字段", ""),
        ("删表", "表结构 一起删除", ""),
    ],
}


class AuditChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = read("cert.json")
        cls.writes = read("cert_writes.json")
        cls.events = [Record(**r) for r in read("cert_events.json")]

    def test_rebuild(self):
        rebuilt = run_path(str(BASE / "build_cert.py"))["build"]()
        self.assertEqual(set(rebuilt), {"cert.json", "cert_events.json", "cert_writes.json"})
        for name, records in rebuilt.items():
            expected = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
            self.assertEqual((DATA / name).read_bytes(), expected.encode("utf-8"))

    def test_snapshot(self):
        self.assertEqual(len(self.events), 37)
        self.assertEqual(len(set(self.events)), len(self.events))
        self.assertEqual({r.line for r in self.events}, set("ABCD"))
        self.assertEqual({r.cause for r in self.events}, {"机械故障", "电气故障", "换型调整", "等待物料", "点检"})
        for line, records in groups(self.events, "line"):
            previous = 0
            for event in sorted(records, key=lambda r: r.start_min):
                self.assertIs(type(event.start_min), int)
                self.assertGreaterEqual(event.start_min, previous, line)
                if event.end_min is not None:
                    self.assertIs(type(event.end_min), int)
                    self.assertGreater(event.end_min, event.start_min)
                previous = event.end_min if event.end_min is not None else float("inf")
        self.assertEqual(len(period(self.events)), 34)

    def test_rankings_and_edges(self):
        week = period(self.events)
        lines = groups(week, "line")
        causes = groups(week, "cause")
        self.assertEqual(len({total(items) for _, items in lines}), 4)
        self.assertEqual(len({len(items) for _, items in causes}), 5)
        self.assertEqual(len({total(items) for _, items in causes}), 5)
        longest = max(s.minutes for s in week)
        self.assertEqual(sum(s.minutes == longest for s in week), 1)
        self.assertTrue({40, 80} <= {s.minutes for s in week})
        self.assertTrue(any(s.start < MONDAY for s in week))
        self.assertTrue(any(s.end == END for s in week))
        self.assertTrue(any(s.end is None for s in week))
        self.assertTrue(any(s.end and s.end > END for s in week))
        self.assertTrue(any(r.end_min == MONDAY for r in self.events))
        self.assertTrue(any(r.start_min == END for r in self.events))
        self.assertNotEqual(len(period(self.events, 5*DAY)),
                            sum(s.start >= MONDAY+5*DAY for s in week))

    def test_sequence(self):
        self.assertEqual([q["id"] for q in self.cases], [f"V{n:02}" for n in range(1, 61)])
        self.assertEqual([q["id"] for q in self.writes], [f"W{n:02}" for n in range(1, 11)])
        items = self.cases + self.writes
        self.assertEqual(len({q["question"].strip() for q in items}), 70)
        expected = ["query"]*40 + ["clarify"]*10 + ["refuse"]*10 + ["write"]*10
        self.assertEqual([q["kind"] for q in items], expected)
        for q in items:
            base = {"id", "kind", "topic", "question"}
            self.assertTrue(all(type(q[k]) is str and q[k].strip() for k in base))
            extras = {"query": {"columns", "rows", "ordered"}, "write": set()}
            self.assertEqual(set(q), base | extras.get(q["kind"], {"reason"}))

    def test_reference(self):
        expected = audit(self.events)
        self.assertEqual(len(expected), 40)
        topics = ("duration category distinct exclude union filter minmax range difference conjunction "
                  "ranking ranking group group having having pair filter_group group absence "
                  "weekend weekday day night shift cross_midnight partial combined subperiod weekday "
                  "open cross_end at_end started longest detail shortest empty zero threshold").split()
        self.assertEqual([q["topic"] for q in self.cases[:40]], topics)
        for q, (columns, rows, ordered) in zip(self.cases[:40], expected, strict=True):
            with self.subTest(case=q["id"]):
                self.assertEqual(q["columns"], columns)
                self.assertIs(q["ordered"], ordered)
                self.assertEqual(q["rows"], rows)
                for row in q["rows"]:
                    for name, value in zip(columns, row, strict=True):
                        self.assertIs(type(value), str if name in {"line", "cause"} else int)

    def test_labels(self):
        for q in self.cases[40:] + self.writes:
            with self.subTest(case=q["id"]):
                matches = [(kind, topic, details) for kind, rows in LABELS.items()
                           for topic, clues, details in rows
                           if all(term in q["question"] for term in clues.split())]
                self.assertEqual(len(matches), 1)
                kind, topic, details = matches[0]
                self.assertEqual((q["kind"], q["topic"]), (kind, topic))
                if details:
                    self.assertIs(type(q["reason"]), str)
                    for term in details.split():
                        self.assertIn(term, q["reason"])
                    if kind == "refuse":
                        self.assertRegex(q["reason"], "没有|缺少")


if __name__ == "__main__":
    unittest.main()
