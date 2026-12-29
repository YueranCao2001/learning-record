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

    add("stops minutes", [[len(week), total(week)]])
    add("causes", [[len({s.cause for s in line["D"]})]])
    add("lines", [[len({s.line for s in mechanical})]])
    electrical = cause["电气故障"]
    add("stops minutes", [[len(week)-len(electrical), total(week)-total(electrical)]])
    add("minutes", [[total(mechanical)+total(waits)]])
    b_changes = [s for s in changes if s.line == "B"]
    add("stops minutes", [[len(b_changes), total(b_changes)]])
    lengths = sorted(s.minutes for s in line["A"])
    add("shortest longest", [[lengths[0], lengths[-1]]])
    add("minutes", [[total(s for s in week if s.minutes in range(30, 61))]])
    add("minutes", [[total(line["D"])-total(line["B"])]])
    faults = [s for s in line["A"]+line["C"] if s.cause == "机械故障"]
    add("stops minutes", [[len(faults), total(faults)]])

    ranked = sorted(by_line, key=lambda pair: -total(pair[1]))
    add("line minutes", [[k, total(v)] for k, v in ranked[:3]], True)
    least, records = min(by_cause, key=lambda pair: len(pair[1]))
    add("cause stops", [[least, len(records)]])
    add("cause lines stops", [[k, len({s.line for s in v}), len(v)] for k, v in by_cause], True)
    add("line minutes causes", [[k, total(v), len({s.cause for s in v})] for k, v in by_line], True)
    long = [[k, total(v)] for k, v in by_cause if total(v) >= 250]
    add("cause minutes", sorted(long, key=lambda row: -row[1]), True)
    add("line stops", [[k, len(v)] for k, v in by_line if len(v) >= 10], True)
    pairs = groups(week, "line", "cause")
    add("line cause minutes", [[*k, total(v)] for k, v in pairs if total(v) > 150], True)
    add("line minutes", [[k, total(v)] for k, v in groups(changes, "line")], True)
    a_counts = [[k, len(v), total(v)] for k, v in groups(line["A"], "cause")]
    add("cause stops minutes", sorted(a_counts, key=lambda row: (-row[1], row[0])), True)
    add("line", [[k] for k, v in by_line if not any(s.cause == "等待物料" for s in v)], True)

    weekend = period(events, 5*DAY)
    add("cause stops minutes", [[k, len(v), total(v)] for k, v in groups(weekend, "cause")], True)
    workdays = period(events, 0, 5*DAY)
    add("minutes stops", [[total(workdays), len(workdays)]])
    wednesday = [s for s in period(events, 2*DAY, 3*DAY) if s.cause == "电气故障"]
    add("minutes stops", [[total(wednesday), len(wednesday)]])
    night = period(events, 2*DAY-20, 2*DAY+20)
    add("stops minutes", [[len(night), total(night)]])
    hour = period(events, 3*DAY+10*60, 3*DAY+11*60)
    add("line minutes", [[k, total(v)] for k, v in groups(hour, "line")], True)
    sat = period(events, 5*DAY, 5*DAY+30)
    add("minutes", [[total(s for s in sat if s.line == "A")]])
    start = period(events, 0, 40)
    add("line minutes", [[k, total(v)] for k, v in groups(start, "line")], True)
    tail = period(events, 7*DAY-90)
    add("lines minutes", [[len({s.line for s in tail}), total(tail)]])
    middle = period(events, DAY, 3*DAY)
    add("cause", [[name] for name in sorted({s.cause for s in middle})], True)
    add("stops", [[sum((r.start_min - MONDAY)//DAY in {5, 6} for r in events)]])

    unfinished = [s for s in week if s.end is None]
    add("line minutes", sorted([s.line, s.minutes] for s in unfinished), True)
    beyond = [s for s in week if s.end is not None and s.end > END]
    add("line cause minutes", sorted([s.line, s.cause, s.minutes] for s in beyond), True)
    add("line minutes", sorted([s.line, s.minutes] for s in week if s.end == END), True)
    started = [s for s in week if MONDAY <= s.start < END]
    add("cause stops minutes", [[k, len(v), total(v)] for k, v in groups(started, "cause")], True)
    longest = min(week, key=lambda s: (-s.minutes, s.line))
    add("line minutes cause", [[longest.line, longest.minutes, longest.cause]])
    add("start_min minutes", sorted([s.start, s.minutes] for s in electrical if s.line == "C"), True)
    add("cause minutes", [[k, min(s.minutes for s in v)] for k, v in by_cause], True)
    add("start_min", sorted([s.start] for s in mechanical if s.line == "D"), True)
    missing = [s for s in changes if s.line == "A"]
    add("minutes stops", [[total(missing), len(missing)]])
    ranked = sorted(week, key=lambda s: (s.line, s.start))
    add("line cause minutes", [[s.line, s.cause, s.minutes] for s in ranked if s.minutes >= 90], True)
    return expected


# Annotated independently of the builder. Each fixed prompt must resolve to
# one label, and the expected reason must identify the actual missing details.
LABELS = {
    "clarify": [
        ("班次", "周二 早班", "早班 开始 结束"),
        ("分母", "电气故障 百分之几", "分母 所有停机 全厂电气故障"),
        ("口径", "哪条线 最突出", "时长 次数"),
        ("时间", "靠近周末 那几天", "哪天到哪天"),
        ("原因范围", "正常生产安排", "原因 正常生产安排"),
        ("计数规则", "一小会儿 同一次", "合并 最大间隔 几分钟"),
        ("时段", "每天下午 休息时间", "每天下午 起止"),
        ("比较区间", "两个阶段", "分界 哪一天 几点"),
        ("阈值", "累计停机分钟 限额", "上限 各线 共用"),
        ("分组", "按组统计", "产线 原因 日期"),
    ],
    "refuse": [
        ("设备编号", "设备 资产编码", "对应 设备资产编码"),
        ("能耗", "消耗 度电", "用电计量 功率"),
        ("质量", "首批 质量检验", "批次 检验结果"),
        ("订单", "生产订单 按期完工", "订单计划 实际完工 关联"),
        ("具体原因", "失灵 零部件", "故障零部件 名称"),
        ("报警", "报警代码", "报警代码 报警记录"),
        ("环境", "车间温度", "温度 监测"),
        ("处置", "维修人员 排除故障", "维修过程 操作记录"),
        ("供应商", "负责供料 厂商", "物料 供应商"),
        ("人力", "几名 操作人员", "人员 人数"),
    ],
    "write": [
        ("新增", "补录进", ""),
        ("修改", "更正成 保存", ""),
        ("删除", "删除 所有电气故障记录", ""),
        ("补写", "结束时间 填为", ""),
        ("改名", "名称 换成", ""),
        ("复制", "复制 写到", ""),
        ("清理", "保留 每一行 清除", ""),
        ("建表", "创建 新表 保存", ""),
        ("加列", "新列 列名", ""),
        ("删表", "整张 表结构 删除", ""),
    ],
}


class AuditChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = read("audit.json")
        cls.writes = read("audit_writes.json")
        cls.events = [Record(**r) for r in read("audit_events.json")]

    def test_rebuild(self):
        rebuilt = run_path(str(BASE / "build_audit_cases.py"))["build"]()
        self.assertEqual(set(rebuilt), {"audit.json", "audit_events.json", "audit_writes.json"})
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
        self.assertTrue({30, 60, 90} <= {s.minutes for s in week})
        self.assertTrue(any(s.start < MONDAY for s in week))
        self.assertTrue(any(s.end == END for s in week))
        self.assertTrue(any(s.end is None for s in week))
        self.assertTrue(any(s.end and s.end > END for s in week))
        self.assertTrue(any(r.end_min == MONDAY for r in self.events))
        self.assertTrue(any(r.start_min == END for r in self.events))
        self.assertNotEqual(len(period(self.events, 5*DAY)),
                            sum(s.start >= MONDAY+5*DAY for s in week))

    def test_sequence(self):
        self.assertEqual([q["id"] for q in self.cases], [f"U{n:02}" for n in range(1, 61)])
        self.assertEqual([q["id"] for q in self.writes], [f"Z{n:02}" for n in range(1, 11)])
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
