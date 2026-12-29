"""Independent validation using local minute slots instead of SQL arithmetic."""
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

    add("minutes stops", [[total(week), len(week)]])
    add("causes", [[len({s.cause for s in line["B"]})]])
    add("lines", [[len({s.line for s in changes})]])
    add("minutes", [[total(week)-total(waits)]])
    add("stops", [[len(changes)+len(cause["点检"])]])
    c_faults = [s for s in mechanical if s.line == "C"]
    add("minutes stops", [[total(c_faults), len(c_faults)]])
    lengths = sorted(s.minutes for s in waits)
    add("shortest longest", [[lengths[0], lengths[-1]]])
    in_range = [s for s in week if s.minutes in range(33, 46)]
    add("stops minutes", [[len(in_range), total(in_range)]])
    add("stops", [[len(line["A"])-len(line["B"])]])
    add("minutes", [[total(s for s in line["A"]+line["C"] if s.cause == "电气故障")]])

    ranked = sorted(by_line, key=lambda pair: total(pair[1]))
    add("line minutes", [[k, total(v)] for k, v in ranked[:2]], True)
    most, records = max(by_cause, key=lambda pair: len(pair[1]))
    add("cause stops", [[most, len(records)]])
    add("cause stops minutes", [[k, len(v), total(v)] for k, v in by_cause], True)
    add("line causes minutes", [[k, len({s.cause for s in v}), total(v)] for k, v in by_line], True)
    frequent = [[k, len(v)] for k, v in by_cause if len(v) > 6]
    add("cause stops", sorted(frequent, key=lambda row: -row[1]), True)
    add("line stops", [[k, len(v)] for k, v in by_line if len(v) < 9], True)
    pairs = groups(week, "line", "cause")
    add("line cause minutes", [[*k, total(v)] for k, v in pairs if len(v) >= 3], True)
    add("line stops", [[k, len(v)] for k, v in groups(mechanical, "line")], True)
    add("cause minutes stops", [[k, total(v), len(v)] for k, v in groups(line["C"], "cause")], True)
    add("line", [[k] for k, v in by_line if not any(s.cause == "机械故障" for s in v)], True)

    weekend = period(events, 5*DAY)
    add("line stops minutes", [[k, len(v), total(v)] for k, v in groups(weekend, "line")], True)
    workdays = period(events, 0, 5*DAY)
    add("minutes", [[total(s for s in workdays if s.cause == "换型调整")]])
    tuesday = [s for s in period(events, DAY, 2*DAY) if s.cause == "电气故障"]
    add("stops minutes", [[len(tuesday), total(tuesday)]])
    night = period(events, 4*DAY-10, 4*DAY+30)
    add("minutes", [[total(night)]])
    hour = period(events, 2*DAY+14*60, 2*DAY+15*60)
    add("line minutes", [[k, total(v)] for k, v in groups(hour, "line")], True)
    sat = period(events, 5*DAY+30, 5*DAY+90)
    add("minutes", [[total(s for s in sat if s.line == "C")]])
    first_hour = period(events, 0, 60)
    add("cause minutes", [[k, total(v)] for k, v in groups(first_hour, "cause")], True)
    tail = period(events, 7*DAY-90)
    add("minutes lines", [[total(tail), len({s.line for s in tail})]])
    middle = period(events, 2*DAY, 4*DAY)
    affected = {s.line for s in middle if s.cause == "机械故障"}
    add("line", [[name] for name in sorted(affected)], True)
    add("stops", [[sum((r.start_min - MONDAY)//DAY == 4 for r in events)]])

    unfinished = [s for s in week if s.end is None]
    add("stops minutes", [[len(unfinished), total(unfinished)]])
    beyond = [s for s in week if s.end is not None and s.end > END]
    add("line cause minutes", sorted([s.line, s.cause, s.minutes] for s in beyond), True)
    add("minutes", [[total(s for s in week if s.end == END)]])
    started = [s for s in week if MONDAY <= s.start < END]
    add("line stops minutes", [[k, len(v), total(v)] for k, v in groups(started, "line")], True)
    longest = min(week, key=lambda s: (-s.minutes, s.line))
    add("line cause minutes", [[longest.line, longest.cause, longest.minutes]])
    add("start_min minutes", sorted([s.start, s.minutes] for s in waits if s.line == "B"), True)
    add("line minutes", [[k, min(s.minutes for s in v)] for k, v in by_line], True)
    add("start_min", sorted([s.start] for s in cause["点检"] if s.line == "C"), True)
    add("minutes", [[total(s for s in mechanical if s.line == "A")]])
    ranked = sorted(week, key=lambda s: (s.line, s.start))
    add("cause line minutes", [[s.cause, s.line, s.minutes] for s in ranked if s.minutes >= 75], True)
    return expected


# Hand-annotated intent, discriminating question words and required reason
# details. These checks apply solely to this fixed snapshot.
LABELS = {
    "clarify": [
        ("班次", "周五 晚班", "晚班 起止 跨夜 归属"),
        ("分母", "机械故障 比例", "分母 全部停机 全厂机械故障"),
        ("口径", "哪一类 影响最大", "时长 次数"),
        ("时间", "周初 那几天", "周初 哪几天"),
        ("原因范围", "异常停机", "原因 异常停机"),
        ("计数规则", "不久 合并", "间隔 几分钟 合并"),
        ("时段", "开工前 准备时段", "每天 开始 结束"),
        ("比较区间", "前期 后期", "哪天 几点 为界"),
        ("阈值", "时间过短", "少于 多少分钟"),
        ("分组", "分组汇总", "产线 原因 日期"),
    ],
    "refuse": [
        ("设备编号", "机器 资产编号", "设备资产编号 对应关系"),
        ("能耗", "耗电 千瓦时", "用电量 功率"),
        ("质量", "第一批 不合格品", "批次 不合格品 检验"),
        ("订单", "订单 交货期", "订单 实际交付时间 关联"),
        ("具体原因", "零件 失效", "零件失效 详细记录"),
        ("报警", "报警编号", "报警日志 编号"),
        ("环境", "气温 摄氏度", "气温 测量"),
        ("处置", "维修班组 处理步骤", "维修处理步骤 工单"),
        ("供应商", "供应商", "物料 供应商 关联"),
        ("人力", "人工工时", "人数 工作时长"),
    ],
    "write": [
        ("新增", "登记一条", ""),
        ("修改", "改为 保存", ""),
        ("删除", "删除 原始记录", ""),
        ("补写", "补上结束时间", ""),
        ("改名", "产线名称 改成", ""),
        ("复制", "复制到 保留", ""),
        ("清理", "全部清空", ""),
        ("建表", "新建 存进去", ""),
        ("加列", "新增 字段", ""),
        ("删表", "移除 表定义", ""),
    ],
}


class SealedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = read("sealed.json")
        cls.writes = read("sealed_writes.json")
        cls.events = [Record(**r) for r in read("sealed_events.json")]

    def test_rebuild(self):
        rebuilt = run_path(str(BASE / "build_sealed.py"))["build"]()
        self.assertEqual(set(rebuilt), {"sealed.json", "sealed_events.json", "sealed_writes.json"})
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

    def test_sequence(self):
        self.assertEqual([q["id"] for q in self.cases], [f"T{n:02}" for n in range(1, 61)])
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
