"""Check archived short-gap inputs without importing a renderer or loading a model."""

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import unittest


DAY = Path(__file__).resolve().parent / "results/2026-12-14"
OLD = DAY / "v3/data"
NEW = DAY / "v3-gap/data"
CELLS = set(product(("bar", "line"), (10, 20), (False, True)))


def rows(folder, name="manifest"):
    path = folder / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def cell(row):
    return row["chart_type"], row["tick_step"], row["value_labels"]


def short(row):
    high, low = row["operands"]
    return 0 < high - low < row["tick_step"]


class GapData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before, cls.after = (rows(d / "train") for d in (OLD, NEW))
        cls.fresh = rows(NEW / "fresh")
        cls.probes = rows(NEW / "fresh", "probes")

    def test_training_distribution(self):
        for data, count, axis_count, single_digit in ((self.before, 2, 1, 2), (self.after, 17, 9, 10)):
            self.assertEqual(Counter(r["task"] for r in data), dict(difference=48, read=32, highest=16))
            self.assertEqual(len({r["image_sha256"] for r in data}), 96)
            diff = [r for r in data if r["task"] == "difference"]
            self.assertEqual(sum(short(r) for r in diff), count)
            self.assertEqual(sum(not r["value_labels"] for r in diff), 24)
            self.assertEqual(sum(short(r) and not r["value_labels"] for r in diff), axis_count)
            self.assertEqual(sum(r["expected"] < 10 for r in diff), single_digit)
            self.assertEqual(sum(r["expected"] == r["tick_step"] for r in diff), 7)

    def test_training_edits(self):
        edited = []
        for old, new in zip(self.before, self.after, strict=True):
            if old == new:
                continue
            edited.append(new)
            self.assertEqual(old | {k: new[k] for k in ("image_sha256", "values", "operands", "expected")}, new)
            self.assertNotEqual(old["image_sha256"], new["image_sha256"])
            self.assertNotEqual(old["values"], new["values"])
            self.assertEqual((new["task"], new["position"]), ("difference", "nonmidpoint"))
            self.assertTrue(short(new))
            self.assertEqual(new["expected"], new["operands"][0] - new["operands"][1])
            for x, y in zip(old["operands"], new["operands"], strict=True):
                self.assertEqual(new["values"][old["values"].index(x)], y)
        self.assertEqual(Counter(map(cell, edited)), {c: 2 for c in CELLS})
        self.assertEqual(Counter(r["pair_kind"] for r in edited), dict(value_change=8, palette_change=8))
        self.assertEqual(sorted(Counter(r["pair_id"] for r in edited).values()), [2] * 8)

    def test_training_auxiliary_reads(self):
        charts = {a["case_id"]: (a, b) for a, b in zip(self.before, self.after, strict=True)}
        for arm in ("control", "operands"):
            before, after = (rows(d / "train", f"{arm}-aux") for d in (OLD, NEW))
            self.assertEqual(len(before), 96)
            for old, new in zip(before, after, strict=True):
                self.assertEqual(old | {k: new[k] for k in ("image_sha256", "expected")}, new)
                key, role = new["case_id"].rsplit("-", 1)
                a, b = charts[key]
                self.assertEqual(new["image_sha256"], b["image_sha256"])
                self.assertEqual(new["expected"], b["values"][a["values"].index(old["expected"])])
                self.assertEqual(len(str(new["expected"])), len(str(old["expected"])))
                if arm == "operands":
                    self.assertEqual(new["read_label"], b["operand_labels"][("high", "low").index(role)])
                else:
                    self.assertNotIn(new["read_label"], b["operand_labels"])

    def test_fresh_contrasts(self):
        groups = defaultdict(list)
        for row in self.fresh:
            groups[row["pair_id"]].append(row)
        self.assertEqual(len(groups), 12)
        moved, coverage = Counter(), Counter()
        for a, b in groups.values():
            varying = ("case_id", "image_path", "image_sha256", "values", "expected")
            if a["task"] == "difference":
                varying += ("operands",)
            self.assertEqual(a | {k: b[k] for k in varying}, b)
            changes = [(x, y) for x, y in zip(a["values"], b["values"], strict=True) if x != y]
            self.assertEqual(len(changes), 1)
            if a["task"] == "read":
                self.assertEqual(changes, [(a["expected"], b["expected"])])
                continue
            delta = list(zip(a["operands"], b["operands"], strict=True))
            self.assertEqual([pair for pair in delta if pair[0] != pair[1]], changes)
            moved[delta.index(changes[0])] += 1
            self.assertNotEqual(short(a), short(b))
            for r in (a, b):
                coverage[cell(r), short(r)] += 1
        self.assertEqual(coverage, Counter(product(CELLS, (False, True))))
        self.assertEqual(moved, {0: 4, 1: 4})

    def test_fresh_answers_and_probes(self):
        receipt = json.loads((NEW / "data-receipt.json").read_bytes())
        labels = {s["group"]: s["labels"] for s in receipt["splits"]["fresh"]["sources"]}
        probes = {r["case_id"]: r for r in self.probes}
        self.assertEqual(len(self.probes), 32)
        for r in self.fresh:
            series = dict(zip(labels[r["source_group"]], r["values"], strict=True))
            if r["task"] == "read":
                self.assertEqual(r["expected"], series[r["read_label"]])
                continue
            high, low = r["operand_labels"]
            self.assertEqual(r["operands"], [series[high], series[low]])
            self.assertEqual(r["expected"], series[high] - series[low])
            for role, label in (("high", high), ("low", low)):
                probe = probes.pop(f"{r['case_id']}-{role}")
                self.assertEqual((probe["read_label"], probe["expected"]), (label, series[label]))
                for key in ("image_sha256", "unit", "split"):
                    self.assertEqual(probe[key], r[key])
        self.assertFalse(probes)

    def test_fresh_is_separate(self):
        prior = self.before + self.after + rows(OLD / "dev") + rows(OLD / "dev", "probes")
        for root, arm in product((OLD, NEW), ("control", "operands")):
            prior += rows(root / "train", f"{arm}-aux")
        self.assertEqual(len({r["image_sha256"] for r in self.fresh}), 24)
        self.assertEqual({r["split"] for r in self.fresh + self.probes}, {"dev"})
        for field in ("question", "image_sha256", "template_family", "source_group"):
            self.assertTrue({r[field] for r in prior}.isdisjoint(r[field] for r in self.fresh + self.probes))
        self.assertTrue({tuple(r["values"]) for r in prior if "values" in r}
                        .isdisjoint(tuple(r["values"]) for r in self.fresh))


if __name__ == "__main__":
    unittest.main()
