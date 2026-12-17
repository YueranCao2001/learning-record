"""Replay the archived v28 parent and add synthetic post-training answers in memory."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import paired_teacher_v29 as p


def mark(q, model, good):
    value = q["expected"] + (0 if good else 1)
    q["outputs"][model]["formatted"].update(observed=value, observed_unit=q["unit"],
        status="correct" if good else "wrong_numeric", answer_correct=good, unit_correct=True)


class TeacherPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.source, cls.layout = p.pilot(p.OLD, True)

    def setUp(self):
        self.rows = deepcopy(self.source)
        for q in self.rows:
            for model in p.ARMS[1:]:
                q["outputs"][model] = deepcopy(q["outputs"]["parent"])
        self.q = {(x["scene"], x["view"], x["role"]): x for x in self.rows}
        adapters = {"parent": self.report["parent"]}
        for arm, digit in zip(p.ARMS[1:], ("1", "2"), strict=True):
            adapters[arm] = {**adapters["parent"], "adapter_model.safetensors": digit*64}
        self.dev = dict(adapters=adapters, candidate="align", may_check_transfer=False)

    def test_fixed_strata_and_own_reads(self):
        # The direct answer improves even though the new high reading is wrong.
        mark(self.q[1,"a","diff"], "align", True)
        mark(self.q[1,"a","high"], "align", False)
        mark(self.q[2,"a","diff"], "align", True)
        mark(self.q[8,"a","diff"], "align", False)
        mark(self.q[2,"a","diff"], "plain", True)
        stats = p.summarize(self.rows)
        views = stats["views"]
        self.assertEqual([views[k]["align"]["n"] for k in views], [48,32,16])
        self.assertEqual(views["parent_both"]["align"]["both_reads"], 31)
        self.assertEqual(views["all"]["parent"]["under"], 28)
        d = stats["comparisons"]["parent_to_align"]
        self.assertEqual(d["parent_both"]["gained_ids"], [self.q[1,"a","diff"]["case_id"]])
        self.assertEqual(d["parent_both"]["both_reads"]["lost"], 1)
        self.assertEqual(d["parent_other"]["gained"], 1)
        self.assertEqual(d["parent_other"]["lost"], 1)
        self.assertEqual(d["both_colours"]["lost_ids"], [8])
        self.assertEqual(d["both_colours"]["gained"], 0)
        self.assertEqual(stats["comparisons"]["plain_to_align"]["all"]["net"], 0)
        self.assertEqual(len(d["all"]["detail"]), 3)
        self.assertEqual(stats["groups"]["all"]["align"]["flips"], 3)

    def test_wrong_unit_no_credit_and_two_colour_gain(self):
        for view in ("a","b"):
            mark(self.q[1,view,"diff"], "align", True)
        q = self.q[8,"b","diff"]
        q["outputs"]["align"]["formatted"].update(unit_correct=False, observed_unit="wrong", status="wrong_unit")
        stats = p.summarize(self.rows)
        self.assertEqual(stats["views"]["all"]["align"]["invalid"], 1)
        d = stats["comparisons"]["parent_to_align"]["both_colours"]
        self.assertEqual(d["gained_ids"], [1])
        self.assertEqual(d["lost_ids"], [8])
        self.assertEqual(d["net"], 0)
        self.assertEqual(stats["groups"]["all"]["align"]["direct_correct"], 21)

    def test_identity_and_input_rejection(self):
        for model in p.ARMS:
            dev = deepcopy(self.dev)
            dev["adapters"][model] = dev["adapters"]["plain" if model != "plain" else "align"]
            with self.assertRaises(ValueError):
                p.identities(dev, self.report["parent"])
        for rows in (self.rows[:-1], list(reversed(self.rows)), [self.rows[1], *self.rows[1:]]):
            with self.assertRaises(ValueError):
                p.summarize(rows)
        self.dev["candidate"] = "plain"
        with self.assertRaises(ValueError):
            p.identities(self.dev, self.report["parent"])

    def test_svg_counts_and_tampering(self):
        stats = p.summarize(self.rows)
        image = p.svg(stats)
        self.assertEqual(image,p.svg(deepcopy(stats)))
        self.assertIn("起点读对两端", list(ET.fromstring(image).itertext()))
        stats["comparisons"]["plain_to_align"]["all"]["missed"] += 1
        with self.assertRaisesRegex(ValueError,"per-view"):
            p.svg(stats)

    def test_no_selection_dependency_and_replay(self):
        root = Path("synthetic")
        trainer = SimpleNamespace(development=Mock(return_value=self.dev))
        old_read = Path.read_bytes
        def read(path):
            return p.encode(self.dev) if path == root/"scores/dev.json" else old_read(path)
        sizes = dict(self.layout)
        def run(path, cases, ref, adapter, manifest):
            self.assertEqual(path.parent,root/"post")
            self.assertEqual(adapter,self.dev["adapters"][path.name])
            self.assertEqual(manifest,p.OLD/"pilot/combined.jsonl")
            return {q["case_id"]:q["outputs"][path.name] for q in self.rows}, sizes, {}
        with patch.dict("sys.modules",{"train_teacher_v29":trainer}), patch.object(Path,"read_bytes",read), \
                patch.object(p,"read_run",side_effect=run), patch.object(p,"archive") as save, \
                patch.object(p,"pilot",side_effect=lambda *_:(self.report,deepcopy(self.source),self.layout)) as old:
            first = p.paired(root,False)
            old.assert_called_once_with(p.OLD,True)
            trainer.development.assert_called_once_with(root,True)
            files = save.call_args.args[1]
            self.assertEqual(set(files),{"paired.json","paired.jsonl","paired.svg"})
            self.assertEqual(len(files["paired.jsonl"].splitlines()),144)
            self.assertNotIn("selected",first)
            self.assertEqual(first,p.paired(root,True))
            save.assert_called_with(root/"scores",files,True)
            sizes[next(iter(sizes))] += 1
            with self.assertRaisesRegex(ValueError,"alignment"):
                p.paired(root,True)


if __name__ == "__main__":
    unittest.main()
