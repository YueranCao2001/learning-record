"""Regression checks for independent questions, chart joins and visual summaries."""
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET

from audit_pair_v20 import flags, read, load
from plot_transfer_v21 import plot


class AuditTests(unittest.TestCase):
    source = Path(__file__).parent/"results/2026-12-17/layer-v21/scores"

    def cases(self):
        items = read(self.source/"transfer.jsonl")
        for q in items:
            q["outputs"]["parent"] = q["outputs"]["base"]
        return items

    def test_chart_join(self):
        table = flags(list(reversed(self.cases())),"late")
        self.assertEqual(len(table),96)
        bad = next(x for x in table if x["case_id"]=="triangle-v21-11-b-hl")
        self.assertEqual(bad["late"]["reads"],[97,71])
        self.assertEqual(bad["late"]["direct"],16)
        self.assertFalse(bad["late"]["direct_correct"])

    def test_wrong_image(self):
        items = self.cases()
        items[0]["image_sha256"] = "not-the-source"
        with self.assertRaises(ValueError):
            flags(items,"late")

    def test_grid(self):
        data = self.cases()
        data[0]=data[1]
        with self.assertRaises(ValueError):
            flags(data,"late")

    def test_plot(self):
        for name in ("layer-v21","pair-v20"):
            arc = self.source.parents[1]/name/"scores"
            report = load(arc/"transfer.json")
            items = read(arc/"transfer.jsonl")
            doc = plot(report,items)
            self.assertEqual(doc,(arc/"answers.svg").read_bytes())
            tree = ET.fromstring(doc)
            self.assertEqual(len(tree.findall(".//{*}rect")),197)
            report["may_check_reload"] = not report["may_check_reload"]
            with self.assertRaises(ValueError):
                plot(report,items)


if __name__=="__main__":
    unittest.main()
