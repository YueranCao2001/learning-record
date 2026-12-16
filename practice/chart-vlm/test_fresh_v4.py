"""Test the fresh synthetic holdout with the archived render environment, never the model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest

try:
    import build_fresh_v4 as panel
except ModuleNotFoundError as exc:
    if exc.name != "PIL":
        raise
    panel = None


@unittest.skipIf(panel is None, "Pillow required")
class FreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        if not font.is_file() or panel.PIL.__version__ != "13.0.0":
            raise unittest.SkipTest("requires the pinned Pillow and msyh.ttc")
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name) / "replay"
        panel.freeze(root, font)
        cls.info = json.loads((root / "input-freeze.json").read_bytes())
        cls.folder = root / "data/holdout"
        cls.cases = panel.read_cases(cls.folder / "manifest.jsonl")
        cls.probes = panel.read_cases(cls.folder / "probes.jsonl")
        cls.first = next(iter(cls.cases.values()))
        cls.source = panel.SOURCES["bar"][0]

    def test_rebuild_and_denominators(self):
        self.assertEqual(self.info["rebuild_identical_files"], 51)
        self.assertEqual(self.info["points_checked"], 240)
        self.assertFalse(any(self.info["isolation"]["intersections"].values()))
        counts = self.info["group_counts"]
        self.assertEqual([counts[k] for k in ("all", "difference", "read", "highest", "probes")],
                         [48, 16, 16, 16, 32])
        for labelled in (False, True):
            subset = [r for r in self.cases.values() if r["task"] == "difference"
                      and r["value_labels"] == labelled]
            for delta, count in ((-1, 3), (0, 2), (1, 3)):
                rows = [r for r in subset if (r["expected"] > r["tick_step"]) -
                        (r["expected"] < r["tick_step"]) == delta]
                self.assertEqual(len(rows), count)
                self.assertEqual({r["chart_type"] for r in rows}, {"bar", "line"})

    def test_no_seen_inputs(self):
        rows = list((self.cases | self.probes).values())
        for key in ("image_sha256", "question", "source_group", "template_family", "values"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overlap"):
                panel.isolation(rows, [{key: self.first[key]}])

    def test_reject_bad_pixels_labels_and_reference(self):
        for fields in ({"values": self.first["values"][::-1]}, {"expected": 0},
                       {"image_sha256": "0" * 64}, {"value_labels": True}, {"unit": None}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                panel.audit_chart(self.folder, self.first | fields, self.source)

    def test_reject_incomplete_probes(self):
        missing = self.probes.copy()
        missing.popitem()
        with self.assertRaises((KeyError, ValueError)):
            panel.group_cases(self.cases, missing)

    def test_reject_palette_change_in_value_pair(self):
        bad = self.cases.copy()
        bad[self.first["case_id"]] = self.first | {"color": panel.PALETTE[1]}
        with self.assertRaises(ValueError):
            panel.check_pairs(bad)


if __name__ == "__main__":
    unittest.main()
