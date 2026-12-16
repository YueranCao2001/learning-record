"""Validate the deterministic v5 render, history separation and precommitted question mix."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest

try:
    import build_fresh_v5 as panel
except ModuleNotFoundError as exc:
    if exc.name != "PIL":
        raise
    panel = None

COMBINED = "92de14e2c170be9bef1f366bebe42843d16c85056d3138c519b2529cb7658b27"


@unittest.skipIf(panel is None, "Pillow required")
class FreshV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        if not font.is_file() or panel.PIL.__version__ != "13.0.0":
            raise unittest.SkipTest("requires the pinned Pillow and msyh.ttc")
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name) / "v5"
        panel.freeze(root, font)
        cls.info = json.loads((root/"input-freeze.json").read_bytes())
        cls.folder = root / "data/holdout"
        cls.cases = panel.read_cases(cls.folder/"manifest.jsonl")
        cls.probes = panel.read_cases(cls.folder/"probes.jsonl")
        cls.rows = list((cls.cases | cls.probes).values())
        cls.first = cls.rows[0]

    def test_frozen_inputs(self):
        self.assertEqual(self.info["files_sha256"]["combined.jsonl"], COMBINED)
        self.assertEqual(self.info["rebuild_identical_files"], 51)
        self.assertEqual(self.info["points_checked"], 240)
        groups = self.info["group_counts"]
        self.assertEqual([groups[k] for k in ("all", "probes", "difference", "read", "highest")],
                         [48, 32, 16, 16, 16])
        self.assertEqual(len(self.info["isolation"]["manifests_sha256"]), 43)
        self.assertFalse(any(self.info["isolation"]["intersections"].values()))

    def test_strata_by_annotation_and_chart(self):
        for label in (True, False):
            for kind, n in (("short", 3), ("equal", 2), ("long", 3)):
                cases = [r for r in self.cases.values() if r["task"] == "difference" and r["value_labels"] == label
                         and panel.v4.gap(r["expected"], r["tick_step"]) == kind]
                self.assertEqual(n, len(cases))
                self.assertEqual({r["chart_type"] for r in cases}, {"bar", "line"})

    def test_no_cross_panel_leakage(self):
        source = panel.SOURCES["bar"][0]
        extra = [{k: self.first[k]} for k in (*panel.FIELDS, "values")]
        extra.extend(({"title": source.title}, {"labels": source.labels}))
        for example in extra:
            with self.subTest(field=next(iter(example))), self.assertRaisesRegex(ValueError, "overlap"):
                panel.isolation(self.rows, extra=[example])
        self.assertFalse(any(panel.isolation(self.rows, extra=[{"question": "additional input"}])
                             ["intersections"].values()))

    def test_partial_inputs_or_corrupt_pairs(self):
        with self.assertRaises(ValueError):
            panel.isolation(self.rows[:-1])
        missing = self.probes.copy()
        missing.popitem()
        with self.assertRaises((ValueError, KeyError)):
            panel.group_cases(self.cases, missing)
        bad = self.cases.copy()
        bad[self.first["case_id"]] = self.first | {"color": panel.PALETTE[1]}
        with self.assertRaises(ValueError):
            panel.check_pairs(bad)

    def test_render_rejects_label_or_reference_change(self):
        for field in ({"values": self.first["values"][::-1]}, {"value_labels": True},
                      {"expected": -1}, {"operands": [1, 1]}, {"color": panel.PALETTE[1]}):
            with self.subTest(field=next(iter(field))), self.assertRaises(ValueError):
                panel.check_pixels(self.folder/self.first["image_path"], self.first | field, panel.SOURCES["bar"][0])


if __name__ == "__main__":
    unittest.main()
