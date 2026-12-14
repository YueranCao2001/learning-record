"""Check the archived development evidence without weights, generated PNGs or a GPU."""

import hashlib
import json
import unittest

from repeat_point_dev import compare, subset
from run_point_dev import ARCHIVE, MODELS, PROJECT, frozen
from score_dev import read_cases
from score_point_dev import evaluate


class PointEvidence(unittest.TestCase):
    def test_geometry_receipt(self):
        render = json.loads((ARCHIVE / "render.json").read_bytes())
        for path, key in ((PROJECT / "check_point_render.py", "script_sha256"),
                          (ARCHIVE / "data/data-receipt.json", "receipt_sha256")):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), render[key])
        self.assertEqual((render["charts"], render["checked_positions"], render["outside_mask_pixels"]),
                         (32, 160, 0))
        self.assertEqual(len(render["edges"]), 32)
        self.assertTrue(all(row["changed_pixels"] > 0 for row in render["edges"]))

    def test_replay(self):
        for name, content in evaluate(ARCHIVE).items():
            self.assertEqual(content, (ARCHIVE / "scores" / name).read_bytes(), name)

    def test_no_double_counting(self):
        paired = read_cases(ARCHIVE / "scores/paired.jsonl")
        report = json.loads((ARCHIVE / "scores/summary.json").read_bytes())["models"]
        self.assertEqual(len(paired), 96)
        for name in MODELS:
            q = report[name]["questions"]["all"]
            for probe, field in ((True, "probe_correct"), (False, "direct_correct")):
                exact = sum(r["outputs"][name]["strict"] == "correct"
                            for r in paired.values() if r["probe"] == probe)
                self.assertEqual(exact, q[field])
            self.assertEqual(q["computed_correct"] - q["direct_correct"],
                             len(q["computed_only"]) - len(q["direct_only"]))
            for scope in ("axis", "labelled", "all"):
                edges = report[name]["direct"][scope]["distractor"]
                self.assertEqual(edges["valid"],
                                 edges["changed"] + edges["unchanged_wrong"] + edges["both_correct"])

    def test_reverse_inputs(self):
        cases, probes, _ = frozen()
        ids = [json.loads(line)["case_id"] for line in subset().splitlines()]
        self.assertEqual(len(ids), 24)
        expected = [k for k in cases if k.startswith(("point-dev-02-", "point-dev-07-"))]
        self.assertEqual(len(expected), 8)
        self.assertEqual(ids, list(reversed(expected + [k for k in probes if k.rsplit("-", 1)[0] in expected])))
        self.assertEqual(compare(ARCHIVE), (ARCHIVE / "repeat/summary.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
