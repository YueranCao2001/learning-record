"""Offline regression and corruption checks for the numeric supervision experiments."""

from copy import deepcopy
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from score_numeric_context import ARMS, PROJECT, absolute_errors, evaluate, load_json, panel, training
from trace_numeric_errors import differing_digit, inputs, margins, replay_rows


ROOT = PROJECT / "results/2026-12-15/numeric"


class NumericResults(unittest.TestCase):
    def test_replay_and_selection(self):
        files = evaluate(ROOT, True)
        for name, blob in files.items():
            self.assertEqual((ROOT / "scores" / name).read_bytes(), blob)
        report = json.loads(files["selection.json"])
        self.assertEqual([len(files[k + ".jsonl"].splitlines()) for k in ("dev", "points")], [48, 96])
        self.assertEqual(tuple(report["checks"]), ARMS)
        self.assertIsNone(report["selected"])
        for arm in ARMS:
            changes = report["checks"][arm]["changes"]
            self.assertEqual(len(changes), 7)
            self.assertEqual({k for k, v in changes.items() if not v["passed"]},
                             {"axis_only_difference.strict_correct", "difference.strict_correct"})
            self.assertEqual(report["dev"]["vs"][arm]["base"]["changed_main"], [])
            self.assertEqual(report["dev"]["vs"][arm]["base"]["changed_probes"], [])
            self.assertFalse(report["points"]["joint_axis_gain"][arm])

    def test_compact_to_space(self):
        report = load_json(ROOT / "scores/selection.json")
        results = report["points"]["runs"]
        for model, reads, invalid in (("base", 7, 0), ("compact", 4, 3), ("space", 8, 0)):
            axis = results[model]["questions"]["axis"]
            self.assertEqual((axis["direct_correct"], axis["probe_correct"], len(axis["invalid_probes"])),
                             (2, reads, invalid))
        recovered = report["points"]["vs"]["space"]["compact"]["probe_strict"]
        self.assertEqual(set(recovered["gains"]), set(results["compact"]["questions"]["axis"]["invalid_probes"])
                         | {"point-dev-05-00-high"})
        self.assertEqual(recovered["losses"], [])
        self.assertEqual(results["space"]["axis_errors"]["difference"]["sum_abs"], 150)

    def test_coverage(self):
        table = {"k": {"formatted": dict(observed=12, status="wrong_unit", unit_correct=False)}}
        errors = absolute_errors(["k"], {"k": {"expected": 12}}, table)
        self.assertEqual(errors["invalid"], ["k"])
        self.assertIsNone(errors["mae"])

    def test_reject_swapped_receipt_and_prediction_order(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "copy"
            copytree(ROOT / "dev", folder / "dev")
            audit = training(ROOT, True)
            swapped = deepcopy(audit)
            swapped["space"] = audit["digits"]
            with self.assertRaisesRegex(ValueError, "wrong weights"):
                panel(folder, "dev", swapped)
            path = folder / "dev/space/predictions.jsonl"
            path.write_bytes(b"".join(reversed(path.read_bytes().splitlines(keepends=True))))
            with self.assertRaisesRegex(ValueError, "changed model inputs"):
                panel(folder, "dev", audit)

    def test_differing_digit(self):
        self.assertEqual(differing_digit('{"answer": 10}', 9)["position"], 1)
        self.assertEqual(differing_digit('{"answer": "95"}', 92)["position"], 2)
        for output in ('{"answer": 9}', '{"answer": 91}', '{}'):
            with self.assertRaises(ValueError):
                differing_digit(output, 9)

    def test_digit_trace(self):
        meta, prior, errors = inputs(ROOT, True)
        trace = load_json(ROOT / "digit-trace.json")
        rows = replay_rows(meta, prior, errors, trace)
        self.assertEqual(margins(rows), trace["chosen_minus_target"])
        self.assertEqual(len(rows), 12)
        row = rows["v3-dev-05-a"]
        row["scores"]["digits"][9] = max(row["scores"]["digits"]) + 1
        with self.assertRaisesRegex(ValueError, "greedy digit"):
            replay_rows(meta, prior, errors, trace)


if __name__ == "__main__":
    unittest.main()
