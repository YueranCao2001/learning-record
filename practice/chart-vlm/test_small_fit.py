"""Exercise split, provenance and replay failures on the checked-in text fixtures."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from shutil import copytree

from build_offset import OUT, build, encode, lines, load_json
from build_small_fit import SCENES, frozen, order, validate
from score_small_fit import read, score
from small_rain import audit, charts

ROOT = OUT.parent / "small-fit"


class SmallFitStudy(unittest.TestCase):
    def test_train_order_and_coverage(self):
        meta, _, cases, fit, _, _ = frozen()
        schedule = list(order(fit))
        self.assertEqual(len(schedule), 128)
        for start in range(0, 128, 32):
            self.assertEqual(set(schedule[start:start+32]), set(fit))
        train = {r["image_sha256"] for r in fit.values()}
        control = {r["image_sha256"] for k, r in cases.items() if k not in fit}
        self.assertEqual((len(train), len(control), len(train & control)), (16, 16, 0))
        self.assertEqual(meta["decision"]["primary"], "e4")

    def test_other_changes_are_rejected(self):
        pool = build(saved=load_json(OUT / "inputs.json"))[2]
        for key, field, replacement in [
                ("train-point-02-01", "color", "#000000"),
                ("train-point-02-01", "values", [69, 51, 32, 16, 48]),
                ("train-point-02-01-low", "unit", "other"),
                ("train-point-02-01-high", "expected", 52)]:
            broken = deepcopy(pool)
            broken[key][field] = replacement
            with self.assertRaises(ValueError):
                validate(broken, SCENES)

    def test_replay_rejects_mixed_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            clone = Path(directory) / "study"
            copytree(ROOT, clone)
            score(clone, True)
            for path, key, value in [
                    ("train/train-receipt.json", "seed", 609),
                    ("run/e1/run-receipt.json", "adapter_sha256", {}),
                    ("digits/receipt.json", "pairs_sha256", "0"*64),
                    ("scores/summary.json", "primary", "e1")]:
                file = clone / path
                original = file.read_bytes()
                file.write_bytes(encode(dict(load_json(file), **{key: value})))
                with self.assertRaises(ValueError):
                    score(clone, True)
                file.write_bytes(original)
            repeat = clone / "run/repeat/predictions.jsonl"
            rows = read(repeat)
            rows[0]["output"] += " "
            repeat.write_bytes(lines(rows))
            with self.assertRaisesRegex(ValueError, "reload"):
                score(clone, True)

    def test_rain_anchors_excluded_from_new_results(self):
        cases, meta = charts(saved=load_json(ROOT / "rain/inputs.json"))
        panel = audit(ROOT, read)
        self.assertEqual(len(cases.keys() - meta["anchors"].keys()), 56)
        self.assertEqual(len(panel["rows"]), 20)
        for name in ("base", "e4"):
            correct = sum(m == v for r in panel["rows"] for m, v in zip(r["may"], r[name])
                          if (r["june"], m) not in ((51, 39), (69, 39)))
            self.assertEqual(correct, panel["summary"][name]["new_correct"])
        self.assertFalse(panel["summary"]["new_changes"].keys() & meta["anchors"].keys())


if __name__ == "__main__":
    unittest.main()
