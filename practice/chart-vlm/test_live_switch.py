"""Replay the published decision and reject common attribution mistakes."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from shutil import copytree

from build_offset import encode, lines, load_json, sha256
from run_live_switch import FROM, LAYOUTS, OLD, STEM, TO, decide, frozen, read
from score_live_switch import evaluate, score, verify_step
from score_switch_transfer import compare, score as transfer_score

ROOT = OLD.parent / "live-switch"


class LiveSwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free = frozen()[3]["base"]
        cls.prior = {r["case_id"]: r for r in read(OLD / "all/base.jsonl")}

    def test_token_nine_requires_the_full_history_and_top_choice(self):
        self.assertEqual(decide(STEM, FROM), TO)
        for i in range(len(STEM)):
            changed = STEM.copy()
            changed[i] += 1
            self.assertEqual(decide(changed, FROM), FROM)
        for history in (STEM[:-1], [], STEM + [TO], [0] + STEM, STEM + [FROM, 19, 23]):
            self.assertEqual(decide(history, FROM), FROM)
        for winner in (TO, 19, 0):
            self.assertEqual(decide(STEM, winner), winner)

    def test_nonstandard_layouts_are_opt_in(self):
        for name, stem in LAYOUTS.items():
            self.assertEqual(decide(stem, FROM), TO if name == "fenced_lines" else FROM)
            self.assertEqual(decide(stem, FROM, True), TO)
            self.assertEqual(decide(stem + [19], FROM, True), FROM)

    def test_raw_argmax_and_text_are_both_checked(self):
        original = next(r for r in read(ROOT / "all/base.jsonl") if r["triggered"])
        key = original["case_id"]
        for mode in ("early", "later", "score", "decoded", "flag", "wrong_top"):
            row = deepcopy(original)
            if mode == "early":
                row["generated_ids"][3] += 1
            if mode == "later":
                row["generated_ids"][10] += 1
            if mode == "score":
                row["scores"]["integer"] -= 1
            if mode == "decoded":
                row["output"] += " "
            if mode == "flag":
                row["triggered"] = False
            if mode == "wrong_top":
                row["raw_argmax"][8] = TO
            with self.assertRaises(ValueError):
                verify_step(row, self.prior[key], self.free[key])

    def test_alternate_cannot_replace_primary(self):
        groups = {g: {"free": dict(correct=2), "live": dict(correct=3), "extended": dict(correct=3)}
                  for g in ("bar", "line")}
        groups["other"] = {"live": dict(new_invalid=[], new_fixed_changes=[["left", "right"]]),
                           "extended": dict(new_invalid=[], new_fixed_changes=[])}
        self.assertFalse(evaluate(groups)["live"]["meets"])
        self.assertTrue(evaluate(groups)["extended"]["meets"])
        groups["other"]["live"].update(new_invalid=["bad"], new_fixed_changes=[])
        self.assertFalse(evaluate(groups)["live"]["meets"])
        groups["other"]["live"]["new_invalid"] = []
        groups["line"]["live"]["correct"] = 2
        self.assertFalse(evaluate(groups)["live"]["meets"])

    def test_wrong_untouched_output_rejected(self):
        row = next(r for r in read(ROOT / "all/base.jsonl") if not r["triggered"])
        key = row["case_id"]
        row["output"] += " "
        with self.assertRaisesRegex(ValueError, "offline reply"):
            verify_step(row, self.prior[key], self.free[key])

    def test_transfer_covers_every_case_and_replays(self):
        models = transfer_score(ROOT, True)
        for arm in models.values():
            self.assertEqual(sum(arm["layouts"].values()), 32)
            self.assertEqual(len(arm["pairs"]), 8)
            self.assertEqual(arm["groups"]["all"]["extended"]["changed"], len(arm["changes"]))

    def test_transfer_unknown_layout_must_pass_through(self):
        free = dict(ids=[14, FROM], greedy=[14, FROM], output="test", scores=None)
        self.assertEqual(compare(free, free.copy()), ("unknown", False))
        with self.assertRaisesRegex(ValueError, "untriggered"):
            compare(free, dict(free, output="drift"))

    def test_transfer_checks_both_paths_and_score_history(self):
        row = next(r for r in read(ROOT / "transfer/base.jsonl") if r["free"] != r["extended"])
        self.assertTrue(compare(row["free"], row["extended"])[1])
        for mode, field in (("free", "ids"), ("extended", "greedy"),
                            ("extended", "ids"), ("extended", "scores")):
            changed = deepcopy(row)
            changed[mode][field][0] += 1
            with self.assertRaises(ValueError):
                compare(changed["free"], changed["extended"])

    def test_repeat_drift_fails_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            clone = Path(temp) / "replay"
            copytree(ROOT, clone)
            score(clone, True)
            path = clone / "repeat/base.jsonl"
            rows = read(path)
            rows[0]["top_score"] += 1
            path.write_bytes(lines(rows))
            receipt = path.with_suffix(".json")
            receipt.write_bytes(encode(dict(load_json(receipt), rows_sha256=sha256(path))))
            with self.assertRaisesRegex(ValueError, "repeat mismatch"):
                score(clone, True)


if __name__ == "__main__":
    unittest.main()
