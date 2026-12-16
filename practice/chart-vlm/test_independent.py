"""Check that a successful development run cannot replace the independent gate decision."""
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from build_offset import load_json
from build_short_contrast import lines, read
from preflight_independent import DAY, HOLD, preflight
from score_independent import ARMS, decision, read_cases, score, verify_streams

ROOT = DAY/"independent"


class IndependentTests(unittest.TestCase):
    def test_preflight_and_replay(self):
        self.assertEqual(preflight(), load_json(ROOT/"before.json"))
        self.assertEqual(score(ROOT, True), load_json(ROOT/"decision.json"))

    def test_conjunctive_thresholds(self):
        original = {str(i): dict(passed=True) for i in range(9)}
        extra = {str(i): dict(passed=True) for i in range(7)}
        self.assertTrue(decision(original, extra, 80)["local_pass"])
        self.assertFalse(decision(original, extra, 79)["local_pass"])
        for group in (original, extra):
            for key in group:
                group[key]["passed"] = False
                self.assertFalse(decision(original, extra, 80)["local_pass"])
                group[key]["passed"] = True
        del original["0"]
        with self.assertRaisesRegex(ValueError, "incomplete gates"):
            decision(original, extra, 80)

    def test_full_eighty_required_and_timing_ignored(self):
        cases = read_cases(HOLD/"manifest.jsonl") | read_cases(HOLD/"probes.jsonl")
        adapter = load_json(ROOT/"before.json")["config"]
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for arm in ARMS:
                copytree(ROOT/arm, d/arm)
            path = d/"repeat/predictions.jsonl"
            records = read(path)
            records[-1]["generation_seconds"] += 1
            path.write_bytes(lines(records))
            _, result = verify_streams(d, cases, adapter)
            self.assertEqual(result["identical"], 80)
            records[-1]["output"] += " "
            path.write_bytes(lines(records))
            _, result = verify_streams(d, cases, adapter)
            self.assertEqual(result["drift"], [records[-1]["case_id"]])
            path.write_bytes(lines(records[:48]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                verify_streams(d, cases, adapter)

    def test_alpha_is_part_of_the_freeze(self):
        config = load_json(ROOT/"before.json")["config"].copy()
        config["adapter_config.json"] = "0"*64
        with self.assertRaisesRegex(ValueError, "unfrozen"):
            verify_streams(ROOT, read_cases(HOLD/"manifest.jsonl") | read_cases(HOLD/"probes.jsonl"), config)

    def test_primary_and_probes_disjoint(self):
        cases = read_cases(HOLD/"manifest.jsonl")
        probes = read_cases(HOLD/"probes.jsonl")
        report = load_json(ROOT/"decision.json")
        self.assertEqual((len(cases), len(probes)), (48, 32))
        self.assertTrue(set(cases).isdisjoint(probes))
        for group, ids in (("all", cases), ("probes", probes)):
            change = report["transitions"][group]
            self.assertTrue(set(change["gains"] + change["losses"]) <= set(ids))


if __name__ == "__main__":
    unittest.main()
