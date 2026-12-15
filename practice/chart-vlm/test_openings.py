"""High scores should not hide invalid replies, a lost stratum or a different path."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from shutil import copytree

from build_offset import encode, lines, load_json, sha256
from probe_integer_prompt import audit, style
from run_openings import HEADERS, MIRROR, PATHS, checked, read
from score_openings import contrast, describe, inspect, score
from simulate_opening import choose, save

ROOT = MIRROR.parent / "openings"


def example(key, old, new, truth=40):
    return dict(case_id=key, scene=key[:2], route="integer", margin=0.25, expected=truth,
                raw={m: "invalid_json" for m in ("free", "integer", "string")},
                values=dict(free=old, string=old, integer=new))


class TestOpenings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.cases, _, cls.free, _ = checked()

    def test_each_chart_type_must_improve_after_exclusion(self):
        plan = dict(groups=dict(bar=["01a", "02a"], line=["11a"], rain=["09a"]),
                    decision=dict(strata=["bar", "line"]))
        rows = [example(k, 41, 40) for k in ("01a", "02a", "09a")]
        rows.append(example("11a", 41, 42))
        result = describe(plan, rows)
        self.assertEqual(result["groups"]["all"]["integer_vs_free"]["net"], 3)
        self.assertFalse(result["decision"]["integer_vs_string"]["both"])
        rows[-1] = example("11a", 41, 40)
        self.assertTrue(describe(plan, rows)["decision"]["integer_vs_string"]["both"])

    def test_gains_do_not_cancel_new_failures(self):
        report = contrast([example("01", 41, 40), example("02", 41, None),
                           example("03", None, 40)], "free")
        self.assertEqual((report["net"], report["newly_invalid"], report["common_valid"]), (2, 1, 1))
        self.assertEqual(report["sum_absolute_error"], [1, 0])
        self.assertFalse(report["improved"])

    def test_quote_route_is_not_shadowed_by_shared_stem(self):
        row = next(x for x in read(ROOT / "all/base.jsonl") if x["free_ids"] == PATHS["string"])
        k = row["case_id"]
        free = self.free["base"][k]["output"]
        self.assertTrue(free.startswith(HEADERS["integer"]))
        self.assertEqual(inspect(self.cases[k], row, free)["route"], "string")
        for problem in ("text", "branch", "ids"):
            altered = deepcopy(row)
            if problem == "text":
                altered["string"]["text"] += " "
            elif problem == "branch":
                altered["string"]["branch"]["integer"] += 1
            else:
                altered["free_ids"] = PATHS["integer"]
            with self.assertRaises(ValueError):
                inspect(self.cases[k], altered, free)

    def test_unmatched_free_prefix_is_not_assigned_a_branch(self):
        row = next(x for x in read(ROOT / "all/base.jsonl") if x["free_ids"] not in PATHS.values())
        k = row["case_id"]
        result = inspect(self.cases[k], row, self.free["base"][k]["output"])
        self.assertEqual(result["route"], "outside")
        self.assertEqual(style('{"answer": "48"}'), dict(fenced=False, kind="string"))
        self.assertEqual(style('{"answer":true}')["kind"], "other")
        self.assertEqual(style('{"answer":2,"answer":1}')["kind"], "other")
        self.assertEqual(style(HEADERS["integer"]+'48}\n\x60\x60\x60'), dict(fenced=True, kind="integer"))

    def test_duplicate_replies_and_tampered_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            clone = Path(temp) / "records"
            copytree(ROOT, clone)
            score(clone, True)
            audit(clone, True)
            save(clone, True)
            for reason in ("duplicate", "changed"):
                path = clone / "repeat/base.jsonl"
                rows = read(ROOT / "repeat/base.jsonl")
                if reason == "duplicate":
                    rows[1] = rows[0]
                else:
                    rows[0]["integer"]["text"] += " "
                path.write_bytes(lines(rows))
                meta = path.with_suffix(".json")
                meta.write_bytes(encode(dict(load_json(meta), rows_sha256=sha256(path))))
                with self.assertRaisesRegex(ValueError, "duplicate|repeat changed"):
                    score(clone, True)
            path = clone / "prompt/run-receipt.json"
            receipt = load_json(path)
            receipt["generation"]["system_prompt"] += " "
            path.write_bytes(encode(receipt))
            # Audit the reminder without letting the broken repeat mask the error.
            for f in (ROOT / "repeat").glob("base.*"):
                (clone / "repeat" / f.name).write_bytes(f.read_bytes())
            with self.assertRaisesRegex(ValueError, "prompt provenance"):
                audit(clone, True)

    def test_offline_switch_does_not_use_answer_correctness(self):
        self.assertEqual(choose(PATHS["string"], "correct", "wrong"), ("wrong", True))
        self.assertEqual(choose(PATHS["integer"], "wrong", "correct"), ("wrong", False))
        outside = [0] + PATHS["string"][1:]
        self.assertEqual(choose(outside, "original", "replacement"), ("original", False))


if __name__ == "__main__":
    unittest.main()
