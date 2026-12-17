"""Archived v21 output and synthetic joins for v23 post-selection diagnostics."""
from copy import deepcopy
import unittest

from audit_triad_v23 import PREVIOUS, answer, group, summarize
from score_difference_v2 import parse_output
from transfer_layout_v19 import read


class TriadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(PREVIOUS/"scores/transfer.jsonl")
        cls.grid = group(cls.rows, ("base","late"))

    def test_archive(self):
        report = summarize(self.rows)
        original = report["groups"]["labels"]["late"]
        self.assertEqual((original["direct_correct"],original["read_correct"]),(31,48))
        self.assertEqual((original["triad_correct"],len(original["wrong_despite_reads"])), (5,17))
        self.assertEqual(report["scenes"]["labels"][10]["late"]["residual"],4)
        self.assertEqual(report["scenes"]["labels"][10]["late"]["wrong_despite_reads"],["hl","ml"])
        self.assertEqual(report["comparisons"]["labels"]["base_to_late"]["by_scene"]["11"],
                         {"direct":-2,"read":0})
        self.assertEqual(report, summarize(list(reversed(self.rows))))

    def test_arm_pairing(self):
        rows = deepcopy(self.rows)
        for q in rows:
            q["outputs"]["parent"] = q["outputs"].pop("late")
            q["outputs"]["cross"] = q["outputs"]["base"]
            q["outputs"]["triad"] = q["outputs"]["parent"]
        report = summarize(rows)
        for view in ("axis","labels"):
            changes = report["comparisons"][view]
            self.assertEqual(changes["cross_to_triad"], changes["base_to_parent"])
            self.assertEqual(changes["parent_to_triad"]["direct"]["lost"],0)
            self.assertEqual(changes["parent_to_triad"]["read"]["gained"],0)
            for name,stats in report["groups"][view].items():
                self.assertEqual(sum(stats[k] for k in ("triad_correct","consistent_wrong",
                                                         "inconsistent","unusable_triads")),16)
        del rows[-1]["outputs"]["cross"]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_consistent_but_wrong(self):
        chart = deepcopy(self.grid[11,True])
        # 16+4=20 is consistent, but high-low should be 26.
        q = chart["hl"]
        q["outputs"]["late"]["formatted"] = parse_output(q,'{"answer":20,"unit":"件"}')
        result = answer(chart,"late")
        self.assertEqual(result["residual"],0)
        self.assertFalse(result["triad_correct"])
        self.assertTrue(result["all_reads"])
        self.assertEqual(len(result["wrong_despite_reads"]),2)

    def test_malformed_or_wrong_unit(self):
        chart = deepcopy(self.grid[11,True])
        for role,output in (("hm","16"), ("ml",'{"answer":10,"unit":"XX"}')):
            q = chart[role]
            q["outputs"]["late"]["formatted"] = parse_output(q,output)
        result = answer(chart,"late")
        self.assertIsNone(result["residual"])
        self.assertEqual(result["invalid"],["hm"])
        self.assertEqual(result["wrong_unit"],["ml"])
        self.assertFalse(result["triad_correct"])

    def test_missing_join(self):
        for field,value in (("image_sha256","different"),("operands",[3,2]),
                            ("scene",2),("role","ml"),("question","wrong")):
            items = deepcopy(self.rows)
            items[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(items)
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])

    def test_score_mismatch(self):
        items = deepcopy(self.rows)
        q = items[0]
        q["outputs"]["late"]["formatted"]["status"] = "correct"
        with self.assertRaises(ValueError):
            summarize(items)


if __name__=="__main__":
    unittest.main()
