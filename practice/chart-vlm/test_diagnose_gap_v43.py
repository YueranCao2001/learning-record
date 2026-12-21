"""V43 diagnostic tests. No checkpoint generation or release artifacts."""
import unittest

from diagnose_gap_v43 import evaluate, selection, PRIOR, MANIFEST, PINS, sha, load, read_cases
from test_score_adjacent_v41 import sample, wrong, answer


def synthetic():
    rows = sample((10,)*8 + (20,)*8 + (30,)*8)
    for row in rows:
        row["outputs"]["selected"] = row["outputs"].pop("vision")
    return rows


class GapDiagnosisTests(unittest.TestCase):
    def test_fixed_control_only_when_none_selected(self):
        stop = {"candidate": None, "may_check_transfer": False}
        self.assertEqual(selection(stop, {"selected": None})[0], "s128")
        with self.assertRaises(ValueError):
            selection({"candidate": "gap", "may_check_transfer": True}, {"selected": None})
        selected = {"candidate": "gap", "checkpoint": "s016"}
        self.assertEqual(selection(selected, {"selected": "s016"})[0], "s016")
        with self.assertRaises(ValueError):
            selection(selected, {"selected": "s256"})

    def test_bias_changes_and_whole_scene_omissions(self):
        rows = synthetic()
        for q in rows:
            if q["scene"] == 1 and q["role"] == "diff":
                q["outputs"]["parent"] = answer(q["expected"]+2, q["expected"])
        wrong(rows, "selected", (17,), ("diff",))
        out, pairs = evaluate(rows)
        self.assertEqual(len(pairs), 72)
        primary = out["primary"]
        self.assertEqual(primary["overall"]["parent"]["over"], 3)
        self.assertEqual(primary["overall"]["parent"]["all_over_scene_ids"], [1])
        self.assertEqual(primary["paired"]["over"]["delta"], -3)
        self.assertEqual(primary["paired"]["direct"]["minimum"], 0)
        self.assertEqual(primary["paired"]["direct"]["maximum"], 3)
        self.assertEqual(primary["example"]["image_id"], "1-anchor")
        self.assertEqual(out["extra"]["paired"]["direct"]["delta"], -1)
        self.assertEqual(out["extra"]["overall"]["selected"]["under"], 1)
        self.assertEqual((out, pairs), evaluate(list(reversed(rows))))

    def test_cancellation_and_invalid_answer(self):
        rows = synthetic()
        wrong(rows, "selected", (1,), ("high", "low"))
        rows[5]["outputs"]["selected"] = answer(None, 6)
        primary = evaluate(rows)[0]["primary"]
        self.assertEqual(primary["paired"]["reads"]["delta"], -2)
        self.assertEqual(primary["paired"]["reads"]["lost"], ["1-anchor-high", "1-anchor-low"])
        result = primary["overall"]["selected"]
        self.assertEqual((result["direct"], result["both"], result["all_three"]), (47, 47, 46))
        self.assertEqual((result["cancelled"], result["direct_and_cancelled"]), (1, 1))
        self.assertEqual((result["unusable"], result["over"], result["under"]), (1, 0, 0))

    def test_missing_extra_group_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluate(synthetic()[:-9])

    def test_archived_parent_identity(self):
        self.assertTrue(all(sha(path) == pin for path, pin in PINS.items()))
        old = read_cases(PRIOR/"scores/study.jsonl")
        cases = read_cases(MANIFEST)
        self.assertEqual(list(old), list(cases))
        rows = [dict(q, outputs=dict(parent=old[k]["outputs"]["parent"], selected=old[k]["outputs"]["parent"]))
                for k, q in cases.items()]
        out, _ = evaluate(rows)
        original = load(PRIOR/"scores/study.json")
        for group in ("primary", "extra"):
            parent = out[group]["overall"]["parent"]
            self.assertEqual(parent, out[group]["overall"]["selected"])
            self.assertTrue(all(parent[k] == v for k, v in original[group]["overall"]["parent"].items()))
            self.assertEqual(out[group]["paired"]["direct"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
