"""Use the frozen v15 panel only as a fixture. No v16 measurements are assumed."""
import unittest

import audit_views_v16 as audit
from build_ratio_v14 import read


def fixture():
    rows = read(audit.V15/"scores/seen.jsonl")
    for row in rows:
        out = row["outputs"]
        out["fixed"] = out.pop("repeat")
        out["switch"] = out.pop("balanced")
    return rows


class TestAudit(unittest.TestCase):
    def test_reference_compatibility(self):
        old = audit.load(audit.V15/"scores/seen.json")
        self.assertEqual(audit.sha(audit.V15/"scores/seen.json"),audit.PIN)
        result = audit.summarize(fixture())
        self.assertEqual(result,audit.summarize(reversed(fixture())))
        for arm in ("local","dual"):
            self.assertEqual(result["views"][arm],old["views"][arm])
        name = "local_to_dual"
        self.assertEqual(result["transitions"][name],old["transitions"][name])
        self.assertEqual(result["transitions"][name]["labels_only"]["axis_only"],["07-hm","07-ml"])
        self.assertEqual(result["scene07"]["hm"]["answers"]["dual"],
                         dict(axis=7,labels=6,state="axis_only"))
        self.assertEqual(result["scene07"]["h"]["answers"]["dual"],
                         dict(axis=56,labels=56,state="both"))
        delta = result["comparisons"][name]
        self.assertEqual(delta["axis_reads"]["correct"],{"local":19,"dual":22})
        self.assertEqual(delta["labels_reads"]["kept"],48)
        for key,counts in old["comparisons"][name].items():
            self.assertEqual(delta[key],counts)

    def test_pair_and_single_totals(self):
        result = audit.summarize(fixture())
        self.assertEqual(len(result["comparisons"]),6)
        for name,groups in result["comparisons"].items():
            a,b = name.split("_to_")
            for combined,x,y in (("all","axis","labels"),("probes","axis_reads","labels_reads")):
                for field in ("kept","gained","lost","missed","n","net"):
                    self.assertEqual(groups[x][field]+groups[y][field],groups[combined][field])
            for prefix in ("","read_"):
                matrix = result[prefix+"transitions"][name]
                counts = result[prefix+"views"]
                ids = [k for row in matrix.values() for entries in row.values() for k in entries]
                self.assertEqual(len(ids),48)
                self.assertEqual(len(set(ids)),48)
                for s in audit.STATES:
                    self.assertEqual(sum(len(matrix[s][t]) for t in audit.STATES),counts[a][s])
                    self.assertEqual(sum(len(matrix[t][s]) for t in audit.STATES),counts[b][s])

    def test_read_with_wrong_unit_is_not_correct(self):
        rows = fixture()
        target = next(r for r in rows if r["case_id"]=="triangle-v12-07-b-h")
        out = target["outputs"]["dual"]
        out["observed_unit"] = "wrong"
        with self.assertRaisesRegex(ValueError,"incorrect success"):
            audit.summarize(rows)
        out.update(correct=False,status="wrong_unit",unit_exact=False)
        result = audit.summarize(rows)
        self.assertEqual(result["scene07"]["h"]["answers"]["dual"]["state"],"axis_only")
        self.assertEqual(result["comparisons"]["local_to_dual"]["labels_reads"]["lost"],1)

    def test_reject_incomplete_pairs(self):
        for role in ("h","hm"):
            for key,value in (("unit","?"),("role","l"),("expected",-9)):
                rows = fixture()
                item = next(r for r in rows if r["case_id"]=="triangle-v12-07-a-"+role)
                item[key] = value
                with self.assertRaisesRegex(ValueError,"duplicate|unmatched"):
                    audit.summarize(rows)
        with self.assertRaisesRegex(ValueError,"missing"):
            audit.summarize(fixture()[:-1])


if __name__=="__main__":
    unittest.main()
