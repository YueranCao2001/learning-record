"""In-memory matched arithmetic controls. No live panel, scoring job or model access."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import paired_borrow_v33 as p


def fixture():
    rows = []
    for panel,pairs,background in (("fit",[(27,23),(31,27),(56,32),(61,37)],[3,6,9]),
                                   ("probe",[(76,72),(81,77),(68,54),(104,90)],[8,11,14])):
        for i,(h,l) in enumerate(pairs):
            uid = f"{panel}-{i}"
            columns = p.primary.borrow_columns(h,l)
            q = dict(case_id=uid, image_sha256=uid, question=uid, source_group=uid,unit="件",
                     panel=panel,split=p.primary.PANELS[panel][1],scene=i+1,tick_step=10,bins=18,top_tick=180,
                     task="difference",value_labels=True,chart_type="bar",expected=h-l,
                     operands=[h,l],indices=[0,1],values=[h,l,*background],digits=len(str(h-l)),
                     borrow=bool(columns),borrow_columns=columns,outputs={},strict={})
            q["cell"] = p.primary.cell(q)
            for m in p.ARMS:
                mark(q,m,True)
            rows.append(q)
    return rows


def mark(q,m,hit):
    value = dict(status="correct" if hit else "wrong_numeric", observed=q["expected"]+int(not hit),
                 observed_unit=q["unit"],unit_correct=True)
    q["outputs"][m] = dict(raw=value.copy(),formatted=value)
    q["strict"][m] = p.primary.evaluate(q,m)


def totals(rows):
    panels = {}
    for key in p.primary.PANELS:
        part = [q for q in rows if q["panel"]==key]
        groups = {k:p.primary.counts([q for q in part if q["cell"]==k]) for k in p.primary.CELLS.values()}
        groups["all"] = p.primary.counts(part)
        panels[key] = dict(groups=groups)
    return dict(panels=panels)


class PairedBorrowTests(unittest.TestCase):
    def test_outcomes_width_and_deterministic_order(self):
        rows = fixture()
        mark(rows[5],"plain",False)
        mark(rows[6],"plain",False)
        mark(rows[4],"equation",False)
        mark(rows[5],"equation",False)
        primary = totals(rows)
        result,details = p.audit(rows,primary)
        self.assertEqual((result,details),p.audit(rows[::-1],primary))
        probe = result["panels"]["probe"]
        self.assertEqual((probe["all"]["n"],probe["same_width"]["n"]),(2,1))
        self.assertEqual(probe["same_width"]["digits"]["2"]["n"],0)
        self.assertEqual(probe["all"]["models"]["plain"]["no_borrow_only"],1)
        self.assertEqual(probe["all"]["models"]["plain"]["borrow_only"],1)
        self.assertEqual(probe["all"]["models"]["equation"]["both_wrong"],1)
        diff = probe["all"]["comparisons"]["both_correct"]["plain_to_equation"]
        self.assertEqual(diff["gained_ids"],["probe-bar-10-14"])
        self.assertEqual(len(details),4)

    def test_appendix_uses_actual_targets_not_predictions(self):
        rows = fixture()
        mark(rows[5],"equation",False)
        a = p.appendix(rows[:4],rows[4:])
        d = a["panels"]["probe"]
        self.assertEqual(d["digits"]["1"]["seen_as_train_answer"],2)
        self.assertEqual(d["digits"]["2"]["seen_as_train_answer"],0)
        self.assertEqual(d["all"]["crossing_hundreds"],1)
        self.assertEqual(d["all"]["answer_on_chart_ids"],["probe-2","probe-3"])
        self.assertEqual(d["all"]["operand_widths"],{"2x2":3,"3x2":1})
        self.assertEqual(d["axes"]["10"]["top_tick"],180)
        self.assertEqual(a["auxiliary_characters"],dict(operand_digits=16,answer_digits=6,operators=8))
        self.assertTrue(all(n==0 for n in a["overlap"].values()))

    def test_duplicate_missing_and_misclassified_pairs(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError,"missing match"):
            p.match(rows[:-1])
        with self.assertRaisesRegex(ValueError,"duplicate match"):
            p.match(rows+[dict(rows[0],case_id="extra",image_sha256="new")])
        for k,v in (("borrow",True),("digits",2),("cell","different"),("case_id","fit-1"),
                    ("chart_type","line"),("tick_step",20)):
            changed = deepcopy(rows)
            changed[0][k] = v
            with self.subTest(field=k),self.assertRaises(ValueError):
                p.match(changed)
        rows[2]["strict"]["plain"]["value"] = 42
        with self.assertRaisesRegex(ValueError,"strict score"):
            p.match(rows)

    def test_refuse_reused_background_and_primary_drift(self):
        rows = fixture()
        original = totals(rows)
        original["panels"]["probe"]["groups"]["two_borrow"]["models"]["plain"]["correct"] = 0
        with self.assertRaisesRegex(ValueError,"count drift"):
            p.audit(rows,original)
        rows[-1]["values"][2:4] = rows[0]["values"][2:4]
        with self.assertRaisesRegex(ValueError,"training reuse"):
            p.appendix(rows[:4],rows[4:])

    def test_only_replay_primary_never_overwrite(self):
        root = Path("synthetic")
        rows = fixture()
        plan = p.load(p.PLAN)
        original = dict(**totals(rows),script=p.SCORE_PIN,audit=plan["audit"],dev="dev",
                        manifests={"fit":plan["manifest"],"probe":plan["probe"]})
        old_sha,old_load,old_read = p.sha,p.load,Path.read_bytes
        def read(path):
            return p.encode(original) if path==root/"scores/borrow.json" else old_read(path)
        def sha(path):
            return path.stem if root in path.parents else old_sha(path)
        def load(path):
            return dict(plan=p.PLAN_PIN) if path==root/"scores/dev.json" else old_load(path)
        with patch.object(p.primary,"score",return_value=original) as replay, \
                patch.object(p,"sha",side_effect=sha),patch.object(p,"load",side_effect=load), \
                patch.object(p,"read_cases",return_value={r["case_id"]:r for r in rows}), \
                patch.object(Path,"read_bytes",read),patch.object(p,"archive") as save:
            first = p.paired(root,False)
            replay.assert_called_once_with(root,True)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"paired.json","paired.jsonl"})
            self.assertEqual(len(blobs["paired.jsonl"].splitlines()),4)
            self.assertEqual(first,p.paired(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            original["dev"] = "wrong"
            with self.assertRaisesRegex(ValueError,"provenance"):
                p.paired(root,True)


if __name__=="__main__":
    unittest.main()
