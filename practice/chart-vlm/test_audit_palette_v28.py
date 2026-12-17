"""No inference. Synthetic colour pairs exercise the pilot trigger and the later audit."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import audit_palette_v28 as a
from plot_palette_v28 import plot


def output(value,unit="个"):
    return dict(formatted=dict(observed=value,observed_unit=unit,unit_correct=unit=="个",
                               status="correct" if unit=="个" else "wrong_unit"))


def fixture():
    rows = []
    for i in range(1,25):
        step = 10 if i<=12 else 20
        center = (i-1)%12>=6
        low = 3*step+center*(step//2)
        high = low+2*step
        for view,color in a.COLORS.items():
            for role in a.ROLES:
                value = dict(diff=high-low,high=high,low=low)[role]
                rows.append(dict(scene=i,view=view,role=role,color=color,case_id=f"{i}-{view}-{role}",
                                 operands=[high,low],values=[low,high,1,2,3],indices=[1,0],expected=value,
                                 tick_step=step,top_tick=15*step,position="midpoint" if center else "tick",
                                 task="difference" if role=="diff" else "read",source_group="synthetic",
                                 value_labels=False,operand_labels=["甲","乙"],read_label="乙" if role=="low" else "甲",
                                 chart_type="bar",unit="个",question="读图 & 作答 "+role,
                                 image_sha256=f"image-{i}-{view}",outputs={"parent":output(value)}))
    return rows


def wrong(q,value,arm="parent"):
    q["outputs"][arm] = output(value)
    q["outputs"][arm]["formatted"]["status"] = "wrong_numeric"


class PaletteAuditTests(unittest.TestCase):
    def test_no_training_for_numeric_or_endpoint_changes(self):
        rows = fixture()
        wrong(rows[0],11)
        wrong(rows[3],12)
        wrong(rows[4],99)
        wrong(rows[6],13)
        wrong(rows[9],13)
        stats = a.statistics(rows,("parent",))
        self.assertFalse(a.gate(stats)["may_train"])
        d = stats["groups"]["all"]["parent"]
        self.assertEqual([d[k] for k in ("both_correct","stable_wrong","changed_wrong","flips")],[22,1,1,0])
        self.assertEqual(d["changed_numbers"],1)
        self.assertEqual(stats["groups"]["step_20_midpoint"]["parent"]["n"],6)

    def test_flip_is_strict_and_direct(self):
        rows = fixture()
        wrong(rows[0],7)
        rows[9]["outputs"]["parent"] = output(rows[9]["expected"],"件")
        stats = a.statistics(rows,("parent",))
        self.assertEqual(a.gate(stats),dict(flip_scenes=[1,2],may_train=True))
        d = stats["groups"]["all"]["parent"]
        self.assertEqual([d[k] for k in ("a_only","b_only","flips_same_reads","changed_numbers")],[1,1,2,1])
        self.assertEqual(d["wrong_despite_reads"],2)
        self.assertEqual(d["manual_correct"],48)
        self.assertEqual(d["unusable"],1)

    def test_manual_subtraction_cannot_change_answer(self):
        rows = fixture()
        wrong(rows[0],21)
        wrong(rows[1],51)
        wrong(rows[4],51)
        wrong(rows[5],31)
        scene = a.statistics(rows,("parent",))["scenes"][0]["parent"]
        self.assertTrue(scene["a"]["consistent_wrong"])
        self.assertFalse(scene["a"]["manual_correct"])
        self.assertFalse(scene["b"]["both_reads"])
        self.assertTrue(scene["b"]["manual_correct"])
        self.assertTrue(scene["flip"])
        self.assertFalse(scene["same_reads"])

    def test_reject_unpaired_inputs(self):
        for field,value in (("color","#000000"),("expected",21),("question","different"),
                            ("role","high"),("image_sha256","other"),("position","midpoint")):
            rows = fixture()
            rows[3][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                a.statistics(rows,("parent",))
        with self.assertRaises(ValueError):
            a.statistics(fixture()[:-1],("parent",))
        with patch.object(a,"REGRESSION","0"*64),self.assertRaisesRegex(ValueError,"drift"):
            a.parent()

    def test_failure_precedes_training_import(self):
        trainer = SimpleNamespace(development=Mock())
        with patch.dict("sys.modules",{"train_palette_v28":trainer}), \
                patch.object(a,"pilot",return_value=({"may_train":False},[],{})), \
                self.assertRaisesRegex(ValueError,"disabled"):
            a.after(Path("fake"),True)
        trainer.development.assert_not_called()

    def test_complete_differential_and_chart(self):
        rows = fixture()
        for q in rows:
            for m in a.TRIALS:
                q["outputs"][m] = deepcopy(q["outputs"]["parent"])
        wrong(rows[0],13)
        wrong(rows[0],13,"plain")
        wrong(rows[9],14,"palette")
        stats = a.statistics(rows,("parent",*a.TRIALS))
        primary = a.contrasts(stats)["plain_to_palette"]
        self.assertEqual(primary["net"],0)
        self.assertEqual(primary["gained_ids"],[1])
        self.assertEqual(primary["lost_ids"],[2])
        report = dict(**stats,primary=primary)
        image = plot(report)
        self.assertEqual(image,plot(deepcopy(report)))
        self.assertIn("同值错","".join(ET.fromstring(image).itertext()))
        primary["net"] += 1
        with self.assertRaisesRegex(ValueError,"delta"):
            plot(report)

    def test_before_replay_uses_only_parent(self):
        rows = fixture()
        wrong(rows[3],19)
        scores = {q["case_id"]:q.pop("outputs")["parent"] for q in rows}
        cases = {q["case_id"]:q for q in rows}
        root = Path("synthetic")
        pilot = SimpleNamespace(verify_pilot=Mock(return_value=(rows,{"manifests":{"pilot":a.FROZEN}})))
        with patch.dict("sys.modules",{"build_palette_v28":pilot}),patch.object(a,"parent",return_value={}), \
                patch.object(a,"sha",return_value=a.FROZEN),patch.object(a,"load",return_value={}), \
                patch.object(a,"read_cases",return_value=cases),patch.object(a,"archive") as save, \
                patch.object(a,"read_run",return_value=(scores,{},{})) as run:
            first = a.before(root,False)
            blobs = save.call_args.args[1]
            self.assertTrue(first["may_train"])
            self.assertEqual(set(blobs),{"pilot.json","pilot.jsonl"})
            self.assertEqual(len(blobs["pilot.jsonl"].splitlines()),144)
            self.assertEqual(first,a.before(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            self.assertTrue(all(call.args[0]==root/"probe/parent" for call in run.call_args_list))

    def test_after_replays_inputs_checks_layout_and_candidate(self):
        root = Path("synthetic")
        rows = fixture()
        wrong(rows[0],19)
        adapters = {m:{"adapter_model.safetensors":m} for m in ("parent",*a.TRIALS)}
        dev = dict(candidate="palette",adapters=adapters)
        trainer = SimpleNamespace(development=Mock(return_value=dev))
        original = dict(parent=adapters["parent"],run={},may_train=True,**a.statistics(rows,("parent",)))
        inputs = {q["case_id"]:q for q in fixture()}
        layout = {"tokens":2048}
        answers = {k:q["outputs"]["parent"] for k,q in inputs.items()}
        control = deepcopy(answers)
        control["1-a-diff"] = rows[0]["outputs"]["parent"]
        def reply(path,cases,reference,adapter,manifest):
            self.assertEqual(manifest,root/"pilot/combined.jsonl")
            self.assertEqual(adapter,adapters[path.name])
            return (control if path.name=="plain" else answers),layout,{}
        with patch.dict("sys.modules",{"train_palette_v28":trainer}), \
                patch.object(a,"pilot",side_effect=lambda *_:(original,deepcopy(rows),{"tokens":2048})) as run, \
                patch.object(a,"read_cases",return_value=inputs),patch.object(a,"archive") as save, \
                patch.object(Path,"read_bytes",side_effect=lambda:a.encode(dev)), \
                patch.object(a,"sha",return_value=a.FROZEN),patch.object(a,"load",return_value={}), \
                patch.object(a,"read_run",side_effect=reply):
            first = a.after(root,False)
            run.assert_called_once_with(root,True)
            trainer.development.assert_called_once_with(root,True)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"seen.json","seen.jsonl","seen.svg"})
            self.assertEqual(first["primary"]["gained_ids"],[1])
            self.assertEqual(first,a.after(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            layout["tokens"] += 1
            with self.assertRaisesRegex(ValueError,"prompt changed"):
                a.after(root,True)
            dev["candidate"] = "plain"
            with self.assertRaisesRegex(ValueError,"development model drift"):
                a.after(root,True)


if __name__=="__main__":
    unittest.main()
