"""Offline tests. Reuse archived v23 arms as fixtures, never as v24 measurements."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import audit_guard_v24 as audit
from transfer_layout_v19 import encode, load, read, read_run


class GuardAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.losses = audit.archived()[-1]
        cls.rows = read(audit.V23/"scores/trace.jsonl")
        cls.old = {q["case_id"]:q["outputs"]["triad"] for q in cls.rows}
        for q in cls.rows:
            q["outputs"]["plain"] = q["outputs"].pop("cross")
            q["outputs"]["guard"] = q["outputs"].pop("triad")

    def test_rescore_and_history(self):
        result = audit.labelled(self.rows,self.old,self.losses)
        self.assertEqual([q["scene"] for q in result["v23_losses"]],[1,3,4,5,6])
        self.assertEqual(result["all"]["correct"],dict(base=29,parent=27,plain=28,guard=27))
        self.assertEqual(result["step_10"]["v23_loss_ids"],self.losses)
        self.assertEqual(result["step_20"]["v23_loss_ids"],[])
        self.assertEqual(result["all"]["recovered_ids"]["plain"],self.losses[:1])
        self.assertEqual(result["all"]["changes"]["base_to_guard"]["lost_ids"],self.losses)
        for part in ("all","step_10","step_20"):
            for delta in result[part]["changes"].values():
                ids = []
                for cell in ("kept","gained","lost","missed"):
                    self.assertEqual(len(delta[cell+"_ids"]),delta[cell])
                    ids.extend(delta[cell+"_ids"])
                self.assertEqual(len(set(ids)),result[part]["n"])
                self.assertEqual(len(ids),delta["n"])

    def test_new_error_not_hidden_by_repair(self):
        rows = deepcopy(self.rows)
        by_id = {q["case_id"]:q for q in rows}
        first = by_id[self.losses[0]]["outputs"]
        first["guard"] = first["base"]
        lost = next(q for q in rows if q["tick_step"]==20 and q["value_labels"] and
                    q["task"]=="difference" and all(audit.correct(q,m) for m in ("base","parent","guard")))
        lost["outputs"]["guard"]["formatted"].update(unit_correct=False,status="wrong_unit")
        result = audit.labelled(rows,self.old,self.losses)
        self.assertEqual(result["all"]["correct"]["guard"],27)
        self.assertEqual(result["step_10"]["recovered_ids"]["guard"],self.losses[:1])
        self.assertEqual(result["step_20"]["new_losses_vs_base"]["guard"],[lost["case_id"]])
        change = result["all"]["changes"]["parent_to_guard"]
        self.assertIn(lost["case_id"],change["lost_ids"])
        self.assertIn(self.losses[0],change["gained_ids"])

    def test_refuse_bad_inputs(self):
        with patch.object(audit,"LOCK","0"*64), self.assertRaisesRegex(ValueError,"archived"):
            audit.archived()
        for field,wrong in (("tick_step",20),("value_labels",False)):
            rows = deepcopy(self.rows)
            q = next(q for q in rows if q["case_id"]==self.losses[0])
            q[field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.labelled(rows,self.old,self.losses)
        with self.assertRaisesRegex(ValueError,"historical losses"):
            audit.labelled(self.rows,self.old,self.losses[:-1]+["triangle-v23-01-b-hl"])

    def test_render(self):
        data = dict(annotated=audit.labelled(self.rows,self.old,self.losses),**audit.summarize(self.rows))
        payload = audit.plot(data)
        self.assertEqual(payload,audit.plot(deepcopy(data)))
        chart = ET.fromstring(payload)
        titles = [x.text for x in chart.findall(".//{*}title") if x.text.startswith("triangle")]
        self.assertEqual(len(set(titles)),96)
        self.assertEqual(sum("对比底模 · 新错" in t for t in titles),5)
        self.assertIn("guard 修复旧错  0 / 5",payload.decode())
        data["groups"]["labels"]["guard"]["direct_correct"] += 1
        with self.assertRaisesRegex(ValueError,"chart total drift"):
            audit.plot(data)

    def test_model_identity_and_replay(self):
        root = Path("fake-v24")
        old = load(audit.V23/"scores/dev.json")["adapters"]
        dev = dict(candidate="guard",adapters=dict(parent=old["parent"],plain=old["cross"],guard=old["triad"]))
        original = Path.read_bytes

        def fetch(path):
            return encode(dev) if path==root/"scores/dev.json" else original(path)

        def route(folder,*args):
            location = {"plain":"extra/cross","guard":"transfer/triad"}.get(folder.name)
            return read_run(audit.V23/location if location else folder,*args)

        with patch.object(Path,"read_bytes",fetch),patch.object(audit,"read_run",side_effect=route):
            result, rows = audit.report(root,dev)
            self.assertEqual(rows,self.rows)
            self.assertEqual(set(result["runs"]),set(audit.ARMS))
            self.assertNotIn("may_check_transfer",result)
            trainer = SimpleNamespace(development=Mock(return_value=dev))
            blobs = {"seen.json":encode(result), "seen.jsonl":audit.lines(rows),"seen.svg":audit.plot(result)}
            with patch.dict("sys.modules",{"train_guard_v24":trainer}),patch.object(audit,"archive") as save, \
                    patch("builtins.print"):
                for replay in (False,True):
                    audit.audit(root,replay)
                    trainer.development.assert_called_with(root,True)
                    save.assert_called_with(root/"scores",blobs,replay)
            dev["adapters"]["guard"] = old["cross"]
            with self.assertRaisesRegex(ValueError,"wrong starting weights"):
                audit.report(root,dev)
            dev["adapters"].update(guard=old["cross"],plain=old["triad"])
            with self.assertRaisesRegex(ValueError,"wrong model"):
                audit.report(root,dev)


if __name__=="__main__":
    unittest.main()
