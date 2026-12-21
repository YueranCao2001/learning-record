"""No live renderer, training, candidate inference or generation of a new panel."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_gap_v43 as t
import transfer_layout_v19 as gates


def dev():
    parent = t.load(t.V40/"scores/dev.json")["adapters"]["parent"]
    arm = {"adapter_config.json":"1"*64, "adapter_model.safetensors":"2"*64}
    checks = dict(eligible=True, changes={k:dict(passed=True) for k in gates.RULES})
    return dict(may_check_transfer=True,candidate="gap",adapters=dict(gap=arm,parent=parent),
                original=dict(checks=dict(gap=checks)),plan="plan",
                protection=dict(base=dict(highest=4),gap=dict(schema=23,highest=4)))


class GapTransferTests(unittest.TestCase):
    def test_every_development_gate_precedes_data(self):
        for failure in ("locked","winner","schema","highest",*gates.RULES):
            a = dev()
            if failure=="locked":
                a["may_check_transfer"] = False
            elif failure=="winner":
                a["candidate"] = "other"
            elif failure in ("schema","highest"):
                a["protection"]["gap"][failure] -= 1
            else:
                a["original"]["checks"]["gap"]["changes"][failure]["passed"] = False
            with self.subTest(failure=failure), patch.object(t,"load",return_value=a), \
                    patch.object(t,"design") as design,patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_replayed_dev_identity(self):
        for failure in ("score","parent","weights","plan","train",None):
            a = dev()
            history = t.load(t.V40/"scores/dev.json")
            plan = dict(candidate="gap",parent=history["adapters"]["parent"],manifest="train")
            if failure=="parent":
                a["adapters"]["parent"] = a["adapters"]["gap"]
            elif failure=="weights":
                a["adapters"]["gap"] = history["adapters"]["vision"]
            elif failure=="plan":
                a["plan"] = "different"
            elif failure=="train":
                plan["manifest"] = "wrong"
            api = Mock()
            api.development.return_value = dict(a,extra=True) if failure=="score" else a
            with self.subTest(failure=failure),patch.dict("sys.modules",{"score_gap_v43":api}), \
                    patch.object(t,"load",side_effect=[a,plan,history]), \
                    patch.object(t,"sha",side_effect=["plan","train"]), \
                    patch.object(Path,"read_bytes",return_value=t.encode(a)):
                if failure:
                    with self.assertRaises(ValueError):
                        t.require_candidate(Path("."))
                else:
                    self.assertEqual(t.require_candidate(Path(".")), a["adapters"]["gap"])
                api.development.assert_called_once_with(Path("."),True)

    def test_prior_inventory_capacity(self):
        self.assertTrue(all(t.sha(f)==pin for f,pin in t.PINS.items()))
        visible,_,names,_,_,history=t.history_v41.inventory()
        self.assertEqual(t.load(t.V41/"data/audit.json")["history"],history)
        for folder in (t.V41,t.V42):
            rows=t.read(folder/"data/manifest.jsonl")
            visible.update(t.cooccurrences(rows))
            names.update(label for q in rows for label in q["labels"])
        groups=t.sources()
        new={label for g in groups.values() for label in g["labels"]}
        self.assertEqual(len(new),80)
        self.assertFalse(new & names)
        refs=t.read(t.TEMPLATES)[::12]
        self.assertEqual([t.pool_audit(refs,n,visible)["distinct_pairs"] for n in (20,21,22)],[0,3,28])

    def test_veto_required(self):
        for bad in (dict(may_check_reload=True,transfer_checks={"axis":False}),
                    dict(may_check_reload=False,transfer_checks={"axis":True})):
            with self.subTest(bad=bad),patch.object(t,"require_candidate",return_value={}), \
                    patch.object(t.v40,"score",return_value=bad),patch.object(t,"design") as design, \
                    self.assertRaisesRegex(ValueError,"v40 veto"):
                t.panel(Path("any"))
            design.assert_not_called()

    def test_first_feasible_interval_and_ambiguous_values(self):
        entry=dict(distinct_pairs=0,required=15)
        eligible=t.unique(20,22)&t.unique(20,23)
        legal=tuple(sorted(eligible)[-3:][::-1])
        bad=next(i for i in range(1,400) if i not in t.unique(20,22) and i not in t.unique(20,23))
        pools=[(0,legal,set()),(1,(bad,*legal[1:]),set())]
        for trial,expected in (([True],22),([None,True],23)):
            with self.subTest(expected=expected),patch.object(t,"pool_audit",return_value=entry), \
                    patch.object(t,"options",return_value=pools),patch.object(t,"choose",side_effect=trial) as choose:
                n,_,attempts=t.allocate([dict(scene=1,tick_step=20)],set(),set())
                self.assertEqual(n,expected)
                self.assertEqual(choose.call_count,len(trial))
                self.assertEqual(attempts[-1]["legal_triples"],[1])

    def test_no_axis_extension_without_shortage(self):
        with patch.object(t,"pool_audit",return_value=dict(distinct_pairs=15,required=15)), \
                patch.object(t,"choose") as choose,self.assertRaisesRegex(ValueError,"not ruled out"):
            t.allocate([],set(),set())
        choose.assert_not_called()

    def test_axis_and_template(self):
        rows=t.read(t.TEMPLATES)
        groups=t.sources()
        values=[100,177,184,197,182]
        for n in t.INTERVALS:
            for step in (10,20):
                self.assertGreater(t.tick_audit(step,n)["clearance"],0)
            hi=t.substitute(rows[3],values,n,groups)
            q=t.substitute(rows[0],values,n,groups)
            self.assertEqual(q["operands"],[184,177])
            self.assertEqual(q["expected"],7)
            self.assertEqual(hi["expected"],184)
            self.assertEqual(q["operand_labels"][0],hi["read_label"])
            self.assertIn(q["operand_labels"][0],q["question"])
            self.assertNotEqual(q["source_group"],rows[0]["source_group"])
            self.assertTrue(q["case_id"].startswith("triangle-v43-"))
        with self.assertRaises(ValueError):
            t.substitute(rows[0],[100,155,184,197,182],22,groups)

    def test_downstream_vetoes(self):
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(Path("."),{"may_check_reload":False},True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(Path("."),{"may_check_regression":False},True)


if __name__=="__main__":
    unittest.main()
