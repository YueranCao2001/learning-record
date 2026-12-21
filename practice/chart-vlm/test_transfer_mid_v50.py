"""No live renderer, training, candidate inference or generation of a new panel."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_mid_v50 as t
import transfer_layout_v19 as gates


def dev():
    parent = t.load(t.V48/"scores/dev.json")["adapters"]["contrast"]
    arm = {"adapter_config.json":"1"*64, "adapter_model.safetensors":"2"*64}
    checks = dict(eligible=True, changes={k:dict(passed=True) for k in gates.RULES})
    return dict(may_check_transfer=True,candidate="mid",checkpoint="s066",adapters=dict(mid=arm,parent=parent),
                original=dict(checks=dict(mid=checks)),plan="plan",
                protection=dict(base=dict(highest=4),mid=dict(schema=23,highest=4)))


class MidTransferTests(unittest.TestCase):
    def test_every_development_gate_precedes_data(self):
        for failure in ("locked","winner","schema","highest",*gates.RULES):
            a = dev()
            if failure=="locked":
                a["may_check_transfer"] = False
            elif failure=="winner":
                a["candidate"] = "other"
            elif failure in ("schema","highest"):
                a["protection"]["mid"][failure] -= 1
            else:
                a["original"]["checks"]["mid"]["changes"][failure]["passed"] = False
            with self.subTest(failure=failure), patch.object(t,"load",return_value=a), \
                    patch.object(t,"design") as design,patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_replayed_dev_identity(self):
        root = Path("mock")
        for failure in ("score","parent","weights","alternate","plan","order","stop","pool","audit","candidate",None):
            a = dev()
            reference = a["adapters"]["parent"]
            plan = dict(candidate="mid",parent=reference,initial=reference,arms=list(t.STOPS),stops=t.STOPS,
                        manifest="plan",audit="plan")
            if failure=="pool":
                plan["manifest"] = "changed"
            elif failure=="audit":
                plan["audit"] = "changed"
            elif failure=="candidate":
                plan["candidate"] = "changed"
            elif failure=="parent":
                a["adapters"]["parent"] = a["adapters"]["mid"]
            elif failure=="weights":
                a["adapters"]["mid"] = reference
            elif failure=="alternate":
                a["adapters"]["mid"] = t.load(t.V48/"train/s064/train-receipt.json")["artifact_sha256"]
            elif failure=="plan":
                a["plan"] = "different"
            elif failure=="order":
                plan["arms"].reverse()
            elif failure=="stop":
                a["checkpoint"] = "s016"
            api = Mock()
            api.development.return_value = dict(a,extra=True) if failure=="score" else a
            original_load = t.load
            original_read = Path.read_bytes
            path = root/"scores/dev.json"
            def load(p):
                if p==path:
                    return a
                return plan if p==t.PLAN else original_load(p)
            def read_bytes(p):
                return t.encode(a) if p==path else original_read(p)
            with self.subTest(failure=failure),patch.dict("sys.modules",{"score_mid_v50":api}), \
                    patch.object(t,"load",side_effect=load),patch.object(t,"previous_veto",return_value=reference), \
                    patch.object(t,"previous_development"),patch.object(t,"sha",return_value="plan"),patch.object(Path,"read_bytes",read_bytes):
                if failure:
                    with self.assertRaises(ValueError):
                        t.require_candidate(root)
                else:
                    self.assertEqual(t.require_candidate(root), a["adapters"]["mid"])
                api.development.assert_called_once_with(root,True)

    def test_reference_terminal_gate(self):
        score=t.load(t.V48/"scores/transfer.json")
        reload=t.load(t.V48/"scores/reload.json")
        failure=t.load(t.V48/"scores/regression.json")
        with patch.object(t.v48,"panel"),patch.object(t.v48,"score",return_value=score), \
                patch.object(t.v48,"reload_check",return_value=reload),patch.object(t.v48,"regression") as regress:
            for verdict in (dict(may_open_fresh=True),dict(regression=dict(v3=True,v4=False)),dict(adapter={})):
                regress.return_value=dict(failure,**verdict)
                with self.subTest(verdict=verdict),self.assertRaisesRegex(ValueError,"v48 v5 veto"):
                    t.previous_veto()
            regress.return_value=failure
            self.assertEqual(t.previous_veto(),score["adapter"])
            with patch.object(t.v48,"score",return_value=dict(score,may_check_reload=False)), \
                    self.assertRaisesRegex(ValueError,"v48 transfer"):
                t.previous_veto()
            with patch.object(t.v48,"reload_check",return_value=dict(reload,may_check_regression=False)), \
                    self.assertRaisesRegex(ValueError,"v48 reload"):
                t.previous_veto()


    def test_v49_rejection_cannot_be_replaced(self):
        ref=t.load(t.V48/"scores/dev.json")["adapters"]["contrast"]
        dev=t.load(t.V49/"scores/dev.json")
        expected=t.previous_development(ref)
        self.assertEqual(expected["selection"],dev["selection"])
        for change in (dict(candidate="pairs"),dict(may_check_transfer=True),dict(selection="other")):
            with self.subTest(change=change),patch("score_pairs_v49.development",return_value=dict(dev,**change)), \
                    self.assertRaisesRegex(ValueError,"v49 development veto"):
                t.previous_development(ref)
        with patch.object(Path,"exists",return_value=True), self.assertRaisesRegex(ValueError,"did not stop"):
            t.previous_development(ref)

    def test_prior_inventory_capacity(self):
        root = t.DAY/"mid-v50"
        visible,series,images,names,_,source = t.inventory(root)
        self.assertEqual(set(source),{"v41","v42","v43","v43_transfer","v44","v46","v48_transfer","v49","v50"})
        for path in (t.V48/"transfer/data"/t.MANIFEST,t.V49/"data/manifest.jsonl",root/"data/manifest.jsonl"):
            rows = t.read(path)
            self.assertTrue(t.cooccurrences(rows)<=visible)
            self.assertTrue({l for q in rows for l in q.get("labels",())}<=names)
            self.assertTrue({q["image_sha256"] for q in rows}<=images)
            self.assertTrue({tuple(q["values"]) for q in rows}<=series)
        new={label for g in t.sources().values() for label in g["labels"]}
        self.assertEqual(len(new),80)
        self.assertFalse(new & names)
        refs=t.read(t.TEMPLATES)[::12]
        self.assertEqual([t.pool_audit(refs,n,visible)["distinct_pairs"] for n in (21,22,23)],[0,0,0])
        last=t.pool_audit(refs,24,visible)
        self.assertGreaterEqual(last["distinct_pairs"],last["required"])
        # Counts only. Do not select a distractor, write a target or run a model.
        pools=[]
        for r in refs:
            domain=t.unique(r["tick_step"],24)
            pools.append([pairs for _,triple,pairs in t.options(r,24,visible,set()) if set(triple)<=domain])
        def enough(remaining,used):
            return not remaining or any(enough(remaining[1:],used|edges)
                                        for edges in remaining[0] if not used&edges)
        self.assertTrue(enough(sorted(pools,key=len),set()))

    def test_original_tick_spacing_and_margins(self):
        old=t.v40.plot(23)
        new=t.plot(24)
        self.assertEqual((old[0],old[1]-14,*old[2:]),new)
        self.assertEqual((t.TITLE_Y-new[1],t.UNIT_Y-new[1]),(45-old[1],88-old[1]))
        for step in (10,20):
            self.assertEqual(t.tick_audit(step,24)["min_spacing"],14)
            self.assertEqual([t.y_at(x,step*24,24) for x in range(step*23+1)],
                             [t.v40.y_at(x,step*23,23) for x in range(step*23+1)])
        for n in (22,23,25):
            with self.assertRaises(ValueError):
                t.plot(n)

    def test_no_unregistered_interval(self):
        entry=dict(distinct_pairs=0,required=15)
        with patch.object(t,"pool_audit",return_value=entry), \
                patch.object(t,"choose",return_value=None) as choose, \
                self.assertRaisesRegex(ValueError,"no legal transfer"):
            t.allocate([],set(),set())
        self.assertEqual(choose.call_count,1)
        self.assertEqual(choose.call_args.args[1],24)

    def test_first_feasible_interval_and_ambiguous_values(self):
        entry=dict(distinct_pairs=0,required=15)
        eligible=t.unique(20,24)
        legal=tuple(sorted(eligible)[-3:][::-1])
        bad=next(i for i in range(1,400) if i not in t.unique(20,24))
        pools=[(0,legal,set()),(1,(bad,*legal[1:]),set())]
        for trial,expected in (([True],24),):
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
            self.assertTrue(q["case_id"].startswith("triangle-v50-"))
        with self.assertRaises(ValueError):
            t.substitute(rows[0],[100,155,184,197,182],24,groups)

    def test_downstream_vetoes(self):
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(Path("."),{"may_check_reload":False},True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(Path("."),{"may_check_regression":False},True)


if __name__=="__main__":
    unittest.main()
