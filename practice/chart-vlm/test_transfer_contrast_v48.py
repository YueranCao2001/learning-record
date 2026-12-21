"""No live renderer, training, candidate inference or generation of a new panel."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_contrast_v48 as t
import transfer_layout_v19 as gates


def dev():
    parent = t.load(t.V43/"scores/dev.json")["adapters"]["gap"]
    arm = {"adapter_config.json":"1"*64, "adapter_model.safetensors":"2"*64}
    checks = dict(eligible=True, changes={k:dict(passed=True) for k in gates.RULES})
    return dict(may_check_transfer=True,candidate="contrast",checkpoint="s016",adapters=dict(contrast=arm,parent=parent),
                original=dict(checks=dict(contrast=checks)),plan="plan",
                protection=dict(base=dict(highest=4),contrast=dict(schema=23,highest=4)))


class ContrastTransferTests(unittest.TestCase):
    def test_every_development_gate_precedes_data(self):
        for failure in ("locked","winner","schema","highest",*gates.RULES):
            a = dev()
            if failure=="locked":
                a["may_check_transfer"] = False
            elif failure=="winner":
                a["candidate"] = "other"
            elif failure in ("schema","highest"):
                a["protection"]["contrast"][failure] -= 1
            else:
                a["original"]["checks"]["contrast"]["changes"][failure]["passed"] = False
            with self.subTest(failure=failure), patch.object(t,"load",return_value=a), \
                    patch.object(t,"design") as design,patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_replayed_dev_identity(self):
        for failure in ("score","parent","weights","alternate","plan","dense_alternate","project_alternate","anchor_alternate","language_only","order","stop","pool",None):
            a = dev()
            root = Path("mock")
            parent = a["adapters"]["parent"]
            plan = dict(candidate="contrast",parent=parent,arms=list(t.STOPS),stops=t.STOPS,
                        manifest=dict(gap=t.PINS[t.V43/"data/manifest.jsonl"],dense=t.PINS[t.V44/"data/manifest.jsonl"]))
            if failure=="pool":
                plan["manifest"]["gap"] = "changed"
            if failure=="parent":
                a["adapters"]["parent"] = a["adapters"]["contrast"]
            elif failure=="weights":
                a["adapters"]["contrast"] = parent
            elif failure=="alternate":
                a["adapters"]["contrast"] = t.load(t.V43/"train/s016/train-receipt.json")["artifact_sha256"]
            elif failure=="plan":
                a["plan"] = "different"
            elif failure=="dense_alternate":
                a["adapters"]["contrast"] = t.load(t.V44/"train/s064/train-receipt.json")["artifact_sha256"]
            elif failure=="project_alternate":
                a["adapters"]["contrast"] = t.load(t.V45/"train/s032/train-receipt.json")["artifact_sha256"]
            elif failure=="anchor_alternate":
                a["adapters"]["contrast"] = t.load(t.V47/"train/s024/train-receipt.json")["artifact_sha256"]
            elif failure=="language_only":
                a["adapters"]["contrast"]["adapter_config.json"]=parent["adapter_config.json"]
            elif failure=="order":
                plan["arms"].reverse()
            elif failure=="stop":
                a["checkpoint"] = "s048"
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
            with self.subTest(failure=failure),patch.dict("sys.modules",{"score_contrast_v48":api}), \
                    patch.object(t,"load",side_effect=load),patch.object(t,"previous_veto",return_value=parent), \
                    patch.object(t,"sha",return_value="plan"),patch.object(Path,"read_bytes",read_bytes):
                if failure:
                    with self.assertRaises(ValueError):
                        t.require_candidate(root)
                else:
                    self.assertEqual(t.require_candidate(root), a["adapters"]["contrast"])
                api.development.assert_called_once_with(root,True)

    def test_prior_inventory_capacity(self):
        visible,_,_,names,_,source = t.inventory(t.DAY/"contrast-v48")
        self.assertEqual(set(source),{"v41","v42","v43","v43_transfer","v44","v46"})
        for path in (t.V43/"data/manifest.jsonl",t.V43/"transfer/data"/t.MANIFEST,t.V44/"data/manifest.jsonl",t.V46/"data/manifest.jsonl"):
            rows = t.read(path)
            self.assertTrue(t.cooccurrences(rows)<=visible)
            self.assertTrue({l for q in rows for l in q["labels"]}<=names)
        new={label for g in t.sources().values() for label in g["labels"]}
        self.assertEqual(len(new),80)
        self.assertFalse(new & names)
        refs=t.read(t.TEMPLATES)[::12]
        self.assertEqual([t.pool_audit(refs,n,visible)["distinct_pairs"] for n in (20,21,22)],[0,0,0])
        last=t.pool_audit(refs,23,visible)
        self.assertGreaterEqual(last["distinct_pairs"],last["required"])
        # Only count independent target edges. Never choose distractors, export questions or run inference.
        pools=[]
        for r in refs:
            domain=t.unique(r["tick_step"],23)
            pools.append([pairs for _,triple,pairs in t.options(r,23,visible,set()) if set(triple)<=domain])
        def enough(remaining,used):
            return not remaining or any(enough(remaining[1:],used|edges)
                                        for edges in remaining[0] if not used&edges)
        self.assertTrue(enough(sorted(pools,key=len),set()))

    def test_production_veto_replays(self):
        self.assertEqual(t.previous_veto(),t.load(t.V43/"scores/dev.json")["adapters"]["gap"])

    def test_veto_required(self):
        for bad in (dict(may_check_reload=True),dict(transfer_checks=dict(axis=True,labels=True,probes=True)),
                    dict(candidate="s016"),dict(adapter={})):
            veto=dict(t.load(t.V43/"scores/transfer.json"),**bad)
            with self.subTest(bad=bad),patch.object(t.v43,"panel",return_value={}), \
                    patch.object(t.v43,"score",return_value=veto), \
                    self.assertRaisesRegex(ValueError,"v43 probe veto"):
                t.previous_veto()

    def test_development_vetoes_required(self):
        parent=t.load(t.V43/"scores/dev.json")["adapters"]["gap"]
        for folder,arm,plan in ((t.V44,"dense","dense-plan-v44.json"),(t.V45,"project","project-plan-v45.json")):
            archived=t.load(folder/"scores/dev.json")
            for change in (dict(may_check_transfer=True),dict(candidate="s032"),dict(adapters={})):
                failed=Mock(return_value=dict(archived,**change))
                with self.subTest(folder=folder,change=change),self.assertRaisesRegex(ValueError,"development veto"):
                    t.dev_veto(parent,folder,arm,t.P/plan,failed)
                failed.assert_called_once_with(folder,True)
            with patch.object(Path,"exists",return_value=True),self.assertRaisesRegex(ValueError,"advanced"):
                t.dev_veto(parent,folder,arm,t.P/plan,Mock())

    def test_anchor_veto_prevents_any_substitution(self):
        parent=t.load(t.V43/"scores/dev.json")["adapters"]["gap"]
        dev=t.load(t.V47/"scores/dev.json")
        path=t.V47/"scores/checkpoints.json"
        for change in (dict(candidate="anchor"),dict(may_check_transfer=True),dict(selection="other")):
            with self.subTest(change=change),patch("score_anchor_v47.development",return_value=dict(dev,**change)), \
                    self.assertRaisesRegex(ValueError,"v47 development veto"):
                t.anchor_veto(parent)
        with patch.object(Path,"exists",return_value=True),self.assertRaisesRegex(ValueError,"v47 advanced"):
            t.anchor_veto(parent)
        for good in (True,False):
            trial=t.load(path)
            arm="s048"
            row=trial["original"]["checks"][arm]
            row["eligible"]=True
            for test in row["changes"].values():
                test["passed"]=True
            trial["protection"][arm].update(schema=24 if good else 22,highest=4)
            with self.subTest(eligible=good),patch("score_anchor_v47.development",return_value=dev), \
                    patch.object(t,"load",side_effect=[t.load(t.ANCHOR_PLAN),trial]):
                if good:
                    with self.assertRaisesRegex(ValueError,"v47 eligible"):
                        t.anchor_veto(parent)
                else:
                    self.assertEqual(t.anchor_veto(parent)["selection"],dev["selection"])

    def test_v46_is_exposure_only(self):
        rows = [dict(scene=k,labels=[f"{k}-{s}" for s in "abcde"],values=list(range(5)),
                     image_sha256=f"image-{k}-{i}",variant=i,role=role)
                for k in range(8) for i in ("s1","s2","d1","d2") for role in ("high","low","diff")]
        t.verify_scale(rows)
        with self.assertRaisesRegex(ValueError,"coverage"):
            t.verify_scale(rows[:-1])
        with patch.object(Path,"exists",return_value=True),self.assertRaisesRegex(ValueError,"diagnostic-only"):
            t.verify_scale(rows)
        with self.assertRaisesRegex(ValueError,"unmatched"):
            t.verify_scale([dict(rows[0],role="diff"),*rows[1:]])
        rows[0]["values"]=[2,3,4,5,6]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            t.verify_scale(rows)

    def test_no_new_training_pool(self):
        with self.assertRaisesRegex(ValueError,"unexpected v48"):
            t.inventory(t.V44)

    def test_no_unregistered_interval(self):
        entry=dict(distinct_pairs=0,required=15)
        with patch.object(t,"pool_audit",return_value=entry), \
                patch.object(t,"choose",return_value=None) as choose, \
                self.assertRaisesRegex(ValueError,"no legal transfer"):
            t.allocate([],set(),set())
        self.assertEqual(choose.call_count,1)
        self.assertEqual(choose.call_args.args[1],23)

    def test_first_feasible_interval_and_ambiguous_values(self):
        entry=dict(distinct_pairs=0,required=15)
        eligible=t.unique(20,22)&t.unique(20,23)
        legal=tuple(sorted(eligible)[-3:][::-1])
        bad=next(i for i in range(1,400) if i not in t.unique(20,22) and i not in t.unique(20,23))
        pools=[(0,legal,set()),(1,(bad,*legal[1:]),set())]
        for trial,expected in (([True],23),):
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
            self.assertTrue(q["case_id"].startswith("triangle-v48-"))
        with self.assertRaises(ValueError):
            t.substitute(rows[0],[100,155,184,197,182],23,groups)

    def test_downstream_vetoes(self):
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(Path("."),{"may_check_reload":False},True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(Path("."),{"may_check_regression":False},True)


if __name__=="__main__":
    unittest.main()
