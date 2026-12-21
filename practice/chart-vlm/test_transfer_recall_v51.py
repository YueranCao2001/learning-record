"""No live renderer, training, candidate inference or generation of a new panel."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_recall_v51 as t
import transfer_layout_v19 as gates


def dev():
    parent = t.load(t.V48/"scores/dev.json")["adapters"]["contrast"]
    arm = {"adapter_config.json":"1"*64, "adapter_model.safetensors":"2"*64}
    checks = dict(eligible=True, changes={k:dict(passed=True) for k in gates.RULES})
    return dict(may_check_transfer=True,candidate="recall",checkpoint="s032",adapters=dict(recall=arm,parent=parent),
                original=dict(checks=dict(recall=checks)),plan="plan",
                protection=dict(base=dict(highest=4),recall=dict(schema=23,highest=4)))


class RecallTransferTests(unittest.TestCase):
    def test_every_development_gate_precedes_data(self):
        for failure in ("locked","winner","schema","highest",*gates.RULES):
            a = dev()
            if failure=="locked":
                a["may_check_transfer"] = False
            elif failure=="winner":
                a["candidate"] = "other"
            elif failure in ("schema","highest"):
                a["protection"]["recall"][failure] -= 1
            else:
                a["original"]["checks"]["recall"]["changes"][failure]["passed"] = False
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
            plan = dict(candidate="recall",parent=reference,initial=reference,arms=list(t.STOPS),stops=t.STOPS,
                        manifest="plan",audit="plan")
            if failure=="pool":
                plan["manifest"] = "changed"
            elif failure=="audit":
                plan["audit"] = "changed"
            elif failure=="candidate":
                plan["candidate"] = "changed"
            elif failure=="parent":
                a["adapters"]["parent"] = a["adapters"]["recall"]
            elif failure=="weights":
                a["adapters"]["recall"] = reference
            elif failure=="alternate":
                a["adapters"]["recall"] = t.load(t.V48/"train/s064/train-receipt.json")["artifact_sha256"]
            elif failure=="plan":
                a["plan"] = "different"
            elif failure=="order":
                plan["arms"].reverse()
            elif failure=="stop":
                a["checkpoint"] = "s264"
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
            with self.subTest(failure=failure),patch.dict("sys.modules",{"score_recall_v51":api}), \
                    patch.object(t,"load",side_effect=load),patch.object(t,"previous_veto",return_value=reference), \
                    patch.object(t,"sha",return_value="plan"),patch.object(Path,"read_bytes",read_bytes):
                if failure:
                    with self.assertRaises(ValueError):
                        t.require_candidate(root)
                else:
                    self.assertEqual(t.require_candidate(root), a["adapters"]["recall"])
                api.development.assert_called_once_with(root,True)

    def test_v50_rejection_cannot_be_replaced(self):
        score=t.load(t.V50/"scores/transfer.json")
        reference=t.load(t.PLAN)["parent"]
        initial=t.load(t.PLAN)["initial"]
        with patch.object(t.v50,"panel"),patch.object(t.v50,"score") as run:
            run.return_value=score
            self.assertEqual(t.previous_veto(reference,initial)["stage"],"transfer")
            for bad in (dict(may_check_reload=True),dict(adapter=reference),
                        dict(transfer_checks=dict(axis=False,labels=True,probes=True))):
                run.return_value=dict(score,**bad)
                with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,"annotated veto"):
                    t.previous_veto(reference,initial)
            with self.assertRaisesRegex(ValueError,"checkpoint changed"):
                t.previous_veto(reference,reference)
        with patch.object(Path,"exists",return_value=True),self.assertRaisesRegex(ValueError,"advanced"):
            t.previous_veto(reference,initial)

    def test_same_chart_changes_only_second_pair(self):
        rows=t.read(t.DAY/"recall-v51/data/manifest.jsonl")
        t.verify_rehearsal(rows)
        def changed(k, **changes):
            return [*rows[:k],dict(rows[k],**changes),*rows[k+1:]]
        for bad in (rows[1:], changed(1,expected=-1),changed(70,expected=-1),changed(76,indices=[1,1]),
                    changed(72,split="dev"),changed(79,question="other"),changed(80,image_sha256="wrong")):
            with self.assertRaises(ValueError):
                t.verify_rehearsal(bad)

    def test_exclusions_and_capacity(self):
        root=t.DAY/"recall-v51"
        visible,series,images,names,_,source=t.inventory(root)
        self.assertEqual(set(source),{"v41","v42","v43","v43_transfer","v44","v46",
                                     "v48_transfer","v49","v50","v50_transfer","v51"})
        for path in (t.V50/"transfer/data"/t.MANIFEST,root/"data/manifest.jsonl"):
            rows=t.read(path)
            self.assertTrue(t.cooccurrences(rows)<=visible)
            self.assertTrue({l for q in rows for l in q["labels"]}<=names)
            self.assertTrue({q["image_sha256"] for q in rows}<=images)
            self.assertTrue({tuple(q["values"]) for q in rows}<=series)
        new={label for g in t.sources().values() for label in g["labels"]}
        self.assertEqual(len(new),80)
        self.assertFalse(new & names)
        refs=t.read(t.TEMPLATES)[::12]
        self.assertEqual(t.pool_audit(refs,23,visible)["distinct_pairs"],0)
        # Count edge-disjoint triples. No distractor selection, chart design or inference.
        def enough(remaining,used):
            return not remaining or any(enough(remaining[1:],used|edges)
                                        for edges in remaining[0] if not used&edges)
        for n,count,feasible in ((24,28,False),(25,142,True)):
            self.assertEqual(t.pool_audit(refs,n,visible)["distinct_pairs"],count)
            pools=[]
            for r in refs:
                domain=t.unique(r["tick_step"],n)
                pools.append([pairs for _,triple,pairs in t.options(r,n,visible,set()) if set(triple)<=domain])
            self.assertEqual(enough(sorted(pools,key=len),set()),feasible)

    def test_fixed_chart_and_tick_spacing(self):
        self.assertEqual(t.plot(24),t.v50.plot(24))
        self.assertEqual(t.plot(25),(96,92,704,442))
        for step in (10,20):
            self.assertEqual(t.tick_audit(step,25)["min_spacing"],14)
            self.assertEqual([t.y_at(x,step*25,25) for x in range(step*24+1)],
                             [t.v50.y_at(x,step*24,24) for x in range(step*24+1)])
        for n in (23,26):
            with self.assertRaises(ValueError):
                t.plot(n)

    def test_no_unregistered_interval(self):
        entry=dict(distinct_pairs=0,required=15)
        with patch.object(t,"pool_audit",return_value=entry), \
                patch.object(t,"choose",return_value=None) as choose, \
                self.assertRaisesRegex(ValueError,"no legal transfer"):
            t.allocate([],set(),set())
        self.assertEqual(choose.call_count,2)
        self.assertEqual(choose.call_args.args[1],25)

    def test_first_feasible_interval_and_ambiguous_values(self):
        entry=dict(distinct_pairs=0,required=15)
        eligible=t.unique(20,24)&t.unique(20,25)
        legal=tuple(sorted(eligible)[-3:][::-1])
        bad=next(i for i in range(1,400) if i not in t.unique(20,24) and i not in t.unique(20,25))
        pools=[(0,legal,set()),(1,(bad,*legal[1:]),set())]
        for trial,expected in (([True],24),([None,True],25)):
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
            self.assertTrue(q["case_id"].startswith("triangle-v51-"))
        with self.assertRaises(ValueError):
            t.substitute(rows[0],[100,155,184,197,182],24,groups)

    def test_downstream_vetoes(self):
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(Path("."),{"may_check_reload":False},True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(Path("."),{"may_check_regression":False},True)


if __name__=="__main__":
    unittest.main()
