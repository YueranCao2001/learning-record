"""Synthetic gate checks and prior capacity only. No v40 transfer chart is created."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_vision_v40 as t
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v37-01-a", case_id="triangle-v37-01-a-hm",
                pair_id="triangle-v37-01", image_path="images/triangle-v37-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    parent = {**identity,"adapter_model.safetensors":"3"*64}
    return dict(may_check_transfer=True,candidate=t.ARM,adapters=dict(vision=identity,parent=parent),
                original=dict(checks=dict(vision=checks)),plan="pin",
                protection=dict(base=dict(highest=4),vision=dict(schema=23,highest=4)))


def study():
    return dict(dev="pin",plan="pin",manifest="pin",may_design_transfer=True,passes_diagnostic=True,
                tick_protection=True,leave_one_out=[1]*16,dev_pass=True)


class VisionTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","direct","metric","schema","highest","study"):
            q,r = dev(),study()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="direct":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"][t.ARM]["changes"]["read.answer_correct"]["passed"] = False
            elif failure=="study":
                r["may_design_transfer"] = False
            else:
                q["protection"][t.ARM][failure] -= 1
            with self.subTest(failure=failure), patch.object(t,"load",side_effect=[q,r]), \
                    patch.object(t,"design") as design, patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_replayed_flags_and_receipts(self):
        for failure in ("dev","study","parent","leave","veto","plan","tick",None):
            a,b = dev(),study()
            plan = dict(parent=a["adapters"]["parent"],candidate=t.ARM)
            if failure=="leave":
                b["leave_one_out"][-1]=0
            elif failure=="veto":
                b["passes_diagnostic"]=False
            elif failure=="plan":
                b["plan"]="old"
            elif failure=="tick":
                b["tick_protection"]=False
            elif failure=="parent":
                plan["parent"]=a["adapters"]["vision"]
            api = Mock()
            api.development.return_value = dict(a,extra=True) if failure=="dev" else a
            api.score.return_value = dict(b,extra=True) if failure=="study" else b
            with self.subTest(failure=failure),patch.dict("sys.modules",{"score_vision_v40":api}), \
                    patch.object(t,"load",side_effect=[a,b,plan]),patch.object(t,"sha",return_value="pin"), \
                    patch.object(Path,"read_bytes",side_effect=[t.encode(a),t.encode(b)]):
                if failure:
                    with self.assertRaises(ValueError):
                        t.require_candidate(Path("."))
                else:
                    self.assertEqual(t.require_candidate(Path(".")),(a["adapters"][t.ARM],plan["parent"]))
                    api.development.assert_called_once_with(Path("."),True)
                    api.score.assert_called_once_with(Path("."),True)

    def test_archived_inputs_and_capacity(self):
        from build_palette_v28 import history,parent_pools
        self.assertEqual(t.sha(t.TEMPLATES.parent/"audit.json"),t.AUDIT_PIN)
        prior,protected = t.previous.pools(list(history()),list(parent_pools()))
        for path,pin in t.RECENT.items():
            self.assertEqual(t.sha(path),pin)
            rows=t.read(path)
            prior.extend(rows)
            protected.extend(rows)
        blocked = t.historical_pairs(prior)|t.cooccurrences(protected)
        with patch.object(t,"choose") as choose,patch.object(t,"render_panel") as render:
            attempts=t.capacity(t.read(t.TEMPLATES)[::12],blocked)
        choose.assert_not_called()
        render.assert_not_called()
        self.assertEqual([r["intervals"] for r in attempts],list(t.previous.INTERVALS))
        self.assertEqual((attempts[-1]["distinct_pairs"],attempts[-1]["required"]),(10,15))

    def test_earlier_vetoes_are_required(self):
        parent=dev()["adapters"]["parent"]
        chart=dict(manifest=t.sha(t.TEMPLATES),sources={"ok":True})
        for failed in ("v37","v38",None):
            tr=dict(may_check_reload=failed=="v37",transfer_checks={"axis":failed=="v37"})
            old=dict(may_design_transfer=failed=="v38",passes_diagnostic=failed=="v38")
            def data(path):
                return chart if path.name=="audit.json" else {"parent":parent}
            with self.subTest(failed=failed),patch.object(t,"load",side_effect=data), \
                    patch.object(t.previous,"inputs",return_value=([],[],chart["sources"])), \
                    patch.object(t.previous,"score",return_value=tr), \
                    patch("score_ticks_v38.development",return_value=dev()), \
                    patch("score_ticks_v38.score",return_value=old):
                if failed:
                    with self.assertRaisesRegex(ValueError,"veto missing"):
                        t.provenance(parent)
                else:
                    self.assertEqual(t.provenance(parent),([],[]))

    def test_v39_development_or_study_veto_is_required(self):
        base=dev()["adapters"]["parent"]
        for fail in ("dev","metric","both","passed","edited"):
            passed=fail not in ("dev","both")
            diagnostic=fail not in ("metric","both")
            one=dict(candidate="sequence",adapters=dict(parent=base),passed=dict(sequence=passed),
                     may_check_transfer=passed,plan=t.PLAN39)
            two=dict(dev_pass=passed,passes_diagnostic=diagnostic,may_design_transfer=passed and diagnostic,
                     plan=t.PLAN39,dev="dev_pin")
            if fail=="edited":
                two["may_design_transfer"]=False
            api=Mock()
            api.development.return_value=one
            api.score.return_value=two
            def digest(path):
                return {"sequence-plan-v39.json":t.PLAN39,"score_sequence_v39.py":t.SCORE39,
                        "dev.json":"dev_pin","study.json":"study_pin"}[path.name]
            with self.subTest(fail=fail),patch.dict("sys.modules",{"score_sequence_v39":api}), \
                    patch.object(Path,"exists",return_value=False),patch.object(t,"sha",side_effect=digest), \
                    patch.object(Path,"read_bytes",side_effect=[t.encode(one),t.encode(two)]):
                if fail in ("passed","edited"):
                    with self.assertRaisesRegex(ValueError,"veto missing"):
                        t.previous_veto(base)
                else:
                    result=t.previous_veto(base)
                    self.assertEqual(result["stop"],"diagnostic" if passed else "development")

    def test_v39_pipeline_cannot_already_be_open(self):
        for path in ("transfer","scores/transfer.json","independent","scores/regression.json"):
            with self.subTest(path=path),patch.object(Path,"exists",lambda p:p==t.V39/path), \
                    self.assertRaisesRegex(ValueError,"proceeded beyond"):
                t.previous_veto({})

    def test_v40_coverage_drift_or_old_diagnostic_is_rejected(self):
        for n in (143,144):
            items=[dict(image_sha256=str(i//3),values=[1,2,3,4,5]) for i in range(n)]
            with self.subTest(n=n),patch.object(t,"require_candidate",return_value=({},{})), \
                    patch.object(t,"previous_veto",return_value={}), \
                    patch.object(t,"provenance",return_value=([dict(image_sha256="0")],[])), \
                    patch.object(t,"read",side_effect=lambda p:[] if p in t.RECENT else items), \
                    self.assertRaisesRegex(ValueError,"diagnostic"):
                t.inputs(Path("synthetic"))

    def test_reject_old_scale_or_failed_allocation(self):
        refs = [dict(scene=i,tick_step=10) for i in t.TIGHT]
        available = [(0,(),{(i,i+1) for i in range(15)})]
        with patch.object(t,"options",return_value=available),patch.object(t,"choose") as choose, \
                self.assertRaisesRegex(ValueError,"prior length not ruled out"):
            t.allocate(refs,set(),set(),set())
        choose.assert_not_called()
        with patch.object(t,"options",return_value=[]),patch.object(t,"choose",return_value=None), \
                self.assertRaisesRegex(ValueError,"no unique"):
            t.allocate(refs,set(),set(),set())

    def test_choose_first_feasible_only_and_exclude_ambiguous(self):
        refs = [dict(scene=1,tick_step=20)]
        candidates = [(0,(23,17,16),set()), (0,(23,17,2),set())]
        with patch.object(t,"capacity",return_value=[]),patch.object(t,"options",return_value=candidates) as opt, \
                patch.object(t,"choose",side_effect=[None,"second"]) as choose:
            n,_,attempts = t.allocate(refs,set(),{(7,5)},{(8,7)})
        self.assertEqual(n,22)
        self.assertEqual(choose.call_count,2)
        self.assertEqual(attempts[-1]["legal_triples"],[1])
        self.assertEqual(opt.call_args.args[2],{(7,5),(8,7)})

    def test_coordinate_inverse_and_canvas(self):
        for n in t.INTERVALS:
            bounds=t.plot(n)
            self.assertEqual(bounds,(96,120,704,120+14*n))
            for step in (10,20):
                top=n*step
                ys=[t.y_at(v,top,n) for v in range(1,top)]
                unique={v for v in range(1,top) if ys.count(ys[v-1])==1}
                self.assertEqual(unique,t.unique(step,n))
                audit=t.tick_audit(step,n)
                self.assertEqual((audit["min_spacing"],audit["clearance"]),(14,1))
                self.assertEqual(len(audit["boxes"]),n+1)
        with self.assertRaisesRegex(ValueError,"scale"):
            t.plot(24)

    def test_geometry_must_be_injective_and_shared(self):
        labels = ["A","B","C","D","E"]
        groups = {"x":dict(kind="line",unit="L",labels=labels,title_boxes={"lm":[0,-14,180,18]},
                           label_boxes=[[-20,-8,20,12]]*5,unit_box=[0,-9,80,11])}
        for n in t.INTERVALS:
            q=dict(scene=1,color="#184F79",tick_step=20,top_tick=20*n,chart_type="line",source_group="x",
                   unit="L",values=[20*n-3,203,320,13,230],indices=[2,4],operand_labels=["C","E"])
            views=[dict(q,value_labels=flag) for flag in (False,True) for _ in range(6)]
            with patch.object(t,"FONT_METRICS",t.sha256(t.encode(groups)).hexdigest()):
                g,_=t.geometry(views,groups)
                self.assertEqual(g["shifted_scenes"],[1])
                chart=g["charts"]["1"]
                self.assertGreater(chart["min_text_gap"],0)
                self.assertGreater(chart["min_axis_data_gap"],0)
                views[6]["color"]="other"
                with self.assertRaisesRegex(ValueError,"paired"):
                    t.geometry(views,groups)
                views[6]["color"]=q["color"]
                q["values"][3]=2
                with self.assertRaisesRegex(ValueError,"nonunique"):
                    t.geometry(views,groups)

    def test_each_transfer_stratum_vetoes(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="vision" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","vision")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_vision_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="vision",adapter=dev()["adapters"]["vision"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/vision",source/"repeat",info["adapter"])
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(source,result,True)

    def test_regression_stops_at_first_veto(self):
        source = Path("synthetic")
        models = {"adapter":{"x":1},"may_check_regression":True}
        for stop in (1,2,3,None):
            checks = [True,True,True]
            if stop:
                checks[stop-1] = False
            with patch.object(gates,"compare",return_value=({},[],[])) as calls, \
                    patch.object(gates,"regression_ok",side_effect=checks), \
                    patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                    patch("builtins.print"):
                verdict = t.regression(source,models,True)
            self.assertEqual(calls.call_count,stop or 3)
            self.assertEqual(list(verdict["regression"]),["v3","v4","v5"][:stop])
            self.assertEqual(verdict["may_open_fresh"],stop is None)

    def test_scoring_archives_diagnostics_in_both_modes(self):
        for replay in (False,True):
            with patch.object(t,"run_panel",return_value={}) as run, \
                    patch.object(t,"read",return_value=[]), \
                    patch("audit_triad_v23.summarize",return_value={}), \
                    patch.object(t,"archive") as archive:
                t.score(Path("."),{},replay)
                run.assert_called_once_with(Path("."),{},replay,"vision")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
