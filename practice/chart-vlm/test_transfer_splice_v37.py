"""Synthetic transfer and gating tests. No real v37 panel is opened."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_splice_v37 as t
import transfer_digit_v27 as v27
import transfer_guard_v24 as frozen
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v36-01-a", case_id="triangle-v36-01-a-hm",
                pair_id="triangle-v36-01", image_path="images/triangle-v36-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True,candidate="splice",adapters=dict(splice=identity),
                original=dict(checks=dict(splice=checks)),
                protection=dict(base=dict(highest=4),splice=dict(schema=23,highest=4)))


class SpliceTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","direct","metric","schema","highest"):
            q = dev()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="direct":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"]["splice"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                q["protection"]["splice"][failure] -= 1
            with self.subTest(failure=failure), patch.object(t,"load",return_value=q), \
                    patch.object(t,"design") as design, patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_success_flag_cannot_bypass_development_replay(self):
        root = Path("synthetic")
        original = dev()
        original["plan"] = "plan"
        original["adapters"]["parent"] = {**original["adapters"]["splice"],"adapter_model.safetensors":"3"*64}
        trainer = Mock()
        for drift in ("veto","replaced","parent"):
            check = dict(original)
            plan = dict(parent=original["adapters"]["parent"],candidate="splice")
            if drift=="veto":
                check["may_check_transfer"] = False
            elif drift=="replaced":
                check["extra"] = True
            else:
                plan["parent"] = original["adapters"]["splice"]
            trainer.development.reset_mock()
            trainer.development.return_value = check
            with self.subTest(drift=drift),patch.dict("sys.modules",{"splice_v37":trainer}), \
                    patch.object(t,"load",side_effect=[original,plan]),patch.object(t,"sha",return_value="plan"), \
                    patch.object(Path,"read_bytes",return_value=t.encode(original)),patch.object(t,"provenance") as rows, \
                    patch.object(t,"design") as design,self.assertRaises(ValueError):
                t.panel(root,None)
            trainer.development.assert_called_once_with(root,True)
            rows.assert_not_called()
            design.assert_not_called()

    def test_locked_allocator_and_renderer(self):
        self.assertIs(t.options,frozen.options)
        self.assertIs(t.choose,frozen.choose)
        self.assertIs(t.exposure,v27.exposure)
        self.assertEqual(t.PLOT,(96,120,704,400))
        self.assertEqual(t.INTERVALS,(10,12,14,15,16,17,18,19,20))
        self.assertEqual(t.SEED,241217)

    def test_archived_manifest_and_digest_drift(self):
        audit = t.TEMPLATES.parent/"audit.json"
        self.assertEqual(t.sha(audit),t.AUDIT_PIN)
        self.assertEqual(t.sha(t.TEMPLATES),t.load(audit)["manifest"])
        self.assertEqual(t.sha(t.DONOR),t.DONOR_PIN)
        self.assertEqual(t.load(t.DONOR)["name"],"late")
        with patch("balance_v36.development") as dev,patch.object(t,"sha",return_value="0"*64), \
                self.assertRaisesRegex(ValueError,"source drift"):
            t.provenance({})
        dev.assert_not_called()

    def test_requires_an_observed_veto_at_first_stop(self):
        for stop in ("transfer","reload","v5",None):
            passed = stop!="transfer"
            transfer = dict(may_check_reload=passed,transfer_checks={"axis":passed})
            repeat = dict(may_check_regression=stop!="reload",repeat={"changed":["x"] if stop=="reload" else []})
            decision = dict(may_open_fresh=not stop,regression=dict(v3=True,v4=True,v5=stop!="v5"))
            with patch.object(t.previous,"score",return_value=transfer) as run, \
                    patch.object(t.previous,"reload_check",return_value=repeat) as reload, \
                    patch.object(t.previous,"regression",return_value=decision) as regress, \
                    patch.object(t,"sha",return_value="hash"):
                if stop is None:
                    with self.assertRaisesRegex(ValueError,"not vetoed"):
                        t.previous_veto({})
                else:
                    self.assertEqual(t.previous_veto({})["v36_veto"],stop)
                run.assert_called_once_with(t.V36,{},True)
                self.assertEqual(reload.called,stop!="transfer")
                self.assertEqual(regress.called,stop in ("v5",None))
        with patch.object(t.previous,"score",side_effect=FileNotFoundError),self.assertRaises(FileNotFoundError):
            t.previous_veto({})

    def test_refuse_unsubstantiated_veto(self):
        with patch.object(t.previous,"score",return_value=dict(may_check_reload=False,transfer_checks={"axis":True})), \
                patch.object(t,"sha",return_value="hash"),self.assertRaisesRegex(ValueError,"no transfer veto"):
            t.previous_veto({})

    def test_prior_and_protected_scopes(self):
        from build_palette_v28 import history,parent_pools
        prior,protected = t.pools(history(),parent_pools())
        sources = {q["origin"] for q in prior}
        locked = {q["origin"] for q in protected}
        self.assertEqual((len(sources),len(locked)),(125,26))
        for p in (t.TEMPLATES,t.previous.TRAIN,t.previous.RANGE,t.previous.TEMPLATES):
            self.assertIn(p.relative_to(t.P).as_posix(),locked)
        pairs = t.historical_pairs(prior)
        self.assertEqual(len(pairs),2600)
        blocked = pairs | t.cooccurrences(protected)
        self.assertEqual(len(blocked),8507)
        # Only aggregate historical capacity. No next-series allocation or rendering.
        with patch.object(t,"choose") as choose:
            attempts = t.capacity(t.read(t.TEMPLATES)[::12],blocked)
        choose.assert_not_called()
        self.assertEqual([r["intervals"] for r in attempts],list(t.previous.INTERVALS))
        self.assertEqual(attempts[-1],dict(intervals=19,scenes=[2,3,4,7,8],counts=[3,5,4,4,4],
                                           distinct_pairs=12,required=15,assigned=False))

    def test_no_expansion_unless_shorter_capacity_is_exhausted(self):
        refs = [dict(scene=i,tick_step=10) for i in t.TIGHT]
        available = [(0,(),{(i,i+1) for i in range(15)})]
        with patch.object(t,"options",return_value=available),patch.object(t,"choose") as choose, \
                self.assertRaisesRegex(ValueError,"prior length not ruled out"):
            t.allocate(refs,set(),set(),set())
        choose.assert_not_called()
        with patch.object(t,"options",return_value=[]),patch.object(t,"choose",return_value=None), \
                self.assertRaisesRegex(ValueError,"no disjoint"):
            t.allocate(refs,set(),set(),set())

    def test_exclusion_boundary(self):
        previous = dict(operands=[9,8],values=[9,8,7,6,5])
        parent = dict(task="read",values=[28,27,26,25,24])
        axis = dict(task="read",values=[38,42,50,55,79])
        current = dict(task="read",values=[45,52,51,69,73])
        prior, train = [previous,parent,axis,current], [parent,current]
        with patch.object(t,"read",return_value=[fixture()]), \
                patch.object(t,"allocate",side_effect=RuntimeError("synthetic stop")) as allocator, \
                self.assertRaisesRegex(RuntimeError,"synthetic stop"):
            t.design(prior,train)
        _,seen,blocked,avoid = allocator.call_args.args
        self.assertEqual(seen,{tuple(q["values"]) for q in prior})
        self.assertTrue({(9,8),(28,24),(73,45)} <= blocked)
        self.assertIn((9,5),avoid)
        self.assertIn((55,42),avoid)
        self.assertNotIn((55,42),blocked)

    def test_common_axis_expansion(self):
        ref = fixture()
        values = [7,81,89,95,86]
        row = t.substitute(ref,values,20)
        self.assertEqual(row["top_tick"],200)
        self.assertEqual(row["question"],ref["question"])
        self.assertNotIn("image_sha256",row)
        for k in ("case_id","image_id","pair_id","image_path"):
            self.assertEqual(row[k],ref[k].replace("triangle-v36-","triangle-v37-"))
        self.assertEqual(fixture(),ref)
        for role,value in zip("hml",row["triplet"],strict=True):
            probe = t.substitute(dict(ref,task="read",role=role),values,20)
            self.assertEqual(probe["expected"],value)
        with self.assertRaises(ValueError):
            t.substitute(ref,values,19)

    def test_disallow_changed_rank_or_gap_stratum(self):
        for values in ([7,81,86,95,89],[7,71,89,95,79],[7,71,89,95,78],[7,80,89,95,86]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                t.substitute(fixture(),values,20)

    def test_audit_distinguishes_background_exposure(self):
        prior = [dict(origin="old",values=[32,41,56,71,95]),
                 dict(origin="old",values=[32,41,56,71,95]),
                 dict(origin="train",values=[34,37,44,71,95])]
        targets = {(41,32),(61,53)}
        visible = targets | {(95,71)}
        summary = t.exposure(prior,targets,visible)
        self.assertEqual(summary["old"],dict(target_pairs=[[41,32]],all_pairs_including_distractors=2))
        self.assertEqual(summary["train"],dict(target_pairs=[],all_pairs_including_distractors=1))

    def test_clearance_boundary_in_both_dimensions(self):
        u = [96,79,176,99]
        for box,shift in (([140,100,174,117],0),([177,98,211,115],0),([140,99,174,116],-2),
                          ([140,98,174,115],-2),([176,98,210,115],-2)):
            info = t.place_unit(u,[box])
            self.assertEqual(info["dy"],shift)
            self.assertGreater(info["after"],0)
        with self.assertRaisesRegex(ValueError,"conflict"):
            t.place_unit(u,[[140,97,174,114]])

    def test_new_scale_and_shared_image_pair_layout(self):
        for step in (10,20):
            out = t.tick_audit(step)
            self.assertEqual((out["min_spacing"],out["clearance"]),(14,1))
            self.assertEqual(len(out["boxes"]),21)
        # Artificial first point at the upper boundary. Its stroke overlaps the unit by 1px.
        labels = ["A","B","C","D","E"]
        sources = {"x":dict(kind="line",unit="L",labels=labels,title_boxes={"lm":[0,-14,180,18]},
                           label_boxes=[[-20,-8,20,12]]*5,unit_box=[0,-9,80,11])}
        for first,second,dy in ((398,203,-2),(397,203,-2),(396,203,0),(203,398,0)):
            q = dict(scene=1,color="#184F79",tick_step=20,top_tick=400,chart_type="line",source_group="x",
                     unit="L",values=[first,second,320,14,230],indices=[2,4],operand_labels=["C","E"])
            views = [dict(q,value_labels=flag) for flag in (False,True) for _ in range(6)]
            with patch.object(t,"FONT_METRICS",t.sha256(t.encode(sources)).hexdigest()):
                g,_ = t.geometry(views,sources)
                chart = g["charts"]["1"]
                self.assertEqual(chart["unit"]["dy"],dy)
                self.assertGreater(chart["min_text_gap"],0)
                self.assertGreater(chart["min_axis_data_gap"],0)
                self.assertEqual(g["shifted_scenes"],[1] if dy else [])
                views[6]["color"] = "other"
                with self.assertRaisesRegex(ValueError,"paired"):
                    t.geometry(views,sources)

    def test_each_transfer_stratum_vetoes(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="splice" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","splice")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_splice_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="splice",adapter=dev()["adapters"]["splice"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/splice",source/"repeat",info["adapter"])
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
                run.assert_called_once_with(Path("."),{},replay,"splice")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
