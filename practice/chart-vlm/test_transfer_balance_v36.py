"""Synthetic transfer and gating tests. No real v36 panel is opened."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_balance_v36 as t
import transfer_digit_v27 as v27
import transfer_guard_v24 as frozen
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v35-01-a", case_id="triangle-v35-01-a-hm",
                pair_id="triangle-v35-01", image_path="images/triangle-v35-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True,candidate="balance",adapters=dict(balance=identity),
                original=dict(checks=dict(balance=checks)),
                protection=dict(base=dict(highest=4),balance=dict(schema=23,highest=4)))


class BalanceTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","direct","metric","schema","highest"):
            q = dev()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="direct":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"]["balance"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                q["protection"]["balance"][failure] -= 1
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
        original["adapters"]["parent"] = {**original["adapters"]["balance"],"adapter_model.safetensors":"3"*64}
        trainer = Mock()
        for drift in ("veto","replaced","parent"):
            check = dict(original)
            plan = dict(parent=original["adapters"]["parent"],candidate="balance")
            if drift=="veto":
                check["may_check_transfer"] = False
            elif drift=="replaced":
                check["extra"] = True
            else:
                plan["parent"] = original["adapters"]["balance"]
            trainer.development.reset_mock()
            trainer.development.return_value = check
            with self.subTest(drift=drift),patch.dict("sys.modules",{"balance_v36":trainer}), \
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
        self.assertIs(t.render_panel,frozen.render_panel)
        self.assertEqual(t.INTERVALS,(10,12,14,15,16,17,18,19))
        self.assertEqual(t.SEED,241217)

    def test_parent_identity_and_template_source(self):
        dev = t.load(t.V35/"scores/dev.json")
        chart,proof = t.history_chain(dev["adapters"]["ruler"])
        self.assertEqual(proof["previous_audit"],t.AUDIT_PIN)
        self.assertEqual(proof["templates"],t.sha(t.TEMPLATES))
        self.assertEqual(proof["v35_sources"],{p.relative_to(t.V35).as_posix():t.sha(p)
                                               for p in (t.TRAIN,t.RANGE,t.TEMPLATES)})
        for k in ("v16_partial","v28_sources","v29_sources","v30_sources","v31_sources","v32_sources",
                  "v33_sources","v34_sources"):
            self.assertEqual(proof[k],chart["sources"][k])
        with self.assertRaisesRegex(ValueError,"parent"):
            t.history_chain(dev["adapters"]["parent"])

    def test_archived_history_is_immutable(self):
        parent = t.load(t.V35/"scores/dev.json")["adapters"]["ruler"]
        sha = t.sha
        for file in (t.TRAIN,t.RANGE,t.RANGE.parent/"audit.json",t.V35/"scores/checkpoints.json",
                     t.V35/"scores/dev.json",t.TEMPLATES,t.TEMPLATES.parent/"audit.json",
                     t.P/"transfer_ruler_v35.py",t.V35/"train/ruler/train-receipt.json",
                     t.V35/"train/s012/train-receipt.json"):
            with self.subTest(file=file), patch.object(
                    t,"sha",side_effect=lambda p:"0"*64 if p==file else sha(p)), self.assertRaises(ValueError):
                t.history_chain(parent)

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
                    self.assertEqual(t.previous_veto({})["v35_veto"],stop)
                run.assert_called_once_with(t.V35,{},True)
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
        paths,parents = history(),parent_pools()
        self.assertEqual(len(t.inventory(paths,t.teacher.HISTORY_PIN)),100)
        self.assertEqual(len(t.inventory(parents,t.teacher.ANCESTOR_PIN)),3)
        prior,protected = t.pools(paths,parents)
        sources = {q["origin"] for q in prior}
        locked = {q["origin"] for q in protected}
        self.assertEqual((len(sources),len(locked)),(124,25))
        for p in (t.TRAIN,t.RANGE,t.TEMPLATES,t.previous.TRAIN,t.previous.PROBE,
                  t.previous.EXTENT,t.previous.TEMPLATES):
            self.assertIn(p.relative_to(t.P).as_posix(),locked)
        self.assertIn(t.previous.PARTIAL.relative_to(t.P).as_posix(),sources)
        pairs = t.historical_pairs(prior)
        self.assertEqual(len(pairs),2552)
        self.assertEqual(len(pairs|t.cooccurrences(protected)),8372)

    def test_tight_strata_need_more_than_eighteen(self):
        from build_palette_v28 import history,parent_pools
        prior,protected = t.pools(history(),parent_pools())
        blocked = t.historical_pairs(prior) | t.cooccurrences(protected)
        tight = [r for r in t.read(t.TEMPLATES)[::12] if r["scene"] in (2,3,4,7,8)]
        self.assertEqual(len(tight),5)
        # Count possible triples only. Do not choose or render any real series.
        for n in t.INTERVALS:
            counts = [len(t.options(r,n,blocked,set())) for r in tight]
            self.assertEqual(counts,{18:[0,6,1,1,1],19:[15,41,28,28,28]}.get(n,[0]*5))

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
        blocked = frozen.all_pairs(range(1,120))
        n,series,attempts = t.allocate([ref],set(),blocked,set())
        self.assertEqual([a["assigned"] for a in attempts],[False,False,True])
        self.assertEqual(n,14)
        row = t.substitute(ref,series[1],n)
        self.assertEqual(row["top_tick"],140)
        self.assertFalse(frozen.all_pairs(row["triplet"]) & blocked)
        self.assertEqual(row["question"],ref["question"])
        self.assertNotIn("image_sha256",row)
        for k in ("case_id","image_id","pair_id","image_path"):
            self.assertEqual(row[k],ref[k].replace("triangle-v35-","triangle-v36-"))
        self.assertEqual(fixture(),ref)
        for role,value in zip("hml",row["triplet"],strict=True):
            probe = t.substitute(dict(ref,task="read",role=role),series[1],n)
            self.assertEqual(probe["expected"],value)

    def test_disallow_changed_rank_or_gap_stratum(self):
        for values in ([7,81,86,95,89],[7,71,89,95,79],[7,71,89,95,78],[7,80,89,95,86]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                t.substitute(fixture(),values,10)

    def test_audit_distinguishes_background_exposure(self):
        prior = [dict(origin="old",values=[32,41,56,71,95]),
                 dict(origin="old",values=[32,41,56,71,95]),
                 dict(origin="train",values=[34,37,44,71,95])]
        targets = {(41,32),(61,53)}
        visible = targets | {(95,71)}
        summary = t.exposure(prior,targets,visible)
        self.assertEqual(summary["old"],dict(target_pairs=[[41,32]],all_pairs_including_distractors=2))
        self.assertEqual(summary["train"],dict(target_pairs=[],all_pairs_including_distractors=1))

    def test_lowest_feasible_axis_is_used(self):
        for blocked_top, expected in ((0,10),(100,12),(120,14),(140,15),(150,16),(160,17),(170,18),(180,19)):
            blocked = frozen.all_pairs(range(1,blocked_top))
            n,_,_ = t.allocate([fixture()],set(),blocked,set())
            self.assertEqual(n,expected)
        with self.assertRaisesRegex(ValueError,"no disjoint"):
            t.allocate([fixture()],set(),frozen.all_pairs(range(1,190)),set())

    def test_tick_clearance_before_render_and_replay(self):
        face = Mock()
        face.getbbox.return_value = (-30,-6,0,7)
        record = t.tick_audit(19,face)
        self.assertEqual({v["clearance"] for v in record.values()},{1})
        self.assertEqual(t.tick_audit(19,saved=record),record)
        face.getbbox.return_value = (-30,-7,0,7)
        with self.assertRaisesRegex(ValueError,"tick"):
            t.tick_audit(19,face)
        record["10"]["boxes"].pop()
        with self.assertRaisesRegex(ValueError,"geometry"):
            t.tick_audit(19,saved=record)

    def test_each_transfer_stratum_vetoes(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="balance" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","balance")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_balance_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="balance",adapter=dev()["adapters"]["balance"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/balance",source/"repeat",info["adapter"])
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
                run.assert_called_once_with(Path("."),{},replay,"balance")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
