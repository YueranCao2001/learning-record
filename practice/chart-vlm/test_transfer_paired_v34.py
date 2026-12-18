"""Synthetic transfer and gating tests. No real v34 panel is opened."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_paired_v34 as t
import transfer_digit_v27 as v27
import transfer_guard_v24 as frozen
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v33-01-a", case_id="triangle-v33-01-a-hm",
                pair_id="triangle-v33-01", image_path="images/triangle-v33-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True,candidate="joint",adapters=dict(joint=identity),
                original=dict(checks=dict(joint=checks)),
                protection=dict(base=dict(highest=4),joint=dict(schema=23,highest=4)))


class PairedTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","direct","metric","schema","highest"):
            q = dev()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="direct":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"]["joint"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                q["protection"]["joint"][failure] -= 1
            with self.subTest(failure=failure), patch.object(t,"load",return_value=q), \
                    patch.object(t,"design") as design, patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_locked_allocator_and_renderer(self):
        self.assertIs(t.options,frozen.options)
        self.assertIs(t.choose,frozen.choose)
        self.assertIs(t.exposure,v27.exposure)
        self.assertIs(t.render_panel,frozen.render_panel)
        self.assertEqual(t.INTERVALS,(10,12,14,15,16))
        self.assertEqual(t.SEED,241217)

    def test_parent_identity_and_template_source(self):
        parent = t.load(t.V33/"scores/dev.json")["adapters"]["equation"]
        proof = t.provenance(parent)
        self.assertEqual(proof["previous_transfer"],t.DECISION_PIN)
        self.assertEqual(proof["templates"],t.sha(t.TEMPLATES))
        self.assertEqual(proof["v33_sources"],{p.relative_to(t.V33).as_posix():t.sha(p)
                                              for p in (t.TRAIN,t.PROBE,t.TEMPLATES)})
        self.assertEqual(proof["v31_sources"],{"data/manifest.jsonl":t.sha(t.previous.previous.SHIFT)})
        with self.assertRaisesRegex(ValueError,"wrong parent"):
            t.provenance(t.load(t.V33/"scores/dev.json")["adapters"]["parent"])

    def test_archived_history_is_immutable(self):
        parent = t.load(t.V33/"scores/dev.json")["adapters"]["equation"]
        sha = t.sha
        for file in (t.TRAIN,t.PROBE,t.V33/"scores/regression.json",t.V33/"scores/reload.json",t.TEMPLATES,
                     t.TEMPLATES.parent/"audit.json",t.P/"transfer_borrow_v33.py",
                     t.V33/"train/equation/train-receipt.json"):
            with self.subTest(file=file), patch.object(
                    t,"sha",side_effect=lambda p:"0"*64 if p==file else sha(p)), self.assertRaises(ValueError):
                t.provenance(parent)

    def test_training_and_probe_must_replay(self):
        root = Path("synthetic")
        train = [dict(values=[4,6,9,12,15],image_sha256=f"{i//3:064x}") for i in range(192)]
        probe = [dict(values=[4,7,9,14,17],image_sha256=f"{64+i//3:064x}") for i in range(96)]
        builder = Mock()
        builder.build.return_value = (train,probe,{})
        plan = dict(audit="audit",manifest="manifest",probe="probe")
        rows = dict(manifest=train,probe=probe)
        with patch.dict("sys.modules",{"build_paired_v34":builder}), patch.object(t,"sha",side_effect=lambda p:p.stem), \
                patch.object(t,"read",side_effect=lambda p:rows[p.stem]):
            current,digests = t.current_rows(root,plan)
            builder.build.assert_called_once_with(root)
            self.assertEqual(digests,{"manifest.jsonl":"manifest","probe.jsonl":"probe"})
            self.assertEqual({q["origin"] for q in current},{"paired-v34/data/"+s for s in digests})
            for key in plan:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    t.current_rows(root,dict(plan,**{key:"changed"}))
            probe[0]["values"].pop()
            with self.assertRaisesRegex(ValueError,"incomplete"):
                t.current_rows(root,plan)

    def test_prior_and_protected_scopes(self):
        from build_palette_v28 import history,parent_pools
        paths,parents = history(),parent_pools()
        self.assertEqual(len(t.inventory(paths,t.teacher.HISTORY_PIN)),100)
        self.assertEqual(len(t.inventory(parents,t.teacher.ANCESTOR_PIN)),3)
        current = [dict(origin="current",values=[391,202,456,610,650],operands=[456,391]),
                   dict(origin="probe",values=[102,503,604,705,806],operands=[705,604])]
        prior,protected = t.pools(paths,parents,current)
        sources = {q["origin"] for q in prior}
        locked = {q["origin"] for q in protected}
        self.assertEqual((len(sources),len(locked)),(118,20))
        for p in (t.TRAIN,t.PROBE,t.TEMPLATES,t.previous.previous.SHIFT,t.previous.TRAIN,
                  t.previous.LABELS,t.previous.PROBE,t.previous.TEMPLATES):
            self.assertIn(p.relative_to(t.P).as_posix(),locked)
        self.assertNotIn(t.previous.previous.previous.TEMPLATES.relative_to(t.P).as_posix(),locked)
        pairs = t.historical_pairs(prior)
        self.assertEqual(len(pairs),2379+2)
        self.assertEqual(len(pairs|t.cooccurrences(protected)),7469+20)
        self.assertTrue(t.historical_pairs(t.read(t.TEMPLATES))<=pairs)
        self.assertTrue(t.cooccurrences(current)<=t.cooccurrences(protected))

    def test_shorter_axes_already_impossible_without_new_data(self):
        from build_palette_v28 import history,parent_pools
        prior,protected = t.pools(history(),parent_pools(),[])
        blocked = t.historical_pairs(prior) | t.cooccurrences(protected)
        tight = [r for r in t.read(t.TEMPLATES)[::12] if r["scene"] in (2,3,4,7,8)]
        self.assertEqual(len(tight),5)
        for n,want in ((10,0),(12,0),(14,3),(15,6)):
            pairs = {p for ref in tight for _,_,group in t.options(ref,n,blocked,set()) for p in group}
            self.assertEqual(len(pairs),want)
            self.assertLess(len(pairs),3*len(tight))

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
            self.assertEqual(row[k],ref[k].replace("triangle-v33-","triangle-v34-"))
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
        for blocked_top, expected in ((0,10),(100,12),(120,14),(140,15),(150,16)):
            blocked = frozen.all_pairs(range(1,blocked_top))
            n,_,_ = t.allocate([fixture()],set(),blocked,set())
            self.assertEqual(n,expected)
        with self.assertRaisesRegex(ValueError,"no disjoint"):
            t.allocate([fixture()],set(),frozen.all_pairs(range(1,160)),set())

    def test_each_transfer_stratum_vetoes(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="joint" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","joint")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_joint_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="joint",adapter=dev()["adapters"]["joint"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/joint",source/"repeat",info["adapter"])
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
                run.assert_called_once_with(Path("."),{},replay,"joint")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
