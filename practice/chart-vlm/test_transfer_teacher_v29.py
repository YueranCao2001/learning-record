"""Synthetic transfer and gating tests. No real v29 panel is opened."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import transfer_teacher_v29 as t
import transfer_digit_v27 as v27
import transfer_guard_v24 as frozen
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v27-01-a", case_id="triangle-v27-01-a-hm",
                pair_id="triangle-v27-01", image_path="images/triangle-v27-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True,candidate="align",adapters=dict(align=identity),
                original=dict(checks=dict(align=checks)),
                protection=dict(base=dict(highest=4),align=dict(schema=23,highest=4)))


class TeacherTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","plain","metric","schema","highest"):
            q = dev()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="plain":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"]["align"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                q["protection"]["align"][failure] -= 1
            with self.subTest(failure=failure), patch.object(t,"load",return_value=q), \
                    patch.object(t,"design") as design, patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_locked_allocator_and_renderer(self):
        self.assertIs(t.allocate,v27.allocate)
        self.assertIs(t.exposure,v27.exposure)
        self.assertIs(t.render_panel,frozen.render_panel)
        self.assertEqual(t.sha(t.P/"transfer_guard_v24.py"),t.ASSIGNMENT_PIN)
        self.assertEqual(t.sha(t.P/"transfer_digit_v27.py"),t.ALLOCATOR_PIN)
        self.assertEqual(t.sha(t.TEMPLATES),t.load(t.TEMPLATES.parent/"audit.json")["manifest"])
        self.assertEqual(t.INTERVALS,(10,12,14))
        self.assertEqual(t.SEED,241217)
        # Derive the 100 expected files independently of the v28 inventory helper.
        from build_digit_v27 import history, parent_pools
        data = t.V27/"data/manifest.jsonl"
        paths = history()+[data,t.TEMPLATES]
        parents = parent_pools()+[data]
        self.assertEqual(len(t.inventory(paths,t.HISTORY_PIN)),100)
        self.assertEqual(len(t.inventory(parents,t.ANCESTOR_PIN)),3)
        self.assertTrue(set(parents)<=set(paths))

    def test_parent_identity(self):
        parent = t.load(t.V27/"scores/dev.json")["adapters"]["digit"]
        proof = t.provenance(parent)
        self.assertEqual(proof["previous_transfer"],t.DECISION_PIN)
        self.assertEqual(proof["templates"],t.sha(t.TEMPLATES))
        with self.assertRaisesRegex(ValueError,"wrong parent"):
            t.provenance(dev()["adapters"]["align"])

    def test_training_must_be_exact_plain_copy_one(self):
        path = Mock()
        plain = t.read(t.V28/"data/plain.jsonl")
        selected = [q for q in plain if q["copy"]==1]
        path.read_bytes.return_value = t.lines(selected)
        self.assertEqual(len(t.verify_sources(path)),4)
        palette = t.read(t.V28/"data/palette.jsonl")
        for bad in (plain,selected[::-1],selected[:-1],plain[1::2],palette[1::2]):
            path.read_bytes.return_value = t.lines(bad)
            with self.assertRaisesRegex(ValueError,"plain copy"):
                t.verify_sources(path)

    def test_changed_reserved_hashes_lock_transfer(self):
        sha = t.sha
        for name in (t.PILOT,*t.RESERVED,t.ALTERNATE):
            with self.subTest(name=name), \
                    patch.object(t,"sha",side_effect=lambda p:"0"*64 if p==t.V28/name else sha(p)), \
                    self.assertRaisesRegex(ValueError,"v28 source drift"):
                t.verify_sources(Mock())

    def test_pilot_and_both_training_arms_protected(self):
        from build_palette_v28 import history,parent_pools
        prior,protected = t.pools(history(),parent_pools())
        blocked = t.historical_pairs(prior) | t.cooccurrences(protected)
        self.assertEqual(len(t.historical_pairs(prior)),1851)
        self.assertEqual(len(blocked),4350)
        for source in [*parent_pools(),*(t.V28/k for k in (t.PILOT,*t.RESERVED,t.ALTERNATE))]:
            self.assertTrue(t.cooccurrences(t.read(source))<=blocked)
        self.assertEqual(len({x["origin"] for x in prior}),104)
        self.assertEqual(len({x["origin"] for x in protected}),7)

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
            self.assertEqual(row[k],ref[k].replace("triangle-v27-","triangle-v29-"))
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
        for blocked_top, expected in ((0,10),(100,12),(120,14)):
            blocked = frozen.all_pairs(range(1,blocked_top))
            n,_,_ = t.allocate([fixture()],set(),blocked,set())
            self.assertEqual(n,expected)
        with self.assertRaisesRegex(ValueError,"no disjoint"):
            t.allocate([fixture()],set(),frozen.all_pairs(range(1,140)),set())

    def test_each_transfer_stratum_vetoes(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="align" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","align")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_align_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="align",adapter=dev()["adapters"]["align"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/align",source/"repeat",info["adapter"])
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(source,result,True)

    def test_scoring_archives_diagnostics_in_both_modes(self):
        for replay in (False,True):
            with patch.object(t,"run_panel",return_value={}) as run, \
                    patch.object(t,"read",return_value=[]), \
                    patch("audit_triad_v23.summarize",return_value={}), \
                    patch.object(t,"archive") as archive:
                t.score(Path("."),{},replay)
                run.assert_called_once_with(Path("."),{},replay,"align")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
