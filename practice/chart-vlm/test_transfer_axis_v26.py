"""Synthetic transfer and gating tests. No real v26 panel is opened."""
from pathlib import Path
import unittest
from unittest.mock import patch

import transfer_axis_v26 as t
import transfer_guard_v24 as frozen
import transfer_layout_v19 as gates


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, top_tick=100, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v24-01-a", case_id="triangle-v24-01-a-hm",
                pair_id="triangle-v24-01", image_path="images/triangle-v24-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


def dev():
    checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
    identity = {"adapter_config.json":"1"*64,"adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True,candidate="axis",adapters=dict(axis=identity),
                original=dict(checks=dict(axis=checks)),
                protection=dict(base=dict(highest=4),axis=dict(schema=23,highest=4)))


class AxisTransferTests(unittest.TestCase):
    def test_lock_precedes_design(self):
        for failure in ("locked","repeat","metric","schema","highest"):
            q = dev()
            if failure=="locked":
                q["may_check_transfer"] = False
            elif failure=="repeat":
                q["candidate"] = failure
            elif failure=="metric":
                q["original"]["checks"]["axis"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                q["protection"]["axis"][failure] -= 1
            with self.subTest(failure=failure), patch.object(t,"load",return_value=q), \
                    patch.object(t,"design") as design, patch.object(t,"render_panel") as render, \
                    self.assertRaises(ValueError):
                t.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_locked_allocator_and_renderer(self):
        self.assertIs(t.allocate,frozen.allocate)
        self.assertIs(t.render_panel,frozen.render_panel)
        self.assertEqual(t.sha(t.P/"transfer_guard_v24.py"),t.ASSIGNMENT_PIN)
        self.assertEqual(t.sha(t.TEMPLATES.parent/"audit.json"),t.RENDER_PIN)
        self.assertEqual(t.sha(t.TEMPLATES),t.load(t.TEMPLATES.parent/"audit.json")["manifest"])
        self.assertEqual(t.INTERVALS,(8,10,12))
        self.assertEqual(t.SEED,241217)

    def test_exclusion_boundary(self):
        previous = dict(operands=[9,8],values=[9,8,7,6,5])
        parent = dict(values=[28,27,26,25,24])
        repeat = dict(operands=[50,38],values=[38,42,50,55,79])
        axis = dict(operands=[52,45],values=[45,52,51,69,73])
        prior, train = [previous,repeat,axis], [parent,repeat,axis]
        with patch.object(t,"read",return_value=[fixture()]), \
                patch.object(t,"allocate",side_effect=RuntimeError("synthetic stop")) as allocator, \
                self.assertRaisesRegex(RuntimeError,"synthetic stop"):
            t.design(prior,train)
        _,seen,blocked,avoid = allocator.call_args.args
        self.assertEqual(seen,{tuple(q["values"]) for q in prior})
        self.assertTrue({(9,8),(28,24),(55,42),(73,45)} <= blocked)
        self.assertIn((9,5),avoid)

    def test_common_axis_expansion(self):
        ref = fixture()
        blocked = frozen.all_pairs(range(1,100))
        n,series,attempts = t.allocate([ref],set(),blocked,set())
        self.assertEqual([a["assigned"] for a in attempts],[False,False,True])
        self.assertEqual(n,12)
        row = t.substitute(ref,series[1],n)
        self.assertEqual(row["top_tick"],120)
        self.assertFalse(frozen.all_pairs(row["triplet"]) & blocked)
        self.assertEqual(row["question"],ref["question"])
        self.assertNotIn("image_sha256",row)
        for k in ("case_id","image_id","pair_id","image_path"):
            self.assertEqual(row[k],ref[k].replace("triangle-v24-","triangle-v26-"))
        self.assertEqual(fixture(),ref)
        for role,value in zip("hml",row["triplet"],strict=True):
            probe = t.substitute(dict(ref,task="read",role=role),series[1],n)
            self.assertEqual(probe["expected"],value)

    def test_disallow_changed_rank_or_gap_stratum(self):
        for values in ([7,81,86,95,89],[7,71,89,95,79],[7,71,89,95,78],[7,80,89,95,86]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                t.substitute(fixture(),values,10)

    def test_axis_as_arm_and_metric_are_distinct(self):
        for failed in ("axis","labels","probes",None):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==failed and arm=="axis" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","axis")})
                    for k in ("axis","labels","probes")]
            report = gates.summarize(rows,t.ARM,{r["case_id"]:1 for r in rows})
            self.assertEqual(report["transfer_checks"],{r["case_id"]:r["case_id"]!=failed for r in rows})
            self.assertEqual(report["may_check_reload"],failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError,"transfer failed"):
                    t.reload_check(Path("."),report,True)

    def test_reload_uses_axis_outputs_and_stops_on_drift(self):
        source = Path("synthetic")
        info = dict(candidate="axis",adapter=dev()["adapters"]["axis"],may_check_reload=True)
        with patch.object(gates,"exact_reload",return_value=dict(changed=["q"])) as compare, \
                patch.object(gates,"sha",return_value="digest"), patch.object(gates,"archive"), \
                patch("builtins.print"):
            result = t.reload_check(source,info,True)
        compare.assert_called_once_with(source/"dev/axis",source/"repeat",info["adapter"])
        with self.assertRaisesRegex(ValueError,"reload failed"):
            t.regression(source,result,True)

    def test_scoring_archives_diagnostics_in_both_modes(self):
        for replay in (False,True):
            with patch.object(t,"run_panel",return_value={}) as run, \
                    patch.object(t,"read",return_value=[]), \
                    patch("audit_triad_v23.summarize",return_value={}), \
                    patch.object(t,"archive") as archive:
                t.score(Path("."),{},replay)
                run.assert_called_once_with(Path("."),{},replay,"axis")
                archive.assert_called_once_with(Path("scores"),{"triad.json":t.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
