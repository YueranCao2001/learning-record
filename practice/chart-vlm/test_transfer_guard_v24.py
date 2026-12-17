"""Synthetic transfer checks. Never generate or render the v24 panel here."""
from pathlib import Path
import unittest
from unittest.mock import patch

import transfer_guard_v24 as g
from transfer_layout_v19 import RULES, summarize


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v23-01-a", case_id="triangle-v23-01-a-hm",
                pair_id="triangle-v23-01", image_path="images/triangle-v23-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="same question", value_labels=False)


def dev():
    checks = dict(eligible=True, changes={k:dict(passed=True) for k in RULES})
    identity = {"adapter_config.json":"1"*64, "adapter_model.safetensors":"2"*64}
    return dict(may_check_transfer=True, candidate="guard", adapters=dict(guard=identity),
                original=dict(checks=dict(guard=checks)),
                protection=dict(base=dict(highest=4), guard=dict(schema=23, highest=4)))


class GuardTransferTests(unittest.TestCase):
    def test_lock_precedes_allocation(self):
        for failure in ("locked", "plain", "development", "schema", "highest"):
            report = dev()
            if failure=="locked":
                report["may_check_transfer"] = False
            elif failure=="plain":
                report["candidate"] = "plain"
            elif failure=="development":
                report["original"]["checks"]["guard"]["changes"]["read.answer_correct"]["passed"] = False
            else:
                report["protection"]["guard"][failure] -= 1
            with self.subTest(failure=failure), patch.object(g,"load",return_value=report), \
                    patch.object(g,"design") as design, patch.object(g,"render_panel") as render, \
                    self.assertRaises(ValueError):
                g.panel(Path("."),Path("font"))
            design.assert_not_called()
            render.assert_not_called()

    def test_axis_priority_and_exhaustion(self):
        blocked = set()
        ref = fixture()
        for n in (8,10,12):
            intervals, series, attempts = g.allocate([ref], set(), blocked, set())
            self.assertEqual(intervals,n)
            self.assertEqual(attempts[-1]["intervals"], n)
            self.assertEqual([row["assigned"] for row in attempts], [False]*(len(attempts)-1)+[True])
            self.assertEqual(g.allocate([ref],set(),blocked,set()), (intervals,series,attempts))
            q = g.substitute(ref, series[1], intervals)
            self.assertEqual(q["top_tick"], n*10)
            self.assertFalse(g.all_pairs(q["triplet"]) & blocked)
            blocked |= g.all_pairs(range(1,n*10))
        with self.assertRaisesRegex(ValueError,"no disjoint"):
            g.allocate([ref], set(), blocked, set())

    def test_overlap_backtracking(self):
        a = fixture()
        b = dict(a,scene=2,values=[39,58,37,31,9])
        def entry(t):
            return (0,t,g.all_pairs(t))
        conflict, alternative = (29,25,21), (19,16,11)
        pools = {1:[entry(conflict),entry(alternative)], 2:[entry(conflict)]}
        result = g.choose([a,b],8,pools,set())
        self.assertEqual([result[1][k] for k in (2,4,1)],list(alternative))
        self.assertEqual([result[2][k] for k in (0,2,3)],list(conflict))
        self.assertIsNone(g.choose([a,b],8,{1:[entry(conflict)],2:[entry(conflict)]},set()))

    def test_prior_and_training_exclusion(self):
        ref = fixture()
        pool = g.options(ref,8,set(),set())
        _, triple, used = pool[0]
        _, disjoint, _ = next(x for x in pool if not x[2] & used)
        forbidden = g.historical_pairs([dict(operands=list(min(used)))])
        forbidden |= g.cooccurrences([dict(values=[*disjoint, 75, 76])])
        legal = g.options(ref,8,forbidden,set())
        self.assertTrue(legal)
        self.assertTrue(all(not pairs & forbidden for _,_,pairs in legal))
        old = g.complete(ref,8,triple,set())
        self.assertIsNotNone(old)
        self.assertNotEqual(g.complete(ref,8,triple,{tuple(old)}),old)

    def test_fixed_ranks_and_question_bins(self):
        ref = fixture()
        values = [7,81,89,95,86]
        q = g.substitute(ref,values,10)
        self.assertEqual((q["expected"],q["triplet"],q["top_tick"]), (3,[89,86,81],100))
        self.assertEqual(q["question"],ref["question"])
        self.assertEqual(q["image_path"],"images/triangle-v24-01-a.png")
        self.assertNotIn("image_sha256",q)
        self.assertEqual(fixture(),ref)
        for role,value in zip("hml",q["triplet"],strict=True):
            probe = g.substitute(dict(ref,task="read",role=role),values,10)
            self.assertEqual(probe["expected"],value)
        for bad,n in ((values,8),(values,11),([7,81,86,95,89],10),([7,81,89,95,80],10),
                      ([7,71,89,95,79],10),([9,81,89,95,86],10)):
            with self.subTest(values=bad,n=n), self.assertRaises(ValueError):
                g.substitute(ref,bad,n)

    def test_score_and_replay_keep_independent_vetoes(self):
        for veto in ("axis","labels","probes"):
            rows = [dict(case_id=k,value_labels=k=="labels",task="read" if k=="probes" else "difference",
                         outputs={arm:{mode:dict(status="wrong" if k==veto and arm=="guard" else "correct")
                                       for mode in ("formatted","raw")} for arm in ("base","guard")})
                    for k in ("axis","labels","probes")]
            report = summarize(rows,"guard",{r["case_id"]:1 for r in rows})
            self.assertFalse(report["may_check_reload"])
            with self.assertRaisesRegex(ValueError,"transfer failed"):
                g.reload_check(Path("."),report,True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            g.regression(Path("."),dict(may_check_regression=False),True)
        for replay in (False,True):
            with patch.object(g,"run_panel",return_value=report) as run, \
                    patch.object(g,"read",return_value=rows), \
                    patch("audit_triad_v23.summarize",return_value={}), \
                    patch.object(g,"archive") as archive:
                self.assertIs(g.score(Path("."),{},replay),report)
                run.assert_called_once_with(Path("."),{},replay,"guard")
                archive.assert_called_once_with(Path("scores"),{"triad.json":g.encode({})},replay)


if __name__ == "__main__":
    unittest.main()
