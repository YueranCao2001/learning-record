"""Synthetic tests only. Do not open a training or transfer panel."""
from pathlib import Path
import unittest
from unittest.mock import patch

from build_triad_v23 import history, parent_pools
from transfer_layout_v19 import RULES, summarize
import transfer_triad_v23 as t


def dev():
    checks = dict(eligible=True, changes={k: dict(passed=True) for k in RULES})
    identity = {"adapter_config.json": "1"*64, "adapter_model.safetensors": "2"*64}
    return dict(may_check_transfer=True, candidate="triad", adapters=dict(triad=identity),
                original=dict(checks=dict(triad=checks)),
                protection=dict(base=dict(highest=4), triad=dict(schema=23, highest=4)))


def fixture():
    return dict(scene=1, values=[9,31,39,58,37], tick_step=10, triplet=[39,37,31],
                image_sha256="old", image_id="triangle-v21-01-a", case_id="triangle-v21-01-a-hm",
                pair_id="triangle-v21-01", image_path="images/triangle-v21-01-a.png",
                task="difference", role="hm", expected=2, indices=[2,4], operands=[39,37],
                question="fixed", value_labels=False)


class TransferTests(unittest.TestCase):
    def test_locked_before_design(self):
        with patch.object(t, "load", return_value=dict(may_check_transfer=False)), \
                patch.object(t, "design") as design, self.assertRaisesRegex(ValueError, "transfer locked"):
            t.panel(Path("."), Path("font"))
        design.assert_not_called()

    def test_candidate_and_seven_checks(self):
        self.assertEqual(t.authorize(dev(), t.ARM), dev()["adapters"]["triad"])
        for key in RULES:
            report = dev()
            report["original"]["checks"]["triad"]["changes"][key]["passed"] = False
            with self.assertRaisesRegex(ValueError, "development failed"):
                t.authorize(report, t.ARM)
        for key, low in (("schema",22), ("highest",3)):
            report = dev()
            report["protection"]["triad"][key] = low
            with self.assertRaisesRegex(ValueError, "protections failed"):
                t.authorize(report, t.ARM)
        with self.assertRaisesRegex(ValueError, "transfer locked"):
            t.authorize(dev(), "cross")

    def test_substitution(self):
        ref = fixture()
        values = [7,21,29,53,26]
        q = t.substitute(ref, values)
        self.assertEqual((q["expected"], q["operands"], q["triplet"]), (3, [29,26], [29,26,21]))
        self.assertEqual(q["question"], "fixed")
        self.assertEqual(q["image_path"], "images/triangle-v23-01-a.png")
        self.assertNotIn("image_sha256", q)
        self.assertEqual(ref, fixture())
        for role, expected in zip("hml", [29,26,21], strict=True):
            read = dict(ref, task="read", role=role)
            self.assertEqual(t.substitute(read, values)["expected"], expected)

    def test_reject_changed_rank_tick_or_relation(self):
        for values in ([7,21,26,53,29], [7,20,29,53,26], [7,21,38,53,26], [7,21,36,53,26]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                t.substitute(fixture(), values)

    def test_pairs_and_series_excluded(self):
        def options(blocked, seen):
            return t.options(fixture(), (2,4,1), blocked, seen, set(), t.Random(t.SEED))

        initial = options(set(), set())
        _, series, pairs = initial[0]
        _, _, later = next(x for x in initial if not x[2] & pairs)
        blocked = t.historical_pairs([dict(operands=list(min(pairs)))])
        blocked |= t.cooccurrences([dict(values=sorted({v for pair in later for v in pair}))])
        seen = {tuple(series)}
        results = options(blocked, seen)
        self.assertTrue(results)
        self.assertEqual(results, options(blocked, seen))
        self.assertTrue(all(tuple(v) not in seen and not p & blocked for _,v,p in results))

    def test_rank_change_is_limited_to_two_opposing_spares(self):
        refs = t.read(t.TEMPLATES)[::12]
        self.assertEqual(len(refs), 16)
        for ref in refs:
            k = ref["scene"]
            before = ref["values"].copy()
            template = t.rank_template(ref)
            self.assertEqual(ref["values"], before)
            moved = [i for i,v in enumerate(template["values"]) if v != before[i]]
            self.assertEqual(moved, {2:[4], 3:[2]}.get(k, []))
            targets = t.SCENES[k-1][1]
            self.assertEqual([template["values"][i] for i in targets], ref["triplet"])
            if k in (2,3):
                below = sum(v < ref["triplet"][2] for v in template["values"])
                self.assertEqual(below, 0 if k==2 else 2)

    def test_frozen_panel_has_disjoint_targets_and_preserves_gap_bins(self):
        prior = [q for f in history() for q in t.read(f)]
        data = t.V21.parent / "triad-v23/data"
        trained = [q for name in ("triad","cross") for q in t.read(data/(name+".jsonl"))]
        parents = [q for f in parent_pools() for q in t.read(f)]
        rows, audit = t.design(prior+trained, parents+trained)
        self.assertEqual([x["scene"] for x in audit["changed_ranks"]], [2,3])
        self.assertEqual(len(rows), 192)
        pairs = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
        self.assertEqual(len(pairs), 48)
        self.assertFalse(pairs & (t.historical_pairs(prior) | t.cooccurrences(parents+trained)))
        for ref,q in zip(t.read(t.TEMPLATES), rows, strict=True):
            self.assertEqual(ref["question"], q["question"])
            if q["task"]=="difference":
                self.assertEqual(t.relation(ref["expected"],ref["tick_step"]),
                                 t.relation(q["expected"],q["tick_step"]))

    def test_all_transfer_sections_independently_veto_reload(self):
        def output(ok):
            return {k: dict(status="correct" if ok else "error") for k in ("formatted", "raw")}

        for failed in ("axis", "labels", "probes", None):
            rows = [dict(case_id=k, value_labels=k=="labels", task="read" if k=="probes" else "difference",
                         outputs=dict(base=output(True), triad=output(k!=failed)))
                    for k in ("axis", "labels", "probes")]
            report = summarize(rows, t.ARM, {r["case_id"]: 1 for r in rows})
            self.assertEqual(report["may_check_reload"], failed is None)
            if failed:
                with self.assertRaisesRegex(ValueError, "transfer failed"):
                    t.reload_check(Path("."), report, True)
        with self.assertRaisesRegex(ValueError, "reload failed"):
            t.regression(Path("."), dict(may_check_regression=False), True)

    def test_diagnostics_follow_replay_without_changing_decision(self):
        root, rows = Path("fake-root"), [dict(case_id="synthetic")]
        decision, metrics = dict(may_check_reload=False), dict(diagnostic=1)
        for replay in (False, True):
            with patch.object(t, "run_panel", return_value=decision) as run, \
                    patch.object(t, "read", return_value=rows) as read, \
                    patch("audit_triad_v23.summarize", return_value=metrics) as summarize_rows, \
                    patch.object(t, "archive") as archive:
                self.assertIs(t.score(root, {}, replay), decision)
                run.assert_called_once_with(root, {}, replay, "triad")
                read.assert_called_once_with(root/"scores/transfer.jsonl")
                summarize_rows.assert_called_once_with(rows)
                archive.assert_called_once_with(root/"scores", {"triad.json": t.encode(metrics)}, replay)


if __name__ == "__main__":
    unittest.main()
