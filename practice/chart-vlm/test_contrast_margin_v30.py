"""Synthetic transfer only. No real panel generation or scoring."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import contrast_margin_v30 as c
import transfer_layout_v19 as gates


def grid():
    rows = []
    for i in range(1, 17):
        points = dict(h=i+8, m=i+6, l=i)
        for flag in (False, True):
            chart = f"series-{i}-{int(flag)}"
            for role in ("hl", "hm", "ml", "h", "m", "l"):
                values = [points[k] for k in role]
                truth = values[0] - (values[1] if len(role) == 2 else 0)
                hit = dict(status="correct", unit_correct=True, observed=truth)
                q = dict(case_id=chart+"-"+role, role=role, scene=i, value_labels=flag,
                         image_id=chart, image_sha256=chart, question=role, unit="件",
                         expected=truth, triplet=list(points.values()), values=list(points.values())+[1,2],
                         outputs={m:dict(raw=hit.copy(), formatted=hit.copy()) for m in c.ARMS})
                if len(role) == 2:
                    q.update(task="difference", operands=values, operand_labels=list(role),
                             indices=["hml".index(k) for k in role])
                else:
                    q.update(task="read", read_label=role)
                rows.append(q)
    return rows


def miss(q, arm):
    q["outputs"][arm]["formatted"].update(status="wrong_numeric", observed=q["expected"]+1)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.rows = grid()

    def test_cluster_cancellation_control_losses_and_observers(self):
        rows = self.rows
        miss(rows[0], "plain")
        miss(rows[1], "margin")
        miss(rows[12], "plain")
        miss(rows[24], "margin")
        miss(rows[3], "parent")  # high read affects hl and hm only on axis, scene 1
        stats, paired = c.summarize(rows)
        diff = stats["comparisons"]["plain_to_margin"]["axis"]
        self.assertEqual((diff["gained"], diff["lost"], diff["net"]), (2,2,0))
        clusters = diff["clusters"]
        self.assertEqual([clusters[k] for k in ("improved","tied","worse","mixed")], [1,14,1,1])
        self.assertEqual(clusters["by_scene"]["1"], dict(gained=1,lost=1,net=0))
        other = stats["observers"]["axis"]["parent"]["other"]
        self.assertEqual((other["n"],other["correct"]["margin"]), (2,1))
        self.assertEqual(stats["observers"]["labels"]["parent"]["other"]["n"],0)
        self.assertEqual(paired[1]["read_ids"], [rows[k]["case_id"] for k in (3,4)])
        self.assertTrue(paired[2]["both_reads"]["parent"])
        self.assertNotIn("read_ids", paired[3])
        recovery = stats["recovery"]["plain"]["axis"]
        self.assertEqual(recovery["restored_ids"], diff["gained_ids"])
        self.assertEqual(recovery["new_loss_ids"], diff["lost_ids"])

    def test_wrong_unit_is_not_a_hit(self):
        self.rows[5]["outputs"]["margin"]["formatted"].update(status="wrong_unit",unit_correct=False)
        stats, _ = c.summarize(self.rows)
        self.assertEqual(stats["metrics"]["probes"]["correct"]["margin"],95)
        self.assertEqual(stats["observers"]["axis"]["margin"]["both"]["n"],46)
        self.assertEqual(stats["comparisons"]["parent_to_margin"]["probes"]["lost"],1)
        self.assertEqual(stats["comparisons"]["parent_to_margin"]["direct"]["lost"],0)

    def test_reject_bad_joins(self):
        for k, value in (("scene",2), ("question","other"), ("operands",[7,2]), ("role","ml")):
            rows = deepcopy(self.rows)
            rows[0][k] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.summarize(rows)
        with self.assertRaises(ValueError):
            c.summarize(self.rows[:-1])
        self.rows[0]["outputs"]["parent"]["formatted"]["observed"] = 0
        with self.assertRaisesRegex(ValueError,"formatted"):
            c.summarize(self.rows)

    def test_primary_required_before_any_replay(self):
        with patch.object(Path,"is_file",return_value=False), patch.object(c.transfer,"panel") as panel, \
                patch.object(c,"read_run") as reader, self.assertRaisesRegex(ValueError,"missing primary"):
            c.contrast(Path("fake"),False)
        panel.assert_not_called()
        reader.assert_not_called()

    def test_primary_failure_precedes_extra_answers(self):
        with patch.object(Path,"is_file",return_value=True), \
                patch.object(c.transfer,"panel",return_value={}) as panel, \
                patch.object(c.transfer,"score",side_effect=ValueError("changed primary")) as score, \
                patch.object(c,"read_run") as reader, self.assertRaisesRegex(ValueError,"changed primary"):
            c.contrast(Path("fake"),False)
        panel.assert_called_once_with(Path("fake"),None)
        score.assert_called_once_with(Path("fake"),{},True)
        reader.assert_not_called()

    def test_replay_after_veto_cannot_select_plain(self):
        root = Path("synthetic")
        miss(self.rows[0],"margin")
        cases = {q["case_id"]:{k:v for k,v in q.items() if k!="outputs"} for q in self.rows}
        first = [dict(cases[q["case_id"]],outputs={m:q["outputs"][m] for m in c.PRIMARY}) for q in self.rows]
        adapters = {m:{"adapter_config.json":"a"*64,"adapter_model.safetensors":str(i)*64}
                    for i,m in enumerate(c.ARMS[1:],1)}
        checks = dict(eligible=True,changes={k:dict(passed=True) for k in gates.RULES})
        dev = dict(adapters=adapters, candidate="margin", may_check_transfer=True,
                   original=dict(checks=dict(margin=checks)),protection=dict(base=dict(highest=3),
                   margin=dict(highest=3,schema=24)))
        sources = dict(candidate="margin",adapter=adapters["margin"],development=c.REF_SHA)
        frozen = dict(sources=sources,manifest=c.REF_SHA)
        primary = dict(candidate="margin",audit=c.REF_SHA,adapter=adapters["margin"],
                       runs={m:m for m in c.PRIMARY}, **gates.summarize(first,"margin"))
        self.assertFalse(primary["may_check_reload"])
        def load(path):
            if path == root/"scores/dev.json":
                return dev
            if path==c.REFERENCE:
                return {}
            self.assertEqual(path, c.transfer.V29/"scores/dev.json")
            return dict(adapters=dict(align=adapters["parent"]))
        def read(path):
            return c.encode(primary) if path.name=="transfer.json" else c.lines(first)
        drift = False
        def read_run(path, panel, ref, adapter, manifest):
            m = path.name
            self.assertEqual(path.parent,root/("transfer" if m in c.PRIMARY else "extra"))
            self.assertEqual(adapter,adapters.get(m))
            self.assertEqual(manifest,root/"transfer/data/combined.jsonl")
            sizes = dict.fromkeys(cases,1+int(drift and m=="plain"))
            return {q["case_id"]:q["outputs"][m] for q in self.rows}, sizes, m
        with patch.object(Path,"is_file",return_value=True), \
                patch.object(c.transfer,"panel",return_value=frozen), \
                patch.object(c.transfer,"score",return_value=primary), patch.object(c,"load",side_effect=load), \
                patch.object(c,"sha",return_value=c.REF_SHA), patch.object(Path,"read_bytes",read), \
                patch.object(c,"read_cases",return_value=cases), patch.object(c,"read_run",side_effect=read_run), \
                patch.object(c,"archive") as save:
            report = c.contrast(root,False)
            self.assertFalse(report["original_checks"]["axis"])
            self.assertNotIn("may_check_reload",report)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"contrast.json","contrast.jsonl"})
            self.assertEqual(len(blobs["contrast.jsonl"].splitlines()),192)
            self.assertEqual(report,c.contrast(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"prompt"):
                c.contrast(root,True)
            adapters["plain"] = adapters["parent"]
            with self.assertRaisesRegex(ValueError,"duplicate weights"):
                c.contrast(root,True)


if __name__ == "__main__":
    unittest.main()
