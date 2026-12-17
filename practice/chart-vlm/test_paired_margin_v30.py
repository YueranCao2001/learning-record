"""Real v29 parent replay, with v30 answers and development identity mocked in memory."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import paired_margin_v30 as p


def mark(q, arm, good):
    q["outputs"][arm]["formatted"].update(status="correct" if good else "wrong_numeric",
        answer_correct=good, unit_correct=True, observed_unit=q["unit"], observed=q["expected"] + int(not good))


class MarginPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent, cls.cases, cls.old, cls.layout, cls.run_info = p.previous()
        cls.adapters = {"parent": cls.parent}
        for arm, digit in zip(p.ARMS[1:], ("1","2"), strict=True):
            cls.adapters[arm] = {**cls.parent, "adapter_model.safetensors": digit*64}

    def setUp(self):
        self.rows = [dict(q, outputs={m: deepcopy(self.old[k]) for m in p.ARMS}) for k,q in self.cases.items()]
        self.dev = dict(candidate="margin", adapters=deepcopy(self.adapters), may_check_transfer=False)

    def test_old_run_bins_and_views(self):
        report = p.summarize(self.rows)
        original = p.load(p.V29/"scores/triad.json")
        for view in p.VIEWS.values():
            self.assertEqual(report["groups"][view]["parent"], original["groups"][view]["align"])
            self.assertEqual([report["gaps"][view][k]["n"] for k in p.GAPS], [48,38,10])
        self.assertEqual(report["both_views"]["all"]["models"]["parent"],
                         dict(both_correct=0, axis_only=2, labels_only=24, neither=22))
        self.assertEqual(report["both_views"]["reads"]["models"]["parent"]["both_correct"],13)
        with patch.dict(p.PINS,{"scores/transfer.json":"0"*64}), self.assertRaisesRegex(ValueError,"input drift"):
            p.previous()

    def test_matched_sub_tick_and_strict_unit(self):
        # Axis role hl is wrong and its full-label counterpart is correct.
        mark(self.rows[0], "margin", True)
        mark(self.rows[1], "plain", True)
        self.rows[3]["outputs"]["margin"]["formatted"].update(status="wrong_unit",unit_correct=False)
        result = p.summarize(self.rows)
        d = result["gaps"]["axis"]["sub_tick"]["comparisons"]["plain_to_margin"]
        self.assertEqual(d["gained_ids"],[self.rows[0]["case_id"]])
        self.assertEqual(d["lost_ids"],[self.rows[1]["case_id"]])
        self.assertEqual(d["net"],0)
        self.assertEqual(result["comparisons"]["axis"]["parent_to_margin"]["read"]["net"],-1)
        self.assertEqual(result["both_views"]["sub_tick"]["comparisons"]["parent_to_margin"]["net"],1)
        self.assertEqual(result["both_views"]["reads"]["comparisons"]["parent_to_margin"]["net"],-1)
        self.assertEqual(result["groups"]["axis"]["margin"]["both_reads"],5)

    def test_pairing_and_identity_drift(self):
        for field, value in (("tick_step",11),("role","hm"),("pair_id","other"),("question","other")):
            rows = deepcopy(self.rows)
            rows[6][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                p.summarize(rows)
        with self.assertRaises(ValueError):
            p.summarize(self.rows[:-1])
        for m in p.ARMS:
            dev = deepcopy(self.dev)
            dev["adapters"][m] = dev["adapters"]["plain" if m != "plain" else "parent"]
            with self.assertRaises(ValueError):
                p.identities(dev,self.parent)
        self.dev["candidate"] = "plain"
        with self.assertRaises(ValueError):
            p.identities(self.dev,self.parent)

    def test_triads_require_all_three_strict_and_exact(self):
        for q in self.rows[:3]:
            mark(q,"margin",True)
        exact = p.summarize(self.rows)
        self.assertEqual(exact["comparisons"]["axis"]["parent_to_margin"]["triad"]["gained_ids"],[1])
        for q in self.rows[:2]:
            mark(q,"margin",False)
        changed = p.summarize(self.rows)
        axis = changed["groups"]["axis"]["margin"]
        self.assertEqual(axis["triad_correct"],0)
        self.assertEqual(axis["consistent_wrong"],exact["groups"]["axis"]["margin"]["consistent_wrong"]+1)
        image = p.svg(changed)
        self.assertEqual(image,p.svg(deepcopy(changed)))
        self.assertIn("自洽但错 / 16",list(ET.fromstring(image).itertext()))
        changed["gaps"]["axis"]["sub_tick"]["comparisons"]["plain_to_margin"]["lost"] += 1
        with self.assertRaisesRegex(ValueError,"delta"):
            p.svg(changed)

    def test_replay_independent_of_transfer_status(self):
        trainer = SimpleNamespace(development=Mock(return_value=self.dev))
        root = Path("synthetic")
        old_read = Path.read_bytes
        def read(path):
            return p.encode(self.dev) if path == root/"scores/dev.json" else old_read(path)
        sizes = dict(self.layout)
        def reply(path, cases, ref, adapter, manifest):
            self.assertEqual(path.parent,root/"post")
            self.assertEqual(adapter,self.adapters[path.name])
            self.assertEqual(manifest,p.PATH)
            return {q["case_id"]:q["outputs"][path.name] for q in self.rows}, sizes, {}
        old = (self.parent,self.cases,self.old,self.layout,self.run_info)
        with patch.dict("sys.modules",{"train_margin_v30":trainer}), patch.object(Path,"read_bytes",read), \
                patch.object(p,"previous",return_value=old), patch.object(p,"read_run",side_effect=reply), \
                patch.object(p,"archive") as save:
            report = p.paired(root,False)
            trainer.development.assert_called_once_with(root,True)
            self.assertNotIn("selected",report)
            files = save.call_args.args[1]
            self.assertEqual(set(files),{"paired.json","paired.jsonl","paired.svg"})
            self.assertEqual(len(files["paired.jsonl"].splitlines()),192)
            self.assertEqual(report,p.paired(root,True))
            save.assert_called_with(root/"scores",files,True)
            sizes[next(iter(sizes))] += 1
            with self.assertRaisesRegex(ValueError,"alignment"):
                p.paired(root,True)


if __name__ == "__main__":
    unittest.main()
