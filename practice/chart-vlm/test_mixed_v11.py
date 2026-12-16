"""Regression tests for the v11 rehearsal and development rules, no model or GPU."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import train_mixed_v11 as script


class MixedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.audit,cls.full,cls.ref = script.design()

    def test_preserve_images_and_unlabelled_read_targets(self):
        original = [r for r in script.read(script.V3/"data/train/manifest.jsonl") if r["task"] == "read"]
        self.assertEqual(len(self.rows),32)
        self.assertEqual(len(self.audit["changed"]),16)
        self.assertEqual(Counter((r["chart_type"],r["tick_step"],r["task"]) for r in self.rows),
                         {(a,b,c):4 for a in ("bar","line") for b in (10,20) for c in ("difference","read")})
        for before,after in zip(original,self.rows,strict=True):
            for key in ("image_path","image_sha256","case_id","pair_id","values","unit","value_labels"):
                self.assertEqual(before[key],after[key])
            if not before["value_labels"]:
                self.assertEqual(before,after)
                continue
            self.assertEqual(after["task"],"difference")
            self.assertNotIn("read_label",after)
            self.assertIn(before["read_label"],after["operand_labels"])
            x,y = after["operands"]
            self.assertGreater(x,y)
            self.assertEqual(x-y,after["expected"])
            self.assertEqual(x-y,min(abs(v-before["expected"]) for v in before["values"]
                                     if v != before["expected"]))

    def test_nearest_distinct_and_no_nontraining_source(self):
        r = dict(split="train",task="read",values=[12,30,15,18,25],read_label="c",
                 expected=15,value_labels=True,unit="boxes")
        target = script.mixed(r,list("abcde"))
        self.assertEqual(target["indices"],[2,0])
        self.assertEqual(target["operand_labels"],["c","a"])
        self.assertEqual(target["expected"],3)
        self.assertEqual(r["task"],"read")
        for change in (dict(split="dev"),dict(expected=16),dict(values=[12,30,15,15,25])):
            with self.assertRaises(ValueError):
                script.mixed(r|change,list("abcde"))

    def test_rehearsal_trajectory_and_token_accounting(self):
        run = deepcopy(self.ref)
        targets = {r["case_id"]:r["expected"] for r in self.rows}
        originals = {r["case_id"]:r["original_value"] for r in self.audit["changed"]}
        for step in run["step_logs"]:
            key = step["case_id"]
            if key in originals:
                step["supervised_tokens"] += len(str(targets[key])) - len(str(originals[key]))
        self.assertEqual(sum(s["supervised_tokens"] for s in run["step_logs"]),572)
        script.match(self.ref,run,self.audit)
        for key in ("supervised_tokens","step","case_id"):
            mutated = deepcopy(run)
            mutated["step_logs"][0][key] = 0
            with self.assertRaises(ValueError):
                script.match(self.ref,mutated,self.audit)
        with self.assertRaises(ValueError):
            script.match(self.ref,run|dict(seed=1),self.audit)

    def test_offline_rebuild_rejects_drift(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            script.archive(root/"data",{"audit.json":script.encode(self.audit),
                                        "manifest.jsonl":script.lines(self.rows)},False)
            self.assertEqual(script.verify(root)[0],self.rows)
            with self.assertRaises(FileNotFoundError):
                script.verify(root,images=True)
            (root/"data/manifest.jsonl").write_bytes(script.lines(self.rows[::-1]))
            with self.assertRaises(ValueError):
                script.verify(root)

    def test_controls_cannot_rescue_a_failed_candidate(self):
        records = dict(full=self.full,rehearsed=self.ref,mixed=self.ref)
        seen = []
        def screen(paths, adapters, plan):
            seen.append(tuple(paths))
            self.assertEqual(set(paths)-{"base"},set(adapters))
            report = dict(original=dict(selected="full",checks=dict(mixed=dict(changes={}))),
                          selected="full" if "full" in paths else None)
            return report,b""
        with (patch.object(script,"training",return_value=records), patch.object(script,"screen",screen),
              patch.object(script,"archive"),patch.object(script,"sha",side_effect=lambda p:
                  script.load(script.P/"response-plan-v4.json")["sources"].get(p.name,"mock")),
              redirect_stdout(StringIO())):
            result = script.score(Path("unused"),True)
        self.assertEqual(seen,[("base","full","rehearsed","mixed"),("base","mixed")])
        self.assertFalse(result["may_check_transfer"])
        self.assertNotIn("selected",result["original"])


if __name__ == "__main__":
    unittest.main()
