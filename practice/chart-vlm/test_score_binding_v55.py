"""Binding training checks. No image generation, holdout inspection or GPU required."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import score_binding_v55 as trainer
import verify_binding_v55 as gates


class BindingPlan(TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            cls.plans = [trainer.groups(trainer.training_sequence(Path(tmp)/k,True),k) for k in trainer.ORDER]

    def test_same_prompts_and_chart_at_every_update(self):
        for a,b in zip(*self.plans,strict=True):
            self.assertEqual(a[:2], b[:2])
            for x,y in zip(a[2:],b[2:],strict=True):
                self.assertEqual(x["question"].split("。")[0],y["question"].split("。")[0])
                self.assertEqual(x["order"],y["order"])
                self.assertEqual(x["task"],"difference")
                self.assertEqual(y["task"],"read")

    def test_names_and_values_survive_rotation(self):
        for plan in self.plans:
            for chart,*texts in plan:
                self.assertEqual(len({tuple(r["order"]) for r in texts}),3)
                for r in texts:
                    facts,question = r["question"].split("。")
                    self.assertEqual(set(facts.split("，")),
                                     {f'{k}有{v}{chart["unit"]}' for k,v in zip(chart["labels"],chart["values"],strict=True)})
                    if r["task"]=="difference":
                        hi,lo = r["indices"]
                        self.assertIn(r["labels"][hi]+"比"+r["labels"][lo],question)
                        self.assertEqual(r["expected"],r["values"][hi]-r["values"][lo])
                    else:
                        self.assertIn(r["labels"][r["point"]],question)
                        self.assertEqual(r["expected"],r["values"][r["point"]])

    def test_strata_remain_paired(self):
        for plan in self.plans:
            self.assertEqual(len({b[0]["image_sha256"] for b in plan}),64)
            for block in range(0,64,16):
                charts = [b[0] for b in plan[block:block+16]]
                self.assertEqual(Counter((q["chart_type"],q["tick_step"],q["value_labels"]) for q in charts),
                                 {(c,t,v):(1 if v else 3) for c in ("bar","line") for t in (10,20) for v in (True,False)})

    def test_mispaired_sources_and_other_splits(self):
        for key,value in (("source_case","drift"),("split","dev"),("modality","image"),("task","highest")):
            rows = deepcopy([q for part in self.plans[0] for q in part])
            rows[2][key]=value
            with self.assertRaises(ValueError):
                trainer.groups(rows,trainer.ORDER[0])

    def test_data_tampering(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/trainer.ORDER[0]
            trainer.training_sequence(root,True)
            file=root/"data/manifest.jsonl"
            file.write_bytes(file.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                trainer.training_sequence(root)

    def test_later_stages_cannot_replace_development(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/trainer.ORDER[0]
            self.assertFalse(gates.verify(root)["local_pass"])
            (root/"scores").mkdir(parents=True)
            (root/"scores/reload.json").touch()
            with self.assertRaises(ValueError):
                gates.verify(root)


if __name__=="__main__":
    main()
