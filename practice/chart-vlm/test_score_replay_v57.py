"""Offline checks for the paired-gap design, masked labels and original ranking."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import score_replay_v57 as replay


class GapReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = replay.DAY/"replay-v57"
        cls.plan, cls.rows, cls.reference = replay.inputs(cls.root)
        cls.batches = replay.groups(cls.rows,cls.root.name)

    def test_pair_preserves_every_other_value(self):
        seen = set()
        for a,b,c,d in self.batches:
            self.assertNotIn(a["scene"],seen)
            seen.add(a["scene"])
            self.assertEqual([q["question"] for q in (a,b)], [a["question"]]*2)
            self.assertEqual(a["color"],b["color"])
            self.assertEqual(a["operand_labels"],b["operand_labels"])
            changed = {i for i,(x,y) in enumerate(zip(a["values"],b["values"],strict=True)) if x!=y}
            self.assertEqual(len(changed),1)
            self.assertLess(changed,set(a["indices"]))
            self.assertEqual(2*a["expected"]+2,a["tick_step"])
            self.assertIn(b["expected"],[a["tick_step"],2*a["tick_step"]])
        self.assertEqual(len(seen),32)

    def test_original_label_order_in_both_prompts(self):
        for a,b,c,d in self.batches:
            for original,text in ((a,c),(b,d)):
                self.assertEqual(original["image_sha256"],text["image_sha256"])
                self.assertEqual(original["case_id"],text["source_case"])
                point=text["point"]
                self.assertEqual(text["expected"],original["values"][point])
                words,query=text["question"].split("。")
                self.assertIn(original["labels"][point],query)
                self.assertEqual(words.split("，"),[f'{name}有{value}{original["unit"]}'
                                                 for name,value in zip(original["labels"],original["values"],strict=True)])

    def test_each_prefix_covers_all_strata(self):
        for n in (8,32):
            freq = Counter((a["tick_step"],a["chart_type"],b["expected"]//a["tick_step"])
                           for a,b,c,d in self.batches[:n])
            self.assertEqual(len(freq),8)
            self.assertEqual(set(freq.values()),{n//8})

    def test_prior_development_veto(self):
        self.assertEqual(self.plan["previous_gate"],"may_check_transfer")
        self.assertEqual(self.plan["previous_digest"],replay.sha(replay.DAY/"joint-v56/scores/dev.json"))
        self.assertEqual(self.plan["initial"],self.reference["artifact_sha256"])

    def test_misaligned_source(self):
        for k,v in (("split","dev"),("source_case","other"),("modality","image")):
            rows=deepcopy(self.rows)
            rows[2][k]=v
            with self.assertRaises(ValueError):
                replay.groups(rows,self.root.name)

    def test_checkpoint_and_selection(self):
        summary=replay.load(self.root/"scores/checkpoints.json")
        winner=summary["selected"]
        self.assertEqual(winner,summary["original"]["dev_ranking"][0])
        for arm,n in replay.STOPS[self.root.name].items():
            receipt=replay.receipt(self.root,arm,self.plan,self.rows,self.reference,True)
            self.assertEqual(receipt["training_cases"],4*n)
            self.assertEqual(receipt["trainable_parameters"],3407872)

    def test_incorrect_weight_file(self):
        with TemporaryDirectory() as path:
            folder=Path(path)
            for key in self.reference["artifact_sha256"]:
                (folder/key).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError,"adapter mismatch"):
                replay.verify_saved(folder,self.reference)


if __name__=="__main__":
    main()
