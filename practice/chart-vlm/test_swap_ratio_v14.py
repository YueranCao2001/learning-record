"""Verify the joins and scoring denominators of the post-decision swap experiment."""
from copy import deepcopy
import unittest

from build_ratio_v14 import design
from swap_ratio_v14 import counts, queries


class TestSwap(unittest.TestCase):
    def test_fixed_prompt_changed_truth(self):
        arms,_ = design()
        originals = arms["probe"][:32]
        paths = {r["image_path"]:"new pixels" for r in originals}
        new = queries(arms,paths)
        self.assertEqual(len(new),32)
        for a,b in zip(originals,new,strict=True):
            self.assertEqual(a["expected"]+b["expected"],19)
            for k in ("question","indices","unit","case_id","operand_labels"):
                self.assertEqual(a[k],b[k])
            self.assertEqual(b["operands"][0]-b["operands"][1],b["expected"])
            self.assertEqual(b["image_sha256"],"new pixels")

    def test_all_four_requires_units_and_both_views(self):
        def item(n):
            return dict(observed=n,unit_correct=True,status="correct")
        rows = [dict(image=str(i),expected=n,original=item(19-n),swapped=item(n))
                for i in range(16) for n in (10,9)]
        self.assertEqual(len(counts(rows)["all_four"]),16)
        x = deepcopy(rows)
        x[1]["swapped"].update(status="wrong_unit",unit_correct=False)
        x[3]["original"].update(status="wrong_numeric",observed=9)
        result = counts(x)
        self.assertEqual(result["all_four"],[str(i) for i in range(2,16)])
        self.assertEqual(result["swapped_correct"],31)
        self.assertEqual(result["both_correct"],30)
        self.assertEqual(result["answer_changed"],31)

    def test_incomplete_or_duplicate_pairs(self):
        source = [dict(image="same",expected=n,original=dict(status="incorrect"),swapped=dict(status="incorrect"))
                  for n in (10,9)]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            counts(source*16)
        with self.assertRaisesRegex(ValueError,"mismatched"):
            counts(source[::-1])


if __name__=="__main__":
    unittest.main()
