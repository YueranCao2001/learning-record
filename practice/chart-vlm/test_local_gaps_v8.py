"""Training-only controls for replacing local gap support."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest

from build_local_gaps_v8 import FACTORS, design, lines, parents, short, verify


class LocalGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = parents()
        cls.after = design()
        for r in cls.after:
            if "image_sha256" not in r:
                r["image_sha256"] = sha256(bytes(r["values"])).hexdigest()
        cls.report = verify(cls.after)

    def test_fixed_anchors_and_repetitions(self):
        self.assertEqual(lines(self.before[128:]),lines(self.after[128:]))
        self.assertEqual([r["case_id"] for r in self.before],[r["case_id"] for r in self.after])
        for i in range(0,128,4):
            a,b,c,d = self.after[i:i+4]
            self.assertEqual(dict(a,case_id=a["case_id"]+"-replay"),b)
            self.assertEqual([c,d],self.before[i+2:i+4])
            self.assertEqual(len({r["operands"][1] for r in (a,b,c,d)}),1)
        self.assertEqual(self.report["changed_rows"],20)
        self.assertEqual(self.report["changed_images"],10)

    def test_only_high_values_change(self):
        moved = Counter()
        for a,b in zip(self.before,self.after,strict=True):
            if not short(a) or a["tick_step"]!=20:
                self.assertEqual(a,b)
                continue
            high,low = a["operands"]
            idx = a["values"].index(high)
            target = b["operands"][0]
            expected = deepcopy(a)
            expected["values"][idx] = target
            expected["operands"][0] = target
            expected["expected"] = target-low
            expected["image_sha256"] = b["image_sha256"]
            self.assertEqual(b,expected)
            if high!=target:
                self.assertNotEqual(a["image_sha256"],b["image_sha256"])
                self.assertLessEqual(abs(high-target),2)
                moved[a["chart_type"]] += 1
        self.assertEqual(moved,{"bar":10,"line":10})

    def test_per_chart_support(self):
        for key,row in self.report["after"].items():
            self.assertEqual(row["mean"],self.report["before"][key]["mean"])
            self.assertEqual((row["odd_images"],row["even_images"]),(4,4))
            self.assertEqual(sum(row["unique_images"].values()),8)
            self.assertEqual(sum(row["rows"].values()),16)
            if key.endswith("-20"):
                self.assertEqual(row["around_half"],[1,1,1])
                self.assertEqual(len(row["unique_images"]),8)
            else:
                self.assertEqual(row,self.report["before"][key])

    def test_preserve_one_way_factor_sums(self):
        def profile(rows):
            sums = Counter()
            for r in rows:
                if short(r):
                    for name in FACTORS:
                        sums[r["chart_type"],r["tick_step"],name,r[name]] += r["expected"]
            return sums
        self.assertEqual(profile(self.before),profile(self.after))
        self.assertEqual(sum(len(str(r["expected"])) for r in self.before),
                         sum(len(str(r["expected"])) for r in self.after))

    def test_reject_drift_or_unintended_reuse(self):
        idx = next(i for i,(a,b) in enumerate(zip(self.before,self.after)) if a!=b)
        for pos,field,value,why in (
            (idx,"question","?","row drift"),
            (idx,"operands",[90,30],"row drift"),
            (idx,"image_sha256",self.before[idx]["image_sha256"],"old image"),
            (idx+1,"image_sha256","0"*64,"replay drift"),
            (idx+2,"expected",0,"row drift"),
            (-1,"expected",0,"row drift"),
        ):
            with self.subTest(pos=pos,field=field):
                copy = deepcopy(self.after)
                copy[pos][field] = value
                with self.assertRaisesRegex(ValueError,why):
                    verify(copy)


if __name__=="__main__":
    unittest.main()
