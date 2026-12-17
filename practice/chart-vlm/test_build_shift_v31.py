"""Contract tests on the frozen inputs and paired design. No predictions required."""
import tempfile
import unittest
from pathlib import Path

from build_shift_v31 import build, design, lines


class ShiftDesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.meta,_ = design()

    def test_coverage_and_exclusions(self):
        self.assertEqual((len(self.rows),self.meta["unique_series"],self.meta["new_targets"]),(288,48,48))
        self.assertEqual((self.meta["target_overlap"],self.meta["blocked_overlap"]),(0,0))
        self.assertEqual(len({q["image_id"] for q in self.rows}),96)
        self.assertEqual({q["split"] for q in self.rows},{"diagnostic"})
        self.assertEqual({q["chart_type"] for q in self.rows},{"bar","line"})

    def test_pairing_is_exact(self):
        for q,b in zip(self.rows[:144],self.rows[144:],strict=True):
            self.assertEqual((q["question"],q["geometry"],q["role"]),(b["question"],b["geometry"],b["role"]))
            self.assertEqual([2*v for v in q["values"]],b["values"])
            self.assertEqual(2*q["expected"],b["expected"])
        for i in range(0,288,18):
            group = self.rows[i:i+18:6]
            self.assertEqual(len({q["expected"] for q in group}),1)
            self.assertEqual(len({q["question"] for q in group}),1)
            for q in group:
                self.assertEqual([v+q["shift"] for v in group[1]["operands"]],q["operands"])
                self.assertEqual(q["values"],self.rows[self.rows.index(q)+3]["values"])

    def test_reject_mixed_rows_and_duplicate_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"data").mkdir()
            data = root/"data/manifest.jsonl"
            data.write_bytes(lines(self.rows[:-1]))
            with self.assertRaisesRegex(ValueError,"row count"):
                build(root)
            data.write_bytes(lines([dict(q,image_sha256="a"*64) for q in self.rows]))
            with self.assertRaisesRegex(ValueError,"PNG overlap"):
                build(root)


if __name__=="__main__":
    unittest.main()
