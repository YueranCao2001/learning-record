"""Run negative checks on in-memory copies of v3 training and development cases."""

import argparse
from copy import deepcopy
from pathlib import Path
import unittest

from verify_data_v3 import SOURCES, audit_chart, check_pairs, group_cases, read_cases


class DataChecks(unittest.TestCase):
    data = None

    @classmethod
    def setUpClass(cls):
        if cls.data is None:
            raise unittest.SkipTest("Run test_data_v3.py --data with a rendered v3 directory")
        cls.train = read_cases(cls.data / "train/manifest.jsonl")
        cls.first = cls.train["v3-train-01-a"]
        cls.source = SOURCES["train"]["bar"][0]
        audit_chart(cls.data / "train", cls.first, cls.source)
        check_pairs(cls.train)

    def reject_change(self, **fields):
        with self.assertRaises(ValueError):
            audit_chart(self.data / "train", {**self.first, **fields}, self.source)

    def test_wrong_answer(self):
        self.reject_change(expected=self.first["expected"] + 1)

    def test_wrong_chart_position(self):
        values = self.first["values"].copy()
        values[0], values[2] = values[2], values[0]
        self.reject_change(values=values)

    def test_wrong_image_hash(self):
        self.reject_change(image_sha256="0" * 64)

    def test_wrong_annotation_flag(self):
        self.reject_change(value_labels=not self.first["value_labels"])

    def test_palette_changed_in_value_pair(self):
        bad = deepcopy(self.train)
        bad["v3-train-01-b"]["color"] = "#FFFFFF"
        with self.assertRaises(ValueError):
            check_pairs(bad)

    def test_wrong_operand_read(self):
        dev = read_cases(self.data / "dev/manifest.jsonl")
        probes = read_cases(self.data / "dev/probes.jsonl")
        group_cases(dev, probes)
        next(iter(probes.values()))["expected"] += 1
        with self.assertRaises(ValueError):
            group_cases(dev, probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    DataChecks.data = parser.parse_args().data
    unittest.main(argv=["test_data_v3"], verbosity=2)
