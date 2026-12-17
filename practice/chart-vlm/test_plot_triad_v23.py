"""Verify scene alignment, strict direct-answer classes and byte replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import plot_triad_v23 as p

ROOT = Path(__file__).parent/"results/2026-12-17/triad-v23"


def source():
    return json.loads((ROOT/"scores/seen.json").read_text(encoding="utf-8"))


class PlotTests(unittest.TestCase):
    def test_key(self):
        row = dict(expected=dict(hl=8, hm=3, ml=5))
        for status, hl, hm, residual, wrong in (
            ("triad_correct",8,3,0,[]), ("consistent_wrong",7,2,0,[]),
            ("inconsistent",8,2,-1,[]), ("unusable_triads",8,3,None,["hm"]),
            ("unusable_triads",None,3,None,[]), ("triad_correct",8,3,0,["m"]),
        ):
            row["triad"] = dict(values=dict(hl=hl,hm=hm,ml=5), residual=residual,
                               triad_correct=status=="triad_correct", invalid=[], wrong_unit=wrong)
            kind, numbers = p.classify(row, "triad")
            self.assertEqual(kind, status)
            self.assertEqual(None in numbers, residual is None)

    def test_alignment_and_counts(self):
        for problem in ("scene", "expected", "answer", "total"):
            report = source()
            row = report["scenes"]["labels"][10]
            if problem=="scene":
                row["scene"] = 10
            elif problem=="expected":
                row["expected"]["h"] += 1
            elif problem=="answer":
                row["parent"]["residual"] = 0
            else:
                report["groups"]["axis"]["cross"]["consistent_wrong"] += 1
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                p.plot(report)

    def test_svg(self):
        report = source()
        data = p.plot(report)
        report["scenes"]["axis"].reverse()
        self.assertEqual(data, p.plot(report))
        svg = ET.fromstring(data)
        self.assertEqual(len(svg.findall(".//{*}g/{*}title")), 96)
        self.assertIn("16 + 4 ≠ 16", data.decode("utf-8"))
        self.assertIn("16 + 10 = 26", data.decode("utf-8"))
        self.assertFalse(svg.findall(".//{*}script"))

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"scores"
            folder.mkdir()
            (folder/"seen.json").write_text(json.dumps(source()), encoding="utf-8")
            p.render(Path(tmp), False)
            p.render(Path(tmp), True)
            (folder/"seen.svg").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                p.render(Path(tmp), True)


if __name__ == "__main__":
    unittest.main()
