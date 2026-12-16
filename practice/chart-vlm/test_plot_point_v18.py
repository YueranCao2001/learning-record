"""Synthetic rendering and replay tests with no model or plotting package."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from build_ratio_v14 import encode, lines, sha
from plot_point_v18 import PALETTE, plot, render
from score_point_v18 import MODELS, summarize
from score_transfer_v6 import parse
from test_score_point_v18 import cases


def fixture():
    data = {q["case_id"]:q for q in cases()}
    preds = {k:dict(output=json.dumps(dict(answer=q["expected"],unit=q["unit"]))) for k,q in data.items()}
    gold = parse(data,preds)
    # Scene 1 moves from 93 to 94 to 98. The first two errors have identical offsets.
    preds["1-0-high"]["output"] = '{"answer":90,"unit":"kg"}'
    preds["1-1-high"]["output"] = '{"answer":91,"unit":"kg"}'
    preds["1-5-high"]["output"] = 'invalid'
    preds["2-5-low"]["output"] = '{"answer":83,"unit":"oz"}'
    point = parse(data,preds)
    rows = [dict(r,outputs={m:(point if m=="point" else gold)[k] for m in MODELS})
            for k,r in data.items()]
    return rows,summarize(rows)


class PlotPointTests(unittest.TestCase):
    def test_three_offsets_and_directions(self):
        rows,report = fixture()
        svg = render(rows,report)
        self.assertEqual(svg,render(rows[::-1],report))
        tree = ET.fromstring(svg)
        cells = {(n.get("x"),n.get("y")):n.text for n in tree.findall("{*}text")}
        self.assertEqual([cells[str(x),"149"] for x in (179,238,297)],["93","94","98"])
        self.assertEqual([cells[str(x),"177"] for x in (179,238,297)],["88","87","83"])
        self.assertEqual([cells[str(x),"148"] for x in (737,796,855)],["90","91","—"])
        self.assertEqual(cells["855","176"],"83")
        self.assertEqual((cells["752","643"],cells["840","643"]),("15/16","16/16"))
        self.assertEqual((cells["752","671"],cells["840","671"]),("14/16","14/16"))
        colors = [r.get("fill") for r in tree.findall("{*}rect")]
        self.assertEqual(colors.count(PALETTE["invalid"][0]),3)  # includes the legend

    def test_summary_drift(self):
        rows,report = fixture()
        report["arms"]["point"]["raw"]["step1"]["moving"]["delta"]["count"] -= 1
        with self.assertRaisesRegex(ValueError,"scores disagree"):
            render(rows,report)

    def test_replay_integrity(self):
        rows,report = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data,folder = root/"data",root/"scores"
            data.mkdir()
            folder.mkdir()
            (data/"probe.jsonl").write_bytes(lines(cases()))
            (folder/"probe.jsonl").write_bytes(lines(rows))
            (folder/"dev.json").write_bytes(encode({}))
            report.update(dev=sha(folder/"dev.json"),manifest=sha(data/"probe.jsonl"))
            (folder/"probe.json").write_bytes(encode(report))
            plot(root)
            plot(root,True)
            (folder/"points.svg").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                plot(root,True)
            (folder/"dev.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"provenance"):
                plot(root,True)


if __name__=="__main__":
    unittest.main()
