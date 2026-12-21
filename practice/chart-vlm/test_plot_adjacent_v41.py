"""Synthetic SVG checks, including direct hits with wrong endpoints and the converse."""
import unittest
import xml.etree.ElementTree as ET

from plot_adjacent_v41 import RUST, render
from score_adjacent_v41 import evaluate
from test_score_adjacent_v41 import answer, sample, wrong

NS = "{http://www.w3.org/2000/svg}"


def panel():
    return sample((10,)*8 + (20,)*8 + (30,)*8)


class ResponseChartTests(unittest.TestCase):
    def test_primary_only_and_no_active_content(self):
        study = evaluate(panel())
        payload = render(study)
        study["scenes"] = list(reversed(study["scenes"][:16]))
        self.assertEqual(payload, render(study))
        root = ET.fromstring(payload)
        self.assertEqual(root.tag, NS+"svg")
        for el in root:
            self.assertIn(el.tag, {NS+k for k in ("title", "text", "circle", "rect", "path")})
            self.assertFalse(any(k.endswith("href") for k in el.attrib))
        labels = [el.text for el in root.findall(NS+"text")]
        self.assertEqual(labels.count("48 / 48"), 6)
        self.assertEqual(labels.count("32 / 32"), 2)
        self.assertNotIn("30", labels)

    def test_independent_marks(self):
        rows = panel()
        # A constant bias shifts all answers for one scene but both deltas stay correct.
        wrong(rows, "parent", (1,), ("diff",), ("anchor", "high", "low"))
        wrong(rows, "vision", (2,), ("high",))
        root = ET.fromstring(render(evaluate(rows)))
        self.assertEqual(len(root.findall(NS+"path")), 1+96-3)
        self.assertEqual(len(root.findall(NS+"circle")), 1+96-1)
        self.assertEqual(sum(el.get("fill") == RUST for el in root.findall(NS+"rect")), 1+64)
        labels = [el.text for el in root.findall(NS+"text")]
        self.assertEqual(labels.count("45 / 48"), 2)
        self.assertEqual(labels.count("47 / 48"), 2)

    def test_missing_answer_not_counted_as_following(self):
        rows = panel()
        rows[2]["outputs"]["vision"] = answer(None, 4)
        root = ET.fromstring(render(evaluate(rows)))
        labels = [el.text for el in root.findall(NS+"text")]
        self.assertEqual(labels.count("—"), 1)
        self.assertIn("30 / 32", labels)

    def test_misleading_chart_is_rejected(self):
        study = evaluate(panel())
        study["primary"]["overall"]["vision"]["direct"] = 1
        with self.assertRaisesRegex(ValueError, "summary"):
            render(study)
        study["scenes"][0]["moves"]["high"]["parent"]["gap_exact"] = False
        with self.assertRaisesRegex(ValueError, "movement"):
            render(study)
        study["scenes"].pop(0)
        with self.assertRaisesRegex(ValueError, "primary"):
            render(study)


if __name__ == "__main__":
    unittest.main()
