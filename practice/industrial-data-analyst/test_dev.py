"""用手算清单和边界样本核对开发集，测试不依赖模型及独立验收集。"""

import json
import unittest
from collections import Counter

from build_dev import DATA, build, occupied


class DevelopmentTests(unittest.TestCase):
    def test_export_matches_reference(self):
        items = json.loads((DATA / "dev.json").read_text(encoding="utf8"))
        self.assertEqual(items, build())
        self.assertEqual(Counter(i["kind"] for i in items), {"query": 16, "clarify": 4, "refuse": 4})
        self.assertEqual(len({i["question"] for i in items}), len(items))
        for item in items:
            for row in item.get("rows", []):
                self.assertEqual(len(row), len(item["columns"]))

    def test_boundary_minutes(self):
        events = [{"start_min": left, "end_min": right}
                  for left, right in [(2, 10), (7, 11), (11, 14), (17, None), (20, 30)]]
        self.assertEqual([r["minutes"] for r in occupied(events, 10, 20)], [1, 3, 3])

    def test_manual_ledger(self):
        # 各线逐次周内分钟数，剔除未相交的三条，跨界 A 首尾两次分别裁为 50 和 40。
        ledger = {
            "A": [50, 20, 45, 125, 25, 70, 50, 40],
            "B": [15, 45, 10, 25, 35, 35, 20, 65, 20, 60],
            "C": [25, 100, 30, 115, 40, 15, 70],
            "D": [75, 30, 30, 45, 35, 50, 60],
        }
        expected = {
            "D01": [[8 + 10 + 7 + 7]],
            "D02": [[4]],
            "D03": [["C"]],
            "D04": [[3 + 2 + 2 + 1]],
            "D05": [[10, sum(ledger["B"])]],
            "D06": [[sum(ledger["A"] + ledger["C"])]],
            "D07": [[k, max(v)] for k, v in ledger.items()],
            "D08": [["机械故障", 225 + 100 + 170 + 60], ["等待物料", 115 + 130 + 115 + 65],
                    ["换型调整", 25 + 55 + 65 + 95], ["点检", 20 + 45 + 45 + 30], ["电气故障", 40 + 75]],
            "D09": [["B", 10], ["A", 8]],
            "D10": [["A", 2], ["B", 2], ["C", 3], ["D", 2]],
            "D11": [["A"], ["B"], ["C"], ["D"]],
            "D12": [[1]],
            "D13": [[50 + 20 + 15 + 45 + 25 + 75]],
            "D14": [[0, 0]],
            "D15": [["A", 40], ["C", 60], ["D", 60]],
            "D16": [],
        }
        self.assertEqual({i["id"]: i["rows"] for i in build() if i["kind"] == "query"}, expected)


if __name__ == "__main__":
    unittest.main()
