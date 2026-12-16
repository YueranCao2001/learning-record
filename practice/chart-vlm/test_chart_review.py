import json
import unittest

from review_chart_gaps import flags, review
from score_chart_review import measure
from score_response_v4 import DAY


def qty(n, unit="u"):
    return json.dumps(dict(answer=n, unit=unit))


class ChartReviewTests(unittest.TestCase):
    def test_representation_and_units(self):
        for bad in ("{}", 'null', '{"answer":1,"answer":2,"unit":"u"}', qty(True),
                    qty("1"), qty(1, None), qty(1, " "), qty(1.0)):
            self.assertEqual(review(bad, qty(5), qty(4)), "invalid_response")
        self.assertEqual(review(qty(1), qty(5), qty(4, "x")), "unit_conflict")
        self.assertEqual(review(qty(1), qty(4), qty(5)), "order_conflict")
        self.assertEqual(review(qty(1), qty(6), qty(4)), "value_conflict")

    def test_has_no_gold_input_and_cannot_rule_out_agreement_on_an_error(self):
        # All three predictions can agree even when the true quantities differ.
        data = [dict(case_id="a"+suffix, output=qty(n)) for suffix, n in (("", 2), ("-high", 7), ("-low", 5))]
        expected = [dict(case_id="a", needs_review=False, reason="consistent")]
        self.assertEqual(flags(data, 1), expected)
        self.assertEqual(flags([dict(r, expected=-99) for r in reversed(data)], 1), expected)
        for bad in (data[:2], data[1:], data+data, []):
            with self.assertRaises(ValueError):
                flags(bad, 1)

    def test_workload(self):
        results = measure(DAY/"response-v4", True)
        self.assertEqual([len(d["caught"]) for d in results.values()], [2, 5])
        self.assertEqual([len(d["false_alarms"]) for d in results.values()], [2, 0])
        self.assertTrue(all(not d["missed"] for d in results.values()))


if __name__ == "__main__":
    unittest.main()
