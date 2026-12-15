"""Boundary tests for ordered joint responses."""
import unittest

from joint_response import parse_joint

READS = '{"high":49,"low":42,"answer":7,"unit":"件"}'
ANSWER = '{"answer":7,"high":49,"low":42,"unit":"件"}'


class JointResponseTests(unittest.TestCase):
    def test_two_orders_and_no_arithmetic_repair(self):
        for raw, order in ((READS, "reads_first"), (ANSWER, "answer_first")):
            got = parse_joint(raw.replace(":7", ":-2"), order, "件")
            self.assertEqual(got, dict(raw_valid=True, format_valid=True, unit_correct=True,
                                       valid=True, error=None, high=49, low=42, answer=-2, unit="件"))
        with self.assertRaises(ValueError):
            parse_joint(READS, "other", "件")

    def test_envelope_and_integer_strings(self):
        for raw in ("```JSON\r\n" + READS + "\r\n```", READS.replace("49", '"049"'),
                    "```\n" + READS.replace("42", '"42"') + "\n```"):
            got = parse_joint(raw, "reads_first", "件")
            self.assertTrue(got["format_valid"] and got["valid"])
            self.assertFalse(got["raw_valid"])
            self.assertEqual((got["high"], got["low"], got["answer"]), (49, 42, 7))
        large = parse_joint(READS.replace("49", '"-' + "9" * 64 + '"'), "reads_first", "件")
        self.assertEqual(large["high"], -int("9" * 64))

    def test_wrong_unit_is_separate(self):
        got = parse_joint(READS, "reads_first", "张")
        self.assertTrue(got["raw_valid"] and got["format_valid"])
        self.assertFalse(got["valid"] or got["unit_correct"])
        self.assertEqual((got["unit"], got["error"]), ("件", "unit"))

    def test_invalid_documents_have_no_partial_fields(self):
        bad = {
            "order": [ANSWER, READS.replace("high", "temp").replace("low", "high").replace("temp", "low")],
            "schema": ["[]", READS.replace('"high":49,', ''), READS[:-1] + ',"extra":0}'],
            "json": [READS + " explanation", READS + READS, "prefix " + READS,
                     READS[:-1] + ',"high":49}', READS.replace("49", "NaN"), READS.replace("7", "Infinity")],
            "type": [READS.replace("42", v) for v in ("false", "42.0", "1e1", "null", '"４２"', '" 42"',
                                                      '"+42"', '"' + "1" * 65 + '"')]
                    + [READS.replace('"件"', "null"), READS.replace("件", r"\ud800")],
        }
        for reason, samples in bad.items():
            for raw in samples:
                with self.subTest(raw=raw):
                    self.assertEqual(parse_joint(raw, "reads_first", "件"),
                                     dict(raw_valid=False, format_valid=False, unit_correct=False,
                                          valid=False, error=reason, high=None, low=None, answer=None, unit=None))


if __name__ == "__main__":
    unittest.main()
