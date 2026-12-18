"""Invariants for descriptive history comparisons."""
import unittest

from history_paired_v34 import transitions


def case(k, ok):
    return dict(case_id=k, expected=2, expected_unit="u", base={},
                candidate=dict(formatted=dict(status="correct" if ok else "wrong_numeric")))


class TestTransitions(unittest.TestCase):
    def setUp(self):
        self.old = [case("a", True), case("b", False), case("c", True)]
        self.new = [case("a", False), case("b", True), case("c", True)]
        self.a = {k:dict(input_tokens=20, output=v) for k,v in zip("abc", ("2","4","2"))}
        self.b = {k:dict(input_tokens=20, output=v) for k,v in zip("abc", ("1","2","2"))}

    def compare(self):
        return transitions(self.old, self.new, self.a, self.b)

    def test_churn_with_zero_net_gain(self):
        out = self.compare()
        self.assertEqual((out["gained"], out["lost"], out["unchanged_text"]), (["b"], ["a"], 1))

    def test_format_only(self):
        self.b["c"]["output"] = " 2 "
        out = self.compare()
        self.assertEqual((out["gained"], out["lost"], out["unchanged_text"]), (["b"], ["a"], 0))

    def test_changed_prompt_or_reference(self):
        self.b["b"]["input_tokens"] = 21
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.compare()
        self.b["b"]["input_tokens"] = 20
        self.new[0]["expected"] = 10
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.compare()

    def test_same_reply_cannot_be_rescored(self):
        self.b["a"]["output"] = "2"
        with self.assertRaisesRegex(ValueError, "scored"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
