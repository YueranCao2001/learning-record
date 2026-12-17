"""Boundary and assignment tests for the next training pool audit."""
import unittest

from count_upper_v26 import balanced_capacity, shared_context


class CapacityTests(unittest.TestCase):
    def test_augment_reassigns_previous_match(self):
        self.assertEqual(balanced_capacity({"a": {1, 2}, "b": {1}}), 1)
        self.assertEqual(balanced_capacity({"a": {1, 2, 3, 4}, "b": {1, 3}}), 2)

    def test_never_count_one_value_twice(self):
        self.assertEqual(balanced_capacity({"a": {1}, "b": {1}}), 0)
        self.assertEqual(balanced_capacity({"a": set(), "b": {1}}), 0)
        with self.assertRaises(ValueError):
            balanced_capacity({})

    def test_background_must_work_for_both_targets(self):
        # Only 4, 7, 10 and 13 fit below 16. No values fit above 20.
        self.assertTrue(shared_context(24, 16, 20, set(), set()))
        for pair in ((16, 4), (20, 7), (13, 10)):
            self.assertFalse(shared_context(24, 16, 20, {pair}, set()))
        for target in (16, 20):
            self.assertFalse(shared_context(24, 16, 20, set(), {(4, 7, 10, 13, target)}))


if __name__ == "__main__":
    unittest.main()
