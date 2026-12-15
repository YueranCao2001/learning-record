"""Run offline with python -B -m unittest -v test_numeric_context."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import train_numeric_context as t


class Tokenizer:
    eos_token_id = 1

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("unexpected special tokens")
        return [220 if c == " " else ord(c) for c in text]

    def decode(self, ids, *, clean_up_tokenization_spaces):
        if clean_up_tokenization_spaces:
            raise AssertionError("whitespace must be preserved")
        return "".join(" " if i == 220 else chr(i) for i in ids)


def compact(case):
    text = json.dumps({"answer": case["expected"], "unit": case["unit"]},
                      ensure_ascii=False, separators=(",", ":"))
    target = Tokenizer().encode(text, add_special_tokens=False) + [1]
    return [1, 2, 3] + target + [10], [-100] * 3 + target + [-100], len(target)


class TestNumericContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.pf, cls.cases = t.reference_data()

    def test_arms_have_identical_context_and_exact_masks(self):
        tokenizer = Tokenizer()
        for value in (0, 4, 21, 109):
            case = {"case_id": "digits", "expected": value, "unit": "每100件"}
            ids, labels, n = compact(case)
            full, all_labels, count = t.numeric_sequence(tokenizer, case, ids, labels, n, "space")
            same, numeric, digits = t.numeric_sequence(tokenizer, case, ids, labels, n, "digits")
            self.assertEqual(full, same)
            self.assertEqual(full[:3], ids[:3])
            self.assertEqual(count, n + 1)
            self.assertEqual(all_labels, [-100] * 3 + full[3:-1] + [-100])
            self.assertEqual(full[-2:], [1, 10])
            body = tokenizer.decode(full[3:-2], clean_up_tokenization_spaces=False)
            self.assertEqual(body, '{"answer": ' + str(value) + ',"unit":"每100件"}')
            self.assertEqual(digits, len(str(value)))
            lo = 3 + len(t.HEAD) + 1
            self.assertEqual(numeric, [-100] * lo + list(map(ord, str(value))) +
                             [-100] * (len(full) - lo - digits))

    def test_rejects_old_mask_or_ids_drift(self):
        case = {"case_id": "drift", "expected": 109, "unit": "件"}
        for source, pos in ((0, -2), (1, 0), (1, -1), (1, -2)):
            data = compact(case)
            data[source][pos] = 99
            with self.assertRaisesRegex(ValueError, "compact mask"):
                t.numeric_sequence(Tokenizer(), case, *data, "digits")

    def test_rejects_unsupported_tokenizer_or_non_integer(self):
        class SplitDigit(Tokenizer):
            def encode(self, text, **kwargs):
                return [8, 9] if text == "0" else super().encode(text, **kwargs)

        case = {"case_id": "split", "expected": 109, "unit": "件"}
        with self.assertRaisesRegex(ValueError, "digit token"):
            t.numeric_sequence(SplitDigit(), case, *compact(case), "digits")
        for answer in (-1, True, 2.0, "3"):
            with self.assertRaisesRegex(ValueError, "invalid arm or answer"):
                t.numeric_sequence(Tokenizer(), dict(case, expected=answer), *compact(case), "digits")

    def test_reference_counts_and_replay(self):
        for arm, total in (("space", 2310), ("digits", 390)):
            extra = t.metadata(arm, self.ref, self.cases)
            steps = []
            for row in self.ref["step_logs"]:
                n = (row["supervised_tokens"] + 1 if arm == "space"
                     else len(str(self.cases[row["case_id"]]["expected"])))
                steps.append(dict(row, supervised_tokens=n))
            run = dict(self.ref, **extra, step_logs=steps, supervised_tokens=total)
            t.audit_receipt(run, arm, self.ref, self.cases)
            with self.assertRaisesRegex(ValueError, "wrong wrapper_sha256"):
                t.audit_receipt(dict(run, wrapper_sha256="changed"), arm, self.ref, self.cases)
            steps[0]["supervised_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "supervision for"):
                t.audit_receipt(run, arm, self.ref, self.cases)
            steps.reverse()
            with self.assertRaisesRegex(ValueError, "step order"):
                t.audit_receipt(run, arm, self.ref, self.cases)

    def test_guard_precedes_batch_and_restores_hooks(self):
        args = SimpleNamespace(arm="space", model_snapshot="offline", manifest="distractor.jsonl",
                               output="unused", steps=192, lr=5e-7, seed=608)
        initial = self.ref["parameter_sha256_before"]
        wrong = self.cases[self.ref["step_logs"][1]["case_id"]]
        original_argv = sys.argv

        def digest(value):
            return value

        def original(*args):
            self.fail("compact batch must not run on failed guards")

        trainer = SimpleNamespace(__file__="train_lora.py", parameter_digest=digest, make_batch=original)
        for value, error in ((None, "unexpected training step"), ("wrong", "unexpected initialization"),
                             (initial, "case drift at step 1")):
            def fail_early():
                if value is not None:
                    trainer.parameter_digest(value)
                trainer.make_batch(None, wrong, None)

            trainer.main = fail_early
            with self.assertRaisesRegex(ValueError, error):
                t.train(trainer, args, self.ref, self.pf, self.cases)
            self.assertIs(trainer.parameter_digest, digest)
            self.assertIs(trainer.make_batch, original)
            self.assertIs(sys.argv, original_argv)

        def complete():
            self.assertNotIn("--arm", sys.argv)
            self.assertEqual(trainer.parameter_digest(initial), initial)
            for row in self.ref["step_logs"]:
                trainer.make_batch(None, self.cases[row["case_id"]], None)
            self.assertEqual(trainer.parameter_digest("trained"), "trained")

        trainer.main = complete
        with patch.object(t, "numeric_batch", return_value=(None, 1)) as batch:
            t.train(trainer, args, self.ref, self.pf, self.cases)
            self.assertEqual(batch.call_count, 192)
        self.assertIs(trainer.parameter_digest, digest)
        self.assertIs(trainer.make_batch, original)
        self.assertIs(sys.argv, original_argv)


if __name__ == "__main__":
    unittest.main()
