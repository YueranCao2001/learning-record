"""CPU-only checks on synthetic prompts and the v9 no-image inference boundary."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from run_text_v9 import read_cases, read_prompts, verify_tensors, write_predictions


class FakeBatch(dict):
    def to(self, device):
        self.input_ids = self["input_ids"]
        return self


class TextTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rows = [
            dict(case_id=f"hidden-id-{i}-{condition}", series_id=f"s{i}", condition=condition,
                 expected=372, unit="件", question=f"问题 {i} {j}")
            for i in range(24) for j, condition in enumerate(("given_text", "arithmetic"))
        ]

    def prompts(self, rows):
        path = self.root / "text.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return read_prompts(path)

    def test_malformed_panel(self):
        for change in (dict(condition="arithmetic"), dict(expected=373), dict(unit="人"),
                       dict(image_path="other.png"), dict(question="<|image_pad|>"),
                       dict(case_id=self.rows[1]["case_id"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.prompts([self.rows[0] | change, *self.rows[1:]])
        with self.assertRaises(ValueError):
            self.prompts(self.rows[:-1])

    def test_only_question_reaches_processor(self):
        processor, model, config = MagicMock(), MagicMock(), object()
        processor.apply_chat_template.return_value = "prompt"
        processor.return_value = FakeBatch(input_ids=SimpleNamespace(shape=(1, 7)), attention_mask=1)
        processor.tokenizer.eos_token_id = 10
        processor.tokenizer.decode.return_value = "原始输出"
        model.generate.return_value.__getitem__.return_value.tolist.return_value = [9, 10]
        path = self.root / "predictions.jsonl"
        with redirect_stdout(StringIO()):
            write_predictions(path, model, processor, config, self.prompts(self.rows), "system")
        outputs = read_cases(path)
        self.assertEqual(list(outputs), [row["case_id"] for row in self.rows])
        for call, source in zip(processor.apply_chat_template.call_args_list, self.rows, strict=True):
            self.assertEqual(call.args, ([
                {"role": "system", "content": [{"type": "text", "text": "system"}]},
                {"role": "user", "content": [{"type": "text", "text": source["question"]}]},
            ],))
            self.assertEqual(outputs[source["case_id"]], dict(
                case_id=source["case_id"], input_tokens=7, generated_tokens=2,
                ends_with_eos=True, output="原始输出"))
        processor.assert_called_with(text=["prompt"], return_tensors="pt")
        model.generate.assert_called_with(**processor.return_value, generation_config=config, use_model_defaults=False)
        processor.return_value["pixel_values"] = 1
        model.generate.reset_mock()
        with self.assertRaisesRegex(ValueError, "unexpected visual inputs"):
            write_predictions(self.root / "invalid.jsonl", model, processor, config, {"key": "q"}, "system")
        model.generate.assert_not_called()

    def test_all_adapter_names_dtypes_and_values(self):
        expected = {str(i): SimpleNamespace(dtype="float", value=i) for i in range(224)}
        actual = {k: SimpleNamespace(dtype="float", cpu=lambda v=v: v) for k, v in expected.items()}

        def equal(a, b):
            return a.value == b.value

        self.assertEqual(verify_tensors(actual, expected, equal), 224)
        for changed in ({"223": SimpleNamespace(dtype="other", cpu=actual["223"].cpu)},
                        {"223": actual["0"]}, {"extra": actual["0"]}):
            with self.subTest(keys=list(changed)), self.assertRaises(ValueError):
                verify_tensors(actual | changed, expected, equal)


if __name__ == "__main__":
    unittest.main()
