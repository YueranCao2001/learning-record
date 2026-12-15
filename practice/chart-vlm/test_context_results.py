"""Replay the matched context controls with the standard library and archived text only."""

import hashlib
import json
from pathlib import Path
from shutil import copytree
import struct
from tempfile import TemporaryDirectory
import unittest

from run_context_dev import MODELS, PREVIOUS, PROTOCOL, TREATMENTS, frozen, load_json, read_cases, sha256
from score_context_dev import report, validated


ARCHIVE = PREVIOUS.parent / "context"


class ContextResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.groups, cls.weights, cls.meta = frozen(ARCHIVE / "images.json")
        cls.original = read_cases(PREVIOUS / "run/base/given/predictions.jsonl")

    def test_replay_and_error_turnover(self):
        content = report(ARCHIVE)
        self.assertEqual(content, (ARCHIVE / "summary.json").read_bytes())
        summary = json.loads(content)
        self.assertEqual(summary["inputs_sha256"], sha256(ARCHIVE / "inputs.json"))
        results = summary["models"]
        self.assertEqual(tuple(results), tuple(MODELS))
        for model, result in results.items():
            with self.subTest(model=model):
                counts = result["counts"]
                self.assertEqual([r["ids"] for r in result["rows"]], [ids for ids, _ in self.groups.values()])
                self.assertEqual(result["repeat_matches"], {"blank": 4, "axes": 4})
                for mode, count in counts.items():
                    missed = [r["ids"][0] for r in result["rows"] if r["statuses"][mode] != "correct"]
                    self.assertEqual(missed, count["missed_prompt_ids"])
                    self.assertEqual(count["total"], 16)
                    self.assertEqual(count["correct"], 16 - len(missed))
                self.assertEqual(counts["text"]["correct"], 16)
                self.assertEqual(counts["blank"]["correct"], 16)
                self.assertEqual(counts["axes"]["missed_prompt_ids"], ["point-dev-05-00", "point-dev-07-00"])
                self.assertEqual(counts["original_0"]["missed_prompt_ids"],
                                 ["point-dev-01-10"] + (["point-dev-03-00"] if model == "base" else []))
                self.assertEqual(counts["original_1"]["missed_prompt_ids"], ["point-dev-01-10"])

    def test_processor_manifest(self):
        audit = load_json(ARCHIVE / "inputs.json")
        self.assertEqual(audit["source_sha256"], sha256(PROTOCOL.parent / "verify_context_tokens.py"))
        self.assertEqual(list(audit["rows"]), list(self.groups))
        pixels_by_png, prompts = {}, set()
        for k, (ids, _) in self.groups.items():
            row = audit["rows"][k]
            for key in ids:
                self.assertEqual(row["tokens"], self.original[key]["input_tokens"])
                self.assertEqual(row["grid"], self.original[key]["image_grid_thw"])
            shared = row["shared_inputs"]
            self.assertEqual(set(shared), {"input_ids", "attention_mask", "image_grid_thw"})
            prompts.add(shared["input_ids"])
            # The archived processor used int64 tensors, batch size one, without padding.
            for field, raw in (("attention_mask", struct.pack("<q", 1) * row["tokens"]),
                               ("image_grid_thw", struct.pack("<3q", *row["grid"]))):
                self.assertEqual(shared[field], hashlib.sha256(raw).hexdigest())
            pngs = {key: self.cases[key]["image_sha256"] for key in ids}
            pngs.update(self.meta["scenes"][self.cases[k]["scene_id"]])
            self.assertEqual(set(row["pixels"]), {*ids, *TREATMENTS})
            for key, digest in row["pixels"].items():
                self.assertEqual(digest, pixels_by_png.setdefault(pngs[key], digest))
            for digest in (*shared.values(), *row["pixels"].values()):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(len(prompts), 16)
        self.assertEqual(len(pixels_by_png), 32 + 8 + 1)
        self.assertEqual(len(set(pixels_by_png.values())), len(pixels_by_png))

    def test_reject_replaced_pixel_fingerprint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images.json").write_bytes((ARCHIVE / "images.json").read_bytes())
            audit = load_json(ARCHIVE / "inputs.json")
            pixels = audit["rows"]["point-dev-01-00"]["pixels"]
            pixels["axes"], pixels["blank"] = pixels["blank"], pixels["axes"]
            (root / "inputs.json").write_bytes((json.dumps(audit, indent=2) + "\n").encode())
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*inputs.json"):
                report(root)

    def test_reject_different_answer_on_fresh_load(self):
        with TemporaryDirectory() as tmp:
            root = copytree(ARCHIVE, Path(tmp) / "archive")
            folder = root / "recheck/base/axes"
            path = folder / "predictions.jsonl"
            rows = list(read_cases(path).values())
            rows[0]["output"] = rows[0]["output"].replace("38", "39")
            path.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
            receipt = load_json(folder / "run-receipt.json")
            receipt["predictions_sha256"] = sha256(path)
            (folder / "run-receipt.json").write_bytes(json.dumps(receipt).encode())
            with self.assertRaisesRegex(ValueError, "different fresh-load response"):
                report(root)

    def test_reject_rehashed_corrupt_recheck(self):
        subdir = Path("recheck/base/axes")
        original = read_cases(ARCHIVE / subdir / "predictions.jsonl")
        self.assertEqual(list(original), list(reversed(load_json(PROTOCOL)["repeat"])))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / subdir
            folder.mkdir(parents=True)
            receipt = load_json(ARCHIVE / subdir / "run-receipt.json")
            for change, message in (({"input_tokens": 1}, "changed token budget"),
                                    ({"image_grid_thw": [1, 50, 32]}, "changed token budget"),
                                    ({"ends_with_eos": False}, "unexpected continuation"),
                                    ({}, "wrong control order")):
                with self.subTest(change=change):
                    rows = list(original.values())
                    if change:
                        rows[0] = {**rows[0], **change}
                    else:
                        rows.reverse()
                    path = folder / "predictions.jsonl"
                    path.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
                    receipt["predictions_sha256"] = sha256(path)
                    (folder / "run-receipt.json").write_bytes(json.dumps(receipt).encode())
                    with self.assertRaisesRegex(ValueError, message):
                        validated(Path(tmp), "base", "axes", self.groups, self.original, self.weights, True)


if __name__ == "__main__":
    unittest.main()
