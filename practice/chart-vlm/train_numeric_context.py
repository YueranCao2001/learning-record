"""Two matched numeric-context arms using train_lora.main unchanged.

The ordinary receipt still identifies train_lora.py in trainer_sha256. Additional
top-level fields identify this wrapper, the reference run, response and loss mask.
supervised_tokens always counts non-ignored labels, including EOS only for space.
"""

import argparse
import json
import sys
from pathlib import Path

from compare_release import load_json, sha256
from run_development_v3 import check_hash, checked_json
from run_point_training import ARCHIVE, PLAN, PROJECT, frozen
from score_point_training import PLAN_SHA256, training_manifest
from select_difference_v3 import check


REFERENCE = ARCHIVE / "train/distractor/train-receipt.json"
REFERENCE_SHA256 = "6ce648503b0d3255c47d46f20dca73df75ec1b87c1e4a83494a0dac43fdd23bf"
MASKS = {"space": "full_assistant_including_eos", "digits": "answer_digits_only"}
HEAD = '{"answer":'
IGNORE = -100


def reference_data():
    check_hash(PLAN, PLAN_SHA256)
    cfg, pf, _ = frozen()
    ref = checked_json(REFERENCE, REFERENCE_SHA256)
    check_hash(PROJECT / "train_lora.py", ref["trainer_sha256"])
    check(ref["parameter_sha256_before"] == cfg["initial_sha256"], "initialization mismatch")
    check(ref["manifest_sha256"] == cfg["manifest_sha256"]["distractor"], "manifest mismatch")
    rows = training_manifest("distractor", cfg)
    cases = {r["case_id"]: r for r in rows}
    check(len(cases) == len(ref["step_logs"]) == 192 and
          set(cases) == {step["case_id"] for step in ref["step_logs"]}, "reference coverage")
    return ref, pf, cases


def numeric_sequence(tokenizer, case, ids, labels, count, arm):
    """Audit a compact chat, then insert exactly one token in its assistant body."""
    key = case["case_id"]
    value = case["expected"]
    check(arm in MASKS and type(value) is int and value >= 0, f"{key}: invalid arm or answer")
    compact = json.dumps({"answer": value, "unit": case["unit"]}, ensure_ascii=False, separators=(",", ":"))
    spaced = compact.replace(HEAD, HEAD + " ", 1)
    check(spaced.startswith(HEAD + " " + str(value) + ',"unit":'), f"{key}: response format")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def decode(tokens):
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    eos = tokenizer.eos_token_id
    old = encode(compact) + [eos]
    new = encode(spaced) + [eos]
    head = encode(HEAD)
    space = encode(" ")
    check(space == [220] and old[:len(head)] == head and
          new == head + space + old[len(head):], f"{key}: space changed tokenization")
    check(new.count(eos) == 1 and decode(new[:-1]) == spaced, f"{key}: response round trip")
    digit_start = len(head) + 1
    for i, digit in enumerate(str(value), digit_start):
        check(encode(digit) == [new[i]] and decode([new[i]]) == digit, f"{key}: digit token")

    start = next((i for i, x in enumerate(labels) if x != IGNORE), -1)
    check(start > 0 and count == len(old) and ids[start:] == old + encode("\n") and
          labels == [IGNORE] * start + old + [IGNORE] * len(encode("\n")), f"{key}: compact mask")
    pos = start + len(head)
    updated = ids[:pos] + space + ids[pos:]
    check(updated == ids[:start] + new + encode("\n"), f"{key}: chat boundary")
    lo, hi = start, start + len(new)
    if arm == "digits":
        lo = start + digit_start
        hi = lo + len(str(value))
        check(decode(updated[lo:hi]) == str(value), f"{key}: digit span")
    mask = [IGNORE] * len(updated)
    mask[lo:hi] = updated[lo:hi]
    return updated, mask, hi - lo


def numeric_batch(compact_batch, processor, case, image_path, arm, pf):
    """Retain the pinned processor's verified image tensors and exact prompt IDs."""
    batch, count = compact_batch(processor, case, image_path)
    key = case["case_id"]
    check(set(batch) == {"input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw"},
          f"{key}: unexpected processor fields")
    original = batch["input_ids"][0].tolist()
    check(len(original) == pf["input_tokens_by_case"][key] and
          count == pf["supervised_tokens_by_case"][key], f"{key}: compact length")
    check(batch["attention_mask"].tolist() == [[1] * len(original)], f"{key}: unexpected padding")
    updated, labels, n = numeric_sequence(processor.tokenizer, case, original,
                                          batch["labels"][0].tolist(), count, arm)
    for name, seq in (("input_ids", updated), ("attention_mask", [1] * len(updated)), ("labels", labels)):
        batch[name] = batch[name].new_tensor([seq])
    check(batch["labels"][batch["labels"] != IGNORE].tolist() ==
          [x for x in labels if x != IGNORE] and sum(x != IGNORE for x in labels) == n, f"{key}: labels")
    return batch, n


def metadata(arm, ref, cases):
    return {
        "arm": arm, "wrapper_sha256": sha256(Path(__file__)),
        "reference_receipt_sha256": REFERENCE_SHA256,
        "response_format": '{"answer": <integer>,"unit":"<unit>"}',
        "mask_policy": MASKS[arm],
        "response_tokens_including_eos": ref["supervised_tokens"] + len(cases),
        "digit_tokens": sum(len(str(r["expected"])) for r in cases.values()),
    }


def audit_receipt(run, arm, ref, cases):
    for name in ("model_id", "revision", "weight_sha256", "trainer_sha256", "manifest_sha256",
                 "seed", "training_cases", "steps", "optimizer", "lora", "execution",
                 "trainable_parameters", "parameter_sha256_before"):
        check(run[name] == ref[name], f"{arm}: changed {name}")
    for name, value in metadata(arm, ref, cases).items():
        check(run[name] == value, f"{arm}: wrong {name}")
    total = 0
    for now, before in zip(run["step_logs"], ref["step_logs"], strict=True):
        key = before["case_id"]
        check(now["step"] == before["step"] and now["case_id"] == key, f"{arm}: step order")
        n = before["supervised_tokens"] + 1 if arm == "space" else len(str(cases[key]["expected"]))
        check(now["supervised_tokens"] == n, f"{arm}: supervision for {key}")
        total += n
    check(run["supervised_tokens"] == total, f"{arm}: total supervision")


def train(trainer, args, ref, pf, cases):
    original_batch, digest, argv = trainer.make_batch, trainer.parameter_digest, sys.argv
    seen = 0
    initialized = False

    def verify_initial(params):
        nonlocal initialized
        value = digest(params)
        check(value == ref["parameter_sha256_before"], "aborting before step one: unexpected initialization")
        initialized = True
        trainer.parameter_digest = digest
        return value

    def make_batch(processor, case, image_path):
        nonlocal seen
        check(initialized and seen < len(ref["step_logs"]), "unexpected training step")
        step = ref["step_logs"][seen]
        check(step["step"] == seen + 1 and case == cases[step["case_id"]], f"case drift at step {seen + 1}")
        batch, n = numeric_batch(original_batch, processor, case, image_path, args.arm, pf)
        seen += 1
        return batch, n

    try:
        trainer.parameter_digest, trainer.make_batch = verify_initial, make_batch
        sys.argv = [trainer.__file__, "--model-snapshot", str(args.model_snapshot),
                    "--manifest", str(args.manifest), "--output", str(args.output),
                    "--steps", str(args.steps), "--lr", str(args.lr), "--seed", str(args.seed)]
        trainer.main()
        check(seen == ref["steps"], "incomplete training")
    finally:
        trainer.make_batch, trainer.parameter_digest, sys.argv = original_batch, digest, argv


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", required=True, choices=MASKS)
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int, choices=[192])
    parser.add_argument("--lr", required=True, type=float, choices=[5e-7])
    parser.add_argument("--seed", required=True, type=int, choices=[608])
    args = parser.parse_args()
    ref, pf, cases = reference_data()
    check(not args.output.exists(), "use a new output directory")
    check(args.manifest.name == "distractor.jsonl", "expected distractor.jsonl")
    check_hash(args.manifest, ref["manifest_sha256"])
    for name, digest in pf["processor_files_sha256"].items():
        check_hash(args.model_snapshot / name, digest)
    extra = metadata(args.arm, ref, cases)
    import train_lora

    # The pinned trainer checks revision, weights and image hashes before loading the model.
    train(train_lora, args, ref, pf, cases)
    path = args.output / "train-receipt.json"
    run = load_json(path)
    run.update(extra)
    audit_receipt(run, args.arm, ref, cases)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
