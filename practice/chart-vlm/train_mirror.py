"""Check the paired model inputs before running the unchanged small-fit optimizer."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

from build_mirror import PLAN, PREVIOUS, frozen, other
from build_offset import check, check_hash, encode, load_json, sha256


def digest(batch):
    h = hashlib.sha256()
    for name in ("input_ids", "attention_mask", "labels", "image_grid_thw"):
        tensor = batch[name]
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def preflight(snapshot, root):
    import torch
    from train_lora import AutoProcessor, make_batch
    from train_numeric_context import numeric_batch

    plan, _, cases, fit, _, pf = frozen()
    for name, expected in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, expected)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    checked = {}
    for k in fit:
        left = other(k)
        inputs = []
        for key in (left, k):
            row = cases[key]
            image = root / "data" / row["image_path"]
            check_hash(image, row["image_sha256"])
            batch, count = numeric_batch(make_batch, processor, row, image, "space", pf)
            inputs.append((batch, count))
        (a, m), (b, n) = inputs
        check(m == n and digest(a) == digest(b) and
              a["pixel_values"].shape == b["pixel_values"].shape and
              not torch.equal(a["pixel_values"], b["pixel_values"]), "paired inputs mismatch: " + k)
        checked[left] = dict(B=k, shared_sha256=digest(a), supervised=n,
                             changed_patches=int((a["pixel_values"] != b["pixel_values"]).any(dim=1).sum()))
    check({k: v["B"] for k, v in checked.items()} == plan["mapping"], "wrong pairs")
    with (root / "preflight.json").open("xb") as file:
        file.write(encode(checked))
    print("All 32 paired inputs have identical text, masks and grids, and distinct pixels.", flush=True)


def run(snapshot, root):
    import train_small_fit as trainer

    preflight(snapshot, root)
    # The base trainer is pinned in the earlier receipt. Supply the matched B
    # manifest only within this call. Keep both the source and swap protocol hashes.
    with patch.object(trainer, "frozen", new=frozen):
        trainer.train(snapshot, root / "data", root / "train")
    path = root / "train/train-receipt.json"
    run = load_json(path)
    previous = load_json(PREVIOUS / "train/train-receipt.json")
    check(run["parameter_sha256_before"] == previous["parameter_sha256_before"], "initial weights")
    for a, b in zip(previous["step_logs"], run["step_logs"], strict=True):
        check(a["step"] == b["step"] and other(a["case_id"]) == b["case_id"] and
              a["supervised_tokens"] == b["supervised_tokens"], "unmatched step")
    run.update(mirror_protocol_sha256=sha256(PLAN), wrapper_sha256=sha256(Path(__file__)),
               pixels_sha256=sha256(root / "pixels.json"), preflight_sha256=sha256(root / "preflight.json"))
    path.write_bytes(encode(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.model_snapshot.resolve(), args.root)
