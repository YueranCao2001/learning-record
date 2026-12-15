"""Train the frozen offset arm under the old one-unit optimizer and token budget."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from build_offset import PROJECT, ROOT, build, check, check_hash, encode, load_json, sha256
from score_unit_shift import check_training
from train_numeric_context import train

PLAN = PROJECT / "offset-protocol.json"
CONTROL = ROOT / "train/unit/train-receipt.json"


def prepare_offset(inputs):
    plan = load_json(PLAN)
    for name, value in plan["files"].items():
        check_hash(PROJECT / name, value)
    check_hash(inputs, plan["inputs_sha256"])
    ref, pf, rows, meta = build(saved=load_json(inputs))
    check(meta["files"]["combined.jsonl"] == plan["training"]["manifest_sha256"]["offset"], "input hash")
    return plan, ref, pf, rows


def details():
    baseline = load_json(CONTROL)
    return dict(protocol_sha256=sha256(PLAN), control_sha256=sha256(CONTROL), arm="offset",
                mask_policy=baseline["mask_policy"], response_format=baseline["response_format"])


def audit_offset(root, replay):
    plan, _, pf, rows = prepare_offset(root / "inputs.json")
    saved = check_training(root, "offset", plan["training"], list(rows), pf, replay)
    old = load_json(CONTROL)
    for name in ("model_id", "revision", "weight_sha256", "trainer_sha256", "seed", "training_cases",
                 "steps", "optimizer", "lora", "execution", "trainable_parameters", "parameter_sha256_before",
                 "supervised_tokens", "mask_policy", "response_format"):
        check(saved[name] == old[name], "different control setting: " + name)
    check(saved["supervised_tokens"] == 2294 and all(saved[k] == v for k, v in details().items()),
          "training provenance")
    for a, b in zip(old["step_logs"], saved["step_logs"], strict=True):
        check(all(a[k] == b[k] for k in ("step", "case_id", "supervised_tokens")), "batch mismatch")
    check(saved["artifact_sha256"]["adapter_model.safetensors"] != old["artifact_sha256"]["adapter_model.safetensors"],
          "old adapter reused")
    return saved


def main(args):
    receipt = args.data / "inputs.json"
    plan, ref, pf, rows = prepare_offset(receipt)
    settings = plan["training"]
    check_hash(args.data / "combined.jsonl", settings["manifest_sha256"]["offset"])
    for key, row in rows.items():
        if row["task"] == "difference":
            check_hash(args.data / row["image_path"], row["image_sha256"])
    for name, value in pf["processor_files_sha256"].items():
        check_hash(args.model_snapshot / name, value)
    check(not (args.root / "train").exists(), "use a fresh training directory")
    target = args.root / "train/offset"
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "inputs.json").open("xb") as out:
        out.write(receipt.read_bytes())
    import train_lora
    config = SimpleNamespace(model_snapshot=args.model_snapshot, manifest=args.data / "combined.jsonl",
                             output=target, steps=settings["steps"], seed=settings["seed"],
                             lr=settings["lr"], arm="space")
    train(train_lora, config, ref, pf, rows)
    path = target / "train-receipt.json"
    run = load_json(path)
    run.update(details())
    path.write_bytes(encode(run))
    saved = audit_offset(args.root, False)
    print("Matched initialization, examples, masks, order and token count:", saved["supervised_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("model-snapshot", "data", "root"):
        parser.add_argument("--" + flag, type=Path, required=True)
    main(parser.parse_args())
