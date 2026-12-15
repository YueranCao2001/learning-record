"""Fixed operand prompts derived only from the original point-development charts."""

from prefix_metrics import evaluate
from run_prefix_dev import (MODELS, PROJECT, check, check_hash, load_json, read_cases,
                            references)


BASELINE = PROJECT / "results/2026-12-15/ticks"
SUMMARY_HASH = "8c79e252c11d98e865cebed1d5e19058227f63ddf9760e90b56f4b4104cf19d6"
PROTOCOL = PROJECT / "operand-protocol.json"
NEW_MODES = ("names", "given", "self_read")
MODES = ("original",) + NEW_MODES


def question(labels, unit, original, values=None):
    """Known values and model readings always use exactly the same wording."""
    check(len(labels) == 2 and (values is None or len(values) == 2), "two operands required")
    def term(i):
        name = "『" + labels[i] + "』"
        return name if values is None else f"{name}（{values[i]}{unit}）"
    return f"本题涉及{term(0)}和{term(1)}。\n{original}"


def operands_from_predictions(rows, k, unit):
    # Never use whether a read matched the ground truth when deciding to include it.
    pair = [rows[k + suffix] for suffix in ("-high", "-low")]
    if any(type(r["answer"]) is not int or r["unit"] != unit or r["strict"].startswith("invalid_")
           for r in pair):
        return None
    return [r["answer"] for r in pair]


def inputs():
    cases, probes, weights = references()
    summary = BASELINE / "scores/summary.json"
    check_hash(summary, SUMMARY_HASH)
    ref = load_json(summary)
    original, reads = {}, {}
    for model in MODELS:
        folder = BASELINE / "run" / model / "original"
        receipt = folder / "run-receipt.json"
        check_hash(receipt, ref["runs"][model]["original"]["receipt_sha256"])
        data = load_json(receipt)
        check(data["model"] == model and data["mode"] == "original"
              and data["adapter_sha256"] == weights.get(model), "different source model")
        check_hash(folder / "predictions.jsonl", data["predictions_sha256"])
        original[model] = read_cases(folder / "predictions.jsonl")
        reads[model] = evaluate(folder, cases, probes)[0]
    prompts = {}
    for k, r in cases.items():
        labels = r["operand_labels"]
        check([r["values"][r["labels"].index(label)] for label in labels] == r["operands"],
              "wrong chart binding")
        check([probes[k + suffix]["read_label"] for suffix in ("-high", "-low")] == labels,
              "wrong probe binding")
        args = labels, r["unit"], r["question"]
        from_reads = {m: operands_from_predictions(reads[m], k, r["unit"]) for m in MODELS}
        prompts[k] = dict(case_id=k, original=r["question"], names=question(*args),
                          given=question(*args, r["operands"]), readings=from_reads,
                          self_read={m: question(*args, values) if values is not None else None
                                     for m, values in from_reads.items()})
    return cases, weights, original, prompts


def requested(prompts, model, mode, repeat=False):
    check(model in MODELS and mode in MODES, "unknown treatment")
    keys = list(prompts)
    if repeat:
        sample = load_json(PROTOCOL)["sample"]
        check(len(set(sample)) == 8 and set(sample) <= set(keys)
              and len({k.rsplit("-", 1)[0] for k in sample}) == 8, "bad repeat sample")
        keys = [k for k in reversed(keys) if k in sample]
    result = {}
    for k in keys:
        q = prompts[k][mode]
        if mode == "self_read":
            q = q[model]
        if q is not None:
            result[k] = q
    return result


def verify_protocol(manifest):
    spec = load_json(PROTOCOL)
    check(spec["modes"] == list(MODES) and spec["models"] == list(MODELS), "unexpected setup")
    check_hash(manifest, spec["manifest_sha256"])
    for path, expected in spec["sources_sha256"].items():
        check_hash(PROJECT / path, expected)
    result = inputs()
    parents = read_cases(manifest)
    check(list(parents.items()) == list(result[3].items()), "changed prompts")
    return result
