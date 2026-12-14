"""Compare short-gap LoRAs to matched adapters on two disjoint development panels."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from compare_release import load_json, sha256
from run_development_v3 import checked_json, check_hash
from score_dev import read_cases
from score_difference_v2 import check_probes, group_cases, score_run, verify_inputs
from select_difference_v3 import changes, check, check_training, rank_candidates
from select_lr_study import evidence, paired_rows, prediction_signature


PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results/2026-12-14"
V3 = RESULTS / "v3"
LR = RESULTS / "v3-lr"
ARCHIVE = RESULTS / "v3-gap"
PLAN_SHA256 = "65c2c90607adfff6aee5960ea63088453aae0a94e77f05b5439f2c309a486165"


def inputs():
    plan = checked_json(PROJECT / "short-gap-protocol.json", PLAN_SHA256)
    for name, digest in plan["sources_sha256"].items():
        check_hash(PROJECT / name, digest)
    ref = checked_json(LR / "scores/dev/selection.json", plan["reference_selection_sha256"])
    preflight = checked_json(ARCHIVE / "preflight.json", plan["preflight_sha256"])
    receipt = checked_json(ARCHIVE / "data/data-receipt.json", plan["data_receipt_sha256"])
    cfg = {**plan["training"], "manifest_sha256": {}}
    ids = {}
    for stem, aux in (("control", "control-aux"), ("operands", "operands-aux"), ("combined", "probes")):
        split = "fresh" if stem == "combined" else "train"
        hashes = receipt["splits"][split]["files_sha256"]
        main, extra = (ARCHIVE / "data" / split / f"{name}.jsonl" for name in ("manifest", aux))
        for path in (main, extra):
            check_hash(path, hashes[path.name])
        digest = hashlib.sha256(main.read_bytes() + extra.read_bytes()).hexdigest()
        check(digest == hashes[f"{stem}.jsonl"], f"changed combined input: {stem}")
        if split == "train":
            ids[stem] = [*read_cases(main), *read_cases(extra)]
            cfg["manifest_sha256"][stem] = digest
            check(digest == preflight["arms"][stem]["manifest_sha256"], "wrong preflight")
    check(ids["control"] == ids["operands"], "sample order mismatch")
    return ref["runs"], cfg, ids, preflight


def training(root, reference, cfg, ids, preflight, replay):
    adapters, audit = {}, {}
    for arm in cfg["order"]:
        prior = f"{arm}-5e-7"
        previous = checked_json(LR / "train" / prior / "train-receipt.json",
                                reference[prior]["training_receipt_sha256"])
        run = check_training(root, arm, cfg, ids[arm], preflight, replay)
        for field in ("model_id", "revision", "weight_sha256", "trainer_sha256", "seed", "steps",
                      "training_cases", "optimizer", "lora", "execution", "trainable_parameters",
                      "parameter_sha256_before"):
            check(run[field] == previous[field], f"{arm}: changed {field}")
        check(previous["artifact_sha256"] == reference[prior]["adapter_sha256"], "prior adapter mismatch")
        check(previous["supervised_tokens"] == cfg["prior_supervised_tokens_per_arm"]
              and run["supervised_tokens"] == cfg["supervised_tokens_per_arm"], "unexpected token count")
        for new, old in zip(run["step_logs"], previous["step_logs"], strict=True):
            check(new["case_id"] == old["case_id"] and new["step"] == old["step"], "different schedule")
        adapters[f"prior-{arm}"] = previous["artifact_sha256"]
        adapters[arm] = run["artifact_sha256"]
        audit[arm] = {
            "training_receipt_sha256": sha256(root / "train" / arm / "train-receipt.json"),
            "matched_run": prior, "supervised_tokens": run["supervised_tokens"],
            "delta_tokens": run["supervised_tokens"] - previous["supervised_tokens"],
            "same_initial_parameters_and_step_order": True,
        }
    return adapters, audit


def gap_groups(cases, probes, fresh):
    if fresh:
        check_probes(cases, probes)
        check(all(row["split"] == "dev" for row in cases.values()), "unexpected split")
        groups = {"all": list(cases), "numeric": list(cases), "probes": list(probes), "highest": []}
        for task in ("difference", "read"):
            groups[task] = [key for key, row in cases.items() if row["task"] == task]
        groups["axis_only_difference"] = [k for k in groups["difference"] if not cases[k]["value_labels"]]
    else:
        split, groups = group_cases(cases, probes)
        check(split == "dev", "development only")
    for short, name in ((True, "short"), (False, "regular")):
        ids = [k for k in groups["difference"] if (cases[k]["expected"] < cases[k]["tick_step"]) == short]
        groups[name] = ids
        for flag, label in ((False, "axis"), (True, "labelled")):
            groups[f"{label}_{name}"] = [k for k in ids if cases[k]["value_labels"] is flag]
    if fresh:
        check([len(groups[g]) for g in ("all", "short", "regular", "read", "probes")] == [24, 8, 8, 8, 32],
              "unexpected panel size")
        a, b = ({cases[k]["pair_id"] for k in groups[g]} for g in ("short", "regular"))
        check(a == b and len(a) == 8, "each pair needs a short and a regular gap")
    return groups


def movements(cases, groups, scores):
    """Compare responses to a one-point change without counting a direction hit as exact."""
    pairs = {}
    for side in ("short", "regular"):
        for key in groups[side]:
            pairs.setdefault(cases[key]["pair_id"], {})[side] = key
    result = {}
    for pair, keys in sorted(pairs.items()):
        a, b = keys["short"], keys["regular"]
        expected = cases[b]["expected"] - cases[a]["expected"]
        rows = [scores[k]["formatted"] for k in (a, b)]
        valid = all(type(r["observed"]) is int and r["unit_correct"] for r in rows)
        observed = rows[1]["observed"] - rows[0]["observed"] if valid else None
        result[pair] = {
            "expected_delta": expected, "observed_delta": observed,
            "direction_correct": valid and observed > 0, "delta_correct": observed == expected,
        }
    return result


def describe(scores, metrics, cases, groups, fresh):
    result = evidence(scores, metrics, cases)
    if fresh:
        del result["formatted"]["highest"]
        result["short_to_regular"] = movements(cases, groups, scores)
    for g in ("short", "regular", "axis_short", "axis_regular", "labelled_short", "labelled_regular"):
        result["formatted"][g] = metrics["formatted"][g]
    pairs = defaultdict(list)
    for key in groups["difference"]:
        pairs[cases[key]["pair_id"]].append(scores[key]["formatted"]["status"] == "correct")
    check(all(len(pair) == 2 for pair in pairs.values()), "unpaired differences")
    result["difference_pairs_both_correct"] = [key for key, flags in pairs.items() if all(flags)]
    return result


def contrast(before, after, cases, probes, groups):
    result = {}
    for group in ("all", "short", "regular", "read", "probes"):
        source = probes if group == "probes" else cases
        result[group] = changes(before, after, {key: source[key] for key in groups[group]})
    result["changed_answers_or_units"] = [
        k for k in before if any(before[k]["formatted"][field] != after[k]["formatted"][field]
                                  for field in ("observed", "observed_unit"))]
    return result


def panel(root, split, reference, adapters, order):
    fresh = split == "fresh"
    data = (ARCHIVE if fresh else V3) / "data" / split
    manifest, extra = data / "manifest.jsonl", data / "probes.jsonl"
    cases, probes = read_cases(manifest), read_cases(extra)
    groups = gap_groups(cases, probes, fresh)
    old_names = {"base": "base", **{f"prior-{a}": f"{a}-5e-7" for a in order}}
    folders = {name: root / split / name for name in (*old_names, *order)}
    if not fresh:
        for name, previous in old_names.items():
            folder = folders[name] = (V3 if name == "base" else LR) / "dev" / previous
            check_hash(folder / "predictions.jsonl", reference[previous]["predictions_sha256"])
            check_hash(folder / "run-receipt.json", reference[previous]["run_receipt_sha256"])
    signature = prediction_signature(folders["base"])
    scores, metrics, runs = {}, {}, {}
    for name, folder in folders.items():
        if name != "base":
            args = SimpleNamespace(manifest=manifest, protocol=PROJECT / "release-protocol-v1.json",
                                   base=folders["base"], candidate=folder)
            verified = verify_inputs(args, extra, len(cases) + len(probes))
            check(verified["adapter_sha256"] == adapters[name], f"wrong adapter: {split}/{name}")
        check(prediction_signature(folder) == signature, "input token or image grid mismatch")
        scores[name], metrics[name] = score_run(folder, cases, probes, groups)
        runs[name] = describe(scores[name], metrics[name], cases, groups, fresh)
        runs[name]["run_receipt_sha256"] = sha256(folder / "run-receipt.json")
    comparisons = {
        arm: {name: contrast(scores[name], scores[arm], cases, probes, groups)
              for name in ("base", f"prior-{arm}")} for arm in order
    }
    rows = []
    for row in paired_rows(cases, probes, scores):
        key = row["case_id"]
        if row["task"] == "difference":
            row["gap"] = "short" if key in groups["short"] else "regular"
            row["tick_step"] = cases[key]["tick_step"]
            row["operands"] = cases[key]["operands"]
        rows.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    paired = "".join(rows).encode("utf-8")
    report = {"runs": runs, "formatted_changes": comparisons, "paired_sha256": hashlib.sha256(paired).hexdigest()}
    return metrics, report, paired


def evaluate(root, replay):
    reference, cfg, ids, pf = inputs()
    adapters, audit = training(root, reference, cfg, ids, pf, replay)
    order = cfg["order"]
    metrics, development, dev_rows = panel(root, "dev", reference, adapters, order)
    ranking = rank_candidates(metrics, order, load_json(PROJECT / "difference-protocol-v2.json"))
    # The separate stress panel is not an input to selection, including tie breaking.
    _, diagnostic, fresh_rows = panel(root, "fresh", reference, adapters, order)
    report = {
        "scope": "Development only. Fresh panel is diagnostic only. No independent evaluation or release.",
        "protocol_sha256": PLAN_SHA256, "selection_code_sha256": sha256(Path(__file__)),
        "training": audit, "adapter_sha256": adapters, **ranking,
        "selected_sha256": adapters.get(ranking["selected"]), "dev": development, "fresh": diagnostic,
    }
    return {
        "selection.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        "dev.jsonl": dev_rows, "fresh.jsonl": fresh_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true", help="Check archived bytes without model files")
    args = parser.parse_args()
    files = evaluate(args.root, args.replay)
    folder = args.root / "scores"
    if args.replay:
        for name, content in files.items():
            check((folder / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Development selection and both paired panels verified.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (folder / name).write_bytes(content)
        print("Selected on v3 dev:", json.loads(files["selection.json"])["selected"])


if __name__ == "__main__":
    main()
