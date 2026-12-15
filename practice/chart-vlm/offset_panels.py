"""Offline comparison against the pinned base and one-unit adapters on three development panels."""
from hashlib import sha256 as digest
from pathlib import Path
import re

from build_unit_shift import generate, lines
from score_numeric_context import absolute_errors
from score_unit_shift import (
    DATA, PLAN, PLAN_HASH, PROJECT, ROOT, analyze, check, check_hash, check_probes, encoded,
    group_cases, load_json, paired_rows, prediction_signature, rank_candidates, read_cases,
    run_folders, score_run, sha256,
)
from unit_shift_metrics import summarize

OLD = ROOT / "scores/selection.json"
PIN = "b2037a45f3c59f15cd9d3801ae1b877e2f83659b3faaf1faefe04c1788b64d64"
ARMS = ("base", "unit", "offset")
FIXED = ("model_id", "revision", "weight_sha256", "manifest_sha256", "runner_sha256", "software",
         "model_config", "generation", "gpu", "cases")
AXIS_METRICS = ("probe_correct", "both_probes_correct", "direct_correct")


def inputs(split, expected):
    if split == "micro":
        rows, _ = generate("micro", receipt=load_json(ROOT / "inputs.json")["micro"])
        cases = {k: v for k, v in rows.items() if v["task"] == "difference"}
        probes = {k: v for k, v in rows.items() if v["task"] == "read"}
        merged = lines(cases.values()) + lines(probes.values())
    else:
        primary, extra = (DATA[split] / f for f in ("manifest.jsonl", "probes.jsonl"))
        cases, probes = read_cases(primary), read_cases(extra)
        merged = primary.read_bytes() + extra.read_bytes()
    check(digest(merged).hexdigest() == expected, f"{split}: altered panel")
    if split == "dev":
        role, groups = group_cases(cases, probes)
        check(role == "dev", "wrong development role")
    else:
        check_probes(cases, probes)
        groups = dict(difference=list(cases), probes=list(probes))
    return cases, probes, groups


def validate_runs(root, split, frozen, adapters, expected, count):
    folders = run_folders(ROOT, split)
    folders = dict(base=folders["base"], unit=folders["unit"], offset=root / split / "offset")
    # Use the immutable development receipts as the model reference, including prompt and decoder.
    for arm in ("base", "unit"):
        for name, key in (("run-receipt.json", "run_receipt_sha256"), ("predictions.jsonl", "predictions_sha256")):
            check_hash(folders[arm] / name, frozen["runs"][arm][key])
    base = load_json(folders["base"] / "run-receipt.json")
    check(base["manifest_sha256"] == expected and base["cases"] == count and "adapter_sha256" not in base,
          f"{split}: base reference mismatch")
    signature = prediction_signature(folders["base"])
    for arm in ("unit", "offset"):
        receipt = load_json(folders[arm] / "run-receipt.json")
        check(all(receipt[field] == base[field] for field in FIXED), f"{split}/{arm}: changed inference")
        check(receipt["adapter_sha256"] == adapters[arm], f"{split}/{arm}: wrong adapter")
        check(prediction_signature(folders[arm]) == signature, f"{split}/{arm}: changed inputs")
    return folders


def breakdown(ids, cases, probes, table):
    """Read metrics always refer to the two single-point questions per difference chart."""
    keys = [k + suffix for k in ids for suffix in ("-high", "-low")]

    def correct(k):
        return table[k]["formatted"]["status"] == "correct"

    def units(keys):
        return sum(table[k]["formatted"]["unit_correct"] for k in keys)

    reads = absolute_errors(keys, probes, table)
    difference = absolute_errors(ids, cases, table)
    reads["invalid_count"] = len(reads["invalid"])
    difference["invalid_count"] = len(difference["invalid"])
    return dict(total=len(ids), probe_correct=sum(map(correct, keys)),
                both_probes_correct=sum(correct(k + "-high") and correct(k + "-low") for k in ids),
                direct_correct=sum(map(correct, ids)), unit=dict(probe_correct=units(keys), direct_correct=units(ids)),
                reads=reads, difference=difference)


def questions(cases, probes, table):
    ids = [k for k, row in cases.items() if row["task"] == "difference"]
    groups = {"all": ids, "axis": [k for k in ids if not cases[k]["value_labels"]],
              "labelled": [k for k in ids if cases[k]["value_labels"]]}
    scenes = {}
    for k in ids:
        scenes.setdefault(cases[k].get("scene_id", cases[k]["pair_id"]), []).append(k)
    return tuple({k: breakdown(keys, cases, probes, table) for k, keys in selection.items()}
                 for selection in (groups, scenes))


def contrasts(rows):
    return {before: {group: {field: rows["offset"][group][field] - rows[before][group][field]
                             for field in AXIS_METRICS}
                     for group in ("axis", "labelled")}
            for before in ("base", "unit")}


def check_anchors(points, micro):
    # Sixteen pictures have the same three questions on both auxiliary panels.
    for arm in ARMS:
        first = read_cases(points[arm] / "predictions.jsonl")
        other = read_cases(micro[arm] / "predictions.jsonl")
        pairs = [(key.replace("unit-dev-", "point-dev-"), key) for key in other if key.split("-")[3][0] == "0"]
        check(len(pairs) == 48, "missing repeated anchor")
        for a, b in pairs:
            check(all(first[a][k] == other[b][k] for k in
                      ("output", "generated_tokens", "image_grid_thw", "input_tokens")), f"{arm}: anchor drift {b}")


def evaluate_panels(root: Path, adapter: dict) -> tuple[dict, dict[str, bytes]]:
    check(set(adapter) == {"adapter_model.safetensors", "adapter_config.json"} and
          all(re.fullmatch("[0-9a-f]{64}", value) for value in adapter.values()), "invalid offset adapter")
    check_hash(OLD, PIN)
    old = load_json(OLD)
    check_hash(PROJECT / "score_unit_shift.py", old["scorer_sha256"])
    check_hash(PLAN, old["protocol_sha256"])
    check(old["protocol_sha256"] == PLAN_HASH, "wrong reference protocol")
    plan = load_json(PLAN)
    for name, sha in plan["files"].items():
        check_hash(PROJECT / name, sha)
    check_hash(PROJECT / "format_chart_output.py", "abdfd6f3e93569813ab13849504ea21d71a5855d10d95c8f0ae692306f5c8a1e")
    check_hash(PROJECT / "select_lr_study.py", "41bde949e7a63cb20f2c47d7f94b0adf0f22af5b9b71cf61d51edaa0c42440a7")
    check_hash(ROOT / "scores/micro.json", old["diagnostics_sha256"]["micro.json"])
    adapters = dict(unit=old["training"]["unit_adapter"], offset=adapter)
    summary, files, paths = dict(reference_sha256=PIN, panels_sha256=plan["panels"], runs={}), {}, {}
    for split in ("dev", "points", "micro"):
        expected = plan["panels"][split]
        cases, probes, groups = inputs(split, expected)
        frozen = load_json(ROOT / "scores/micro.json") if split == "micro" else old[split]
        paths[split] = validate_runs(root, split, frozen, adapters, expected, len(cases) + len(probes))
        tables, metrics, scenes, stats = {}, {}, {}, {}
        summary["runs"][split] = {}
        for arm, folder in paths[split].items():
            tables[arm], metrics[arm] = score_run(folder, cases, probes, groups)
            summary["runs"][split][arm] = dict(predictions_sha256=metrics[arm]["predictions_sha256"],
                                               receipt_sha256=sha256(folder / "run-receipt.json"))
            stats[arm], scenes[arm] = questions(cases, probes, tables[arm])
            if split == "dev":
                stats[arm]["primary"] = metrics[arm]["formatted"]
            if split == "micro":
                counts, rows = analyze(cases, tables[arm])
                files[f"micro-{arm}-pairs.jsonl"] = lines(rows)
                files[f"micro-{arm}-groups.json"] = encoded(counts)
                for scene, scene_stats in scenes[arm].items():
                    for role in ("target", "distractor"):
                        scene_stats[role] = summarize([r for r in rows if r["scene_id"] == scene and
                                                      (r["kind"] == "distractor") == (role == "distractor")])
                stats[arm]["pairs"] = counts["axis"]
        if split == "dev":
            policy = load_json(PROJECT / "difference-protocol-v2.json")
            selection = rank_candidates(metrics, ["offset"], policy)["checks"]["offset"]
            checks = summary["checks"] = selection["changes"]
            for name, item in checks.items():
                group, key = name.split(".")
                item.update(total=metrics["base"]["formatted"][group]["total"],
                            **{arm: metrics[arm]["formatted"][group][key] for arm in ARMS})
            check(len(checks) == 7, "development rules changed")
            summary.update(dev_passed=sum(c["passed"] for c in checks.values()), dev_ok=selection["eligible"])
        summary[split] = stats
        stats["offset_minus"] = contrasts(stats)
        files[f"{split}-scenes.json"] = encoded(scenes)
        files[f"{split}-main.jsonl"] = lines(paired_rows(cases, {}, tables))
        files[f"{split}-probes.jsonl"] = lines(paired_rows({}, probes, tables))
    check_anchors(paths["points"], paths["micro"])
    summary["anchor_matches_per_arm"] = 48
    summary["points_regression"] = {arm: {group: [k for k, delta in changes.items() if delta < 0]
                                          for group, changes in diff.items()}
                                    for arm, diff in summary["points"]["offset_minus"].items()}
    summary["micro_ok"] = all(diff["axis"][field] > 0 for diff in summary["micro"]["offset_minus"].values()
                              for field in ("both_probes_correct", "direct_correct"))
    summary["eligible"] = summary["dev_ok"] and summary["micro_ok"]
    return summary, files
