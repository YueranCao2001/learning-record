"""Replay a single frozen v43 checkpoint on the already observed v41 inputs.

No fallback selection, training expansion, transfer or release decision comes
from this diagnostic. The fixed s128 control is used only if development vetoed
every checkpoint. It is never substituted for an existing winner.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import score_adjacent_v41 as original
import score_gap_v43 as trial
from score_dev import read_cases
from score_evidence_v42 import summarize
from score_prompt_v10 import read_run
from transfer_layout_v19 import P, REFERENCE, REF_SHA, archive, authorize, check, encode, lines, load, sha

PRIOR = P / "results/2026-12-21/adjacent-v41"
MANIFEST = PRIOR / "data/manifest.jsonl"
MODELS = ("parent", "selected")
PINS = {
    MANIFEST: "5737f6e5eb044c3701772e75f2131cf2608d81465858b6968c4511ce7080ef8d",
    PRIOR/"scores/study.json": "df25da107dc272543b870d55e1a5cb15abe13ccf8f44aeb539b96da38880a5ca",
    PRIOR/"scores/study.jsonl": "0102a1f5d46bed825ddd19c061ec601607f9600c9f56e6fcc91b76d098419018",
    trial.PLAN: "ab2b2e19c66303deb91c71f4ffb6c8bef2bc3e2adb57c044ea8b8e8151de8912",
    P/"score_gap_v43.py": "9ad45003f48c05d41cb162b22140e19be353c523afd3fa0dacee42a38df1969c",
    P/"score_adjacent_v41.py": "3307e4fa5ebea558dc267d326bb5e05d74531f0a7a006fc6d57aba6e796b59b4",
    P/"score_evidence_v42.py": "d69863a57ee7db6066885776a7692504dfc13fd21742ee05d20cf399127270b1",
}


def selection(dev, checkpoints):
    winner = checkpoints["selected"]
    if winner is None:
        check(dev["candidate"] is None and dev["may_check_transfer"] is False, "inconsistent veto")
        return "s128", "fixed_control_no_dev_winner"
    check(winner in trial.STOPS and dev["checkpoint"] == winner and dev["candidate"] == "gap",
          "development selection changed")
    return winner, "frozen_dev_winner"


def frozen(root):
    dev = trial.development(root, True)
    check(sha(root/"scores/checkpoints.json") == dev["selection"], "checkpoint drift")
    key, mode = selection(dev, load(root/"scores/checkpoints.json"))
    receipt = root/"train"/key/"train-receipt.json"
    record = load(receipt)
    adapter = record["artifact_sha256"]
    check(record["arm"] == key and record["steps"] == trial.STOPS[key]
          and record["plan"] == dev["plan"] == sha(trial.PLAN)
          and record["parent"] == dev["adapters"]["parent"], "wrong checkpoint")
    if mode == "frozen_dev_winner":
        check(authorize(dev, "gap") == adapter and dev["receipts"]["gap"] == sha(receipt), "wrong winner")
    folder = receipt.parent/"adapter"
    if folder.exists():
        check(all(sha(folder/k) == v for k, v in adapter.items()), "local adapter drift")
    return dict(checkpoint=key, selection_mode=mode, dev=sha(root/"scores/dev.json"),
                selection=dev["selection"], receipt=sha(receipt), adapter=adapter, parent=record["parent"])


def per_image(view):
    q = view["diff"]
    scores = {}
    for model in MODELS:
        item = original.triplet(view, model)
        value = item["values"]["diff"]
        err = value-q["expected"] if value is not None else None
        item.update(error=err, over=err is not None and err > 0, under=err is not None and err < 0,
                    unusable=err is None, direct_and_cancelled=item["direct"] and item["cancelled"])
        scores[model] = item
    return dict(image_id=q["image_id"], scene=q["scene"], variant=q["variant"],
                chart=q["chart_type"], step=q["tick_step"], image_sha256=q["image_sha256"],
                cases={r: view[r]["case_id"] for r in original.ROLES},
                truth={r: view[r]["expected"] for r in original.ROLES}, variants=scores)


def paired(images, metric):
    shifts = defaultdict(int)
    gained, lost = [], []
    keys = ("high", "low") if metric == "reads" else (metric,)
    for item in images:
        for k in keys:
            a, b = (item["variants"][m][k] for m in MODELS)
            shifts[item["scene"]] += int(b)-int(a)
            if a != b:
                key = item["cases"][k] if metric == "reads" else item["image_id"]
                (gained if b else lost).append(key)
    delta = len(gained)-len(lost)
    leave = {str(i): delta-d for i, d in sorted(shifts.items())}
    return dict(gained=gained, lost=lost, delta=delta, leave_one_out=leave,
                minimum=min(leave.values()), maximum=max(leave.values()))


def section(images):
    overall = {m: summarize(images, m) for m in MODELS}
    scene_ids = sorted({q["scene"] for q in images})
    for model in MODELS:
        overall[model]["all_over_scene_ids"] = [
            i for i in scene_ids if all(q["variants"][model]["over"] for q in images if q["scene"] == i)]
    effects = {k: paired(images, k) for k in ("direct", "reads", "both", "all_three", "over", "under", "cancelled")}
    check(all(v["delta"] == overall["selected"][k]-overall["parent"][k] for k,v in effects.items()),
          "paired counts changed")
    def changed(item):
        a, b = (item["variants"][m]["values"]["diff"] for m in MODELS)
        return a != b
    example = next((item for item in images if changed(item)), images[0])
    return dict(overall=overall, paired=effects, example=example,
                example_rule="First direct response change in scene and variant order, else first image.")


def evaluate(rows):
    groups = original.group_cases(rows)
    images = [per_image(group[k]) for _, group in sorted(groups.items()) for k in original.VARIANTS]
    primary = [im for im in images if im["step"] in (10, 20)]
    extra = [im for im in images if im["step"] == 30]
    check(len(primary) == 48 and len(extra) == 24, "wrong diagnostic coverage")
    return dict(primary=section(primary), extra=section(extra)), images


def score(root, replay):
    check(all(sha(path) == pin for path, pin in PINS.items()) and sha(REFERENCE) == REF_SHA,
          "unregistered inputs")
    chosen = frozen(root)
    history = original.score(PRIOR, True)
    cases = read_cases(MANIFEST)
    check(len(cases) == 216 and chosen["parent"] == history["adapters"]["parent"], "wrong v41 parent")
    reference = load(REFERENCE)
    folder = root/"diagnostic"
    before, layout, old = read_run(PRIOR/"parent", cases, reference, chosen["parent"], MANIFEST)
    after, other, current = read_run(folder/"selected", cases, reference, chosen["adapter"], MANIFEST)
    check(layout == other and old == history["runs"]["parent"], "input or reference drift")
    rows = [dict(q, outputs=dict(parent=before[k], selected=after[k])) for k, q in cases.items()]
    result, pairs = evaluate(rows)
    for group in ("primary", "extra"):
        parent = result[group]["overall"]["parent"]
        check(all(parent[k] == v for k, v in history[group]["overall"]["parent"].items()), "v41 score drift")
    result.update(**chosen, scope="Descriptive only. Seen v41 inputs. No gate, selection or release.",
                  inputs={path.relative_to(P).as_posix(): pin for path, pin in PINS.items()},
                  program=sha(Path(__file__)), reference=REF_SHA, runs=dict(parent=old, selected=current))
    archive(folder, {"summary.json": encode(result), "pairs.jsonl": lines(pairs)}, replay)
    for group in ("primary", "extra"):
        for model, metrics in result[group]["overall"].items():
            print(group, model, {k: metrics[k] for k in ("n", "both", "direct", "over", "under", "unusable")})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
