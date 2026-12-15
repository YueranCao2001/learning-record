"""Exploratory free generation on the base model. Only append one instruction."""
import argparse
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

from build_offset import check, check_hash, encode, load_json, sha256
from format_chart_output import unique_object
from opening_motion import EVENTS, result as events
from score_mirror import motion
from run_openings import FREE, PLAN, checked, read
from score_openings import PIN, contrast, verify_model
from small_fit_metrics import observe

MENTION = "当 answer 是整数时，直接写数字，数字两侧不加双引号。"


def check_setup(root):
    check_hash(PLAN, PIN)
    plan, cases, refs, original, pf = checked()
    rows = verify_model(root, "base", plan, cases, refs["base"], original["base"])
    for name in ("bar", "line"):
        part = [r for r in rows if r["case_id"] in plan["groups"][name]]
        for ref in ("string", "free"):
            check(contrast(part, ref)["improved"], "no cross-chart evidence for follow-up")
    return plan, cases, refs["base"], original["base"], pf, rows


def run(snapshot, data, root):
    import run_baseline

    plan, _, ref, _, pf, _ = check_setup(root)
    manifest = data / "combined.jsonl"
    check_hash(manifest, plan["manifest"])
    for name, expected in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, expected)
    check(run_baseline.SYSTEM_PROMPT == ref["generation"]["system_prompt"], "system prompt mismatch")
    args = ["run_baseline.py", "--model-snapshot", str(snapshot), "--manifest", str(manifest),
            "--output", str(root / "prompt")]
    with patch.object(run_baseline, "SYSTEM_PROMPT", run_baseline.SYSTEM_PROMPT + MENTION), patch.object(
            sys, "argv", args):
        run_baseline.main()
    path = root / "prompt/run-receipt.json"
    data = load_json(path)
    data.update(wrapper_sha256=sha256(Path(__file__)), question_source=sha256(FREE["base"] / "predictions.jsonl"))
    path.write_bytes(encode(data))


def style(text):
    """Read JSON type before normalizing digit strings. Removing a fence is counted separately."""
    text = text.strip()
    fence = re.fullmatch(r"\x60\x60\x60(?:json)?\r?\n(.*?)\r?\n\x60\x60\x60", text,
                         flags=re.DOTALL | re.IGNORECASE)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=unique_object)
        answer = obj.get("answer") if isinstance(obj, dict) else None
    except (ValueError, RecursionError):
        answer = None
    return dict(fenced=fence is not None, kind={int: "integer", str: "string"}.get(type(answer), "other"))


def audit(root, replay):
    plan, cases, ref, free, _, rows = check_setup(root)
    receipt = load_json(root / "prompt/run-receipt.json")
    for field in ("model_id", "revision", "weight_sha256", "runner_sha256", "software", "model_config",
                  "manifest_sha256", "cases"):
        check(receipt[field] == ref[field], "changed setup: " + field)
    check("adapter_sha256" not in receipt and receipt["generation"] == dict(
        ref["generation"], system_prompt=ref["generation"]["system_prompt"] + MENTION) and
        receipt["wrapper_sha256"] == sha256(Path(__file__)) and
        receipt["question_source"] == sha256(FREE["base"] / "predictions.jsonl"), "prompt provenance")
    predicted = read(root / "prompt/predictions.jsonl")
    check([r["case_id"] for r in predicted] == list(cases), "prompt reply order")
    deltas, report = set(), []
    for old, output in zip(rows, predicted, strict=True):
        k = output["case_id"]
        deltas.add(output["input_tokens"] - free[k]["input_tokens"])
        check(output["image_grid_thw"] == free[k]["image_grid_thw"] and
              0 < output["generated_tokens"] <= ref["generation"]["max_new_tokens"], "generation mismatch")
        result = observe(cases[k], output["output"])
        before, after = style(free[k]["output"]), style(output["output"])
        report.append(dict(case_id=k, scene=old["scene"], expected=old["expected"],
                           values=dict(old["values"], prompt=result["value"]), before=before, after=after,
                           strict=result["raw"]))
    check(len(deltas) == 1 and min(deltas) > 0, "inconsistent prompt length")
    groups = dict(plan["groups"], all=list(cases), other=plan["groups"]["bar"] + plan["groups"]["line"])
    summary = {}
    for name, keys in groups.items():
        part = [r for r in report if r["case_id"] in keys]
        counts = {m: sum(r["values"][m] == r["expected"] for r in part) for m in ("free", "integer", "prompt")}
        gained = [r["case_id"] for r in part if r["values"]["free"] != r["expected"] == r["values"]["prompt"]]
        lost = [r["case_id"] for r in part if r["values"]["free"] == r["expected"] != r["values"]["prompt"]]
        summary[name] = dict(n=len(part), correct=counts, gained=gained, lost=lost,
            unquoted=[sum(r[t]["kind"] == "integer" for r in part) for t in ("before", "after")],
            fenced=[sum(r[t]["fenced"] for r in part) for t in ("before", "after")],
            raw_invalid=sum(r["strict"] not in ("correct", "wrong_numeric") for r in part),
            invalid=sum(r["values"]["prompt"] is None for r in part),
            new_invalid=sum(r["values"]["prompt"] is None and r["values"]["free"] is not None for r in part))
    def values(mode):
        return {r["case_id"]: r["values"][mode] for r in report}
    for name, keys in groups.items():
        summary[name]["movement"] = {}
        for mode in ("free", "integer", "prompt"):
            selected = [events(r) for r in motion(cases, values(mode)) if r["moving_ids"][0] in keys]
            summary[name]["movement"][mode] = dict(n=len(selected), **{
                event: sum(row[event] for row in selected) for event in EVENTS})
    result = dict(suffix=MENTION, extra_tokens=min(deltas), groups=summary, readings=report)
    path = root / "scores/prompt.json"
    if replay:
        check(path.read_bytes() == encode(result), "changed free prompt scores")
    else:
        with path.open("xb") as f:
            f.write(encode(result))
    print("Free, forced integer, reminder:", {k: summary[k]["correct"] for k in ("bar", "line", "rain")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        check(args.model_snapshot and args.data, "provide data and snapshot for generation")
        run(args.model_snapshot, args.data, args.root)
    audit(args.root, args.replay)
