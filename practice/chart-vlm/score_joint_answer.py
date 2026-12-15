"""Validate raw answers and re-score the joint chart experiment using only archived files."""
import argparse
import json
from pathlib import Path

from audit_unit_pixels import pairs
from build_unit_shift import PROJECT, ROOT, lines
from joint_metrics import ORDERS, classify, decision, pair_rows, panel, read_summary
from run_digit_shift import ARMS, check, check_hash, load_json, read_rows, sha256, sources
from run_joint_answer import LABELS, PIN, design
from score_operand_labels import parse


def check_run(root, refs, jobs, replay):
    fwd, rev = [load_json(root / directory / "receipt.json") for directory in ("run", "recheck")]
    check(fwd["reverse"] is False and rev["reverse"] is True and rev == dict(fwd, reverse=True),
          "reverse answers differ")
    check(fwd["protocol"] == PIN and fwd["runner"] == sha256(PROJECT / "run_joint_answer.py"),
          "wrong protocol or generator")
    check(fwd["software"] == refs["base"]["software"] and fwd["gpu"] == refs["base"]["gpu"], "runtime")
    pixels = load_json(ROOT / "pixels.json")["pixels"]
    check(set(fwd["pixels"]) == {j["image"] for j in jobs.values()}, "images")
    for j in jobs.values():
        check((fwd["pixels"][j["image"]] == pixels[j["case"]]) == (j["condition"] == "plain"), "pixel drift")
    answers = {}
    for arm in ARMS:
        filename = arm + ".jsonl"
        path = root / "run" / filename
        check_hash(path, fwd["files"][filename])
        reverse = root / "recheck" / filename
        if not replay or reverse.exists():
            check_hash(reverse, fwd["files"][filename])
        rows = read_rows(path)
        check([r["id"] for r in rows] == list(jobs), "missing or reordered generations")
        for r in rows:
            check(r["grid"] == [1, 32, 50] and type(r["output"]) is str, "image or output")
            tokens = r["tokens"]
            check(0 < len(tokens) <= 64 and all(type(t) is int and t >= 0 for t in tokens), "tokens")
            check(r["ended"] is (tokens[-1] == fwd["eos"]) and fwd["eos"] not in tokens[:-1]
                  and (r["ended"] or len(tokens) == 64), "unexpected stop")
        answers[arm] = {r["id"]: r for r in rows}
    check(all(answers["base"][k]["input_tokens"] == answers["unit"][k]["input_tokens"] for k in jobs),
          "input sizes")
    return answers, fwd


def score_questions(arm, cases, full, new, prior, condition):
    # The two-operand labels were added to these exact pictures, not to the other four scenes.
    baseline = {r["case_id"]: r for r in read_rows(LABELS / "scores" / (arm + "-questions.jsonl"))}
    previous = {r["case_id"]: r for r in read_rows(LABELS / "run" / arm / "predictions.jsonl")}
    probe_ref = {r["case_id"]: r for r in read_rows(ROOT / "scores/micro-probes.jsonl")}
    result = {}
    for k, case in cases.items():
        truth = [*case["operands"], case["expected"]]
        prefix = k + "/" + condition + "/"
        original = prior[k] if condition == "plain" else previous[k + "-both"]
        direct = parse(case, original["output"])
        check(direct == baseline[k][condition] and baseline[k]["truth"] == truth[-1], "baseline")
        readings = []
        for name in ("high", "low"):
            q = k + "-" + name
            src = prior[q] if condition == "plain" else new[prefix + name]
            got = parse(full[q], src["output"])
            if condition == "plain":
                old = probe_ref[q]["outputs"][arm]
                check(got == (old["answer"] if old["unit"] == case["unit"] and
                              old["strict"] in ("correct", "wrong_numeric") else None), "reference read")
            readings.append(got)
        high, low = readings
        separate = dict(high=high, low=low, computed=None if None in readings else high - low,
                        reads_correct=readings == truth[:2])
        joint = {order: classify(case, new[prefix + order]["output"], order) for order in ORDERS}
        result[k] = dict(case_id=k, scene=case["scene_id"], truth=truth, direct=direct, separate=separate, **joint)
    return result


def analyze(arm, cases, new, prior):
    full = sources()[1]
    edges = [(kind, a, b) for kind, a, b in pairs({k: v for k, v in full.items() if v["task"] == "difference"})
             if a in cases and b in cases]
    blobs, report = {}, {}
    for mode in ("plain", "both"):
        questions = score_questions(arm, cases, full, new, prior, mode)
        paired = pair_rows(questions, edges)
        report[mode] = panel(questions, paired)
        report[mode]["posthoc_operand_changes"] = read_summary(questions, paired)
        stem = arm + "-" + mode
        blobs[stem + "-questions.jsonl"] = lines(questions.values())
        blobs[stem + "-pairs.jsonl"] = lines(paired)
        if mode == "both":
            misses = [q for q in questions.values() if q["direct"] != q["truth"][2]]
            check(len(misses) == 10, "unexpected prior errors")
            blobs[arm + "-misses.jsonl"] = lines(misses)
    report["checks"] = decision(report["plain"])
    report["diagnostic_pass"] = all(report["checks"].values())
    report["limit_hits"] = [k for k, r in new.items() if not r["ended"]]
    return report, blobs


def original_panel():
    """Post hoc sanity check using old answers only. No new prompt on the selection panel."""
    primary = ROOT.parent.parent / "2026-12-14/v3/data/dev/manifest.jsonl"
    check_hash(primary, "3ba138792b3c76a89e4623b321fb37bb1b994c00bcf633ae15a38224ac9e5039")
    frozen = ROOT / "scores/selection.json"
    check_hash(frozen, "b2037a45f3c59f15cd9d3801ae1b877e2f83659b3faaf1faefe04c1788b64d64")
    check_hash(ROOT / "scores/dev.jsonl", load_json(frozen)["diagnostics_sha256"]["dev.jsonl"])
    saved = {r["case_id"]: r for r in read_rows(ROOT / "scores/dev.jsonl")}
    result = []
    for case in read_rows(primary):
        if case["task"] != "difference":
            continue
        key = case["case_id"]
        ids = [key + "-high", key + "-low", key]
        truth = [*case["operands"], case["expected"]]
        check([saved[k]["expected"] for k in ids] == truth and truth[0] - truth[1] == truth[2], "old truth")
        row = dict(id=key, kind=case["pair_kind"], labels=case["value_labels"], truth=truth)
        for arm in ARMS:
            values = [saved[k]["outputs"][arm] for k in ids]
            check(all(v["strict"] in ("correct", "wrong_numeric") and type(v["answer"]) is int and
                      v["unit"] == case["unit"] for v in values), "invalid original observation")
            high, low, direct = [v["answer"] for v in values]
            row[arm] = dict(high=high, low=low, direct=direct, computed=high-low,
                            direct_ok=direct == truth[2], computed_ok=high-low == truth[2])
        result.append(row)
    check(len(result) == 12, "dev differences")
    return result


def score(root, replay):
    cases, jobs, refs, old = design()
    records, receipt = check_run(root, refs, jobs, replay)
    out = {"prior-dev.jsonl": lines(original_panel())}
    meta = dict(protocol=PIN, input_hashes=receipt["files"], sources={
        f: sha256(PROJECT / f) for f in ("score_joint_answer.py", "joint_metrics.py", "joint_response.py")})
    for arm in ARMS:
        report, files = analyze(arm, cases, records[arm], old[arm])
        out.update(files)
        out[arm + ".json"] = (json.dumps(report, separators=(",", ":")) + "\n").encode()
        meta[arm] = {name: report[name]["all"] for name in ("plain", "both")}
        meta[arm]["checks"] = report["checks"]
        meta[arm]["diagnostic_pass"] = report["diagnostic_pass"]
    meta["different_tokens"] = [k for k in jobs if records["base"][k]["tokens"] != records["unit"][k]["tokens"]]
    meta["equal_prompt_lengths"] = all(
        records["base"][k]["input_tokens"] == records["base"][k.replace("reads_first", "answer_first")]["input_tokens"]
        for k in jobs if k.endswith("/reads_first"))
    out["summary.json"] = (json.dumps(meta, indent=1) + "\n").encode()
    folder = root / "scores"
    if not replay:
        folder.mkdir(exist_ok=False)
    for name, data in out.items():
        path = folder / name
        if not replay:
            path.write_bytes(data)
        check(path.read_bytes() == data, "score mismatch: " + name)
    return {a: meta[a]["diagnostic_pass"] for a in ARMS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print("Read-first diagnostic passed:", score(args.root, args.replay))
