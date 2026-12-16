"""One locked adapter, two original scoring policies and an independent 80-answer reload."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from build_offset import check, encode, load_json, sha256
from build_short_contrast import lines
from preflight_independent import HOLD, P, preflight
from score_difference_v2 import group_cases, original_gates, parse_output, read_cases, score_run, verify_inputs
from select_difference_v3 import changes, rank_candidates

ARMS = ("base", "candidate", "repeat")


def additional(metrics):
    policy = load_json(P/"difference-protocol-v2.json")
    comparison = rank_candidates(metrics, ["candidate"], policy)["checks"]["candidate"]
    evidence = {}
    for field, gate in comparison["changes"].items():
        section, metric = field.split(".")
        b, c = [metrics[k]["formatted"][section][metric] for k in ARMS[:2]]
        evidence[field] = dict(base=b, candidate=c, minimum_delta=gate["minimum"],
                               delta=gate["delta"], passed=gate["passed"])
    return evidence


def decision(primary, extra, reloaded):
    check(len(primary) == 9 and len(extra) == 7, "incomplete gates")
    counts = [sum(r["passed"] for r in gates.values()) for gates in (primary, extra)]
    passed = counts == [9, 7] and reloaded == 80
    return dict(passed=counts, local_pass=passed, hub_verification_required=passed,
                status="pending_private_hub_verification" if passed else "not_eligible",
                failed=[field for gates in (primary, extra) for field, r in gates.items() if not r["passed"]])


def verify_streams(root, inputs, expected):
    metadata = {}
    streams = {}
    ref = load_json(P/"results/2026-12-14/v3/dev/base/run-receipt.json")
    for name in ARMS:
        folder = root/name
        receipt = load_json(folder/"run-receipt.json")
        check(all(ref[k] == receipt[k] for k in ("software", "model_id", "revision", "weight_sha256",
                                                  "model_config", "generation", "runner_sha256")), "runner")
        check(receipt.get("adapter_sha256") == (None if name == "base" else expected), "unfrozen adapter")
        if name != "base":
            args = SimpleNamespace(manifest=HOLD/"manifest.jsonl", protocol=P/"release-protocol-v1.json",
                                   base=root/"base", candidate=folder)
            verify_inputs(args, HOLD/"probes.jsonl", 80)
        rows = streams[name] = read_cases(folder/"predictions.jsonl")
        check(list(rows) == list(inputs) and len(rows) == receipt["cases"] == 80, "coverage")
        check(all(type(r["output"]) is str and type(r["generated_tokens"]) is int and
                  0 < r["generated_tokens"] <= receipt["generation"]["max_new_tokens"]
                  for r in rows.values()), "malformed generation")
        check(all(all(r[k] == streams["base"][key][k] for k in ("image_grid_thw", "input_tokens"))
                  for key, r in rows.items()), "prompt or image grid mismatch")
        metadata[name] = dict(receipt=sha256(folder/"run-receipt.json"),
                              predictions=sha256(folder/"predictions.jsonl"))
    drift = [k for k in inputs if any(streams["candidate"][k][field] != streams["repeat"][k][field]
                                      for field in ("output", "generated_tokens"))]
    return streams, dict(files=metadata, compared=len(inputs), identical=len(inputs)-len(drift), drift=drift)


def pairs(cases, scores):
    ordered = {}
    for key, row in cases.items():
        ordered.setdefault(row["pair_id"], []).append(key)
    result = {}
    for pair, ids in ordered.items():
        check(len(ids) == 2 and len({(cases[k]["task"], cases[k]["pair_kind"]) for k in ids}) == 1, "pair")
        a = cases[ids[0]]
        result[pair] = dict(task=a["task"], kind=a["pair_kind"], ids=ids,
                            **{arm: [table[k]["formatted"]["status"] == "correct" for k in ids]
                               for arm, table in scores.items()})
    return result


def by_gap(cases, scores):
    table = []
    for k, c in cases.items():
        if c["task"] != "difference":
            continue
        record = dict(case_id=k, expected=c["expected"], operands=c["operands"],
                      step=c["tick_step"], labelled=c["value_labels"])
        for arm, values in scores.items():
            observed = [values[k+"-"+role]["formatted"]["observed"] for role in ("high", "low")]
            err = [a-b if type(a) is int else None for a, b in zip(observed, c["operands"], strict=True)]
            record[arm] = dict(direct=values[k]["formatted"]["observed"], reads=observed,
                               errors=err, **values[k]["diagnosis"])
        table.append(record)
    return table


def analyze(root):
    prior = preflight()
    check(encode(prior) == (root/"before.json").read_bytes(), "preflight drift")
    cases, probes = (read_cases(HOLD/f) for f in ("manifest.jsonl", "probes.jsonl"))
    _, groups = group_cases(cases, probes)
    streams, repeat = verify_streams(root, cases | probes, prior["config"])
    scores, metrics, formats = {}, {}, {}
    for arm in ARMS[:2]:
        table, run = score_run(root/arm, cases, probes, groups)
        scores[arm], metrics[arm] = table, run
        formats[arm] = dict(raw_main=dict(Counter(table[k]["raw"]["status"] for k in cases)),
                            fenced=sum(streams[arm][k]["output"].strip().startswith("```") for k in cases),
                            fixed_by_format=[k for k in cases if table[k]["raw"]["status"] != "correct"
                                             and table[k]["formatted"]["status"] == "correct"],
                            visual={g: sum(table[k]["visual_correct"] for k in groups[g])
                                    for g in ("axis_only", "all")})
    gates = original_gates(load_json(P/"release-protocol-v1.json"), groups, scores["base"], scores["candidate"],
                           metrics["candidate"]["raw_pairs"])
    additional_gates = additional(metrics)
    status = decision(gates, additional_gates, repeat["identical"])
    outcomes = pairs(cases, scores)
    gap_rows = by_gap(cases, scores)
    transitions = {g: changes(scores["base"], scores["candidate"],
                              {k: (cases | probes)[k] for k in ids}) for g, ids in groups.items()}
    # Rebuild both files produced by the unmodified v2 scoring CLI, including raw and formatted rows.
    args = SimpleNamespace(manifest=HOLD/"manifest.jsonl", protocol=P/"release-protocol-v1.json",
                           base=root/"base", candidate=root/"candidate")
    native = verify_inputs(args, HOLD/"probes.jsonl", 80)
    native.update(**metrics, split="holdout", gates=gates, v1_passed=status["passed"][0] == 9)
    check(load_json(root/"original/summary.json") == native, "original CLI summary mismatch")
    expected = [dict(case_id=k, probe=k in probes, expected=c["expected"], expected_unit=c["unit"],
                     **{arm: s[k] for arm, s in scores.items()}) for k, c in (cases | probes).items()]
    native_rows = (root/"original/paired.jsonl").read_bytes().splitlines()
    check([json.loads(line) for line in native_rows] == expected, "original CLI observations mismatch")
    # Post-hoc description. Exclude this table from both sets of gates.
    stripped = {}
    for arm in ARMS[:2]:
        stats = Counter()
        for k, row in cases.items():
            raw = streams[arm][k]["output"].strip()
            fence = re.fullmatch(r"`{3}(?:json)?\r?\n(.*?)\r?\n`{3}", raw, re.S | re.I)
            stats[parse_output(row, fence[1] if fence else raw)["status"]] += 1
        stripped[arm] = dict(stats)
    report = dict(scope="Previously frozen v3 holdout, one adapter. After this run use for regression only.",
                  gates=gates, additional_gates=additional_gates, decision=status,
                  selected=prior["config"], before=sha256(root/"before.json"), repeat=repeat,
                  original_summary=sha256(root/"original/summary.json"),
                  original_rows=sha256(root/"original/paired.jsonl"), formats=formats, transitions=transitions,
                  remove_fence_only_not_used_for_gates=stripped,
                  gap_families=dict(shorter_than_tick=sum(x["expected"] < x["step"] for x in gap_rows),
                                    unlabelled_shorter_than_tick=sum(not x["labelled"] and x["expected"] < x["step"]
                                                                     for x in gap_rows)))
    return report, outcomes, gap_rows


def score(root, replay):
    report, outcomes, gap_rows = analyze(root)
    files = {"decision.json": encode(report), "pairs.json": encode(outcomes), "differences.jsonl": lines(gap_rows)}
    for name, data in files.items():
        path = root/name
        if replay:
            check(path.read_bytes() == data, "replay drift: " + name)
        else:
            with path.open("xb") as out:
                out.write(data)
    print(report["decision"], "identical", report["repeat"]["identical"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
