"""Replay exact decoding decisions and keep the alternate-layout audit separate."""
import argparse
import math
from collections import Counter
from pathlib import Path

from build_offset import check, check_hash, encode, lines, load_json, sha256
from opening_motion import EVENTS, result
from probe_integer_prompt import style
from run_live_switch import (FROM, LAYOUTS, NAMES, OLD, PARTS, PEACH, PLAN, STEM, TO,
                             frozen, keys_for, layout, read)
from score_mirror import motion
from simulate_opening import choose, policy
from small_fit_metrics import observe

PIN = "dc666987a20595674485fcd3db5bb9a8663dcd78e1eb2d304841248468eee386"
MODES = ("free", "live", "extended")


def records(root, name, part, plan, cases, ref):
    keys = keys_for(plan, cases, part, name)
    path = root / part / (name + ".jsonl")
    receipt = load_json(path.with_suffix(".json"))
    check(receipt == dict(model=name, part=part, count=len(keys), protocol=PIN,
                          base=ref["weight_sha256"], adapter=ref.get("adapter_sha256"),
                          generation=ref["generation"], manifest=plan["manifest"],
                          software={k: ref["software"][k] for k in ("torch", "transformers")},
                          rows_sha256=sha256(path)), "receipt mismatch")
    rows = read(path)
    check([r["case_id"] for r in rows] == list(keys), "reply coverage")
    return {r["case_id"]: r for r in rows}


def verify_step(row, trace, free, alternate=False):
    """Use archived tokens as the independent reference, not the runtime decision function."""
    actual, greedy = row["generated_ids"], row["raw_argmax"]
    head = trace["free_ids"]
    name = layout(head)
    check(name is not None and row["layout"] == name and layout(actual) == name, "unknown layout")
    n = len(LAYOUTS[name]) if alternate else len(STEM)
    check(len(actual) == len(greedy) and n < len(actual) <= 64 and
          all(type(i) is int and i >= 0 for i in actual + greedy), "token stream")
    check(row["position"] == n+1 and greedy[:n+1] == head[:n+1] and
          greedy[n] == row["before"], "natural history changed")
    if alternate:
        check(name != "fenced_lines", "primary layout in supplement")
        fire = head[n] == FROM
    else:
        expected, fire = choose(head, free["output"], trace["integer"]["text"])
        check(row["output"] == expected, "offline reply mismatch")
        if name == "fenced_lines":
            check(row["scores"] == trace["integer"]["branch"] and row["before"] == trace["integer"]["top"],
                  "score drift on the shared history")
    check(row["triggered"] is fire, "wrong trigger")
    changed = [i for i, (a, b) in enumerate(zip(actual, greedy, strict=True)) if a != b]
    check(changed == ([n] if fire else []) and (not fire or actual[n] == TO), "unexpected edit")
    if not fire:
        check(actual[:len(head)] == head and len(actual) == free["generated_tokens"] and
              row["output"] == free["output"], "untouched answer drift")
    scores = row["scores"]
    check(set(scores) == {"integer", "string"} and math.isfinite(row["top_score"]) and
          all(math.isfinite(s) and s <= row["top_score"] for s in scores.values()), "invalid logits")
    for choice, token in (("integer", TO), ("string", FROM)):
        if row["before"] == token:
            check(scores[choice] == row["top_score"], "winner score")
    if fire:
        check(scores["string"] > scores["integer"], "greedy tie favors token 220")


def assess(cases, keys, values, flags, pairs, mode):
    baseline, current = values["free"], values[mode]
    old = {k for k in keys if baseline[k] == cases[k]["expected"]}
    new = {k for k in keys if current[k] == cases[k]["expected"]}
    common = [k for k in keys if current[k] is not None and baseline[k] is not None]
    subset = [r for r in pairs if r["moving_ids"][0] in keys]
    added = [r["fixed_ids"] for r in subset if r[mode]["fixed_changed"] and
             not r["free"]["fixed_invalid"] and not r["free"]["fixed_changed"]]
    agreement = dict(n=len(subset), **{e: sum(r[mode][e] for r in subset) for e in EVENTS})
    return dict(n=len(keys), correct=len(new), gained=sorted(new-old), lost=sorted(old-new),
                triggered=sum(flags[mode][k] for k in keys),
                changed=sum(current[k] != baseline[k] for k in keys),
                invalid=sum(current[k] is None for k in keys),
                new_invalid=[k for k in keys if current[k] is None and baseline[k] is not None],
                common_valid=len(common), sum_abs_error=[sum(abs(v[k]-cases[k]["expected"]) for k in common)
                                                         for v in (baseline, current)],
                movement=agreement, new_fixed_changes=added)


def evaluate(groups):
    # A net count cannot compensate for a new invalid answer or new fixed-point response.
    decisions = {}
    for mode in ("live", "extended"):
        gains = {g: groups[g][mode]["correct"] > groups[g]["free"]["correct"] for g in ("bar", "line")}
        other = groups["other"][mode]
        decisions[mode] = dict(gains=gains, no_new_invalid=not other["new_invalid"],
                               no_new_fixed_change=not other["new_fixed_changes"],
                               meets=all(gains.values()) and not other["new_invalid"] and
                               not other["new_fixed_changes"])
    return decisions


def coverage(cases, answers, pairs, traces):
    """Post-hoc ceiling for a selector limited to existing answers, never used in decoding."""
    hits, missing, by_pair = {}, [], []
    for row in answers:
        k = row["case_id"]
        c = cases[k]
        if c["scene_id"] == "train-point-09":
            continue
        options = dict(row["values"])
        for kind in ("integer", "string"):
            options[kind] = observe(c, traces[k][kind]["text"])["value"]
        hits[k] = [mode for mode, value in options.items() if value == c["expected"]]
        if not hits[k]:
            missing.append(dict(case_id=k, expected=c["expected"], available=sorted(
                {v for v in options.values() if v is not None})))
    for pair in pairs:
        if pair["scene"] == "train-point-09":
            continue
        moving, fixed = [all(hits[k] for k in pair[group]) for group in ("moving_ids", "fixed_ids")]
        by_pair.append(dict(scene=pair["scene"], side=pair["side"], moving=moving, fixed=fixed,
                            all_four=moving and fixed))
    check(len(hits) == 56 and len(by_pair) == 14, "candidate coverage panel")
    return dict(n=len(hits), reachable=len(hits)-len(missing), missing=missing,
                beyond_extended=[k for k, modes in hits.items() if modes and "extended" not in modes],
                available_hits={k: modes for k, modes in hits.items() if modes}, pairs=by_pair,
                counts={g: sum(p[g] for p in by_pair) for g in ("moving", "fixed", "all_four")})


def analyze(name, cases, free, runs, estimate):
    traces = {r["case_id"]: r for r in read(OLD / "all" / (name + ".jsonl"))}
    primary = runs["all"]
    alt = runs["alternate"]
    check(all(primary[k] == r for k, r in runs["repeat"].items()), "repeat mismatch")
    report, values, flags = [], {m: {} for m in MODES}, {m: {} for m in MODES}
    for k, c in cases.items():
        row = primary[k]
        verify_step(row, traces[k], free[k])
        if k in alt:
            verify_step(alt[k], traces[k], free[k], alternate=True)
        expanded = alt.get(k, row)
        outputs = dict(free=free[k]["output"], live=row["output"], extended=expanded["output"])
        parsed = {m: observe(c, text) for m, text in outputs.items()}
        for m in MODES:
            values[m][k] = parsed[m]["value"]
        flags["free"][k] = False
        flags["live"][k] = row["triggered"]
        flags["extended"][k] = expanded["triggered"]
        report.append(dict(case_id=k, layout=row["layout"], expected=c["expected"], unit=c["unit"],
                           live=row["triggered"], extended=expanded["triggered"],
                           values={m: parsed[m]["value"] for m in MODES},
                           raw={m: parsed[m]["raw"] for m in MODES},
                           types={m: style(v)["kind"] for m, v in outputs.items()},
                           forced=observe(c, traces[k]["integer"]["text"])["value"]))
    check([k for k in cases if flags["live"][k]] == estimate["switched_ids"], "trigger set")
    pairs = []
    for orig, live, wide in zip(*(motion(cases, values[m]) for m in MODES), strict=True):
        check(orig["fixed_ids"] == live["fixed_ids"] == wide["fixed_ids"], "pair order")
        pairs.append(dict(scene=orig["scene"], side=orig["side"], moving_ids=orig["moving_ids"],
                          fixed_ids=orig["fixed_ids"], expected=orig["expected"], fixed_truth=orig["fixed_truth"],
                          free=result(orig), live=result(live), extended=result(wide)))
    groups = {}
    for group in ("all", "rain", "other", "bar", "line"):
        keys = [k for k, c in cases.items() if group == "all" or
                (group == "rain" and c["scene_id"] == "train-point-09") or
                (c["scene_id"] != "train-point-09" and group in ("other", c["chart_type"]))]
        block = groups[group] = {m: assess(cases, keys, values, flags, pairs, m) for m in MODES}
        archived = estimate["groups"][group]
        for field in ("n", "correct", "changed", "invalid", "gained", "lost", "motion", "switches"):
            target = {"motion": "movement", "switches": "triggered"}.get(field, field)
            check(archived[field] == block["live"][target], "offline count drift: " + field)
        for m in MODES:
            part = [r for r in report if r["case_id"] in keys]
            block[m]["integer_type"] = sum(r["types"][m] == "integer" for r in part)
            block[m]["raw_valid"] = sum(r["raw"][m] in ("correct", "wrong_numeric") for r in part)
            block[m]["diff_from_forced"] = [r["case_id"] for r in part if r["values"][m] != r["forced"]]
    summary = dict(groups=groups, decisions=evaluate(groups),
                   layouts=dict(Counter(r["layout"] for r in report)),
                   repeat=len(runs["repeat"]), alternate_reruns=len(alt),
                   peach=[r for r in report if r["case_id"] in PEACH])
    return summary, report, pairs, coverage(cases, report, pairs, traces)


def score(root, replay):
    check_hash(PLAN, PIN)
    plan, cases, refs, free, _ = frozen()
    previous = policy(OLD)
    check(previous == load_json(OLD / "scores/route.json"), "offline estimate drift")
    arms, movements, files, limits = {}, [], {}, {}
    for name in NAMES:
        batches = {p: records(root, name, p, plan, cases, refs[name]) for p in PARTS}
        arm, answers, pairs, limits[name] = analyze(name, cases, free[name], batches, previous["by_model"][name])
        arms[name] = arm
        movements.extend(dict(model=name, **r) for r in pairs)
        files[name + ".jsonl"] = lines(answers)
    summary = dict(models=arms, primary="live", exploratory="extended",
                   any_new_fixed_change=any(not a["decisions"]["live"]["no_new_fixed_change"]
                                            for a in arms.values()),
                   meets_for_all=all(a["decisions"]["live"]["meets"] for a in arms.values()))
    files.update({"summary.json": encode(summary), "movements.jsonl": lines(movements)})
    files["coverage.json"] = encode(dict(post_hoc=True, models=limits))
    dest = root / "scores"
    if replay:
        for name, data in files.items():
            check((dest / name).read_bytes() == data, "score mismatch: " + name)
    else:
        dest.mkdir(exist_ok=False)
        for name, data in files.items():
            (dest / name).write_bytes(data)
    for name, arm in arms.items():
        print(name, "free, live, exploratory",
              {k: [group[m]["correct"] for m in MODES] for k, group in arm["groups"].items()})
    print("Primary meets in all models:", summary["meets_for_all"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
