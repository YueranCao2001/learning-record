"""Recompute exact readings, route checks and movement contrasts from text records."""
import argparse
import math
from collections import Counter
from pathlib import Path

from build_offset import check, check_hash, encode, lines, load_json, sha256
from opening_motion import MODES, summarize_motion
from run_openings import HEADERS, MIRROR, NAMES, PATHS, PLAN, PREVIOUS, checked, read, route
from small_fit_metrics import observe

PIN = "2bdd591f620f804085a45436be842e3b57bfdfd9bfa392d00dd11ecd8b24742d"
REFERENCES = ("string", "free")


def records(root, name, part, keys, ref):
    path = root / part / (name + ".jsonl")
    receipt = load_json(path.with_suffix(".json"))
    check(receipt == dict(protocol_sha256=PIN, model=name, part=part, n=len(keys),
                          base=ref["weight_sha256"], adapter=ref.get("adapter_sha256"),
                          software={k: ref["software"][k] for k in ("torch", "transformers")},
                          rows_sha256=sha256(path)), "inference provenance")
    results = read(path)
    check([r["case_id"] for r in results] == list(keys), "missing, duplicate or shuffled reply")
    return {r["case_id"]: r for r in results}


def inspect(case, row, free):
    branch = row["integer"]["branch"]
    top = row["integer"]["top"]
    check(set(branch) == set(HEADERS) and all(math.isfinite(v) for v in branch.values()) and
          type(top) is int and top >= 0, "bad logits")
    selected = route(free)
    ids = row["free_ids"]
    check(len(ids) == 9 and all(type(x) is int and x >= 0 for x in ids), "bad free ids")
    check(next((t for t, path in PATHS.items() if ids == path), "outside") == selected,
          "answer prefix mismatch")
    for mode, header in HEADERS.items():
        x = row[mode]
        check(x["text"].startswith(header) and x["branch"] == branch and x["top"] == top,
              "different shared context")
        if top == PATHS[mode][-1]:
            check(branch[mode] == max(branch.values()), "non-maximal choice")
    if selected != "outside":
        check(row[selected]["text"] == free and top == PATHS[selected][-1], "free path drift")
    outputs = dict(free=free, **{m: row[m]["text"] for m in HEADERS})
    observed = {m: observe(case, text) for m, text in outputs.items()}
    return dict(case_id=case["case_id"], scene=case["scene_id"], chart=case["chart_type"],
                expected=case["expected"], unit=case["unit"], route=selected,
                margin=branch["integer"] - branch["string"], top=top,
                values={m: r["value"] for m, r in observed.items()},
                raw={m: r["raw"] for m, r in observed.items()})


def anchor_rows(name):
    anchors = load_json(PREVIOUS / "rain/inputs.json")["anchors"]
    subset = {anchors[r["case_id"]]: {m: r[m] for m in HEADERS} for r in read(MIRROR / "openings.jsonl")
              if r["model"] == name and r["case_id"] in anchors}
    check(len(subset) == 4, "missing anchors")
    return subset


def verify_model(root, name, plan, cases, ref, original):
    batch = records(root, name, "all", cases, ref)
    duplicate = records(root, name, "repeat", plan["repeat"], ref)
    check(all(batch[k] == v for k, v in duplicate.items()), "new-process repeat changed")
    for k, pair in anchor_rows(name).items():
        check(all(batch[k][m] == pair[m] for m in HEADERS), "previous rain reply or score drift")
    return [inspect(case, batch[k], original[k]["output"]) for k, case in cases.items()]


def correct(row, mode):
    return row["values"][mode] == row["expected"]


def contrast(rows, reference):
    gained = lost = invalid = changed = old_abs = new_abs = common = 0
    for r in rows:
        old = r["values"][reference]
        new = r["values"]["integer"]
        gained += new == r["expected"] != old
        lost += old == r["expected"] != new
        invalid += old is not None and new is None
        if old is not None and new is not None:
            common += 1
            old_abs += abs(old - r["expected"])
            new_abs += abs(new - r["expected"])
            changed += new != old
    return dict(gained=gained, lost=lost, net=gained-lost, newly_invalid=invalid,
                common_valid=common, changed_among_valid=changed,
                sum_absolute_error=[old_abs, new_abs], improved=gained > lost and invalid == 0)


def table(rows):
    report = dict(n=len(rows), routes=dict(Counter(r["route"] for r in rows)),
                  tied=sum(r["margin"] == 0 for r in rows))
    for mode in MODES:
        report[mode] = dict(correct=sum(correct(r, mode) for r in rows),
                            invalid=sum(r["values"][mode] is None for r in rows),
                            raw_invalid=sum(r["raw"][mode] not in ("correct", "wrong_numeric") for r in rows))
    for ref in REFERENCES:
        report["integer_vs_" + ref] = contrast(rows, ref)
    return report


def matched_scope(rows):
    # Describe the observed prefix separately. This split uses the original
    # generated text only, and never selects the more accurate forced branch.
    out = {}
    for mode in (*HEADERS, "outside"):
        part = [r for r in rows if r["route"] == mode]
        out[mode] = dict(n=len(part), correct={m: sum(correct(r, m) for r in part) for m in MODES},
                         integer_vs_free=contrast(part, "free"))
    return out


def describe(plan, rows):
    keys = {r["case_id"] for r in rows}
    groups = {k: set(v) for k, v in plan["groups"].items()}
    check(set.union(*groups.values()) == keys and sum(map(len, groups.values())) == len(rows), "partition")
    groups.update(all=keys, other=keys - groups["rain"])
    selection = {k: [r for r in rows if r["case_id"] in ids] for k, ids in groups.items()}
    tallies = {k: table(subset) for k, subset in selection.items()}
    scenes = {}
    for scene in sorted({r["scene"] for r in rows}):
        subset = [r for r in rows if r["scene"] == scene]
        scenes[scene] = dict(correct={m: sum(correct(r, m) for r in subset) for m in MODES},
                             invalid={m: sum(r["values"][m] is None for r in subset) for m in MODES},
                             outside=sum(r["route"] == "outside" for r in subset))
    stability, decision = {}, {}
    for ref in REFERENCES:
        label = "integer_vs_" + ref
        flags = {}
        stability[label] = {}
        for stratum in plan["decision"]["strata"]:
            sub = selection[stratum]
            flags[stratum] = tallies[stratum][label]["improved"]
            # Descriptive sensitivity only. Omitting a scene never changes the decision.
            stability[label][stratum] = {s: contrast([r for r in sub if r["scene"] != s], ref)["net"]
                                          for s in sorted({r["scene"] for r in sub})}
        decision[label] = dict(by_chart=flags, both=all(flags.values()))
    return dict(groups=tallies, scenes=scenes, drop_one_scene_net=stability,
                free_route_other=matched_scope(selection["other"]), decision=decision)


def score(root, replay):
    check_hash(PLAN, PIN)
    plan, cases, refs, free, _ = checked()
    separate, tallies, paired, movements = {}, {}, {}, []
    files = {}
    for name in NAMES:
        rows = separate[name] = verify_model(root, name, plan, cases, refs[name], free[name])
        files[name + ".jsonl"] = lines(rows)
        tallies[name] = describe(plan, rows)
        values = {m: {r["case_id"]: r["values"][m] for r in rows} for m in MODES}
        paired[name], detail = summarize_motion(cases, values)
        movements.extend(dict(model=name, **r) for r in detail)
    agreeing = {}
    for mode in MODES:
        groups = zip(*(separate[n] for n in NAMES), strict=True)
        agreeing[mode] = [triple[0]["case_id"] for triple in groups if
                          len({r["values"][mode] for r in triple}) > 1 or
                          any(r["values"][mode] is None for r in triple)]
    summary = dict(by_model=tallies, unequal_or_invalid_ids=agreeing, primary=plan["decision"]["primary"],
                   per_model=dict(questions=len(cases), repeat_pairs=len(plan["repeat"]), rain_anchors=4))
    files.update({"summary.json": encode(summary), "motion.json": encode(paired),
                  "motion.jsonl": lines(movements)})
    dest = root / "scores"
    if replay:
        for name, blob in files.items():
            check((dest / name).read_bytes() == blob, "score drift: " + name)
    else:
        dest.mkdir(exist_ok=False)
        for name, blob in files.items():
            (dest / name).write_bytes(blob)
    for name, result in tallies.items():
        print(name, "free, integer, string", {k: [result["groups"][k][m]["correct"] for m in MODES]
                                              for k in ("bar", "line", "rain")})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
