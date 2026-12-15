"""Audit a matched training swap. A and B always name physical images."""
import argparse
from collections import Counter
from pathlib import Path

from build_mirror import PLAN, PREVIOUS, STAGES, frozen, original, other
from build_offset import PROJECT, check, check_hash, encode, lines, load_json, sha256
from mirror_norms import audit as weight_audit
from score_small_fit import generations, nonnegative, read, training
from small_fit_metrics import SCENES, observe, summarize
from small_rain import charts

PIN = "9fa4549c2fcd52c57e482b77f2a23cc8b92f2caa15aeed62fa92bd449b899564"
SIDES = ("A", "B")


def verify_train(root, meta, fit, ref, pf, replay):
    raw = load_json(root / "train/train-receipt.json")
    check(raw["mirror_protocol_sha256"] == PIN and
          raw["wrapper_sha256"] == sha256(PROJECT / "train_mirror.py"), "mirror protocol")
    for name in ("pixels", "preflight"):
        check_hash(root / (name + ".json"), raw[name + "_sha256"])
    checks = load_json(root / "preflight.json")
    pixels = load_json(root / "pixels.json")
    check({k: v["B"] for k, v in checks.items()} == meta["mapping"], "probe mapping")
    names = {k.rsplit("-", 1)[0]: v.rsplit("-", 1)[0] for k, v in meta["mapping"].items()}
    check({k: r["B"] for k, r in pixels.items()} == names and len(names) == 16, "image mapping")
    for k, item in checks.items():
        row = fit[item["B"]]
        pix = pixels[k.rsplit("-", 1)[0]]
        check(item["supervised"] == pf["supervised_tokens_by_case"][k]+1 and
              len(item["shared_sha256"]) == 64 and item["changed_patches"] > 0, "bad input comparison")
        check(pix["changed"] > 0 and pix["outside"] == 0 and pix["chart"] == row["chart_type"] and
              pix["label"] == row["distractor_label"] and pix["values"][0] != pix["values"][1],
              "pixel evidence")
    checkpoints, stats = training(root, meta, fit, ref, pf, replay)
    old = load_json(PREVIOUS / "train/train-receipt.json")
    for a, b in zip(old["step_logs"], raw["step_logs"], strict=True):
        check(a["step"] == b["step"] and other(a["case_id"]) == b["case_id"] and
              a["supervised_tokens"] == b["supervised_tokens"], "different supervision")
    for stage in STAGES:
        check(checkpoints[stage]["parameter_sha256"] != old["checkpoints"][stage]["parameter_sha256"],
              "previous checkpoint reused")
    return checkpoints, stats


def verify_run(folder, reference, cases, adapter, manifest):
    run = load_json(folder / "run-receipt.json")
    old = load_json(reference / "run-receipt.json")
    for k in ("model_id", "revision", "weight_sha256", "software", "model_config",
              "generation", "runner_sha256"):
        check(run[k] == old[k], "inference drift: " + k)
    check(run["adapter_sha256"] == adapter and run["cases"] == old["cases"] == len(cases) and
          run["manifest_sha256"] == old["manifest_sha256"] == manifest, "wrong model or data")
    replies = read(folder / "predictions.jsonl")
    check([r["case_id"] for r in replies] == list(cases), "inference coverage")
    for r, b in zip(replies, read(reference / "predictions.jsonl"), strict=True):
        check(all(r[k] == b[k] for k in ("case_id", "image_grid_thw", "input_tokens")) and
              0 < r["generated_tokens"] <= run["generation"]["max_new_tokens"] and
              nonnegative(r["generation_seconds"]), "wrong prompt metadata")
    return {r["case_id"]: r["output"] for r in replies}


def physical(key):
    return SIDES[int(key.split("-")[-2][-1])]


def crossover(cases, base, train_a, train_b):
    # Each physical image is scored twice: after training on its side and
    # after training on the opposite side. These are repeated measures.
    cells = {}
    for side in SIDES:
        counts = Counter()
        for k, row in cases.items():
            if physical(k) != side:
                continue
            x, y = train_a[k], train_b[k]
            seen, unseen = (x, y) if side == "A" else (y, x)
            counts["n"] += 1
            counts["base"] += base[k] == row["expected"]
            counts["seen"] += seen == row["expected"]
            counts["opposite"] += unseen == row["expected"]
            counts["seen_only"] += seen == row["expected"] and unseen != row["expected"]
            counts["opposite_only"] += unseen == row["expected"] and seen != row["expected"]
            counts["different_value"] += x != y
            counts["invalid_either"] += x is None or y is None
        cells[side] = dict(counts)
    # Sum explicitly to preserve zero counts.
    cells["both_sides"] = {k: cells["A"][k] + cells["B"][k] for k in cells["A"]}
    return cells


def motion(cases, values):
    report = []
    for sid in SCENES:
        moving = cases[sid + "-00-high"]["target_role"]
        fixed = "low" if moving == "high" else "high"
        for d, side in enumerate(SIDES):
            ids = [sid + "-" + str(t) + str(d) + "-" for t in (0, 1)]
            m = [values[k + moving] for k in ids]
            f = [values[k + fixed] for k in ids]
            truth = [cases[k + moving]["expected"] for k in ids]
            anchor = [cases[k + fixed]["expected"] for k in ids]
            check(anchor[0] == anchor[1] and abs(truth[0]-truth[1]) == 1, "wrong motion")
            report.append(dict(scene=sid, side=side, moving_ids=[k+moving for k in ids],
                               fixed_ids=[k+fixed for k in ids], expected=truth, observed=m,
                               fixed_truth=anchor, fixed_values=f, moving_both=m == truth, fixed_both=f == anchor,
                               fixed_changed=None not in f and f[0] != f[1], invalid=None in m + f,
                               all_four=m == truth and f == anchor))
    return report


def compare(cases, old, new):
    check(old["base"] == new["base"], "baseline changed")
    by_arm = {"base": old["base"]}
    assessments, summaries = {}, {}
    for side, outputs in zip(SIDES, (old, new), strict=True):
        report, _ = summarize(cases, outputs)
        summaries["base"] = report["arms"]["base"]
        assessments[side] = dict(expand=report["expand"], checks={
            "A": report["checks"]["fit"], "B": report["checks"]["control"]})
        for stage in STAGES:
            by_arm[side + "_" + stage] = outputs[stage]
            summaries[side + "_" + stage] = report["arms"][stage]
    values, panel, all_motion, changes = {}, {}, [], []
    for arm, texts in by_arm.items():
        stats = summaries[arm]
        observed = {k: observe(cases[k], v) for k, v in texts.items()}
        values[arm] = {k: r["value"] for k, r in observed.items()}
        rows = motion(cases, values[arm])
        all_motion.extend(dict(arm=arm, **r) for r in rows)
        panel[arm] = dict(pairs=stats["pairs"])
        for side, name in (("A", "fit"), ("B", "control")):
            subset = [r for r in rows if r["side"] == side]
            item = panel[arm][side] = stats[name]
            for field in ("moving_both", "fixed_both", "fixed_changed", "all_four", "invalid"):
                item[field] = [r["scene"] for r in subset if r[field]]
            check(len(item["moving_both"]) == item["target_moves"]["both"], "motion mismatch")
            keys = [k for k in cases if physical(k) == side]
            item["changed_text"] = sum(texts[k] != old["base"][k] for k in keys)
            item["changed_value"] = sum(values[arm][k] != values["base"][k] for k in keys)
    for key, row in cases.items():
        changes.append(dict(case_id=key, side=physical(key), expected=row["expected"], unit=row["unit"],
                            observed={k: v[key] for k, v in values.items()}))
    matched = {s: crossover(cases, values["base"], values["A_"+s], values["B_"+s]) for s in STAGES}
    return dict(arms=panel, decisions=assessments, matched=matched, primary="e4"), changes, all_motion


def rain(root, weights, old, new):
    source = PREVIOUS / "rain"
    cases, meta = charts(saved=load_json(source / "inputs.json"))
    ref = source / "base"
    base = {r["case_id"]: r["output"] for r in read(ref / "predictions.jsonl")}
    a = verify_run(source / "e4", ref, cases, weights["A"], meta["manifest_sha256"])
    b = verify_run(root / "rain/e4", ref, cases, weights["B"], meta["manifest_sha256"])
    data = {"base": base, "A_e4": a, "B_e4": b}
    anchors = meta["anchors"]
    details, summary = [], {}
    for arm, texts in data.items():
        original_texts = {"base": old["base"], "A_e4": old["e4"], "B_e4": new["e4"]}[arm]
        check(all(texts[k] == original_texts[v] for k, v in anchors.items()), "rain anchor mismatch")
        values = {k: observe(cases[k], v)["value"] for k, v in texts.items()}
        if arm == "base":
            baseline = values
        novel = cases.keys() - anchors.keys()
        gained = sorted(k for k in novel if values[k] == cases[k]["expected"] != baseline[k])
        lost = sorted(k for k in novel if values[k] != cases[k]["expected"] == baseline[k])
        correct = sum(values[k] == cases[k]["expected"] for k in novel)
        counts = {str(m): sum(values[k] == m for k, v in cases.items() if v["expected"] == m)
                  for m in (38, 39, 40)}
        groups = {}
        for k, c in cases.items():
            _, april, may, june, _ = c["values"]
            groups.setdefault((april, june), {})[may] = values[k]
        check(len(groups) == 20 and all(set(g) == {38, 39, 40} for g in groups.values()), "grid")
        summary[arm] = dict(correct_excluding_anchors=correct, n=len(novel), gained=gained, lost=lost,
                            all_three=sum(all(k == v for k, v in g.items()) for g in groups.values()),
                            by_may=counts, invalid=sum(x is None for x in values.values()))
        for k, c in cases.items():
            if arm == "base":
                details.append(dict(case_id=k, anchor=anchors.get(k), expected=c["expected"]))
        for row in details:
            row[arm] = values[row["case_id"]]
    return dict(summary=summary, rows=details)


def openings(root):
    from mirror_openings import HEADERS, NAMES, inputs, provenance

    cases, refs, free = inputs(root)
    receipt = load_json(root / "openings-receipt.json")
    paths = receipt["paths"]
    check(receipt == dict(provenance(refs), paths=paths, raw_sha256=sha256(root / "openings.jsonl")),
          "opening provenance")
    stem = [73594, 2236, 198, 515, 220, 330, 9217, 788]
    check(paths == {"integer": stem+[220], "string": stem+[330]}, "unexpected token contrast")
    rows = read(root / "openings.jsonl")
    check([(r["model"], r["case_id"]) for r in rows] == [(n, k) for n in NAMES for k in cases],
          "opening order")
    details, summary = [], {}
    for row in rows:
        model, k = row["model"], row["case_id"]
        case = cases[k]
        original_text = free[model][k]
        actual = "string" if original_text.startswith(HEADERS["string"]) else "integer"
        check(row[actual]["text"] == original_text, "observed path did not reproduce")
        branch = row[actual]["branch"]
        check(all(row[t]["branch"] == branch and row[t]["top"] == paths[actual][-1] and
                  row[t]["text"].startswith(HEADERS[t]) and branch[actual] >= branch[t]
                  for t in HEADERS), "inconsistent branch scores")
        results = {mode: observe(case, row[mode]["text"])["value"] for mode in HEADERS}
        details.append(dict(model=model, case_id=k, expected=case["expected"], actual=actual,
                            margin=branch["integer"] - branch["string"], **results))
    for name in NAMES:
        group = [r for r in details if r["model"] == name]
        summary[name] = dict(n=len(group), changed=sum(r["integer"] != r["string"] for r in group),
            free=sum(r[r["actual"]] == r["expected"] for r in group),
            integer=sum(r["integer"] == r["expected"] for r in group),
            string=sum(r["string"] == r["expected"] for r in group),
            invalid=sum(r[t] is None for t in HEADERS for r in group),
            tied=sum(r["margin"] == 0 for r in group))
    matched = {}
    for mode in HEADERS:
        matched[mode] = sum(len({r[mode] for r in details if r["case_id"] == k}) == 1 for k in cases)
    return dict(summary=summary, matched_values_across_models=matched, rows=details)


def score(root, replay):
    check_hash(PLAN, PIN)
    meta, _, cases, fit, ref, pf = frozen()
    source_meta, _, _, source_fit, *_ = original()
    source_ck, source_train = training(PREVIOUS, source_meta, source_fit, ref, pf, True)
    old = generations(PREVIOUS, cases, source_meta, source_ck, pf)
    checkpoints, stats = verify_train(root, meta, fit, ref, pf, replay)
    new = dict(base=old["base"])
    for stage in (*STAGES, "repeat"):
        ck = checkpoints["e4" if stage == "repeat" else stage]["artifact_sha256"]
        new[stage] = verify_run(root / "run" / stage, PREVIOUS / "run/base", cases, ck,
                                meta["manifest_sha256"]["combined.jsonl"])
    check(new.pop("repeat") == new["e4"] and all(x["generated_tokens"] == y["generated_tokens"] for x, y in
          zip(read(root / "run/repeat/predictions.jsonl"), read(root / "run/e4/predictions.jsonl"), strict=True)),
          "different e4 reload")
    summary, rows, motions = compare(cases, old, new)
    weights = {"A": source_ck["e4"]["artifact_sha256"], "B": checkpoints["e4"]["artifact_sha256"]}
    panel = rain(root, weights, old, new)
    summary.update(training={"A": source_train, "B": stats}, reload_matches=len(cases),
                   updates=weight_audit(root), rain=panel["summary"])
    condition = openings(root)
    summary["openings"] = condition["summary"]
    files = {"summary.json": encode(summary), "readings.jsonl": lines(rows), "movements.jsonl": lines(motions),
             "rain.json": encode(panel), "openings.json": encode(condition)}
    dest = root / "scores"
    if replay:
        for name, blob in files.items():
            check((dest / name).read_bytes() == blob, "replay mismatch: " + name)
    else:
        dest.mkdir(exist_ok=False)
        for name, blob in files.items():
            (dest / name).write_bytes(blob)
    print("A/B correct:", {a: [r[s]["correct"] for s in SIDES] for a, r in summary["arms"].items()})
    print("e4 crossover:", summary["matched"]["e4"]["both_sides"])
    print("Expand:", {a: r["expand"] for a, r in summary["decisions"].items()})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
