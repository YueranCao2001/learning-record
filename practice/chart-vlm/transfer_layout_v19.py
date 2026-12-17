"""Freeze transfer only after v19 shift or v20 pair passes its registered development checks.

Reuse v11/v12 prompts, ranks and gaps. This panel can veto a candidate, never
select one. The final result only authorizes a separate independent evaluation.
"""
import argparse
from pathlib import Path
from random import Random
import re

from build_panel_v12 import MANIFEST, exclude_seen, historical_pairs, rank_order
from build_point_v18 import DAY, P, V8, all_pairs, check, encode, history, lines, load, read, sha
from build_triangle_v11 import SCENES, design as templates
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dev import read_cases
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive
from score_stop_v7 import PANELS, compare, exact_reload, regression_ok

ARM = "shift"
SIZES = {"axis": 48, "labels": 48, "probes": 96}
RULES = {"axis_only_difference.strict_correct", "difference.strict_correct",
         "read.strict_correct", "read.answer_correct", "numeric.unit_correct",
         "probes.answer_correct", "probes.unit_correct"}


def authorize(dev, arm=ARM):
    check(dev["may_check_transfer"] is True and dev["candidate"] == arm, "transfer locked")
    screen = dev["original"]["checks"][arm]
    tests = screen["changes"]
    check(screen["eligible"] is True and tests.keys() == RULES
          and all(v["passed"] is True for v in tests.values()), "development failed")
    protect = dev["protection"]
    check(protect[arm]["schema"] >= 23 and protect[arm]["highest"] >= protect["base"]["highest"],
          "development protections failed")
    adapter = dev["adapters"][arm]
    check(set(adapter) == {"adapter_model.safetensors", "adapter_config.json"} and
          all(re.fullmatch("[0-9a-f]{64}", x) for x in adapter.values()), "invalid adapter identity")
    return adapter


def previous_root(root):
    candidates = [root.parent/name for name in ("layout-v19-run", "layout-v19")]
    found = [p for p in candidates if (p/"scores/dev.json").is_file()]
    check(len(found) == 1, "expected one completed v19 run")
    return found[0]


def inputs(root, arm=ARM):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), arm)
    from train_layout_v19 import development as screen19
    from probe_layout_v19 import verify
    check(arm in (ARM, "pair"), "unregistered arm")
    if arm == ARM:
        dev = screen19(root, True)
        layout = root
        parent = V8/"data/manifest.jsonl"
        check(sha(parent) == load(V8/"train/local/train-receipt.json")["manifest_sha256"],
              "parent manifest")
    else:
        from train_pair_v20 import development as screen20
        dev = screen20(root, True)
        layout = previous_root(root)
        # All v4 paired, name, anchor and read rehearsal images come from this pool.
        parent = DAY/"response-v4/data/manifest.jsonl"
        check(sha(parent) == "6c0259d2b012e345f29a37ee465902af32bd2c5c0a219cb683f38b5e367e68be",
              "parent manifest")
        old = screen19(layout, True)
        check(not old["may_check_transfer"] or (layout/"transfer/data"/MANIFEST).exists(),
              "v19 pending transfer")
    check(authorize(dev, arm) == adapter and encode(dev) == path.read_bytes(), "development replay changed")
    verify(layout)
    paths = history() + [DAY/"point-v18"/f for f in (
        "data/point.jsonl", "data/difference.jsonl", "data/probe.jsonl",
        "data/mixed.jsonl", "data/readback.jsonl", "layout/data/manifest.jsonl")]
    check(len(set(paths)) == len(paths) == 82, "historical inventory")
    current = [root/"data"/f"{k}.jsonl" for k in ("repeat", arm)]
    layout_files = [layout/"probe/data/manifest.jsonl"]
    sources = ["build_triangle_v11", "build_panel_v12", "build_prompt_v10", "build_transfer_v6",
               "build_release_data", "build_difference_v3", "probe_layout_v19", "train_layout_v19",
               "score_prompt_v10", "score_transfer_v6", "format_chart_output", "score_difference_v2"]
    if arm == "pair":
        sources.append("train_pair_v20")
        layout_files.extend(layout/"data"/f"{k}.jsonl" for k in ("repeat", ARM))
        if (layout/"transfer").exists():
            panel(layout)
            layout_files.append(layout/"transfer/data"/MANIFEST)
    train = [q for f in (parent, *current) for q in read(f)]
    prior = [q for f in paths + current + layout_files for q in read(f)]
    record = dict(development=sha(path), candidate=arm, adapter=adapter, script=sha(Path(__file__)),
                  history={f.relative_to(P).as_posix(): sha(f) for f in paths},
                  parent_pool=sha(parent), layout={f.relative_to(layout).as_posix(): sha(f) for f in layout_files},
                  current={f.relative_to(root).as_posix(): sha(f) for f in current},
                  dependencies={name: sha(P/(name+".py")) for name in sources})
    return prior, train, record


def cooccurrences(rows):
    return {pair for q in rows if "values" in q for pair in all_pairs(q["values"])}


def replacements(ref, positions, blocked, seen, avoid, rng):
    """Propose translations without changing any of the three difference answers."""
    step = ref["tick_step"]
    h, m, l = ref["triplet"]
    spare = [k for k in rank_order(ref) if k not in positions]
    below = sum(ref["values"][k] < l for k in spare)
    check(len(spare) == 2 and all(ref["values"][k] < l or ref["values"][k] > h for k in spare),
          "expected two outside distractors")
    options = []
    for delta in range(1-l, 8*step-h):
        targets = [x + delta for x in (h, m, l)]
        pairs = all_pairs(targets)
        if not delta or any(x % step == 0 for x in targets) or pairs & blocked:
            continue
        # Out-of-triplet extrema preserve the original rank of all five points.
        low = list(range(2, targets[2]-2))
        high = list(range(targets[0]+3, 8*step-1))
        if len(low) < below or len(high) < 2-below:
            continue
        for _ in range(32):
            others = sorted(rng.sample(low, below) + rng.sample(high, 2-below))
            values = [0]*5
            for pos, value in zip([*positions, *spare], targets+others, strict=True):
                values[pos] = value
            if tuple(values) in seen or any(a == b for a, b in zip(ref["values"], values, strict=True)):
                continue
            if others[1]-others[0] < 3:
                continue
            options.append((len(pairs & avoid), values, pairs))
            break
    rng.shuffle(options)
    return sorted(options, key=lambda item: item[0])


def assign(choices, taken=frozenset()):
    """Resolve pair collisions across scenes, starting with the least flexible."""
    if not choices:
        return {}
    scene = min(choices, key=lambda i: len(choices[i]))
    for _, values, pairs in choices[scene]:
        if pairs & taken:
            continue
        rest = {k: v for k, v in choices.items() if k != scene}
        solution = assign(rest, taken | pairs)
        if solution is not None:
            return {scene: values, **solution}
    return None


def design(prior, train, *, version="v19", seed=191217):
    old = templates()
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    blocked = historical_pairs(prior) | cooccurrences(train)
    avoid = cooccurrences(prior)
    rng = Random(seed)
    choices = {r["scene"]: replacements(r, SCENES[r["scene"]-1][1], blocked, seen, avoid, rng)
               for r in old[::12]}
    check(len(choices) == 16 and all(choices.values()), "no admissible scene")
    series = assign(choices)
    check(series is not None, "could not isolate all scenes")
    rows = []
    for ref in old:
        values = series[ref["scene"]]
        triple = [values[i] for i in SCENES[ref["scene"]-1][1]]
        row = dict(ref, values=values, triplet=triple)
        check(rank_order(row) == rank_order(ref), "changed rank")
        for key in ("case_id", "image_id", "image_path", "pair_id"):
            row[key] = ref[key].replace("triangle-v11-", f"triangle-{version}-")
        if ref["task"] == "difference":
            hi, lo = row["operands"] = [values[i] for i in row["indices"]]
            check(hi-lo == ref["expected"], "changed difference")
        else:
            row["expected"] = triple[("h", "m", "l").index(ref["role"])]
        rows.append(row)
    check(len(rows) == len({q["case_id"] for q in rows}) == 192, "transfer coverage")
    targets = {tuple(r["operands"]) for r in rows if r["task"] == "difference"}
    check(len(targets) == 48 and not targets & blocked, "transfer pair contamination")
    return rows, dict(training_cooccurrences=0,
                      previous_chart_cooccurrences=sorted(map(list, targets & avoid)))


def render_panel(folder, rows, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group: s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True, exist_ok=False)
    for q in rows[::6]:
        src, step = sources[q["source_group"]], q["tick_step"]
        check([src.labels[i] for i in q["indices"]] == q["operand_labels"] and
              q["unit"] == src.unit and q["color"] in palette, "renderer drift")
        layout = Layout(q["template_family"], size, plot, step, 8*step, q["value_labels"], step == 20, bg)
        render(folder/q["image_path"], q["chart_type"], src, layout, q["values"], q["color"], font)
    return {"font": sha(font), "pillow": PIL.__version__}


def panel(root, font=None, *, arm=ARM):
    prior, train, sources = inputs(root, arm)
    version, seed = ("v19", 191217) if arm == ARM else ("v20", 201217)
    rows, extra = design(prior, train, version=version, seed=seed)
    folder = root/"transfer/data"
    audit = folder/"audit.json"
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        rebuild = root/"transfer/rebuild"
        env = render_panel(folder, rows, font)
        check(render_panel(rebuild, rows, font) == env, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k, v in images.items()), "rebuild mismatch")
    else:
        env = load(audit)["environment"]
        images = {r["image_path"]: r["image_sha256"] for r in read(folder/MANIFEST)}
        if (folder/"images").exists():
            for r in rows[::6]:
                k = r["image_path"]
                check(sha(folder/k) == images[k], "transfer image changed")
    check(len(images) == len(set(images.values())) == 32 and
          all(re.fullmatch("[0-9a-f]{64}", h) for h in images.values()), "image coverage")
    manifest = [dict(r, image_sha256=images[r["image_path"]]) for r in rows]
    coverage = exclude_seen(manifest, prior)
    archive(folder, {MANIFEST: lines(manifest)}, font is None)
    result = dict(scope="Training-source transfer veto only. No candidate selection or release.",
                  environment=env, sources=sources, manifest=sha(folder/MANIFEST), **coverage, **extra)
    archive(folder, {"audit.json": encode(result)}, font is None)
    return result


def summarize(rows, arm=ARM, sizes=SIZES):
    ids = [r["case_id"] for r in rows]
    check(len(set(ids)) == len(ids) == sum(sizes.values()), "unpaired transfer rows")
    sections = {
        "axis": [r for r in rows if r["task"] == "difference" and r["value_labels"] is False],
        "labels": [r for r in rows if r["task"] == "difference" and r["value_labels"] is True],
        "probes": [r for r in rows if r["task"] == "read"],
    }
    report = {}
    for name, part in sections.items():
        check(len(part) == sizes[name], "transfer stratum: "+name)
        report[name] = {"n": len(part)}
        for mode in ("formatted", "raw"):
            flags = {k: {q["case_id"]: q["outputs"][k][mode]["status"] == "correct" for q in part}
                     for k in ("base", arm)}
            report[name][mode] = dict(correct={k: sum(v.values()) for k, v in flags.items()},
                                      changes=changes(flags["base"], flags[arm]))
    checks = {}
    for name in sections:
        result = report[name]["formatted"]["correct"]
        checks[name] = result[arm] >= result["base"]
    return dict(metrics=report, transfer_checks=checks, may_check_reload=all(checks.values()))


def run_panel(root, audit, replay, arm=ARM):
    check(audit["sources"]["candidate"] == arm, "candidate drift")
    folder = root/"transfer"
    manifest = folder/"data"/MANIFEST
    check(sha(manifest) == audit["manifest"] and sha(REFERENCE) == REF_SHA, "run inputs changed")
    cases = read_cases(manifest)
    adapter = audit["sources"]["adapter"]
    scores, runs = {}, {}
    for name, artifact in (("base", None), (arm, adapter)):
        scores[name], layout, runs[name] = read_run(folder/name, cases, load(REFERENCE), artifact, manifest)
        if name == "base":
            reference = layout
        check(layout == reference, "unequal prompt lengths")
    rows = [dict(q, outputs={name: table[k] for name, table in scores.items()}) for k, q in cases.items()]
    report = dict(scope=audit["scope"], audit=sha(folder/"data/audit.json"), adapter=adapter,
                  candidate=arm, runs=runs, **summarize(rows, arm))
    archive(root/"scores", {"transfer.json": encode(report), "transfer.jsonl": lines(rows)}, replay)
    for k, v in report["metrics"].items():
        print(k, v["formatted"]["correct"], "of", v["n"])
    print("Transfer", report["transfer_checks"])
    return report


def reload_check(root, transfer, replay):
    check(transfer["may_check_reload"] is True, "transfer failed")
    arm, adapter = transfer["candidate"], transfer["adapter"]
    result = exact_reload(root/"dev"/arm, root/"repeat", adapter)
    report = dict(transfer=sha(root/"scores/transfer.json"), candidate=arm, adapter=adapter,
                  repeat=result, may_check_regression=not result["changed"])
    archive(root/"scores", {"reload.json": encode(report)}, replay)
    print("Reload changes", result["changed"])
    return report


def regression(root, reload, replay):
    check(reload["may_check_regression"] is True, "reload failed")
    verdicts, files = {}, {}
    for name, (data, base) in PANELS.items():
        report, paired, gaps = compare(data, base, root/"regression"/name, reload["adapter"])
        verdicts[name] = regression_ok(report)
        files.update({name+".json": encode(report), name+".jsonl": lines(paired),
                      name+"-gaps.jsonl": lines(gaps)})
        if not verdicts[name]:
            break
    result = dict(reload=sha(root/"scores/reload.json"), adapter=reload["adapter"], regression=verdicts,
                  may_open_fresh=verdicts.keys() == PANELS.keys() and all(verdicts.values()))
    files["regression.json"] = encode(result)
    archive(root/"scores", files, replay)
    print("Regression", verdicts, "May open fresh", result["may_open_fresh"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--v20", action="store_true", help="expect the independent pair candidate, not shift")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--font", type=Path)
    actions.add_argument("--score", action="store_true")
    actions.add_argument("--reload", action="store_true")
    actions.add_argument("--regression", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.font and args.replay:
        parser.error("cannot render in replay mode")
    arm = "pair" if args.v20 else ARM
    frozen = panel(args.root, args.font, arm=arm)
    print("Transfer manifest", frozen["manifest"])
    if args.score or args.reload or args.regression:
        transfer = run_panel(args.root, frozen, args.replay or not args.score, arm)
        if args.reload or args.regression:
            reload = reload_check(args.root, transfer, args.replay or args.regression)
            if args.regression:
                regression(args.root, reload, args.replay)
