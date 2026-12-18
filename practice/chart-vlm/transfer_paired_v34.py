"""V34 joint transfer veto, with frozen v33 templates and v33 equation parent.

Before adding v34, scenes 2, 3, 4, 7 and 8 have zero legal triples at 10
or 12 intervals. At 14 and 15 the five scenes share just 3 and 6 eligible
pairs respectively, for 15 required targets. Try each common length in
order, then allow 16 without changing ranks, gap strata or gates.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_borrow_v33 as previous
import transfer_teacher_v29 as teacher
from transfer_digit_v27 import (
    MANIFEST, P, SCENES, SEED, archive, authorize, check, choose, cooccurrences,
    encode, exclude_seen, exposure, historical_pairs, inventory, lines, load, options,
    rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha,
)

ARM = "joint"
PLAN = P/"paired-plan-v34.json"
V33 = P/"results/2026-12-17/borrow-v33"
TEMPLATES = V33/"transfer/data"/MANIFEST
TRAIN = V33/"data/manifest.jsonl"
PROBE = V33/"data/probe.jsonl"
INTERVALS = (*previous.INTERVALS,16)
DECISION_PIN = "cdeb8824a5c4449c8f5653af5ecbb14ac931db51cfcd777efe6cca47040f1f26"
REGRESSION_PIN = "b2ac0dcb33eac673708222e94d6fe9a424c48af2c504765cb0ef28b181438d5a"
SCRIPT_PIN = "9792a92a039e4a4b7964f1f9928368a8aff502c27cc8aa3b6e674cd1ab5ebb7c"


def provenance(parent):
    """Replay the chain through v33 without rerunning a transfer or any model."""
    decision = V33/"scores/transfer.json"
    audit = TEMPLATES.parent/"audit.json"
    dev = V33/"scores/dev.json"
    receipt = V33/"train/equation/train-receipt.json"
    reload_path = V33/"scores/reload.json"
    regression_path = V33/"scores/regression.json"
    verdict, chart, report, record = map(load,(decision,audit,dev,receipt))
    links = chart["sources"]
    check(sha(decision)==DECISION_PIN and sha(audit)==verdict["audit"]
          and verdict["may_check_reload"] is True and sha(TEMPLATES)==chart["manifest"]
          and sha(dev)==links["development"] and sha(receipt)==report["receipts"]["equation"]
          and sha(previous.PLAN)==links["plan"]==report["plan"]==record["plan"]
          and sha(P/"transfer_borrow_v33.py")==links["script"]==SCRIPT_PIN, "v33 source drift")
    check(verdict["candidate"]==record["arm"]=="equation" and
          parent==verdict["adapter"]==report["adapters"]["equation"]==record["artifact_sha256"]
          and report["adapters"]["parent"]==record["parent"], "wrong parent")
    earlier = previous.provenance(record["parent"])
    check(all(links[k]==v for k,v in earlier.items()), "inherited source drift")
    repeat, result = map(load,(reload_path, regression_path))
    check(sha(regression_path)==REGRESSION_PIN and sha(reload_path)==result["reload"]
          and repeat["transfer"]==DECISION_PIN and repeat["may_check_regression"] is True
          and result["adapter"]==repeat["adapter"]==parent and result["may_open_fresh"] is False
          and result["regression"]=={"v3":True,"v4":True,"v5":False}, "v33 verdict drift")
    check(sha(TRAIN)==record["manifest_sha256"]==links["training"]["manifest.jsonl"] and
          sha(PROBE)==links["training"]["probe.jsonl"] and
          sha(V33/"data/audit.json")==links["training_audit"], "v33 chart drift")
    inherited = {k:earlier[k] for k in ("v28_screen","v28_sources","v29_sources","v30_sources",
                                        "v31_sources","v31_audit","v32_sources","v32_pixel")}
    return dict(**inherited, parent_receipt=sha(receipt), previous_transfer=sha(decision),
                previous_audit=sha(audit), templates=sha(TEMPLATES), previous_regression=REGRESSION_PIN,
                v33_sources={p.relative_to(V33).as_posix():sha(p) for p in (TRAIN,PROBE,TEMPLATES)})


def current_rows(root, plan):
    """Replay both manifests, including probe images that never entered training."""
    from build_paired_v34 import build
    train, probe, _ = build(root)
    data = root/"data"
    check(sha(data/"audit.json")==plan["audit"], "v34 audit drift")
    current, signatures = [], {}
    for name, key, rows in (("manifest.jsonl","manifest",train),("probe.jsonl","probe",probe)):
        path = data/name
        check(len(rows)==(192 if key=="manifest" else 96)
              and len({q["image_sha256"] for q in rows})==len(rows)//3, "v34 image coverage: "+name)
        check(sha(path)==plan[key] and read(path)==rows, "v34 manifest drift: "+name)
        check(all(len(q["values"])==len(set(q["values"]))==5 and
                  re.fullmatch("[0-9a-f]{64}",q["image_sha256"]) for q in rows),
              "incomplete protected chart: "+name)
        current.extend(dict(q,origin="paired-v34/data/"+name) for q in rows)
        signatures[name] = sha(path)
    return current,signatures


def pools(paths, parents, current):
    archived = [dict(q,origin=p.relative_to(P).as_posix())
                for p in (TRAIN,PROBE,TEMPLATES) for q in read(p)]
    check(len(archived)==96+48+192 and len({q["image_sha256"] for q in archived})==96+48+32,
          "v33 coverage drift")
    return previous.pools(paths,parents,archived+current)


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from train_paired_v34 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent","direct",ARM} and dev["plan"]==sha(PLAN), "development drift")
    plan = load(PLAN)
    check(dev["adapters"]["parent"]==plan["parent"] and plan["candidate"]==ARM
          and plan["arms"]==["direct",ARM], "unregistered training inputs")
    paths, parents = list(history()), list(parent_pools())
    current, signatures = current_rows(root,plan)
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path), plan=sha(PLAN),
                   **provenance(dev["adapters"]["parent"]),
                   prior=inventory(paths,teacher.HISTORY_PIN), ancestors=inventory(parents,teacher.ANCESTOR_PIN),
                   training=signatures, training_audit=plan["audit"], script=sha(Path(__file__)),
                   dependencies={name:sha(P/(name+".py")) for name in (
                       "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                       "transfer_guard_v24", "transfer_digit_v27", "transfer_teacher_v29",
                       "transfer_margin_v30", "build_panel_v12", "build_triangle_v11",
                       "build_release_data", "build_difference_v3", "build_palette_v28",
                       "build_shift_v31", "build_half_v32", "transfer_half_v32", "pixel_half_v32",
                       "build_borrow_v33", "train_borrow_v33", "transfer_borrow_v33",
                       "build_paired_v34", "train_paired_v34", "audit_triad_v23",
                       "score_prompt_v10", "score_transfer_v6", "format_chart_output")})
    prior, protected = pools(paths,parents,current)
    return prior,protected,sources


def allocate(refs, seen, blocked, avoid):
    """Keep v24 search order and v27 failure handling, adding one common length."""
    attempts = []
    for intervals in INTERVALS:
        pools = {r["scene"]:options(r, intervals, blocked, avoid) for r in refs}
        order = sorted(refs, key=lambda r:len(pools[r["scene"]]))
        solution = choose(order, intervals, pools, seen)
        attempts.append(dict(intervals=intervals, legal_triples=[len(v) for v in pools.values()],
                             assigned=solution is not None))
        if solution is not None:
            return intervals, solution, attempts
    raise ValueError("no disjoint assignment within registered axis limits")


def substitute(ref, values, intervals):
    step = ref["tick_step"]
    hml = [values[k] for k in SCENES[ref["scene"]-1][1]]
    q = dict(ref, values=values, triplet=hml, top_tick=intervals*step)
    q.pop("image_sha256")
    check(rank_order(q) == rank_order(ref) and len(set(values)) == 5 and
          all(a != b for a,b in zip(values, ref["values"], strict=True)) and
          intervals in INTERVALS and 0 < min(values) < max(values) < q["top_tick"] and
          all(x % step for x in hml), "rank, scale or tick drift")
    for field in ("case_id", "image_id", "pair_id", "image_path"):
        q[field] = ref[field].replace("triangle-v33-", "triangle-v34-")
        check(q[field] != ref[field], "image group mismatch")
    if q["task"] == "difference":
        hi, lo = q["operands"] = [values[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi > lo and relation(hi-lo,step) == relation(ref["expected"],step),
              "changed per-question gap stratum")
    else:
        check(q["task"] == "read" and q["role"] in ("h", "m", "l"), "invalid read")
        q["expected"] = hml["hml".index(q["role"])]
    return q


def design(prior, train):
    reference = read(TEMPLATES)
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    blocked = historical_pairs(prior) | cooccurrences(train)
    avoid = cooccurrences(prior)
    intervals, series, attempts = allocate(reference[::12], seen, blocked, avoid)
    rows = [substitute(r,series[r["scene"]],intervals) for r in reference]
    check(len(rows) == len({q["case_id"] for q in rows}) == 192 and
          len({tuple(q["values"]) for q in rows}) == 16 and
          len({q["image_path"] for q in rows}) == 32, "transfer coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows) ==
          {(task,flag):48 for task in ("difference","read") for flag in (False, True)}, "strata")
    differences = [q for q in rows if q["task"] == "difference"]
    targets = {tuple(q["operands"]) for q in differences}
    check(len(targets)==48 and not targets & blocked, "target contamination")
    check(sum(q["expected"] < q["tick_step"] for q in differences)==76, "short-gap count")
    changes = [dict(scene=r["scene"], role=r["role"], before=r["expected"], after=q["expected"])
               for r,q in zip(reference,rows,strict=True) if q["task"] == "difference"
               and not q["value_labels"] and q["expected"] != r["expected"]]
    visible = cooccurrences(rows)
    def ranges(panel):
        return dict(intervals=panel[0]["top_tick"]//panel[0]["tick_step"],
                    reads_above_eight=sum(r["expected"]>8*r["tick_step"]
                                          for r in panel if r["task"]=="read"))
    return rows, dict(seed=SEED, intervals=intervals, attempts=attempts, changed_gaps=changes,
                      changed_ranks=[], ranges=dict(before=ranges(reference), after=ranges(rows)),
                      training_cooccurrences=len(targets & cooccurrences(train)),
                      protected_scope="v4, v20, v27 and v29 training pools, v28 pilot, alternate and both "
                                      "reserved arms, v30 train and transfer, v31, v32 train, probe, "
                                      "annotated probe and transfer, v33 train, probe and transfer, "
                                      "v34 train and probe.",
                      blocked_pairs=len(blocked),
                      previous_chart_cooccurrences=sorted(map(list,targets & avoid)),
                      visible_pairs=len(visible), known_target_overlap=len(targets & historical_pairs(prior)),
                      overlap_scope="Distinct numeric pairs from explicit chart values. Target pairs exclude distractors.",
                      overlap_by_source=exposure(prior, targets, visible))


def panel(root, font=None):
    prior, train, sources = inputs(root)
    rows, extra = design(prior, train)
    folder = root / "transfer/data"
    expected = load(TEMPLATES.parent / "audit.json")["environment"]
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        import PIL
        check(expected == {"font":sha(font), "pillow":PIL.__version__}, "render settings drift")
        rebuild = root / "transfer/rebuild"
        for dest in (folder, rebuild):
            check(render_panel(dest, rows, font) == expected, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k,v in images.items()), "rebuild mismatch")
    else:
        images = {r["image_path"]: r["image_sha256"] for r in read(folder/MANIFEST)}
        if (folder / "images").exists():
            for q in rows[::6]:
                key = q["image_path"]
                check(sha(folder/key) == images[key], "transfer image changed")
    check(len(images) == len(set(images.values())) == 32 and
          all(re.fullmatch("[0-9a-f]{64}", h) for h in images.values()), "image coverage")
    manifest = [dict(q, image_sha256=images[q["image_path"]]) for q in rows]
    coverage = exclude_seen(manifest, prior)
    result = dict(scope="Training-source transfer veto only. No candidate selection or release.",
                  environment=expected, sources=sources,
                  manifest=sha256(lines(manifest)).hexdigest(), **coverage, **extra)
    archive(folder, {MANIFEST:lines(manifest), "audit.json":encode(result)}, font is None)
    return result


def score(root, frozen, replay):
    from audit_triad_v23 import summarize
    report = run_panel(root, frozen, replay, ARM)
    folder = root/"scores"
    metrics = summarize(read(folder/"transfer.jsonl"))
    archive(folder, {"triad.json":encode(metrics)}, replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--font", type=Path)
    actions.add_argument("--score", action="store_true")
    actions.add_argument("--reload", action="store_true")
    actions.add_argument("--regression", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.font and args.replay:
        parser.error("cannot render in replay mode")
    frozen = panel(args.root, args.font)
    print("Transfer manifest", frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root, frozen, args.replay or not args.score)
        if args.reload or args.regression:
            reload = reload_check(args.root, transfer, args.replay or args.regression)
            if args.regression:
                regression(args.root, reload, args.replay)
