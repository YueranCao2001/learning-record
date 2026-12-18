"""v36 balance veto. Unlock only after a verified v35 failure and a passing development replay.

The v35 parent is checkpoint s012. No new training series are introduced.
On frozen history, scenes 2/3/4/7/8 admit no triple through 17 intervals.
At 18 intervals scene 2 still has none. Try 19 last with positive tick clearance.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_ruler_v35 as previous
from transfer_ruler_v35 import (
    MANIFEST, P, PLOT, SIZE, SCENES, SEED, archive, authorize, check, choose, cooccurrences,
    encode, exclude_seen, exposure, historical_pairs, inventory, lines, load, options,
    rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha, teacher,
    tick_audit,
)

ARM = "balance"
PLAN = P/"balance-plan-v36.json"
V35 = P/"results/2026-12-18/ruler-v35"
TEMPLATES = V35/"transfer/data"/MANIFEST
TRAIN = V35/"data/manifest.jsonl"
RANGE = V35/"range/data/manifest.jsonl"
INTERVALS = (*previous.INTERVALS,19)
AUDIT_PIN = "1749f4944d230dcdb6425ed45fb0fb9feb87acafc98c79215e53df3c42991297"
SCRIPT_PIN = "f1ec76534e39bfc5cdd039844403d2a5d79f1f837c130df006b23156817ea0c3"


def history_chain(parent):
    """The v35 transfer audit pins the authorized development run, data and dependencies."""
    audit = TEMPLATES.parent/"audit.json"
    receipt = V35/"train/ruler/train-receipt.json"
    dev = V35/"scores/dev.json"
    selection = V35/"scores/checkpoints.json"
    chart,report,record = map(load,(audit,dev,receipt))
    links = chart["sources"]
    check(sha(audit)==AUDIT_PIN and sha(TEMPLATES)==chart["manifest"]
          and sha(dev)==links["development"] and sha(receipt)==report["receipts"]["ruler"]
          and sha(previous.PLAN)==links["plan"]==report["plan"]==record["plan"]
          and sha(P/"transfer_ruler_v35.py")==links["script"]==SCRIPT_PIN
          and all(sha(P/(k+".py"))==v for k,v in links["dependencies"].items()), "v35 source drift")
    check(sha(selection)==report["selection"] and sha(V35/"train/s012/train-receipt.json")==sha(receipt)
          and load(selection)["selected"]==report["checkpoint"]==record["arm"]=="s012"
          and links["candidate"]=="ruler" and parent==authorize(report,"ruler")==links["adapter"]==record["artifact_sha256"]
          and report["adapters"]["parent"]==record["parent"], "wrong parent or checkpoint")
    earlier = previous.provenance(record["parent"])
    check(all(links[k]==v for k,v in earlier.items()), "inherited source drift")
    check(sha(TRAIN)==record["manifest_sha256"]==links["training"]["manifest.jsonl"]
          and sha(TRAIN.parent/"audit.json")==links["training_audit"] and sha(RANGE)==links["range"]
          and sha(RANGE.parent/"audit.json")==links["range_audit"], "v35 chart drift")
    return chart,dict(earlier,parent_receipt=sha(receipt),previous_audit=sha(audit),templates=sha(TEMPLATES),
                      previous_regression=None,v35_selection=sha(selection),
                      v35_sources={p.relative_to(V35).as_posix():sha(p) for p in (TRAIN,RANGE,TEMPLATES)})


def previous_veto(chart):
    """Recompute the first negative decision from the archived predictions. Missing results never count as vetoes."""
    folder = V35/"scores"
    transfer = previous.score(V35,chart,True)
    proof = dict(previous_transfer=sha(folder/"transfer.json"))
    if transfer["may_check_reload"] is False:
        check(any(ok is False for ok in transfer["transfer_checks"].values()), "no transfer veto")
        return dict(proof,v35_veto="transfer")
    repeat = previous.reload_check(V35,transfer,True)
    proof["v35_reload"] = sha(folder/"reload.json")
    if repeat["may_check_regression"] is False:
        check(repeat["repeat"]["changed"], "no reload veto")
        return dict(proof,v35_veto="reload")
    decision = previous.regression(V35,repeat,True)
    checks = decision["regression"]
    check(decision["may_open_fresh"] is False and any(ok is False for ok in checks.values()),
          "v35 not vetoed")
    return dict(proof,previous_regression=sha(folder/"regression.json"),
                v35_veto=next(k for k,v in checks.items() if v is False))


def provenance(parent):
    chart,links = history_chain(parent)
    return dict(links,**previous_veto(chart))


def pools(paths, parents):
    archived = [dict(q,origin=p.relative_to(P).as_posix())
                for p in (TRAIN,RANGE,TEMPLATES) for q in read(p)]
    check(len(archived)==144+96+192 and len({q["image_sha256"] for q in archived})==72+32+32,
          "v35 coverage drift")
    return previous.pools(paths,parents,archived)


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from balance_v36 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent",ARM} and dev.get("plan",sha(PLAN))==sha(PLAN),"development drift")
    plan = load(PLAN)
    check(dev["adapters"]["parent"]==plan["parent"] and plan["candidate"]==ARM
          and adapter["adapter_model.safetensors"]!=plan["parent"]["adapter_model.safetensors"],
          "unregistered candidate")
    paths, parents = list(history()),list(parent_pools())
    proof = provenance(plan["parent"])
    sources = dict(candidate=ARM,adapter=adapter,development=sha(path),plan=sha(PLAN),**proof,
                   prior=inventory(paths,teacher.HISTORY_PIN),ancestors=inventory(parents,teacher.ANCESTOR_PIN),
                   script=sha(Path(__file__)),dependencies={"transfer_ruler_v35":SCRIPT_PIN,
                                                            "balance_v36":sha(P/"balance_v36.py")})
    prior,protected = pools(paths,parents)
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
        q[field] = ref[field].replace("triangle-v35-", "triangle-v36-")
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
                                      "v34 train, probe, transfer and extent, v35 train, axis diagnostic and transfer. "
                                      "No new v36 training data.",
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
        from build_release_data import get_font
        from build_difference_v3 import GEOMETRY
        check(GEOMETRY["train"][:2]==(SIZE,PLOT), "plot geometry drift")
        extra["ticks"] = tick_audit(extra["intervals"],face=get_font(font,17))
        rebuild = root / "transfer/rebuild"
        for dest in (folder, rebuild):
            check(render_panel(dest, rows, font) == expected, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k,v in images.items()), "rebuild mismatch")
    else:
        extra["ticks"] = tick_audit(extra["intervals"],saved=load(folder/"audit.json")["ticks"])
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
