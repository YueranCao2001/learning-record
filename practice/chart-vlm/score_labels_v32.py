"""v32 matched original and pixel-annotated images. No oracle, fallback or selection."""
import argparse
from collections import Counter
from pathlib import Path

import score_half_v32 as half
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)

ARMS = ("parent","contrast")
PROBE = "29faff714a6445096a104b7f798ed13d5237c91ae4e84414cedd0ff38be938d6"
PIXEL_PIN = "eaebbd935dc65e2302efdca62048316143b99b9905892d432dddd25254a536a3"
MUTABLE = {"image_path","image_sha256","value_labels"}


def arithmetic(record):
    """Evaluate in the order of the question, without referring to expected values."""
    if record["status"]=="decline":
        check(record.get("reason") and not {"answer","values","indices","operands"} & record.keys(),
              "ambiguous pixel refusal")
        return None
    check(record["status"]=="ok", "invalid pixel status")
    values = record["values"]
    i,j = record["indices"]
    check(len(values)==5 and all(type(x) is int for x in values) and
          type(i) is type(j) is int and i!=j and 0<=i<5 and 0<=j<5 and
          record["operands"]==[values[i],values[j]] and type(record["answer"]) is int and
          record["answer"]==values[i]-values[j], "pixel arithmetic drift")
    return record["answer"]


def match(cases, annotated, records, audit):
    """No prompt/target change, resampling or incomplete annotated panel."""
    check([q["case_id"] for q in records if q["split"]=="diagnostic"]==list(cases) and
          len({q["case_id"] for q in records})==len(records), "missing or repeated pixel result")
    reads = {r["case_id"]:r for r in records if r["split"]=="diagnostic"}
    declines = [q["case_id"] for q in records if q["status"]=="decline"]
    check(len(declines)==len(audit["declined"]) and set(declines)==set(audit["declined"]), "decline drift")
    for uid,q in cases.items():
        r = reads[uid]
        check(q["split"]=="diagnostic" and q["value_labels"] is False and
              r["image_sha256"]==q["image_sha256"] and r["question"]==q["question"], "pixel request drift")
        arithmetic(r)
    if set(declines) & cases.keys():
        check(not annotated and audit["manifest"] is None, "cannot drop declined cases")
        return reads
    check([q["case_id"] for q in annotated]==list(cases) and audit["manifest"] is not None,
          "incomplete labelled panel")
    old = {q["image_sha256"] for q in cases.values()}
    new = {q["image_sha256"] for q in annotated}
    check(len(new)==len(cases) and not old & new,"unchanged or repeated image")
    for i,q in enumerate(annotated,1):
        ref = cases[q["case_id"]]
        changed = {k for k in ref if ref[k]!=q.get(k)}
        check(set(ref)==set(q) and changed<=MUTABLE and q["value_labels"] is True and
              q["image_sha256"]==reads[q["case_id"]]["label_sha256"] and
              q["image_path"]==f"images/annotated-{i:02d}.png",
              "annotation changed a field other than image metadata")
    return reads


def pixel_result(q,r):
    value = arithmetic(r)
    valid = value is not None and r["unit"]==q["unit"]
    matched = valid and r["indices"]==q["indices"]
    both = matched and r["operands"]==q["operands"]
    correct = valid and value==q["expected"]
    return dict(status=r["status"], reason=r.get("reason"), value=value, unit=r.get("unit"),
                correct=correct, both_reads=both, cancellation=correct and matched and not both,
                full_series=valid and r["values"]==q["values"], indices=r.get("indices"),
                operands=r.get("operands"), values=r.get("values"))


def strict(q,out):
    a = out["formatted"]
    valid = type(a["observed"]) is int and a["observed_unit"]==q["unit"] and a["unit_correct"] is True
    check((a["status"]=="correct")==bool(valid and a["observed"]==q["expected"]), "strict flag drift")
    return a["status"]=="correct"


def compare(before,after):
    diff = changes(before,after)
    diff["net"] = diff["gained"]-diff["lost"]
    return diff


def stats(flags):
    n = len(flags)
    hits = sum(flags.values())
    return dict(n=n,correct=hits,rate=hits/n if n else None)


def counts(rows):
    pixel_hits = {q["case_id"]:q["pixel"]["correct"] for q in rows}
    refused = [r["pixel"]["reason"] for r in rows if r["pixel"]["status"]=="decline"]
    pixel = dict(**stats(pixel_hits),declined=len(refused),reasons=dict(sorted(Counter(refused).items())),
                 **{k:sum(q["pixel"][k] for q in rows) for k in ("both_reads","full_series","cancellation")})
    available = all(q["annotated_sha256"] is not None for q in rows)
    check(available or all(q["annotated_sha256"] is None for q in rows), "partial label scores")
    models,comparisons,versus_original,versus_labels = {},{},{},{}
    for m in ARMS:
        before = {q["case_id"]:strict(q,q[m]["original"]) for q in rows}
        versus_original[m] = compare(pixel_hits,before)
        models[m] = {"original":stats(before),"labelled":None}
        if available:
            after = {q["case_id"]:strict(q,q[m]["labelled"]) for q in rows}
            models[m]["labelled"] = stats(after)
            comparisons[m] = compare(before,after)
            versus_labels[m] = compare(pixel_hits,after)
    return dict(n=len(rows),pixel=pixel,models=models,comparisons=comparisons,
                pixel_to_original=versus_original,pixel_to_labelled=versus_labels)


def summarize(rows):
    check(rows and len(rows)==len({q["case_id"] for q in rows}), "expected unique diagnostic rows")
    groups = dict(all=counts(rows),non_center=counts([q for q in rows if q["regime"]!="half"]))
    groups.update({k:counts([q for q in rows if q["regime"]==k]) for k in half.REGIMES})
    steps = {str(s):counts([q for q in rows if q["tick_step"]==s])
             for s in sorted({q["tick_step"] for q in rows})}
    by_scene = {}
    for q in rows:
        panel = by_scene.setdefault(q["scene"],{})
        check(q["regime"] not in panel,"duplicate scene position")
        panel[q["regime"]] = q
    check(all(set(b)==set(half.REGIMES) for b in by_scene.values()),"incomplete triplet")
    labels = rows[0]["annotated_sha256"] is not None
    triplets = {"n":len(by_scene), "models":{}, "comparisons":{},
                "pixel":stats({i:all(q["pixel"]["correct"] for q in b.values()) for i,b in by_scene.items()})}
    for m in ARMS:
        flags = {view:{i:all(strict(q,q[m][view]) for q in b.values()) for i,b in by_scene.items()}
                 for view in (("original","labelled") if labels else ("original",))}
        triplets["models"][m] = {k:stats(v) for k,v in flags.items()}
        if labels:
            triplets["comparisons"][m] = compare(flags["original"],flags["labelled"])
    return dict(groups=groups,tick_step=steps,triplets=triplets)


def score(root,replay):
    from pixel_half_v32 import verify
    original = half.score(root,True)
    folder = root/"scores"
    path = root/"data/probe.jsonl"
    labelled_path = root/"pixel/data/manifest.jsonl"
    dev = load(folder/"dev.json")
    adapters = half.identities(root,dev,original["manifests"]["fit"])
    ref = load(REFERENCE)
    check(sha(REFERENCE)==REF_SHA and sha(P/"run_baseline.py")==ref["runner_sha256"] and
          sha(P/"pixel_half_v32.py")==PIXEL_PIN and
          original["dev"]==sha(folder/"dev.json") and original["adapters"]==adapters and
          sha(path)==original["manifests"]["probe"]==PROBE, "original diagnostic drift")
    cases = read_cases(path)
    images = (root/"data/images").is_dir() and (root/"pixel/data/images").is_dir()
    annotated,records,audit = verify(root,images=images)
    check(encode(audit)==(root/"pixel/audit.json").read_bytes() and
          sha(root/"pixel/reads.jsonl")==audit["reads"] and lines(records)==(root/"pixel/reads.jsonl").read_bytes(),
          "pixel audit drift")
    reads = match(cases,annotated,records,audit)
    overlay = {}
    if annotated:
        overlay = read_cases(labelled_path)
        check(sha(labelled_path)==audit["manifest"] and list(overlay.values())==annotated,"annotation manifest drift")
    else:
        check(not labelled_path.exists(),"stale annotation manifest")
    runs,answers = {},{}
    for view,source,panel in (("original",path,"probe"),("labelled",labelled_path,"pixel")):
        if view=="labelled" and not annotated:
            break
        data = overlay if view=="labelled" else cases
        runs[view],answers[view] = {},{}
        for m in ARMS:
            table,layout,run = read_run(root/panel/m,data,ref,adapters[m],source)
            if view=="original":
                check(run==original["runs"]["probe"][m],"original prediction changed")
                if m=="parent":
                    reference = layout
            check(list(table)==list(cases)==list(layout) and layout==reference,"prompt or answers changed")
            runs[view][m],answers[view][m] = run,table
    rows = []
    for uid,q in cases.items():
        results = {m:{view:arms[m][uid] for view,arms in answers.items()} for m in ARMS}
        rows.append(dict(q,annotated_sha256=overlay[uid]["image_sha256"] if annotated else None,
                         pixel=pixel_result(q,reads[uid]),**results))
    summary = summarize(rows)
    for name,group in summary["groups"].items():
        prior = original["panels"]["probe"]["groups"][name]
        check(group["n"]==prior["n"] and all(group["models"][m]["original"]["correct"]==
              prior["models"][m]["correct"] for m in ARMS),"original counts changed")
    report = dict(scope="Unseen diagnostic only. No selection or substitution for the registered raw images.",
                  definitions="All cases stay in the denominator. Pixel arithmetic uses only signed observed "
                              "operands and unit. Declines count as failures. If any probe declines, the entire "
                              "annotation panel is unavailable. Comparisons run from original to labelled. "
                              "Pixel comparisons use arithmetic as the starting point. Triplets require three hits.",
                  script=sha(Path(__file__)),pixel_script=sha(P/"pixel_half_v32.py"),reference=REF_SHA,
                  half=sha(folder/"half.json"),dev=original["dev"],probe=PROBE,
                  pixel_audit=sha(root/"pixel/audit.json"),reads=audit["reads"],manifest=audit["manifest"],
                  annotations_available=bool(annotated),adapters={m:adapters[m] for m in ARMS},
                  runs=runs,**summary)
    archive(folder,{"labels.json":encode(report),"labels.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    result = score(args.root,args.replay)
    for k in ("all","non_center","half"):
        d = result["groups"][k]
        print(k,"pixel",d["pixel"]["correct"],"of",d["n"],"declined",d["pixel"]["declined"],d["models"])
