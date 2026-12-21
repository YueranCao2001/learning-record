"""V64 center transfer veto for the registered 752-pixel chart family only.

The v63 regression veto is replayed with its sealed processor certificate.
For v64 the registered canvas fixes the visual grid before any score is read.
Both models need the same prompts in manifest order. No selection or release.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import grid_range_v63 as grid63
import transfer_range_v63 as ranges
from transfer_range_v63 import (
    DAY, MANIFEST, P, add_panel, authorize, check, cooccurrences, digest, encode, endpoints,
    extend, load, old, read, regression, reload_check, sha, stop_after, verify_font,
)
from transfer_layout_v19 import REFERENCE, REF_SHA, archive, lines, read_cases, summarize
from score_prompt_v10 import parse
from audit_triad_v23 import summarize as triads


V35 = P/"results/2026-12-18/ruler-v35"
V63 = DAY/"range-v63"
ORDER = ["center-v64"]
PREFIXES = {"center-v64":"秋实 飞谷 春城 露山 云新"}
HISTORY_SHA = "48c604640e806b0298af017cebb703de9fbb3a1671d1055c7d12852e086d7874"
BLOCKS = (3,7,0,1,2,4,5,6)


def archive_inputs():
    files = {P/k for k in (*ranges.HISTORY_FILES, "range-plan-v63.json", "score_range_v63.py",
                           "transfer_range_v63.py", "measure_grid_v63.py", "grid_range_v63.py")}
    for sub in ("data","train","dev","scores","transfer","repeat","regression"):
        files.update(f for f in (V63/sub).rglob("*.json*") if f.suffix in (".json",".jsonl") and
                     "adapter" not in f.parts and "rebuild" not in f.parts and f.name!="comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(digest(HISTORY_FILES)==HISTORY_SHA,"historical evidence or code changed")
    return ranges.history_lock()


def previous_panels(reference,initial):
    check(reference==initial,"v64 must restart from v48")
    state,forbidden,proofs = ranges.previous_panels(reference,initial)
    plan,adapter = ranges.verify_stage(V63,reference,initial,forbidden)
    check(adapter and adapter!=initial and load(V63/"scores/dev.json")["checkpoint"]=="s008",
          "v63 checkpoint identity mismatch")
    ranges.add_training(state,V63,plan)
    frozen = load(V63/"transfer/data/audit.json")
    src = frozen["sources"]
    check(src["adapter"]==adapter and src["script"]==sha(Path(ranges.__file__))
          and src["development"]==sha(V63/"scores/dev.json") and src["manifests"]==state[-1]
          and src["prior_vetoes"]==proofs and src["historical_lock"]==ranges.HISTORY_SHA,
          "v63 transfer drift")
    transfer = grid63.score(V63,frozen,True)
    check(transfer["adapter"]==adapter and transfer["may_check_reload"]
          and transfer["transfer_checks"]==dict(axis=True,labels=True,probes=True),"v63 transfer not passed")
    repeat = reload_check(V63,transfer,True)
    check(repeat["may_check_regression"],"v63 reload mismatch")
    verdict = regression(V63,repeat,True)
    check(not verdict["may_open_fresh"] and verdict["regression"]=={"v3":True,"v4":True,"v5":False},"missing v63 v5 veto")
    stop_after(V63,"regression")
    add_panel(state,V63)
    check(tuple(map(len,state[:4]))==(17266,4283,6170,2313),"incomplete pre-v64 inventory")
    proofs[V63.name] = dict(stage="regression",digest=sha(V63/"scores/regression.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_center_v64 as trial
    check(root.name in ORDER and trial.STOPS=={"center-v64":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"center plan or lineage changed")
    if dev["may_check_transfer"]:
        adapter = authorize(dev,arm)
        check(dev["checkpoint"] in stops and adapter["adapter_model.safetensors"] not in forbidden,
              "repeated or unregistered checkpoint")
    else:
        check(dev["candidate"] is None,"selection after development veto")
        adapter = None
    for step in stops:
        rec = load(root/"train"/step/"train-receipt.json")
        forbidden.add(rec["artifact_sha256"]["adapter_model.safetensors"])
    return plan,adapter


def check_center(q,raw):
    check(raw and raw["split"]=="train" and raw["task"]=="difference" and not raw["value_labels"]
          and raw["position"]=="midpoint" and raw["role"] in ("near","far"),"not a v35 midpoint")
    hi,lo = raw["operands"]
    tick = raw["tick_step"]
    check(hi-lo==raw["expected"] and hi>lo and all(2*(v%tick)==tick for v in (hi,lo)),"wrong midpoint")
    indices = [raw["values"].index(v) for v in raw["operands"]]
    check(q==dict(raw,indices=indices,modality="image",source_trial=V35.name,source_case=raw["case_id"]),
          "changed v35 source")


def training_sources(rows):
    check(len(rows)==len({r["case_id"] for r in rows})==192,"missing or duplicate training case")
    original = read(V63/"data/manifest.jsonl")
    ranges.training_sources(original)
    pool = {r["case_id"]:r for r in read(V35/"data/manifest.jsonl")}
    for step in range(32):
        prior = BLOCKS[step//4]*4+step%4
        group = rows[6*step:6*step+6]
        control = original[6*prior:6*prior+6]
        if step>=8:
            check(group==control,"changed retained v63 group or block order")
            continue
        check(control[2]["expected"]%control[2]["tick_step"]==0 and
              all(group[k]==control[k] for k in (0,1,3)),"changed v63 control")
        q = group[2]
        check_center(q,pool.get(q["case_id"]))
        check(all(q[k]==control[2][k] for k in ("chart_type","tick_step","expected")),
              "changed chart type, tick or answer")
        check(group[4:]==[extend(q,j) for j in (0,1)],"changed midpoint endpoint")
    check(Counter(q["role"] for q in rows[2:48:6])=={"near":4,"far":4},"unbalanced v35 roles")
    check(len({q["image_sha256"] for q in rows[2:48:6]})==8,"repeated v35 image")


def add_training(state,root,plan):
    training_sources(read(root/"data/manifest.jsonl"))
    old.add_training(state,root,plan)


def sources(root):
    return endpoints.sources(root,PREFIXES)


def inventory(root):
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state,forbidden,proofs = previous_panels(reference,initial)
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    last = proofs[V63.name]
    check(plan["previous_stop"]=="regression.json" and plan["previous_gate"]=="may_open_fresh"
          and plan["previous_digest"]==last["digest"],"v63 veto does not match v64 plan")
    add_training(state,root,plan)
    visible,series,images,labels,history,source = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    import score_center_v64 as trial
    metadata = dict(candidate=plan["candidate"],adapter=adapter,plan=sha(trial.plan_file(root)),
                    development=sha(root/"scores/dev.json"),script=sha(Path(__file__)),
                    inventory=history["sources_sha256"],manifests=source,prior_vetoes=proofs,
                    historical_lock=HISTORY_SHA,scorer=sha(Path(trial.__file__)),
                    visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,metadata


def panel(root,font=None):
    return endpoints.transfer_panel(root,font,inventory,sources)


def expected_grid(frozen):
    n = frozen["intervals"]
    canvas = frozen["geometry"]["canvas"]
    check(type(n) is int and n in old.INTERVALS and canvas==list(old.canvas(n))
          and all(type(x) is int for x in canvas) and canvas[0]==752,"unexpected registered canvas")
    return [1,2*round(canvas[1]/32),48]


def run_inputs(folder,cases,ref,adapter,manifest,grid,lengths=None):
    receipt = folder/"run-receipt.json"
    output = folder/"predictions.jsonl"
    rec = load(receipt)
    for k in ("model_id","revision","weight_sha256","runner_sha256","model_config","software","generation"):
        check(rec[k]==ref[k],"unexpected setting: "+k)
    check(rec["manifest_sha256"]==sha(manifest) and rec["cases"]==len(cases)==192,"manifest drift")
    check(rec.get("adapter_sha256")==adapter,"wrong model")
    preds = read_cases(output)
    check(list(preds)==list(cases),"unexpected predictions or order")
    layout = {k:q["input_tokens"] for k,q in preds.items()}
    check(all(type(x) is int for p in preds.values() for x in p["image_grid_thw"]),"invalid grid dimensions")
    grid63.check_layout(preds,dict(grid=grid,lengths=layout),rec)
    check(lengths is None or layout==lengths,"unequal prompt lengths")
    return preds,layout,dict(receipt=sha(receipt),predictions=sha(output),n=len(preds))


def score(root,frozen,replay):
    arm = "center"
    src = frozen["sources"]
    reader = sha(Path(__file__))
    check(root.name in ORDER and src["candidate"]==arm and src["script"]==reader
          and frozen["scope"]=="Transfer veto for center-v64. No selection or release.",
          "wrong transfer scope or reader")
    folder = root/"transfer"
    audit = folder/"data/audit.json"
    manifest = folder/"data"/MANIFEST
    check(load(audit)==frozen and sha(manifest)==frozen["manifest"] and sha(REFERENCE)==REF_SHA,
          "run inputs changed")
    grid = expected_grid(frozen)
    cases = read_cases(manifest)
    check(len({q["image_sha256"] for q in cases.values()})==32 and
          all(q["top_tick"]==frozen["intervals"]*q["tick_step"] for q in cases.values()),"layout drift")
    adapter = src["adapter"]
    check(adapter and adapter["adapter_model.safetensors"],"missing center adapter")
    predictions,runs = {},{}
    lengths = None
    for name,artifact in (("base",None),(arm,adapter)):
        predictions[name],lengths,runs[name] = run_inputs(folder/name,cases,load(REFERENCE),artifact,
                                                         manifest,grid,lengths)
    scores = {name:parse(cases,preds) for name,preds in predictions.items()}
    rows = [dict(q,outputs={name:table[k] for name,table in scores.items()}) for k,q in cases.items()]
    report = dict(scope=frozen["scope"],audit=sha(audit),adapter=adapter,candidate=arm,runs=runs,
                  grid=grid,reader=reader,prompt_lengths_sha256=sha256(encode(lengths)).hexdigest(),
                  **summarize(rows,arm))
    archive(root/"scores",{"transfer.json":encode(report),"transfer.jsonl":lines(rows),
                           "triad.json":encode(triads(rows))},replay)
    print("Transfer",report["transfer_checks"],"Grid",grid)
    return report


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    cli.add_argument("--root",required=True,type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--font",type=Path)
    group.add_argument("--score",action="store_true")
    group.add_argument("--reload",action="store_true")
    group.add_argument("--regression",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.font and args.replay:
        cli.error("cannot render in replay mode")
    frozen = panel(args.root,args.font)
    print("Transfer manifest",frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root,frozen,args.replay or not args.score)
        if args.reload or args.regression:
            repeat = reload_check(args.root,transfer,args.replay or args.regression)
            if args.regression:
                regression(args.root,repeat,args.replay)


if __name__=="__main__":
    main()
