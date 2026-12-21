"""V65 v49 read-only repair. V50 s264 is the initializer and v48 is the reference.

Replay the full v64 transfer and stop chain. No transfer on a development veto,
no selection on transfer, and no substitution of a reload error for a veto.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import transfer_center_v64 as center
from transfer_center_v64 import (
    DAY, MANIFEST, P, REFERENCE, REF_SHA, add_panel, archive, authorize, check, cooccurrences,
    digest, encode, endpoints, expected_grid, lines, load, old, parse, read, read_cases,
    regression, reload_check, run_inputs, sha, stop_after, summarize, triads, verify_font,
)


V49 = DAY/"pairs-v49"
V50 = DAY/"mid-v50"
V64 = DAY/"center-v64"
ORDER = ["repair-v65"]
PREFIXES = {"repair-v65":"沙岚 若霜 竹荷 绮晴 西川"}
HISTORY_SHA = "5116108bfde0d7f9d69e13e8dc10279164e0410a220e4912cb62e6e8a0f1ef9a"
STRATA = (("bar",10),("bar",20),("line",10),("line",20))


def archive_inputs():
    files = {P/k for k in (*center.HISTORY_FILES, "center-plan-v64.json", "score_center_v64.py",
                           "transfer_center_v64.py")}
    for sub in ("data","train","dev","scores","transfer","repeat","regression"):
        files.update(f for f in (V64/sub).rglob("*.json*") if f.suffix in (".json",".jsonl") and
                     "adapter" not in f.parts and "rebuild" not in f.parts and f.name!="comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(digest(HISTORY_FILES)==HISTORY_SHA,"historical evidence or code changed")
    reference,prior = center.history_lock()
    initial = load(V50/"train/s264/train-receipt.json")["artifact_sha256"]
    check(reference==prior and reference!=initial,"expected v48 reference and v50 s264 initializer")
    return reference,initial


def metadata(root,plan,adapter,state,proofs,trial,reader,history_sha):
    visible,_,_,_,history,source = state
    return dict(candidate=plan["candidate"],adapter=adapter,plan=sha(trial.plan_file(root)),
                development=sha(root/"scores/dev.json"),script=sha(Path(reader)),
                inventory=history["sources_sha256"],manifests=source,prior_vetoes=proofs,
                historical_lock=history_sha,scorer=sha(Path(trial.__file__)),
                visible_digest=sha256(encode(sorted(visible))).hexdigest())


def previous_panels(reference,initial):
    import score_center_v64 as trainer
    check(initial==load(V50/"train/s264/train-receipt.json")["artifact_sha256"],"wrong v50 initialization")
    state,forbidden,proofs = center.previous_panels(reference,reference)
    check(initial["adapter_model.safetensors"] in forbidden,"v50 s264 missing from history")
    plan,adapter = center.verify_stage(V64,reference,reference,forbidden)
    check(adapter and adapter!=reference and load(V64/"scores/dev.json")["checkpoint"]=="s032",
          "v64 checkpoint identity mismatch")
    center.add_training(state,V64,plan)
    frozen = load(V64/"transfer/data/audit.json")
    check(frozen["sources"]==metadata(V64,plan,adapter,state,proofs,trainer,center.__file__,center.HISTORY_SHA),
          "v64 inventory drift")
    transfer = center.score(V64,frozen,True)
    check(transfer["adapter"]==adapter and not transfer["may_check_reload"] and
          transfer["transfer_checks"]==dict(axis=True,labels=True,probes=False),"missing v64 read veto")
    stop_after(V64,"transfer")
    add_panel(state,V64)
    check(tuple(map(len,state[:4]))==(17396,4299,6202,2393),"incomplete pre-v65 inventory")
    proofs[V64.name] = dict(stage="transfer",digest=sha(V64/"scores/transfer.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_repair_v65 as trial
    check(root.name in ORDER and trial.STOPS=={"repair-v65":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"repair plan or lineage changed")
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


def training_sources(rows):
    check(len(rows)==len({r["case_id"] for r in rows})==64,"missing or duplicate training case")
    pool = {k:{} for k in STRATA}
    for q in read(V49/"data/manifest.jsonl"):
        if (q["split"]=="train" and q["task"]=="read" and q["value_labels"] is False
                and q["view"]=="a" and q["role"]=="original"):
            pool[q["chart_type"],q["tick_step"]].setdefault(q["scene"],[]).append(q)
    selected = {k:list(groups.values())[:8] for k,groups in pool.items()}
    check(all(len(groups)==8 for groups in selected.values()),"incomplete v49 strata")
    for step in range(32):
        key = STRATA[step%4]
        pair = rows[step*2:step*2+2]
        check(pair==selected[key][step//4],"changed v49 source or order")
        high,low = pair
        check(high["image_sha256"]==low["image_sha256"] and high["image_path"]==low["image_path"]
              and high["expected"]>low["expected"] and [high["point"],low["point"]]==high["indices"],
              "expected two ordered reads from the same image")
        for q in pair:
            check(q["expected"]==q["values"][q["point"]] and q["read_label"]==q["labels"][q["point"]],
                  "wrong endpoint")
    check(len({r["image_sha256"] for r in rows})==len({r["scene"] for r in rows})==32,
          "repeated training image")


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
    last = proofs[V64.name]
    check(plan["previous_stop"]=="transfer.json" and plan["previous_gate"]=="may_check_reload"
          and plan["previous_digest"]==last["digest"],"v64 veto does not match v65 plan")
    add_training(state,root,plan)
    visible,series,images,labels,_,_ = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    import score_repair_v65 as trial
    return visible,series,images,metadata(root,plan,adapter,state,proofs,trial,__file__,HISTORY_SHA)


def panel(root,font=None):
    return endpoints.transfer_panel(root,font,inventory,sources)


def score(root,frozen,replay):
    arm = "repair"
    src = frozen["sources"]
    reader = sha(Path(__file__))
    check(root.name in ORDER and src["candidate"]==arm and src["script"]==reader
          and frozen["scope"]=="Transfer veto for repair-v65. No selection or release.",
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
    check(adapter and adapter["adapter_model.safetensors"],"missing repair adapter")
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
