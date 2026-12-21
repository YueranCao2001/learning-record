"""V66 transfer veto after a full replay of the v65 difference veto.

Initialize from v65 s032. Keep v48 as the development comparator. Register
all training-chart content before attempting any new transfer.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import transfer_repair_v65 as repair
from transfer_repair_v65 import (
    DAY, MANIFEST, P, REFERENCE, REF_SHA, add_panel, archive, authorize, check, cooccurrences,
    digest, encode, endpoints, expected_grid, lines, load, metadata, old, parse, read, read_cases,
    regression, reload_check, run_inputs, sha, stop_after, summarize, triads, verify_font,
)


V65 = DAY/"repair-v65"
ORDER = ["shift-v66"]
PREFIXES = {"shift-v66":"溪安 藤源 秋亭 鹿谷 小黎"}
HISTORY_SHA = "1d34b5ff702f8f98f5308b8a3816c899b6f65bca37c6c1c9a0b99f3c4e04802e"


def archive_inputs():
    files = {P/k for k in (*repair.HISTORY_FILES, "repair-plan-v65.json", "score_repair_v65.py",
                           "transfer_repair_v65.py")}
    for sub in ("data","train","dev","scores","transfer","repeat","regression"):
        files.update(f for f in (V65/sub).rglob("*.json*") if f.suffix in (".json",".jsonl") and
                     "adapter" not in f.parts and "rebuild" not in f.parts and f.name!="comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(digest(HISTORY_FILES)==HISTORY_SHA,"historical evidence or code changed")
    reference,prior = repair.history_lock()
    initial = load(V65/"train/s032/train-receipt.json")["artifact_sha256"]
    check(initial!=reference and initial!=prior,"expected v48 reference and v65 s032 initializer")
    return reference,initial


def previous_panels(reference,initial):
    import score_repair_v65 as trainer
    prior = load(repair.V50/"train/s264/train-receipt.json")["artifact_sha256"]
    state,forbidden,proofs = repair.previous_panels(reference,prior)
    plan,adapter = repair.verify_stage(V65,reference,prior,forbidden)
    check(adapter==initial and adapter["adapter_model.safetensors"] in forbidden
          and load(V65/"scores/dev.json")["checkpoint"]=="s032","v65 checkpoint identity mismatch")
    repair.add_training(state,V65,plan)
    frozen = load(V65/"transfer/data/audit.json")
    check(frozen["sources"]==metadata(V65,plan,adapter,state,proofs,trainer,repair.__file__,repair.HISTORY_SHA),
          "v65 inventory drift")
    transfer = repair.score(V65,frozen,True)
    check(transfer["adapter"]==adapter and not transfer["may_check_reload"] and
          transfer["transfer_checks"]==dict(axis=False,labels=False,probes=True),"missing v65 difference veto")
    stop_after(V65,"transfer")
    add_panel(state,V65)
    check(tuple(map(len,state[:4]))==(17533,4315,6234,2473),"incomplete pre-v66 inventory")
    proofs[V65.name] = dict(stage="transfer",digest=sha(V65/"scores/transfer.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_shift_v66 as trial
    check(root.name in ORDER and trial.STOPS=={"shift-v66":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"shift plan or lineage changed")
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
    check(len(rows)==len({q["case_id"] for q in rows})==288,"incomplete v66 coverage")
    check(len({q["image_sha256"] for q in rows})==len({q["image_path"] for q in rows})==96
          and len({tuple(q["values"]) for q in rows})==64
          and len({v for q in rows for v in q["labels"]})==160,"incorrect v66 chart inventory")
    for i in range(32):
        group = rows[9*i:9*i+9]
        base = group[0]
        check(all(q["split"]=="train" and q["scene"]==i+1 and
                  all(q[k]==base[k] for k in ("labels","indices","value_labels","chart_type","unit"))
                  for q in group),"inconsistent v66 scene")
        a,b = base["indices"]
        check(len(set(base["labels"]))==5 and 0<=a<5 and 0<=b<5 and a!=b,"invalid endpoint indices")
        for j,view in enumerate(("coarse","dense","shift")):
            high,low,diff = group[3*j:3*j+3]
            values = diff["values"]
            labels = diff["labels"]
            check(len(set(values))==len(values)==5 and all(q["view"]==view and
                  all(q[k]==diff[k] for k in ("values","image_sha256","image_path","tick_step"))
                  for q in (high,low,diff)),"misaligned v66 view")
            for q,point,role in ((high,a,"high"),(low,b,"low")):
                check(q["task"]=="read" and q["role"]==role and q["point"]==point
                      and q["read_label"]==labels[point] and q["expected"]==values[point],"wrong v66 read")
            check(diff["task"]=="difference" and diff["role"]=="diff" and diff["operands"]==[values[a],values[b]]
                  and diff["operand_labels"]==[labels[a],labels[b]]
                  and diff["expected"]==values[a]-values[b]>0,"wrong v66 difference")
        values = base["values"]
        shifted = group[6]["values"]
        check(base["tick_step"]==2*group[3]["tick_step"]==2*group[6]["tick_step"]
              and group[3]["values"]==values and shifted[a]-values[a]==shifted[b]-values[b]!=0
              and all(values[k]==shifted[k] for k in range(5) if k not in (a,b)),"invalid shift")
    check(Counter(q["value_labels"] for q in rows[::9])=={False:24,True:8},"unbalanced v66 views")


def register_training(state,rows,pin):
    """Reject previous targets first. Only then block all visible values, including distractors."""
    visible,series,images,labels,_,manifests = state
    training_sources(rows)
    targets = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    observed = cooccurrences(rows)
    sequences = {tuple(q["values"]) for q in rows}
    hashes = {q["image_sha256"] for q in rows}
    names = {v for q in rows for v in q["labels"]}
    check(len(targets)==64 and targets<=observed and not targets & visible,
          "repeated v66 training target")
    check(not series & sequences and not images & hashes and not labels & names,"v66 training overlap")
    visible.update(observed)
    series.update(sequences)
    images.update(hashes)
    labels.update(names)
    manifests["v66"] = pin


def add_training(state,root,plan):
    path = root/"data/manifest.jsonl"
    check(root.name in ORDER and sha(path)==plan["manifest"] and sha(path.parent/"audit.json")==plan["audit"]
          and plan["training_cases"]==288,"training manifest drift")
    register_training(state,read(path),plan["manifest"])


def sources(root):
    return endpoints.sources(root,PREFIXES)


def inventory(root):
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state,forbidden,proofs = previous_panels(reference,initial)
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    last = proofs[V65.name]
    check(plan["previous_stop"]=="transfer.json" and plan["previous_gate"]=="may_check_reload"
          and plan["previous_digest"]==last["digest"],"v65 veto does not match v66 plan")
    add_training(state,root,plan)
    visible,series,images,labels,_,_ = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    import score_shift_v66 as trial
    return visible,series,images,metadata(root,plan,adapter,state,proofs,trial,__file__,HISTORY_SHA)


def panel(root,font=None):
    return endpoints.transfer_panel(root,font,inventory,sources)


def score(root,frozen,replay):
    arm = "shift"
    src = frozen["sources"]
    reader = sha(Path(__file__))
    check(root.name in ORDER and src["candidate"]==arm and src["script"]==reader
          and frozen["scope"]=="Transfer veto for shift-v66. No selection or release.",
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
    check(adapter and adapter["adapter_model.safetensors"],"missing shift adapter")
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
