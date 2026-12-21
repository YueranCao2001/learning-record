"""Gate v60 using the original sampling and scoring protocols.

Resume from the fixed v48 reference, never from the rejected v59 checkpoint.
All v59 transfer material remains excluded from new targets.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_balance_v59 as balance
from transfer_balance_v59 import (
    DAY, MANIFEST, P, TEMPLATES, V49, V54, V58, add_panel, archive, authorize, check, cooccurrences,
    encode, geometry, lines, load, old, read, regression, reload_check, render_panel, run_panel,
    score, sha, stop_after, verify_font,
)


V32 = DAY.parent/"2026-12-17/half-v32"
V59 = DAY/"balance-v59"
ORDER = ["fractions-v60"]
PREFIXES = {"fractions-v60":"河星 华芷 兰渡 芳茶 观棠"}
HISTORY_SHA = "2f44efdc6174fb1cc80719490e5f1abb7ee4a8dfecef6b4c704154711d079a17"


def archive_inputs():
    files = {P/k for k in (*balance.HISTORY_FILES, "balance-plan-v59.json", "score_balance_v59.py",
                           "transfer_balance_v59.py")}
    for sub in ("data","train","dev","scores","transfer"):
        folder = V59/sub
        files.update(f for f in folder.rglob("*.json*") if f.suffix in (".json", ".jsonl")
                     and "adapter" not in f.parts and "rebuild" not in f.parts and f.name != "comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(sha256(encode({k:sha(P/k) for k in HISTORY_FILES})).hexdigest()==HISTORY_SHA,
          "historical evidence or code changed")
    reference, _ = balance.history_lock()
    check(reference==load(DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"],
          "incorrect v48 reference")
    return reference,reference


def previous_panels(reference,initial):
    check(reference==initial,"v60 must restart from v48")
    prior = load(V58/"train/unit/train-receipt.json")["artifact_sha256"]
    state,forbidden,proofs = balance.previous_panels(reference,prior)
    plan,adapter = balance.verify_stage(V59,reference,prior,forbidden)
    check(adapter and adapter!=initial,"v59 checkpoint identity mismatch")
    balance.add_training(state,V59,plan)
    frozen = load(V59/"transfer/data/audit.json")
    check(frozen["sources"]["adapter"]==adapter and frozen["sources"]["script"]==sha(Path(balance.__file__))
          and frozen["sources"]["development"]==sha(V59/"scores/dev.json"),"v59 transfer drift")
    transfer = balance.score(V59,frozen,True)
    check(transfer["transfer_checks"]==dict(axis=False,labels=True,probes=True)
          and not transfer["may_check_reload"] and transfer["adapter"]==adapter,"missing v59 transfer veto")
    stop_after(V59,"transfer")
    add_panel(state,V59)
    check(tuple(map(len,state[:4]))==(16846,4235,6074,2073),"incomplete pre-v60 inventory")
    proofs[V59.name] = dict(stage="transfer",digest=sha(V59/"scores/transfer.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_fractions_v60 as trial
    check(root.name in ORDER and trial.STOPS=={"fractions-v60":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"fractions plan or lineage changed")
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
    check(len(rows)==len({q["case_id"] for q in rows})==128,"missing or duplicate training case")
    original = read(V59/"data/manifest.jsonl")
    # Keep the three unchanged streams identical, including the update order.
    for start in (0,1,3):
        check(rows[start::4]==original[start::4],"v59 anchor stream changed")
    plain = rows[2::4]
    check(Counter(q["source_trial"] for q in plain)=={"half-v32":24,"mid-v50":8},
          "wrong number of half-step or whole-tick questions")
    pools = {V32.name:{q["case_id"]:q for q in read(V32/"data/manifest.jsonl")},
             "mid-v50":{q["case_id"]:q for q in read(DAY/"mid-v50/data/manifest.jsonl")[200:]
                        if q["position"] in ("midpoint_operands","equal_offset")}}
    for q in plain:
        trial = q["source_trial"]
        item = pools[trial].get(q["case_id"])
        check(item and item["split"]=="train" and item["task"]=="difference" and not item["value_labels"],
              "unregistered training source")
        check(q==dict(item,modality="image",source_case=item["case_id"],source_trial=trial),
              "changed plain training row")


def add_training(state,root,plan):
    training_sources(read(root/"data/manifest.jsonl"))
    old.add_training(state,root,plan)


def sources(root):
    check(root.name in PREFIXES,"unknown transfer version")
    version = root.name.split("-")[1]
    groups = {}
    for suffix, (name,group) in zip(old.SUFFIXES,old.sources(V54).items(),strict=True):
        labels = [word+suffix for word in PREFIXES[root.name].split()]
        check(len(labels)==5 and all(len(label)==3 for label in labels),"category length")
        groups[name.replace("v54-",version+"-")] = dict(group,labels=labels)
    return groups


def inventory(root):
    import score_fractions_v60 as trial
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state,forbidden,proofs = previous_panels(reference,initial)
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    last = proofs["balance-v59"]
    check(plan["previous_stop"]=="transfer.json" and plan["previous_gate"]=="may_check_reload"
          and plan["previous_digest"]==last["digest"],"v59 veto does not match v60 plan")
    add_training(state,root,plan)
    visible,series,images,labels,history,source = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    metadata = dict(candidate=plan["candidate"],adapter=adapter,plan=sha(trial.plan_file(root)),
                    development=sha(root/"scores/dev.json"),script=sha(Path(__file__)),
                    inventory=history["sources_sha256"],manifests=source,prior_vetoes=proofs,
                    historical_lock=HISTORY_SHA,scorer=sha(Path(trial.__file__)),
                    visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,metadata


def design(root,blocked,seen):
    templates = read(TEMPLATES)
    n,series,attempts = old.allocate(templates[::12],blocked,seen)
    groups = sources(root)
    rows = [old.substitute(q,series[q["scene"]],n,groups,root.name.split("-")[1]) for q in templates]
    check(len(rows)==len({q["case_id"] for q in rows})==192 and len({q["image_path"] for q in rows})==32,
          "question coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows)==
          {(task,flag):48 for task in ("difference","read") for flag in (False,True)},"strata")
    sequences = {tuple(q["values"]) for q in rows}
    pairs = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    check(len(sequences)==16 and not sequences & seen,"series overlap")
    check(len(pairs)==48 and not pairs & blocked,"historical target overlap")
    check(sum(q["task"]=="difference" and q["expected"]<q["tick_step"] for q in rows)==76,"short-gap count")
    changes = [dict(scene=q["scene"],role=q["role"],before=r["expected"],after=q["expected"])
               for q,r in zip(rows,templates,strict=True) if q["task"]=="difference"
               and not q["value_labels"] and q["expected"]!=r["expected"]]
    visible = cooccurrences(rows)
    return rows,dict(seed=old.SEED,intervals=n,attempts=attempts,changed_gaps=changes,changed_ranks=[],
                     new_category_names=80,blocked_pairs=len(blocked),new_series=len(sequences),new_pairs=len(pairs),
                     unique_inverse_points=80,visible_pairs=len(visible),incidental_overlap=len(visible & blocked),
                     known_target_overlap=0,overlap_scope="Targets exclude all historical co-occurrences. "
                     "Incidental overlap includes distractors.")


def panel(root,font=None):
    blocked,seen,old_images,metadata = inventory(root)
    rows,extra = design(root,blocked,seen)
    folder = root/"transfer/data"
    expected = load(TEMPLATES.parent/"audit.json")["environment"]
    groups = sources(root)
    extra["geometry"],extra["ticks"] = geometry(rows,groups)
    if font is not None:
        import PIL
        check(not folder.parent.exists(),"transfer already opened")
        check(expected=={"font":sha(font),"pillow":PIL.__version__},"render settings changed")
        verify_font(font,groups)
        rebuild = root/"transfer/rebuild"
        for dest in (folder,rebuild):
            check(render_panel(dest,rows,font,extra["geometry"])==expected,"render settings drift")
        images = {q["image_path"]:sha(folder/q["image_path"]) for q in rows[::6]}
        check(all(sha(rebuild/k)==v for k,v in images.items()),"render mismatch")
    else:
        images = {q["image_path"]:q["image_sha256"] for q in read(folder/MANIFEST)}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in images.items()),"image drift")
    check(len(images)==len(set(images.values()))==32 and not set(images.values()) & old_images
          and all(re.fullmatch("[0-9a-f]{64}",h) for h in images.values()),"image coverage")
    manifest = lines([dict(q,image_sha256=images[q["image_path"]]) for q in rows])
    result = dict(scope=f"Transfer veto for {root.name}. No selection or release.",
                  environment=expected,sources=metadata,manifest=sha256(manifest).hexdigest(),**extra)
    archive(folder,{MANIFEST:manifest,"audit.json":encode(result)},font is None)
    return result


if __name__=="__main__":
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
