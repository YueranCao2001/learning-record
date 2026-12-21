"""Authorize the v57 transfer only after replaying both binding trials and v57 development.

The old score, renderer and regression protocols are used unchanged. A previous
trial with an unused independent evaluation is not a valid stopping point.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_binding_v55 as binding
from transfer_binding_v55 import (
    DAY, MANIFEST, P, TEMPLATES, V54, add_panel, archive, authorize, check, cooccurrences,
    encode, geometry, lines, load, old, read, regression, reload_check, render_panel, run_panel,
    score, sha, stop_after, verify_font,
)


V50 = DAY/"mid-v50"
ORDER = ["replay-v57"]
PREFIXES = {"replay-v57":"晴栖 沧麓 玉湛 枫洲 泉湾"}
HISTORY_FILES = sorted(binding.HISTORY_FILES + [
    "score_binding_v55.py", "transfer_binding_v55.py", "bind-plan-v55.json", "joint-plan-v56.json"])
HISTORY_SHA = "46bca3616594c1fbbf5be3a064ef1232970fccef2a591a9278df5b8dceb12cf2"


def history_lock():
    # The v56 plan pins the v55 veto. The v57 plan pins the v56 veto.
    # Recompute both verdicts and the consumed transfer inventory in previous_panels.
    check(sha256(encode({k:sha(P/k) for k in HISTORY_FILES})).hexdigest()==HISTORY_SHA,
          "historical evidence or code changed")
    return binding.history_lock()


def previous_panels(reference,initial):
    state = binding.previous_panels()
    forbidden = binding.prior_weights()
    proofs = load(V54/"transfer/data/audit.json")["sources"]["prior_vetoes"]
    proofs[V54.name] = dict(stage="regression",digest=sha(V54/"scores/regression.json"))
    for key in binding.ORDER:
        folder = DAY/key
        plan,adapter = binding.verify_stage(folder,reference,initial,forbidden)
        binding.add_training(state,folder,plan)
        if adapter:
            # Reconstruct all immutable evidence before admitting the prior panel.
            binding.panel(folder)
        stage = binding.prior_veto(folder,adapter)
        if adapter:
            add_panel(state,folder)
        proofs[key] = dict(stage=stage,digest=sha(folder/"scores"/(stage+".json")))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_replay_v57 as trial
    check(root.name in ORDER and trial.STOPS=={"replay-v57":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"replay plan or lineage changed")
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
    from score_replay_v57 import scene_labels
    # The first 128 v50 questions use the old v3 source names instead of an explicit labels field.
    source = {q["case_id"]:q for q in read(V50/"data/manifest.jsonl")[:128]}
    check(len(rows)==len({q["case_id"] for q in rows})==128,"missing or duplicate training case")
    for q in rows:
        item = source.get(q.get("source_case"))
        check(item is not None and q["split"]==item["split"]=="train"
              and q["labels"]==scene_labels(item)
              and all(q[k]==item[k] for k in ("values","image_sha256","image_path")),
              "unregistered training source")
    for index in range(0,len(rows),4):
        check(Counter(q["modality"] for q in rows[index:index+4])=={"text":2,"image":2},
              "incorrect training modalities")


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
    import score_replay_v57 as trial
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state,forbidden,proofs = previous_panels(reference,initial)
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    last = proofs["joint-v56"]
    check(plan["previous_stop"]==last["stage"]+".json" and plan["previous_digest"]==last["digest"],
          "v56 veto does not match v57 plan")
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
