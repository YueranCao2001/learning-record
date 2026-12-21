"""Gate the v55/v56 transfer panels on the original development and history checks.

Reuse the v52 chart generator, answer scorer and exact reload/regression rules.
The two binding studies reuse training scenes; only their transfer charts are new.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_sprint_v52 as old
from transfer_sprint_v52 import (
    DAY, MANIFEST, P, TEMPLATES, add_panel, archive, authorize, check, cooccurrences,
    encode, geometry, lines, load, read, regression, reload_check, render_panel, run_panel,
    score, sha, stop_after, verify_font,
)


V49 = DAY/"pairs-v49"
V54 = DAY/"final-v54"
PREFIXES = {"bind-v55":"星野 河澄 翠岭 沐江 海菱", "joint-v56":"芸峰 鹤林 弦月 石棠 云璧"}
ORDER = list(PREFIXES)
HISTORY_SHA = "7843a52d39c8fa3507dd747b52c4c5af653057b85990d27f684dfc07bed49984"


def archive_inputs():
    files = {P/k for k in ("score_sprint_v52.py", "transfer_sprint_v52.py", "build_scale_v53.py")}
    files.update(P/k for k in old.HISTORY_FILES)
    for trial in old.ORDER:
        folder = DAY/trial
        files.add(old.plan_file(folder))
        for subdir in ("data", "train", "dev", "transfer", "scores", "repeat", "regression"):
            files.update(f for f in (folder/subdir).rglob("*.json*") if f.suffix in (".json", ".jsonl")
                         and "adapter" not in f.parts and "rebuild" not in f.parts and f.name != "comparison.json")
    files.add(DAY/"scale-v53/named/parent/manifest.jsonl")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    # Cover the entire v51 lock, the next three trials and all inherited scoring code.
    digest = sha256(encode({k:sha(P/k) for k in HISTORY_FILES})).hexdigest()
    check(digest == HISTORY_SHA, "historical evidence or code changed")
    stop_after(old.V51, "transfer")
    for name, stage in zip(old.ORDER, ("transfer","regression","regression"), strict=True):
        root = DAY/name
        stop_after(root, stage)
        verdict = load(root/"scores"/(stage+".json"))
        check((not verdict["may_check_reload"]) if stage=="transfer" else
              (not verdict["may_open_fresh"] and verdict["regression"]=={"v3":False}),
              "historical veto missing")
    ref = load(DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"]
    check(ref == load(V54/"scores/dev.json")["adapters"]["parent"], "contrast adapter drift")
    return ref, ref


def previous_panels():
    state = old.v51.inventory(old.V51)
    add_panel(state,old.V51)
    for name in old.ORDER:
        root = DAY/name
        old.add_training(state,root,load(old.plan_file(root)))
        add_panel(state,root)
    visible, series, images, labels = state[:4]
    check(tuple(map(len,(visible,series,images,labels)))==(16430,4187,5978,1833),
          "incomplete pre-v55 inventory")
    return state


def prior_weights():
    blocked = {a["adapter_model.safetensors"] for a in
               load(old.v51.v48.V40/"scores/dev.json")["adapters"].values()}
    for path in HISTORY_FILES:
        if path.endswith("/train-receipt.json"):
            check(len(path.split("/"))>=3,"bad training path")
            record = load(P/path)
            if "artifact_sha256" in record:
                blocked.add(record["artifact_sha256"]["adapter_model.safetensors"])
    return blocked


def verify_stage(root,reference,initial,forbidden):
    import score_binding_v55 as trial
    check(root.name in ORDER and trial.ORDER==ORDER,"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"binding plan or lineage changed")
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
    source = {q["case_id"]:q for q in read(V49/"data/manifest.jsonl")}
    check(rows and len(rows)==len({q["case_id"] for q in rows}),"duplicate training case")
    for q in rows:
        item = source.get(q.get("source_case"))
        check(item is not None and q["split"]==item["split"]=="train"
              and all(q[k]==item[k] for k in ("values","labels","image_sha256","image_path")),
              "unregistered training source")
    check(Counter(q["modality"] for q in rows)=={"text":3*len(rows)//4,"image":len(rows)//4},
          "incorrect training modalities")


def add_training(state,root,plan):
    rows = read(root/"data/manifest.jsonl")
    training_sources(rows)
    # This branch checks every image, series and visible pair against the v54 inventory.
    old.add_training(state,root,plan)


def prior_veto(folder,adapter):
    if not adapter:
        stage = "dev"
    else:
        frozen = load(folder/"transfer/data/audit.json")
        check(frozen["sources"]["adapter"]==adapter and frozen["sources"]["script"]==sha(Path(__file__))
              and frozen["sources"]["development"]==sha(folder/"scores/dev.json"),
              "prior adapter or verdict drift")
        verified = score(folder,frozen,True)
        stage = "transfer"
        if verified["may_check_reload"]:
            repeat = reload_check(folder,verified,True)
            stage = "reload"
            if repeat["may_check_regression"]:
                verdict = regression(folder,repeat,True)
                check(not verdict["may_open_fresh"],"prior trial requires independent evaluation")
                stage = "regression"
    stop_after(folder,stage)
    return stage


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
    import score_binding_v55 as trial
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state = previous_panels()
    forbidden = prior_weights()
    proofs = load(V54/"transfer/data/audit.json")["sources"]["prior_vetoes"]
    proofs[V54.name] = dict(stage="regression",digest=sha(V54/"scores/regression.json"))
    for key in ORDER[:ORDER.index(root.name)]:
        folder = DAY/key
        plan,adapter = verify_stage(folder,reference,initial,forbidden)
        add_training(state,folder,plan)
        stage = prior_veto(folder,adapter)
        if adapter:
            add_panel(state,folder)
        proofs[key] = dict(stage=stage,digest=sha(folder/"scores"/(stage+".json")))
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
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
