"""Authorize a transfer only after replaying v60's development veto and v61's selection.

Both trials restart from the same v48 adapter. Each group of four v60
training questions is followed by exactly two reads from its unlabelled chart.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_fractions_v60 as fractions
from transfer_fractions_v60 import (
    DAY, MANIFEST, P, TEMPLATES, V54, V59, add_panel, archive, authorize, check, cooccurrences,
    encode, geometry, lines, load, old, read, regression, reload_check, render_panel,
    score, sha, stop_after, verify_font,
)


V60 = DAY/"fractions-v60"
ORDER = ["endpoints-v61"]
PREFIXES = {"endpoints-v61":"芦泽 云月 怡星 杉亭 桑林"}
HISTORY_SHA = "20f8c4292b3953fbe6dafde6251a4f02b7cea743744e77b94ef0e70353a69a4a"


def archive_inputs():
    files = {P/k for k in (*fractions.HISTORY_FILES, "fractions-plan-v60.json", "score_fractions_v60.py",
                           "transfer_fractions_v60.py")}
    for sub in ("data","train","dev","scores"):
        folder = V60/sub
        files.update(f for f in folder.rglob("*.json*") if f.suffix in (".json", ".jsonl")
                     and "adapter" not in f.parts and "rebuild" not in f.parts and f.name != "comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(sha256(encode({k:sha(P/k) for k in HISTORY_FILES})).hexdigest()==HISTORY_SHA,
          "historical evidence or code changed")
    return fractions.history_lock()


def previous_panels(reference,initial):
    state,forbidden,proofs = fractions.previous_panels(reference,initial)
    plan,adapter = fractions.verify_stage(V60,reference,initial,forbidden)
    check(adapter is None,"expected v60 development veto")
    stop_after(V60,"dev")
    fractions.add_training(state,V60,plan)
    proofs[V60.name] = dict(stage="dev",digest=sha(V60/"scores/dev.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_endpoints_v61 as trial
    check(root.name in ORDER and trial.STOPS=={"endpoints-v61":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"endpoints plan or lineage changed")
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
    check(len(rows)==len({q["case_id"] for q in rows})==192,"missing or duplicate training case")
    original = read(V60/"data/manifest.jsonl")
    check(len(original)==128,"incomplete v60 control")
    for i in range(32):
        control = original[4*i:4*i+4]
        group = rows[6*i:6*i+6]
        check(control==group[:4],"changed v60 control row or order")
        q = control[2]
        check(q["split"]=="train" and not q["value_labels"] and q["task"]=="difference",
              "wrong source for endpoints")
        for j,role in enumerate(("high","low")):
            point = q["indices"][j]
            label = q["operand_labels"][j]
            expected = q["operands"][j]
            check(q["values"][point]==expected and q["source_case"]==q["case_id"],
                  "inconsistent original operands")
            probe = dict(q,case_id=q["case_id"]+"-"+role,task="read",role=role,point=point,
                         read_label=label,expected=expected,question=f'读图回答，{label}有多少{q["unit"]}？')
            check(group[4+j]==probe,"changed endpoint or training source")


def add_training(state,root,plan):
    training_sources(read(root/"data/manifest.jsonl"))
    old.add_training(state,root,plan)


def sources(root,prefixes=PREFIXES):
    check(root.name in prefixes,"unknown transfer version")
    version = root.name.split("-")[1]
    groups = {}
    for suffix, (name,group) in zip(old.SUFFIXES,old.sources(V54).items(),strict=True):
        labels = [word+suffix for word in prefixes[root.name].split()]
        check(len(labels)==5 and all(len(label)==3 for label in labels),"category length")
        groups[name.replace("v54-",version+"-")] = dict(group,labels=labels)
    return groups


def inventory(root):
    import score_endpoints_v61 as trial
    check(root.name in ORDER,"unregistered transfer root")
    reference,initial = history_lock()
    state,forbidden,proofs = previous_panels(reference,initial)
    plan,adapter = verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    last = proofs["fractions-v60"]
    check(plan["previous_stop"]=="dev.json" and plan["previous_gate"]=="may_check_transfer"
          and plan["previous_digest"]==last["digest"],"v60 veto does not match v61 plan")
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


def design(root,blocked,seen,groups=None):
    templates = read(TEMPLATES)
    n,series,attempts = old.allocate(templates[::12],blocked,seen)
    groups = sources(root) if groups is None else groups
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
    return transfer_panel(root,font,inventory,sources)


def transfer_panel(root,font,inventory_fn,source_fn):
    """Keep panel construction independent of the trial-specific training checks."""
    blocked,seen,old_images,metadata = inventory_fn(root)
    groups = source_fn(root)
    rows,extra = design(root,blocked,seen,groups)
    folder = root/"transfer/data"
    expected = load(TEMPLATES.parent/"audit.json")["environment"]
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


def main(panel_fn):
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
    frozen = panel_fn(args.root,args.font)
    print("Transfer manifest",frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root,frozen,args.replay or not args.score)
        if args.reload or args.regression:
            repeat = reload_check(args.root,transfer,args.replay or args.regression)
            if args.regression:
                regression(args.root,repeat,args.replay)


if __name__=="__main__":
    main(panel)
