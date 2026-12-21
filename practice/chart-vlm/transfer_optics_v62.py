"""Require a verified v61 veto before testing v62's vision-only update.

The control is byte-identical to v61. The candidate and comparison both
start at v48. A new transfer requires a separate development pass.
"""
from hashlib import sha256
from pathlib import Path

import transfer_endpoints_v61 as endpoints
from transfer_endpoints_v61 import (
    DAY, MANIFEST, P, add_panel, authorize, check, cooccurrences, encode, load, old, read,
    regression, reload_check, score, sha, stop_after, verify_font,
)


V61 = DAY/"endpoints-v61"
ORDER = ["optics-v62"]
PREFIXES = {"optics-v62":"紫斓 秋舟 玉顺 暮野 秀清"}
INPUT_SHA = "d02b1f7e88c5f0e3d4fe9b636519927f2770f2ace696684dbbffd38dde16437f"
HISTORY_SHA = "68091ba07ba04039740d14925f58658462f0aa01c2ab2b0c18f7c86ce0bd34a7"


def archive_inputs():
    files = {P/k for k in (*endpoints.HISTORY_FILES, "endpoints-plan-v61.json", "score_endpoints_v61.py",
                           "transfer_endpoints_v61.py")}
    for sub in ("data","train","dev","transfer/data"):
        files.update(f for f in (V61/sub).rglob("*.json*") if f.suffix in (".json", ".jsonl")
                     and "adapter" not in f.parts)
    for name in ("checkpoints.json","checkpoints.jsonl","dev.json","dev.jsonl"):
        files.add(V61/"scores"/name)
    return sorted(f.relative_to(P).as_posix() for f in files)


def archive_outcomes():
    files = set(INPUT_FILES)
    for sub in ("scores","transfer","repeat","regression"):
        files.update(f.relative_to(P).as_posix() for f in (V61/sub).rglob("*.json*")
                     if f.suffix in (".json",".jsonl") and "rebuild" not in f.parts and f.name!="comparison.json")
    return sorted(files)


INPUT_FILES = archive_inputs()
HISTORY_FILES = archive_outcomes()


def digest(files):
    return sha256(encode({k:sha(P/k) for k in files})).hexdigest()


def history_lock():
    check(digest(INPUT_FILES)==INPUT_SHA and digest(HISTORY_FILES)==HISTORY_SHA,
          "historical evidence or code changed")
    return endpoints.history_lock()


def confirmed_digest():
    """Read only. A digest can be sealed only after replaying a real veto."""
    check(digest(INPUT_FILES)==INPUT_SHA,"changed pre-veto evidence")
    previous_panels(*endpoints.history_lock())
    return digest(HISTORY_FILES)


def verify_veto(transfer):
    if not transfer["may_check_reload"]:
        return "transfer"
    repeat = reload_check(V61,transfer,True)
    check(repeat["may_check_regression"],"v61 reload mismatch requires investigation")
    verdict = regression(V61,repeat,True)
    check(not verdict["may_open_fresh"],"v61 still eligible")
    return "regression"


def previous_panels(reference,initial):
    check(reference==initial,"v62 must restart from v48")
    state,forbidden,proofs = endpoints.previous_panels(reference,initial)
    plan,adapter = endpoints.verify_stage(V61,reference,initial,forbidden)
    check(adapter and adapter!=initial and load(V61/"scores/dev.json")["checkpoint"]=="s032",
          "v61 checkpoint identity mismatch")
    endpoints.add_training(state,V61,plan)
    frozen = load(V61/"transfer/data/audit.json")
    src = frozen["sources"]
    check(src["adapter"]==adapter and src["script"]==sha(Path(endpoints.__file__))
          and src["development"]==sha(V61/"scores/dev.json") and src["manifests"]==state[-1]
          and src["prior_vetoes"]==proofs and src["historical_lock"]==endpoints.HISTORY_SHA,
          "v61 transfer drift")
    transfer = score(V61,frozen,True)
    check(transfer["adapter"]==adapter,"wrong v61 transfer adapter")
    stage = verify_veto(transfer)
    stop_after(V61,stage)
    add_panel(state,V61)
    check(tuple(map(len,state[:4]))==(16989,4251,6106,2153),"incomplete pre-v62 inventory")
    proofs[V61.name] = dict(stage=stage,digest=sha(V61/"scores"/(stage+".json")))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_optics_v62 as trial
    check(root.name in ORDER and trial.STOPS=={"optics-v62":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"optics plan or lineage changed")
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
    check(rows==read(V61/"data/manifest.jsonl"),"training rows must equal v61")
    endpoints.training_sources(rows)


def add_training(state,root,plan):
    for name in ("manifest.jsonl","audit.json"):
        check((root/"data"/name).read_bytes()==(V61/"data"/name).read_bytes(),"changed v61 control bytes")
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
    last = proofs["endpoints-v61"]
    gate = {"transfer":"may_check_reload","regression":"may_open_fresh"}[last["stage"]]
    check(plan["previous_stop"]==last["stage"]+".json" and plan["previous_gate"]==gate
          and plan["previous_digest"]==last["digest"],"v61 veto does not match v62 plan")
    add_training(state,root,plan)
    visible,series,images,labels,history,source = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    import score_optics_v62 as trial
    metadata = dict(candidate=plan["candidate"],adapter=adapter,plan=sha(trial.plan_file(root)),
                    development=sha(root/"scores/dev.json"),script=sha(Path(__file__)),
                    inventory=history["sources_sha256"],manifests=source,prior_vetoes=proofs,
                    historical_lock=HISTORY_SHA,scorer=sha(Path(trial.__file__)),
                    visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,metadata


def panel(root,font=None):
    return endpoints.transfer_panel(root,font,inventory,sources)


if __name__=="__main__":
    endpoints.main(panel)
