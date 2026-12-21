"""Test the v63 range mix only after replaying the v62 regression veto.

V63 retains all but twelve unmarked differences and their two reads.
It restarts at v48. Only original training examples can replace a difference.
"""
from hashlib import sha256
from pathlib import Path

import transfer_optics_v62 as optics
from score_endpoints_v61 import extend
from transfer_optics_v62 import (
    DAY, MANIFEST, P, add_panel, authorize, check, cooccurrences, digest, encode, endpoints,
    load, old, read, regression, reload_check, score, sha, stop_after, verify_font,
)


V49 = DAY/"pairs-v49"
V62 = DAY/"optics-v62"
ORDER = ["range-v63"]
PREFIXES = {"range-v63":"朝宁 远渡 禾青 星坡 新汀"}
HISTORY_SHA = "91d35503df8b00e2abf1e62959d7be4a81d6634ed108896cf0071534131954d2"


def archive_inputs():
    files = {P/k for k in (*optics.HISTORY_FILES, "optics-plan-v62.json", "score_optics_v62.py",
                           "transfer_optics_v62.py")}
    for sub in ("data","train","dev","scores","transfer","repeat","regression"):
        files.update(f for f in (V62/sub).rglob("*.json*") if f.suffix in (".json",".jsonl") and
                     "adapter" not in f.parts and "rebuild" not in f.parts and f.name!="comparison.json")
    return sorted(f.relative_to(P).as_posix() for f in files)


HISTORY_FILES = archive_inputs()


def history_lock():
    check(digest(HISTORY_FILES)==HISTORY_SHA,"historical evidence or code changed")
    return optics.history_lock()


def previous_panels(reference,initial):
    check(reference==initial,"v63 must restart from v48")
    state,forbidden,proofs = optics.previous_panels(reference,initial)
    plan,adapter = optics.verify_stage(V62,reference,initial,forbidden)
    check(adapter and adapter!=initial and load(V62/"scores/dev.json")["checkpoint"]=="s032",
          "v62 checkpoint identity mismatch")
    optics.add_training(state,V62,plan)
    frozen = load(V62/"transfer/data/audit.json")
    src = frozen["sources"]
    check(src["adapter"]==adapter and src["script"]==sha(Path(optics.__file__))
          and src["development"]==sha(V62/"scores/dev.json") and src["manifests"]==state[-1]
          and src["prior_vetoes"]==proofs and src["historical_lock"]==optics.HISTORY_SHA,
          "v62 transfer drift")
    transfer = score(V62,frozen,True)
    check(transfer["adapter"]==adapter and transfer["may_check_reload"]
          and transfer["transfer_checks"]==dict(axis=True,labels=True,probes=True),"v62 transfer not passed")
    repeat = reload_check(V62,transfer,True)
    check(repeat["may_check_regression"],"v62 reload mismatch")
    verdict = regression(V62,repeat,True)
    check(not verdict["may_open_fresh"] and verdict["regression"]=={"v3":False},"missing v62 v3 veto")
    stop_after(V62,"regression")
    add_panel(state,V62)
    check(tuple(map(len,state[:4]))==(17123,4267,6138,2233),"incomplete pre-v63 inventory")
    proofs[V62.name] = dict(stage="regression",digest=sha(V62/"scores/regression.json"))
    return state,forbidden,proofs


def verify_stage(root,reference,initial,forbidden):
    import score_range_v63 as trial
    check(root.name in ORDER and trial.STOPS=={"range-v63":{"s032":32,"s008":8}},"unknown training trial")
    dev = trial.development(root,True)
    path = trial.plan_file(root)
    plan = load(path)
    arm = root.name.split("-")[0]
    stops = trial.STOPS[root.name]
    check(dev["plan"]==sha(path) and plan["candidate"]==arm and plan["initial"]==initial
          and plan["parent"]==dev["adapters"]["parent"]==reference and plan["arms"]==list(stops)
          and plan["stops"]==stops,"range plan or lineage changed")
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


def validate_range(q,control):
    check(q["split"]=="train" and q["task"]=="difference" and not q["value_labels"],
          "not an unmarked training difference")
    tick = q["tick_step"]
    check((q["chart_type"],tick)==(control["chart_type"],control["tick_step"]),"chart or tick changed")
    a,b = q["indices"]
    hi,lo = q["operands"]
    check([q["labels"][a],q["labels"][b]]==q["operand_labels"] and
          [q["values"][a],q["values"][b]]==[hi,lo] and q["expected"]==hi-lo,"wrong source operands")
    check(hi-lo>tick and (hi-lo)%tick!=0,"wrong range")


def training_sources(rows):
    check(len(rows)==len({r["case_id"] for r in rows})==192,"missing or duplicate training case")
    original = read(V62/"data/manifest.jsonl")
    optics.training_sources(original)
    pool = {r["case_id"]:r for r in read(V49/"data/manifest.jsonl")}
    check(rows[72:]==original[72:],"changed v62 tail")
    for start in range(0,72,6):
        group = rows[start:start+6]
        control = original[start:start+6]
        check(all(group[k]==control[k] for k in (0,1,3)),"changed v62 control")
        q = group[2]
        raw = pool.get(q["case_id"])
        check(raw and q==dict(raw,modality="image",source_trial=V49.name,source_case=raw["case_id"]),
              "changed v49 source")
        validate_range(q,control[2])
        check(group[4:]==[extend(q,j) for j in (0,1)],"changed endpoint")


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
    last = proofs[V62.name]
    check(plan["previous_stop"]=="regression.json" and plan["previous_gate"]=="may_open_fresh"
          and plan["previous_digest"]==last["digest"],"v62 veto does not match v63 plan")
    add_training(state,root,plan)
    visible,series,images,labels,history,source = state
    new = {name for group in sources(root).values() for name in group["labels"]}
    check(len(new)==80 and not new & labels,"repeated transfer names")
    import score_range_v63 as trial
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
