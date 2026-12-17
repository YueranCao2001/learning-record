"""Frozen v28 colour-pair screen, then a separate post-training diagnostic."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from score_offgrid_difference import guarded_subtraction
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)

V27 = P/"results/2026-12-17/digit-v27"
DESIGN = P/"palette-design-v28.json"
PLAN = "69458bb4e8826ee064568b0b58a3cb6c7e85c26d9b2727ada26f9894a11c14b1"
FROZEN = "6b36e878c85b5e2d922ed48375388dcf91681b74892909d49cdba1e4487bdac5"
RECEIPT = "faf9161619630b8c6634455a08f0b5cd4a94ec696f5b135ad3d25e24c2756521"
REGRESSION = "c8e4d489fdbbe889db178e3f5d3bb1819d68f19b96dd30bec1573205a0ddd35a"
TRIALS = ("plain","palette")
ROLES = ("diff","high","low")
COLORS = {"a":"#184F79","b":"#913D26"}
PAIRS = ("both_correct","a_only","b_only","stable_wrong","changed_wrong","unusable_wrong")
STEPS, POSITIONS = (10,20), ("tick","midpoint")


def parent():
    receipt = V27/"train/digit/train-receipt.json"
    gate = V27/"scores/regression.json"
    check(sha(REFERENCE)==REF_SHA and sha(DESIGN)==PLAN and sha(receipt)==RECEIPT
          and sha(gate)==REGRESSION, "parent, reference or design drift")
    model,plan,decision = load(receipt),load(DESIGN),load(gate)
    check(plan["candidate"]=="palette" and plan["arms"]==list(TRIALS) and model["arm"]=="digit"
          and plan["parent"]==model["artifact_sha256"]==decision["adapter"]
          and plan["parent_parameters"]==model["parameter_sha256_after"]
          and decision["may_open_fresh"] is False, "v27 identity mismatch")
    return plan["parent"]


def grid(rows,arms):
    """A complete 24 × 2 × 3 join. Reject altered questions and mixed endpoint identities."""
    keys = list(product(range(1,25),COLORS,ROLES))
    check(len(rows)==len({q["case_id"] for q in rows})==144 and
          [(q["scene"],q["view"],q["role"]) for q in rows]==keys, "pilot coverage or order")
    cells = dict(zip(keys,rows,strict=True))
    check(len({q["image_sha256"] for q in rows})==48, "expected 48 distinct images")
    bins = Counter()
    for i in range(1,25):
        ref = cells[i,"a","diff"]
        bins[ref["tick_step"],ref["position"]] += 1
        high,low = ref["operands"]
        truth = dict(diff=high-low,high=high,low=low)
        check(high>low and [ref["values"][k] for k in ref["indices"]]==[high,low], "bad operands")
        check(ref["top_tick"]==15*ref["tick_step"] and all(v%ref["tick_step"]==
              (0 if ref["position"]=="tick" else ref["tick_step"]//2) for v in (high,low)), "tick drift")
        for view,role in product(COLORS,ROLES):
            q = cells[i,view,role]
            check(set(q["outputs"])==set(arms) and q["value_labels"] is False and
                  q["color"]==COLORS[view] and q["image_sha256"]==cells[i,view,"diff"]["image_sha256"],
                  "image or model drift")
            check(all(q[k]==ref[k] for k in ("values","operands","indices","operand_labels","position",
                  "tick_step","top_tick","unit","source_group","chart_type")) and
                  q["task"]==("difference" if role=="diff" else "read") and
                  q["question"]==cells[i,"a",role]["question"] and q["expected"]==truth[role],
                  "unmatched colour pair")
            if role!="diff":
                check(q["read_label"]==ref["operand_labels"][int(role=="low")], "endpoint label drift")
    check(bins=={k:6 for k in product(STEPS,POSITIONS)}, "pilot strata drift")
    return cells


def answer(chart,arm):
    raw = {k:chart[k]["outputs"][arm]["formatted"] for k in ROLES}
    values,correct = {},{}
    for k,a in raw.items():
        valid = type(a["observed"]) is int and a["unit_correct"] is True
        values[k] = a["observed"] if valid else None
        correct[k] = a["status"]=="correct"
        check(correct[k]==(valid and values[k]==chart[k]["expected"]), "strict flag mismatch")
    manual,unit,refusal = guarded_subtraction(raw["high"],raw["low"])
    if refusal or unit!=chart["diff"]["unit"]:
        manual = None
    residual = None if manual is None or values["diff"] is None else values["diff"]-manual
    both = correct["high"] and correct["low"]
    return dict(values=values,correct=correct,both_reads=both,manual=manual,
                manual_correct=manual==chart["diff"]["expected"],residual=residual,
                consistent=residual==0,consistent_wrong=residual==0 and not correct["diff"],
                wrong_despite_reads=both and not correct["diff"])


def pair(a,b):
    x,y = a["values"]["diff"],b["values"]["diff"]
    left,right = a["correct"]["diff"],b["correct"]["diff"]
    if left or right:
        status = "both_correct" if left and right else ("a_only" if left else "b_only")
    elif x is None or y is None:
        status = "unusable_wrong"
    else:
        status = "stable_wrong" if x==y else "changed_wrong"
    ends = [(a["values"][k],b["values"][k]) for k in ("high","low")]
    same = None if any(None in p for p in ends) else all(u==v for u,v in ends)
    return dict(a=a,b=b,status=status,flip=left!=right,changed_number=x is not None and y is not None and x!=y,
                same_reads=same)


def counts(part,arm):
    scenes = [q[arm] for q in part]
    charts = [s[v] for s in scenes for v in COLORS]
    def hits(key):
        return sum(s[key] for s in charts)
    statuses = Counter(s["status"] for s in scenes)
    return dict(n=len(part),**{k:statuses[k] for k in PAIRS},
                flips=sum(s["flip"] for s in scenes),changed_numbers=sum(s["changed_number"] for s in scenes),
                flips_same_reads=sum(s["flip"] and s["same_reads"] is True for s in scenes),
                flips_changed_reads=sum(s["flip"] and s["same_reads"] is False for s in scenes),
                a_correct=sum(s["a"]["correct"]["diff"] for s in scenes),
                b_correct=sum(s["b"]["correct"]["diff"] for s in scenes),
                direct_correct=sum(q["correct"]["diff"] for q in charts),
                endpoint_correct=sum(q["correct"][k] for q in charts for k in ("high","low")),
                both_reads=hits("both_reads"),manual_correct=hits("manual_correct"),
                wrong_despite_reads=hits("wrong_despite_reads"),consistent=hits("consistent"),
                consistent_wrong=hits("consistent_wrong"),unusable=sum(q["residual"] is None for q in charts))


def statistics(rows,arms):
    cells = grid(rows,arms)
    scenes = []
    for i in range(1,25):
        ref = cells[i,"a","diff"]
        scene = {k:ref[k] for k in ("scene","tick_step","position","operands","expected","unit","question")}
        for arm in arms:
            scene[arm] = pair(*(answer({k:cells[i,v,k] for k in ROLES},arm) for v in COLORS))
        scenes.append(scene)
    splits = {"all":scenes}
    for step in STEPS:
        splits[f"step_{step}"] = [q for q in scenes if q["tick_step"]==step]
    for pos in POSITIONS:
        splits[pos] = [q for q in scenes if q["position"]==pos]
        for step in STEPS:
            splits[f"step_{step}_{pos}"] = [q for q in splits[pos] if q["tick_step"]==step]
    groups = {k:{m:counts(part,m) for m in arms} for k,part in splits.items()}
    return dict(groups=groups,scenes=scenes)


def gate(stats):
    flipped = [s["scene"] for s in stats["scenes"] if s["parent"]["flip"]]
    check(len(flipped)==stats["groups"]["all"]["parent"]["flips"], "inconsistent parent screen")
    return dict(flip_scenes=flipped,may_train=bool(flipped))


def pilot(root,replay):
    from build_palette_v28 import verify_pilot
    adapter = parent()
    source,audit = verify_pilot(root,images=False)
    path = root/"pilot/combined.jsonl"
    cases = read_cases(path)
    check(sha(path)==audit["manifests"]["pilot"]==FROZEN and list(cases.values())==source, "pilot source drift")
    scores,sizes,run = read_run(root/"probe/parent",cases,load(REFERENCE),adapter,path)
    rows = [dict(q,outputs={"parent":scores[i]}) for i,q in cases.items()]
    stats = statistics(rows,("parent",))
    result = dict(scope="Screen v27 digit only. A direct strict correctness flip across colours permits training. "
                        "Two wrong numbers, even when different, cannot trigger training.",
                  design=PLAN,script=sha(Path(__file__)),manifest=sha(path),audit=sha(root/"data/audit.json"),
                  parent=adapter,parent_receipt=RECEIPT,regression=REGRESSION,run=run,**gate(stats),**stats)
    archive(root/"scores",{"pilot.json":encode(result),"pilot.jsonl":lines(rows)},replay)
    return result,rows,sizes


def before(root,replay):
    return pilot(root,replay)[0]


def contrasts(stats):
    scenes = stats["scenes"]
    result = {}
    for left,right in (("parent","plain"),("parent","palette"),TRIALS):
        a,b = ({q["scene"]:q[m]["status"]=="both_correct" for q in scenes} for m in (left,right))
        change = changes(a,b)
        change["net"] = change["gained"]-change["lost"]
        changed = [q for q in scenes if a[q["scene"]]!=b[q["scene"]]]
        change["detail"] = [dict(scene=q["scene"],operands=q["operands"],expected=q["expected"],
                                 before=[q[left][v]["values"]["diff"] for v in COLORS],
                                 after=[q[right][v]["values"]["diff"] for v in COLORS]) for q in changed]
        result[left+"_to_"+right] = change
    return result


def after(root,replay):
    original,rows,expected = pilot(root,True)
    check(original["may_train"] is True,"no parent correctness flip; training disabled")
    # Lazy imports keep the first stage independent of all training and plotting code.
    from train_palette_v28 import development
    from plot_palette_v28 import plot
    dev = development(root,True)
    adapters = dev["adapters"]
    check(encode(dev)==(root/"scores/dev.json").read_bytes() and dev["candidate"]=="palette" and
          set(adapters)=={"parent",*TRIALS} and adapters["parent"]==original["parent"] and
          len({a["adapter_model.safetensors"] for a in adapters.values()})==3,"development model drift")
    path = root/"pilot/combined.jsonl"
    cases = read_cases(path)
    runs = {"parent":original["run"]}
    for m in TRIALS:
        scores,sizes,runs[m] = read_run(root/"probe"/m,cases,load(REFERENCE),adapters[m],path)
        check(sizes==expected,"prompt changed")
        for q in rows:
            q["outputs"][m] = scores[q["case_id"]]
    stats = statistics(rows,("parent",*TRIALS))
    check(all(v["parent"]==original["groups"][k]["parent"] for k,v in stats["groups"].items()),
          "parent results changed")
    comparisons = contrasts(stats)
    result = dict(scope="Seen pilot only. No selection or release. Primary = palette minus plain, "
                        "both direct strict answers correct. Endpoint subtraction is diagnostic only.",
                  definitions="Counts per pair unless a_correct/b_correct, direct, both_reads, manual or "
                              "consistency (2 images per pair), or endpoint_correct (4 per pair). "
                              "Residual = direct - (high - low) with valid integers and units only.",
                  pilot=sha(root/"scores/pilot.json"),dev=sha(root/"scores/dev.json"),runs=runs,
                  script=sha(Path(__file__)),plot=sha(Path(__file__).with_name("plot_palette_v28.py")),
                  primary=comparisons["plain_to_palette"],comparisons=comparisons,**stats)
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows),"seen.svg":plot(result)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--before",action="store_true")
    stage.add_argument("--after",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = (before if args.before else after)(args.root,args.replay)
    for name,group in report["groups"]["all"].items():
        print(name,"both",group["both_correct"],"flips",group["flips"],"of",group["n"])
    if args.before:
        print("May train",report["may_train"],"flip scenes",report["flip_scenes"])
    else:
        print("Net both correct",report["primary"]["net"])
