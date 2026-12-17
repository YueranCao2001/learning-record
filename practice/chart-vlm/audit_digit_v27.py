"""v27 post-training comparison on v26 charts. No model selection or release decision."""
import argparse
from itertools import product
from pathlib import Path

from audit_triad_v23 import summarize
from paired_axis_v26 import FROZEN
from plot_digit_v27 import plot
from transfer_layout_v19 import (MANIFEST, P, REFERENCE, REF_SHA, archive, changes, check,
                                 encode, lines, load, read_cases, read_run, sha, summarize as veto)

V26 = P/"results/2026-12-17/axis-v26"
DECISION = "2df7a4c669f921ef06fbf2ff1e09894120649324c9dacb016632d323d8245dbd"
PAIRED = "5ab404e6064c823a1a57479277f2e7daab65afd0bc91d15f4187d417fbecc3bf"
DEV = "d70b83cdf02f931fe3e9631f12ded96193fc75bd9a41e0efc196130ebb702843"
ARMS = ("base","parent","axis","plain","digit")
TRIALS = ("plain","digit")


def archived():
    """Authenticate all three prior runs and reconstruct the original two-model veto."""
    folder = V26/"scores"
    path = V26/"transfer/data"/MANIFEST
    check(sha(path)==FROZEN and sha(REFERENCE)==REF_SHA and sha(folder/"transfer.json")==DECISION
          and sha(folder/"dev.json")==DEV and sha(folder/"paired.json")==PAIRED, "v26 input drift")
    prior = load(folder/"paired.json")
    verdict = load(folder/"transfer.json")
    adapters = load(folder/"dev.json")["adapters"]
    check(verdict["candidate"]=="axis" and verdict["adapter"]==adapters["axis"]
          and prior["decision"]==DECISION and sha(path.parent/"audit.json")==verdict["audit"]
          and load(path.parent/"audit.json")["manifest"]==FROZEN, "v26 transfer binding")
    cases = read_cases(path)
    scores,runs = {},{}
    for arm in ARMS[:3]:
        location = V26/("extra" if arm=="parent" else "transfer")/arm
        scores[arm],sizes,runs[arm] = read_run(location,cases,load(REFERENCE),adapters.get(arm),path)
        if arm=="base":
            reference = sizes
        check(sizes==reference and runs[arm]==prior["runs"][arm], "changed v26 run")
        if arm!="parent":
            check(runs[arm]==verdict["runs"][arm], "changed v26 decision inputs")
    rows = [dict(q,outputs={m:scores[m][i] for m in ARMS[:3]}) for i,q in cases.items()]
    original = [dict(q,outputs={m:q["outputs"][m] for m in ("base","axis")}) for q in rows]
    result = veto(original,"axis")
    check(all(verdict[k]==v for k,v in result.items()) and result["may_check_reload"] is False,
          "v26 verdict drift")
    archive(folder,{"transfer.jsonl":lines(original),"paired.jsonl":lines(rows)},True)
    return cases, reference, adapters["parent"], scores, runs


def correct(q,m):
    return q["outputs"][m]["formatted"]["status"]=="correct"


def transition(part,a,b):
    flags = [{q["case_id"]:correct(q,m) for q in part} for m in (a,b)]
    left,right = flags
    result = changes(left,right)
    result.update(net=result["gained"]-result["lost"],
                  kept_ids=[i for i in left if left[i] and right[i]],
                  missed_ids=[i for i in left if not left[i] and not right[i]])
    return result


def counts(part):
    return dict(n=len(part),correct={m:sum(correct(q,m) for q in part) for m in ARMS},
                changes={a+"_to_"+b:transition(part,a,b)
                         for a,b in [*product(("base","parent","axis"),TRIALS),
                                     ("parent","axis"),TRIALS]})


def detail(q):
    """An invalid response cannot count as a numeric suffix change or a correct read."""
    values, errors = {}, {}
    for m in ARMS:
        a = q["outputs"][m]["formatted"]
        number = a["observed"] if type(a["observed"]) is int and a["unit_correct"] else None
        values[m] = number
        if number is None:
            errors[m] = "invalid_or_wrong_unit"
        elif number==q["expected"]:
            errors[m] = "correct"
        elif number>=0 and str(number)[:-1]==str(q["expected"])[:-1]:
            errors[m] = "last_digit_only"
        else:
            errors[m] = "prefix_changed"
        check((errors[m]=="correct")==correct(q,m), "inconsistent strict score")
    return dict(case_id=q["case_id"],scene=q["scene"],role=q["role"],tick_step=q["tick_step"],
                label=q["read_label"],expected=q["expected"],unit=q["unit"],values=values,errors=errors)


def retention(part):
    """Count gains on the original mistakes separately from preserving original hits."""
    kept = [q for q in part if correct(q,"parent")]
    other = [q for q in part if not correct(q,"parent")]
    def compare(subset):
        delta = transition(subset,*TRIALS)
        return dict(n=len(subset),correct={m:sum(correct(q,m) for q in subset) for m in ARMS},
                    plain_to_digit=delta)
    return dict(n=len(part),parent_correct=compare(kept),parent_wrong=compare(other))


def statistics(rows):
    charts = summarize(rows)
    groups = {}
    for flag,task in product((False,True),("read","difference")):
        part = [q for q in rows if q["task"]==task and q["value_labels"] is flag]
        check(len(part)==48, "wrong stratum size")
        groups[task+("_labels" if flag else "_axis")] = counts(part)
    groups["read_total"] = counts([q for q in rows if q["task"]=="read"])
    reads = [q for q in rows if q["task"]=="read" and not q["value_labels"]]
    entries = [detail(q) for q in reads]
    old = groups["read_axis"]["changes"]["parent_to_axis"]
    known = load(V26/"scores/paired.json")["groups"]["read_axis"]["all"]["axis_vs"]["parent"]
    check(old["lost_ids"]==known["lost_ids"] and len(old["lost_ids"])==3 and
          groups["read_axis"]["correct"]["parent"]==7, "prior read cases changed")
    lost = [q for q in reads if q["case_id"] in old["lost_ids"]]
    prior_values = {q["expected"] for q in lost}
    prior_digits = {v%10 for v in prior_values}
    # All cases remain in the primary comparison. These cuts explain concentration in the old failures.
    cuts = dict(v26_losses=lost,
                other_same_value=[q for q in reads if q["expected"] in prior_values and q not in lost],
                same_digit_other_value=[q for q in reads if q["expected"]%10 in prior_digits and
                                        q["expected"] not in prior_values],
                other_digits=[q for q in reads if q["expected"]%10 not in prior_digits])
    check(sum(map(len,cuts.values()))==48,"incomplete digit breakdown")
    breakdown = {k:retention(v) for k,v in cuts.items()}
    digits = {str(i):retention([q for q in reads if q["expected"]%10==i]) for i in range(10)}
    steps = {str(i):retention([q for q in reads if q["tick_step"]==i]) for i in (10,20)}
    primary = retention(reads)
    delta = primary["parent_correct"]["plain_to_digit"]["net"]
    new = primary["parent_wrong"]["plain_to_digit"]["net"]
    check(delta+new==groups["read_axis"]["changes"]["plain_to_digit"]["net"],"unbalanced attribution")
    errors = {m:{kind:sum(q["errors"][m]==kind for q in entries)
                 for kind in ("correct","last_digit_only","prefix_changed","invalid_or_wrong_unit")}
              for m in ARMS}
    return dict(primary=primary,groups=groups,history=breakdown,by_digit=digits,by_step=steps,
                axis_reads=entries,read_errors=errors,triads=charts["groups"])


def report(root,dev):
    check(dev["candidate"]=="digit" and (root/"scores/dev.json").read_bytes()==encode(dev),
          "development identity mismatch")
    cases,reference,parent,scores,runs = archived()
    adapters = dev["adapters"]
    check(set(adapters)=={"parent",*TRIALS} and adapters["parent"]==parent and
          len({a["adapter_model.safetensors"] for a in adapters.values()})==3, "model identity mismatch")
    for m in TRIALS:
        scores[m],sizes,runs[m] = read_run(root/"post"/m,cases,load(REFERENCE),adapters[m],
                                            V26/"transfer/data"/MANIFEST)
        check(sizes==reference, "prompt length drift")
    rows = [dict(q,outputs={m:scores[m][i] for m in ARMS}) for i,q in cases.items()]
    result = dict(scope="Seen v26 panel only. No tuning, selection, transfer veto or release.",
                  definitions="Formatted strict answers and units. Retention = parent-correct unlabelled "
                              "reads still correct. Gains use only parent mistakes. Last-digit-only errors "
                              "keep the decimal prefix. Digits with zero support retain n=0.",
                  decision=DECISION,paired=PAIRED,manifest=FROZEN,script=sha(Path(__file__)),
                  plot=sha(Path(__file__).with_name("plot_digit_v27.py")),
                  dev=sha(root/"scores/dev.json"),runs=runs,**statistics(rows))
    return result,rows


def audit(root,replay):
    from train_digit_v27 import development
    result,rows = report(root,development(root,True))
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows),"seen.svg":plot(result)},replay)
    for name,subset in result["primary"].items():
        if isinstance(subset,dict):
            print(name,subset["correct"],"of",subset["n"])
    for name,item in result["groups"].items():
        print(name,item["correct"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
