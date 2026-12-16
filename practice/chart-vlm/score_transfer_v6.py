"""Training-source only. All scores come from model output, never from the rendered values."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from build_offset import encode
from build_short_contrast import check, lines, sha
from build_transfer_v6 import replay as verify_panel
from format_chart_output import format_chart_output
from score_dev import read_cases
from score_difference_v2 import diagnose, parse_output
from score_follow_v4 import verify_inputs
from score_mask_v6 import DAY, P, archive, change, score, verify_training

DATA = DAY/"transfer-v6/data"
COMBINED = "15a1b56d6c64f701fdb5381068f1f3722c759017077b9dad89822dd3cc05b49f"
ARMS = ("base", "names", "read", "rehearsed")


def parse(rows, predictions):
    check(list(predictions)==list(rows), "unexpected predictions or order")
    scores = {}
    for k,case in rows.items():
        text = predictions[k]["output"]
        check(isinstance(text,str), "prediction must be text")
        try:
            normalized = format_chart_output(text)
        except (ValueError, RecursionError):
            normalized = ""
        scores[k] = dict(raw=parse_output(case,text), formatted=parse_output(case,normalized))
    return scores


def groups(cases, probes):
    result = {"difference":list(cases), "probes":list(probes)}
    for flag,kind in ((False,"axis"),(True,"labels")):
        ids = [k for k,r in cases.items() if r["value_labels"]==flag]
        result[kind] = ids
        result[kind+"_probes"] = [k for k,r in probes.items() if r["value_labels"]==flag]
        for size in ("short","equal","long"):
            result[kind+"_"+size] = [k for k in ids if cases[k]["gap_kind"]==size]
        for chart in ("bar","line"):
            result[kind+"_"+chart] = [k for k in ids if cases[k]["chart_type"]==chart]
    return result


def summarize(cases, sets, scores):
    def right(k):
        return scores[k]["formatted"]["status"] == "correct"
    for key, case in cases.items():
        scores[key]["diagnosis"] = diagnose(key,case,scores)
    report = {}
    for name, ids in sets.items():
        row = dict(total=len(ids), strict=sum(right(k) for k in ids),
                   answer=sum(scores[k]["formatted"]["answer_correct"] for k in ids),
                   unit=sum(scores[k]["formatted"]["unit_correct"] for k in ids),
                   raw=sum(scores[k]["raw"]["status"]=="correct" for k in ids))
        if not name.endswith("probes"):
            row.update({f:sum(scores[k]["diagnosis"][f] for k in ids) for f in
                        ("both_read_exact","direct_wrong_both_read_exact","program_correct","cancellation")})
            row["joint"] = sum(right(k) and right(k+"-high") and right(k+"-low") for k in ids)
        report[name] = row
    report["annotation_pairs"] = dict(total=12, both_correct=sum(
        right(k) and right(k[:-1]+"b") for k in sets["axis"]))
    return report


def check_transfer(metrics):
    # Diagnostic veto. Both numbers and units must be right on the separate read probes.
    return {k:metrics["rehearsed"][k]["strict"]>=metrics["base"][k]["strict"]
            for k in ("axis","labels","probes")}


def run(root, replay):
    dev = score(root, True)
    records, _ = verify_training(root, True)
    check(verify_panel(DATA)["hashes"]["combined.jsonl"]==COMBINED, "different panel")
    main, extra = DATA/"manifest.jsonl", DATA/"probes.jsonl"
    cases, probes = read_cases(main), read_cases(extra)
    sets = groups(cases, probes)
    folder = root/"transfer"
    sources, tables, metrics = {}, {}, {}
    for arm in ARMS:
        out = folder/arm
        if arm != "base":
            args = SimpleNamespace(manifest=main, protocol=P/"release-protocol-v1.json",
                                   base=folder/"base", candidate=out)
            verified = verify_inputs(args, extra, 72)
            check(verified["combined_manifest_sha256"]==COMBINED and
                  verified["adapter_sha256"]==records[arm]["artifact_sha256"], "mismatched arm")
        path = out/"predictions.jsonl"
        predictions = read_cases(path)
        inputs = [(k,p["input_tokens"],p["image_grid_thw"]) for k,p in predictions.items()]
        if arm=="base":
            reference = inputs
        check(inputs==reference, "image grid or prompt length changed")
        sources[arm] = dict(receipt=sha(out/"run-receipt.json"), predictions=sha(path))
        tables[arm] = parse(cases | probes,predictions)
        metrics[arm] = summarize(cases,sets,tables[arm])
        print(arm, [metrics[arm][k]["strict"] for k in ("axis","labels","difference","probes")],
              "joint",metrics[arm]["difference"]["joint"])
    contrasts = {}
    for before, after in (("base","names"),("names","read"),("names","rehearsed"),
                          ("read","rehearsed"),("base","rehearsed")):
        pair = {}
        for subset in ("difference","probes"):
            old,new = [{k:tables[arm][k]["formatted"] for k in sets[subset]} for arm in (before,after)]
            pair[subset] = change(old,new)
        contrasts[before+"_to_"+after] = pair
    checks = check_transfer(metrics)
    report = dict(scope="Diagnostic only. Never a release decision.", manifest=COMBINED,
                  development=sha(root/"scores/dev.json"), receipts=sources, metrics=metrics, changes=contrasts,
                  terminal_dev=dev["terminal_eligible"], transfer_checks=checks,
                  may_check_regression=dev["terminal_eligible"] and all(checks.values()))
    paired = [dict(case_id=k,expected=r["expected"],unit=r["unit"],value_labels=r["value_labels"],
                   gap_kind=r["gap_kind"],outputs={arm:tab[k] for arm,tab in tables.items()})
              for k,r in (cases | probes).items()]
    archive(root/"scores",{"transfer.json":encode(report),"transfer.jsonl":lines(paired)},replay)
    print("May check regression",report["may_check_regression"],checks)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,args.replay)
