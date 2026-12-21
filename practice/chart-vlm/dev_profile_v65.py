"""Audit the archived development trade-off without re-ranking or running any model."""
from collections import Counter
import json
from pathlib import Path

from score_binding_v55 import DAY, check, load, read


def profile():
    checkpoints = []
    expected = None
    for index in [43,44,45,*range(47,65)]:
        paths = list(DAY.glob(f"*-v{index}/scores/checkpoints.json"))
        check(len(paths)==1,"expected one complete development report")
        root = paths[0].parents[1]
        report = load(paths[0])
        paired = read(root/"scores/checkpoints.jsonl")
        ids = [(q["case_id"],q["expected"]) for q in paired]
        if expected is None:
            expected = ids
        check(expected==ids and len(ids)==48 and len(set(ids))==48,"unpaired development answers")
        for name,rec in report["original"]["checks"].items():
            folder = root/"dev"/name
            pred = read(folder/"predictions.jsonl")
            check([q["case_id"] for q in pred]==[key for key,_ in ids],"raw answer mismatch")
            out = tuple(q["output"] for q in pred)
            axis, diff, reads, probes, main, _ = rec["rank"]
            passed = sum(item["passed"] for item in rec["changes"].values())
            checkpoints.append(dict(trial=root.name,arm=name,axis=axis,diff=diff,reads=reads,probes=probes,
                                    main=main,passed=passed,selected=report["selected"]==name,raw=out))
    chosen = [r for r in checkpoints if r["selected"]]
    def counts(items):
        return dict(checkpoints=len(items),main_patterns=len({d["raw"][:24] for d in items}),
                    answer_patterns=len({d["raw"] for d in items}),axis=dict(Counter(d["axis"] for d in items)),
                    common_main=Counter(d["raw"][:24] for d in items).most_common(1)[0][1],
                    gates=dict(Counter(d["passed"] for d in items)))
    return dict(development=counts(checkpoints),selected=counts(chosen),
                perfect_axis=[{k:v for k,v in q.items() if k!="raw"} for q in checkpoints if q["axis"]==6])


if __name__ == "__main__":
    print(json.dumps(profile(),indent=2))
