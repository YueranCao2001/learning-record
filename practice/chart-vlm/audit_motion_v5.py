"""Attribution only, for historical checkpoints after the v5 independent decision."""
from pathlib import Path
import argparse

from build_short_contrast import check, sha, lines, read
from build_offset import encode
from score_motion_v5 import PREV, PANEL, load, archive, compare
from score_release_v5 import evaluate


def compact(run, arm):
    return {r["case_id"]:r[arm]["formatted"] for r in run[:48]}


def transitions(a,b):
    changed = []
    for key, before in a.items():
        after = b[key]
        if before==after:
            continue
        prev, now = before["status"]=="correct", after["status"]=="correct"
        kind = "gain" if now and not prev else "loss" if prev and not now else "other"
        changed.append(dict(case_id=key, kind=kind, before=before, after=after))
    return dict(gains=sum(r["kind"]=="gain" for r in changed), losses=sum(r["kind"]=="loss" for r in changed),
                changes=changed)


def analyze(root,replay):
    release = evaluate(root,True)
    check(release["decision"]["status"]=="not_eligible", "not a failed candidate")
    path = root/"independent"
    frozen = read(path/"paired.jsonl")
    tables = {"base":compact(frozen,"base")}
    scores = {"base":release["metrics"]["base"]}
    sources = {}
    for name, trained in (("names",PREV/"follow/train/names"),("read",PREV/"reads/train/read")):
        src = root/"post"/name
        adapter = load(trained/"train-receipt.json")["artifact_sha256"]
        info, observations, _ = compare(PANEL/"data/holdout",path/"base",src,adapter)
        check(compact(observations,"base")==tables["base"], "baseline changed")
        tables[name] = compact(observations,"candidate")
        scores[name] = info["metrics"]["candidate"]
        sources[name] = dict(adapter=adapter,receipt=sha(src/"run-receipt.json"),
                             predictions=sha(src/"predictions.jsonl"))
    tables["v5"] = compact(frozen,"candidate")
    scores["v5"] = release["metrics"]["candidate"]
    pairs = ("base","names"),("names","read"),("read","v5"),("base","v5")
    changes = {a+"_to_"+b:transitions(tables[a],tables[b]) for a,b in pairs}
    summary = dict(scope="Already seen v5 inputs. No selection and no new release decision.",
                   decision=sha(path/"decision.json"), sources=sources, metrics=scores, transitions=changes)
    questions = [dict(case_id=k,expected=row["expected"],expected_unit=row["expected_unit"],
                      **{name:data[k] for name,data in tables.items()})
                 for row in frozen[:48] for k in (row["case_id"],)]
    archive(root/"post",{"audit.json":encode(summary),"paired.jsonl":lines(questions)},replay)
    for name,m in scores.items():
        print(name,[m["formatted"][k]["strict_correct"] for k in
                    ("axis_only_difference","difference","read","highest","all","probes")])
    for name,events in changes.items():
        print(name,events["gains"],events["losses"])
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    analyze(args.root,args.replay)
