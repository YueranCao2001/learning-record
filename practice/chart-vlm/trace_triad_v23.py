"""Post-verdict attribution only. Keep the signed-off two-model decision immutable."""
import argparse
from pathlib import Path

from audit_triad_v23 import GAPS, VIEWS, summarize
from transfer_layout_v19 import (MANIFEST, REFERENCE, archive, check, encode, lines,
                                 load, read_cases, read_run, sha)
from transfer_triad_v23 import panel, score

LOCK = "f8aa09346d1f66eb8d1ed4d44882141ece4ed36f9f4c6715fbfc66454c18369b"
ARMS = ("base", "parent", "cross", "triad")


def right(q, arm):
    return q["outputs"][arm]["formatted"]["status"] == "correct"


def trace(part):
    """Record the full correctness path. A net count alone hides backsliding."""
    check(part and len({q["case_id"] for q in part}) == len(part), "empty or repeated question")
    paths = {}
    same = 0
    for q in part:
        output = q["outputs"]
        check(set(output) == set(ARMS), "four answers required")
        key = "".join(str(int(right(q, k))) for k in ARMS)
        paths.setdefault(key, []).append(q["case_id"])
        same += output["cross"]["formatted"] == output["triad"]["formatted"]
    return dict(n=len(part), correct={m:sum(right(q,m) for q in part) for m in ARMS},
                same_cross_triad=same, paths=paths)


def detail(rows, changed):
    check(len(changed)==2 and changed=={2,3}, "rank change mismatch")
    result = {}
    for flag, view in VIEWS.items():
        part = [q for q in rows if q["value_labels"] is flag and q["task"]=="difference"]
        check(len(part)==48 and len({(q["scene"],q["role"]) for q in part})==48,
              "missing direct comparisons")
        cells = dict(all=part, unchanged_rank=[q for q in part if q["scene"] not in changed],
                     changed_rank=[q for q in part if q["scene"] in changed])
        cells.update({f"step_{step}":[q for q in part if q["tick_step"]==step] for step in (10,20)})
        cells.update({role:[q for q in part if q["role"]==role] for role in GAPS})
        check([len(v) for v in cells.values()]==[48,42,6,24,24,16,16,16], "stratum size")
        # Each of the 16 scenes contributes three dependent differences in each view.
        delta = sum(right(q,"triad")-right(q,"base") for q in part)
        omitted = {str(i):delta-sum(right(q,"triad")-right(q,"base")
                                    for q in part if q["scene"]==i) for i in range(1,17)}
        result[view] = dict(cells={k:trace(v) for k,v in cells.items()},
                            leave_one_scene_out_delta_vs_base=omitted)
    return result


def run(root, replay):
    folder = root/"scores"
    check(sha(folder/"transfer.json")==LOCK, "changed transfer verdict")
    audit = panel(root)
    decision = score(root,audit,True)
    check(decision["may_check_reload"] is False, "expected a stopped candidate")
    manifest = root/"transfer/data"/MANIFEST
    cases = read_cases(manifest)
    adapters = load(folder/"dev.json")["adapters"]
    scores, runs = {}, {}
    for model in ARMS:
        location = "transfer" if model in decision["runs"] else "extra"
        adapter = None if model=="base" else adapters[model]
        scores[model], current, runs[model] = read_run(root/location/model,cases,load(REFERENCE),
                                                      adapter,manifest)
        if model in decision["runs"]:
            check(runs[model]==decision["runs"][model], "changed decision inputs")
        if model == "base":
            first = current
        check(first == current, "prompt drift")
    rows = [dict(q,outputs={k:scores[k][i] for k in ARMS}) for i,q in cases.items()]
    stats = summarize(rows)
    for view in VIEWS.values():
        for arm in ("base","triad"):
            original = load(folder/"triad.json")
            check(stats["groups"][view][arm]==original["groups"][view][arm], "changed metrics")
    attribution = detail(rows,{entry["scene"] for entry in audit["changed_ranks"]})
    report = dict(scope="Exploratory after transfer. No alternative candidate or gate.",
                  order=ARMS, key="1 = formatted strict correct, 0 = other",
                  decision=LOCK, script=sha(Path(__file__)), runs=runs,
                  attribution=attribution, **stats)
    archive(folder, {"trace.json":encode(report), "trace.jsonl":lines(rows)}, replay)
    for view,data in attribution.items():
        print(view, data["cells"]["all"]["correct"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    opts = parser.parse_args()
    run(opts.root, opts.replay)
