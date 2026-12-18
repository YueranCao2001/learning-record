"""Audit scale shift and exact question/answer overlap without changing any gate."""
import argparse
from collections import defaultdict
from pathlib import Path

from transfer_layout_v19 import archive, check, encode, load, read, sha
from transfer_paired_v34 import score, panel

ARMS = ("base", "joint")


def key(q):
    return q["task"], q["question"], q["expected"], q["unit"]


def totals(rows):
    return dict(n=len(rows), correct={m:sum(q["outputs"][m]["formatted"]["status"] == "correct"
                                            for q in rows) for m in ARMS})


def coverage(training, rows):
    tops, seen = defaultdict(set), defaultdict(list)
    for q in training:
        tops[q["tick_step"]].add(q["top_tick"])
        seen[key(q)].append(q["case_id"])
    check(all(len(v) == 1 for v in tops.values()) and set(tops) == {q["tick_step"] for q in rows},
          "incomparable tick scales")
    overlap = {q["case_id"]:seen[key(q)] for q in rows if key(q) in seen}
    probes = [q for q in rows if q["task"] == "read"]
    result = dict(overlap=overlap, all_reads=totals(probes),
                  filtered_reads=totals([q for q in probes if q["case_id"] not in overlap]), strata={})
    for step in sorted(tops):
        top = next(iter(tops[step]))
        for labels in (False, True):
            part = [q for q in probes if q["tick_step"] == step and q["value_labels"] == labels]
            check(part and len({q["top_tick"] for q in part}) == 1, "transfer scale drift")
            beyond = [q for q in part if q["expected"] > top]
            within = [q for q in part if q["expected"] <= top]
            name = str(step) + ("_labels" if labels else "_axis")
            result["strata"][name] = dict(training_top=top, transfer_top=part[0]["top_tick"],
                all_reads=totals(part), within=totals(within), beyond=totals(beyond),
                beyond_ids=[q["case_id"] for q in beyond])
    return result


def audit(root, replay):
    gate = score(root, panel(root), True)
    train, scored = root/"data/manifest.jsonl", root/"scores/transfer.jsonl"
    result = coverage(read(train), read(scored))
    check(result["all_reads"] == dict(n=96, correct=gate["metrics"]["probes"]["formatted"]["correct"]),
          "unmatched read scores")
    result.update(scope="Descriptive sensitivity only. Match task, literal question, target and unit "
                  "against v34 training rows. Above the training axis maximum at the same tick step "
                  "is not equivalent to unseen in pretraining or prior adapters.",
                  program=sha(Path(__file__)), training=sha(train), scored=sha(scored),
                  historical_cooccurrences=load(root/"transfer/data/audit.json")["previous_chart_cooccurrences"])
    archive(root/"scores", {"coverage.json":encode(result)}, replay)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = audit(args.root, args.replay)
    print(result["overlap"], result["filtered_reads"])
    for k, v in result["strata"].items():
        print(k, v["all_reads"], v["beyond"])
