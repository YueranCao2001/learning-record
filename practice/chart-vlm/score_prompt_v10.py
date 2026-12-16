"""Score the two registered prompt conditions against the same image and unit."""
import argparse
from collections import defaultdict
from pathlib import Path

from build_offset import encode
from build_prompt_v10 import DAY, MANIFEST, P, check, lines, load, sha, verify
from score_dev import read_cases
from score_operand_v9 import ARMS, compact, count, transition
from score_response_v4 import archive
from score_transfer_v6 import parse

PLAN = P/"prompt-plan-v10.json"
PIN = "4047d7a1de5c5409824d9f555e7e95d8ab34a8d7f1dbc29a869ea56ca1acd375"
DATA = DAY/"panel-v10/data"
KINDS = ("compare", "subtract")
VIEWS = ("axis", "labels")


def inputs():
    check(sha(PLAN) == PIN, "plan drift")
    for path, digest in load(PLAN)["inputs"].items():
        check(sha(P/path) == digest, "input drift: "+path)
    verify(DATA)
    ref = load(DAY/"operand-v9/visual/base/run-receipt.json")
    adapter = load(DAY/"local-gaps-v8/train/local/train-receipt.json")["artifact_sha256"]
    return read_cases(DATA/MANIFEST), ref, adapter


def read_run(folder, cases, ref, adapter, manifest=DATA/MANIFEST):
    receipt = folder/"run-receipt.json"
    output = folder/"predictions.jsonl"
    rec = load(receipt)
    for k in ("model_id", "revision", "weight_sha256", "runner_sha256", "model_config", "software", "generation"):
        check(rec[k] == ref[k], "unexpected setting: "+k)
    check(rec["manifest_sha256"] == sha(manifest) and rec["cases"] == len(cases), "manifest drift")
    check(rec.get("adapter_sha256") == adapter, "wrong model")
    preds = read_cases(output)
    layout = {}
    for k, row in preds.items():
        check(row["image_grid_thw"] == [1, 30, 48], "unexpected visual grid")
        check(type(row["input_tokens"]) is int and row["input_tokens"] > 0 and
              type(row["generated_tokens"]) is int and
              1 <= row["generated_tokens"] <= rec["generation"]["max_new_tokens"], "invalid token counts")
        layout[k] = row["input_tokens"]
    return parse(cases, preds), layout, dict(receipt=sha(receipt), predictions=sha(output), n=len(preds))


def pair(cases, scores, tokens):
    check(set(scores) == set(ARMS), "expected both arms")
    charts = defaultdict(dict)
    for k,c in cases.items():
        group = charts[c["image_id"]]
        kind = c["condition"]
        check(kind in KINDS and kind not in group and k == c["image_id"]+"-"+kind, "invalid request pair")
        group[kind] = c
    rows = []
    for key, group in charts.items():
        check(set(group) == set(KINDS), "incomplete chart")
        a,b = (group[kind] for kind in KINDS)
        check(a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == {"question","case_id","condition"},
              "the two requests must differ only by prompt and identifiers")
        row = {k:a[k] for k in ("series_id","batch","scene","source_group","tick_step","chart_type",
                                  "offset","value_labels","operands","expected","unit")}
        row.update(case_id=key, first=next(iter(group)), image_sha256=a["image_sha256"],
                   input_tokens={q:tokens[group[q]["case_id"]] for q in KINDS})
        for arm in ARMS:
            row[arm] = {q:compact(scores[arm][group[q]["case_id"]]) for q in KINDS}
        rows.append(row)
    check(len(rows) == len({r["image_sha256"] for r in rows}) == 96, "expected 96 distinct images")
    return rows


def stats(rows, arm):
    before, after = ([r[arm][q] for r in rows] for q in KINDS)
    moves = transition(zip(before, after, strict=True))
    net = moves["gained"] - moves["lost"]
    return dict(compare=count(before), subtract=count(after), moves=moves, net=net)


def triples(rows, arm):
    by_scene = defaultdict(dict)
    for r in rows:
        group = by_scene[r["batch"],r["scene"],r["value_labels"]]
        check(r["offset"] not in group, "repeated offset")
        group[r["offset"]] = r[arm]
    state = []
    for group in by_scene.values():
        check(set(group) == {-1,0,1}, "missing offset")
        state.append([dict(correct=all(x[q]["correct"] for x in group.values())) for q in KINDS])
    return transition(state)


def split(rows, arm):
    return {v:stats([r for r in rows if r["value_labels"] == (v == "labels")], arm) for v in VIEWS}


def decision(views):
    net = {v:views[v]["net"] for v in VIEWS}
    return dict(net=net, qualifies=min(net.values()) >= 0 and max(net.values()) > 0)


def summarize(rows, arm):
    views = split(rows, arm)
    batches = {b:split([r for r in rows if r["batch"] == b], arm) for b in "AB"}
    omissions = {str(i):decision(split([r for r in rows if r["scene"] != i], arm)) for i in range(1,9)}
    slices = {}
    for field in ("tick_step", "chart_type", "scene", "offset", "first"):
        slices[field] = {}
        for value in sorted({r[field] for r in rows}):
            x = split([r for r in rows if r[field] == value], arm)
            slices[field][str(value)] = {v:x[v]["moves"] for v in VIEWS}
    return dict(total=stats(rows, arm), views=views, batches=batches,
                triples={v:triples([r for r in rows if r["value_labels"] == (v == "labels")],arm) for v in VIEWS},
                slices=slices, pooled=decision(views), by_batch={b:decision(x) for b,x in batches.items()},
                omit_scene=omissions)


def score(root, replay):
    cases, ref, adapter = inputs()
    scores, runs, tokens = {}, {}, {}
    for arm in ARMS:
        scores[arm], tokens[arm], runs[arm] = read_run(root/"runs"/arm, cases, ref,
                                                       adapter if arm == "local" else None)
    check(tokens["base"] == tokens["local"], "different token counts across models")
    rows = pair(cases, scores, tokens["base"])
    arms = {arm:summarize(rows, arm) for arm in ARMS}
    result = dict(plan=PIN, runs=runs, generations=sum(v["n"] for v in runs.values()), arms=arms,
                  consider_training=arms["local"]["pooled"]["qualifies"])
    archive(root/"scores", {"summary.json":encode(result), "paired.jsonl":lines(rows)}, replay)
    for arm, stats_by_arm in arms.items():
        print(arm, "net by view", stats_by_arm["pooled"]["net"], "batches", stats_by_arm["by_batch"])
    print("Consider training:", result["consider_training"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
