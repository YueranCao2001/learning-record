"""Offline question routing for two registered Chinese chart prompts.

The router sees a question and an image identity. No labels, roles, endpoint
indices, reference values, direct answer or precomputed correctness enter it.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

from format_chart_output import format_chart_output
from score_dev import read_cases, reject_constant, score_answer, unique_object
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, check, encode, lines, load,
                                 read_run, sha)


DIFF = re.compile(r"请算出「([一-鿿]+)」比「([一-鿿]+)」多出的数量，单位为([个人件份张盒])。")
READ = "请读取图中「{}」这一项的数值，单位为{}。"
MODES = ("raw", "formatted")
V30_PINS = {
    "scores/dev.json": "01e35f810f0310125bf32f7f0a968ecbf2e9e779c6890ba434672233d258b345",
    "scores/contrast.json": "6f7b791d7b2d91ef24c12f3a45b1d31a94a15def44a2d7fe6a782103d089594d",
    "scores/contrast.jsonl": "9c6981fe78641fc78cc47da562aa49d8f6c056408301c974f5269b60cc7820eb",
}


class Refused(ValueError):
    """A request or response outside the registered protocol."""


@dataclass(frozen=True)
class Request:
    image_id: str
    image_sha256: str
    question: str


def split(request):
    if (not isinstance(request.image_id, str) or not request.image_id.strip()
            or not isinstance(request.image_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", request.image_sha256)):
        raise Refused("image_identity")
    match = DIFF.fullmatch(request.question) if isinstance(request.question, str) else None
    if not match:
        raise Refused("unsupported_question")
    left, right, unit = match.groups()
    if left == right:
        raise Refused("same_label")
    return tuple(Request(request.image_id, request.image_sha256, READ.format(label, unit))
                 for label in (left, right)), unit


def integer(raw, unit, mode):
    if mode not in MODES:
        raise ValueError("unknown protocol")
    if type(raw) is not str:
        raise Refused("invalid_output")
    try:
        text = raw if mode == "raw" else format_chart_output(raw)
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise Refused("invalid_output") from exc
    if (type(value) is not dict or set(value) != {"answer", "unit"}
            or type(value["answer"]) is not int):
        raise Refused("invalid_output")
    if value["unit"] != unit:
        raise Refused("wrong_unit")
    return value["answer"]


def subtract(request, replies, mode):
    """Each reply is (original read request, model text). Match by identity, never by order."""
    wanted, unit = split(request)
    answers = {}
    for read, text in replies:
        if read not in wanted or read in answers:
            raise Refused("unexpected_or_duplicate_read")
        answers[read] = integer(text, unit, mode)
    if len(answers) != 2:
        raise Refused("missing_read")
    return {"answer": answers[wanted[0]] - answers[wanted[1]], "unit": unit}


def match_reads(request, index):
    wanted, _ = split(request)
    ids = []
    for key in wanted:
        matches = index.get(key, ())
        if len(matches) != 1:
            raise Refused("ambiguous_read" if matches else "missing_read")
        ids.append(matches[0])
    return ids


def route(requests, direct_ids, read_text):
    """Replay lookups using raw model text. Case IDs only identify stored messages."""
    index = defaultdict(list)
    for k in read_text:
        index[requests[k]].append(k)
    results = {}
    for k in direct_ids:
        req = requests[k]
        row = results[k] = {"reads": []}
        try:
            ids = row["reads"] = match_reads(req, index)
        except Refused as exc:
            for mode in MODES:
                row[mode] = dict(refusal=str(exc))
            continue
        replies = [(requests[i], read_text[i]) for i in ids]
        for mode in MODES:
            try:
                row[mode] = dict(output=subtract(req, replies, mode))
            except Refused as exc:
                row[mode] = dict(refusal=str(exc))
    return results


def token_cost(ids, predictions):
    return dict(calls=len(ids), **{key:sum(predictions[k][key] for k in ids)
                                  for key in ("input_tokens","generated_tokens")})


def evaluate(cases, predictions, scores):
    """Project to the request boundary, route, then consult references to score."""
    requests = {k:Request(q["image_id"],q["image_sha256"],q["question"]) for k,q in cases.items()}
    direct = [k for k,q in cases.items() if q["task"]=="difference"]
    read_text = {k:predictions[k]["output"] for k,q in cases.items() if q["task"]=="read"}
    result = route(requests,direct,read_text)
    reads = [i for item in result.values() for i in item["reads"]]
    costs = dict(direct=token_cost(direct,predictions), uncached_reads=token_cost(reads,predictions),
                 unique_reads=token_cost(set(reads),predictions))
    stats = {"matched":sum(len(row["reads"])==2 for row in result.values())}
    for mode in MODES:
        refusals = Counter()
        for k,row in result.items():
            item = row[mode]
            item["direct"] = scores[k][mode]["status"]=="correct"
            if "output" in item:
                status = score_answer(json.dumps(item["output"]),cases[k])[0]
                item["correct"] = status=="correct"
            else:
                refusals[item["refusal"]] += 1
                item["correct"] = False
        trials = [row[mode] for row in result.values()]
        hits = sum(x["correct"] for x in trials)
        baseline = sum(x["direct"] for x in trials)
        stats[mode] = dict(n=len(direct), direct=baseline, direct_rate=baseline/len(direct),
                           correct=hits, strict_rate=hits/len(direct), refused=sum(refusals.values()),
                           reasons=dict(sorted(refusals.items())),
                           gained=sum(x["correct"] and not x["direct"] for x in trials),
                           lost=sum(x["direct"] and not x["correct"] for x in trials))
    stats["format_effect"] = dict(
        newly_accepted=sum("refusal" in x["raw"] and "output" in x["formatted"] for x in result.values()),
        gained=sum(not x["raw"]["correct"] and x["formatted"]["correct"] for x in result.values()),
        lost=sum(x["raw"]["correct"] and not x["formatted"]["correct"] for x in result.values()))
    return dict(cost=costs, **stats), result


def benchmark(name, manifest, folders, adapters, contrast=None):
    cases = read_cases(manifest)
    old = contrast is not None
    check(len(cases)==(192 if old else 288) and
          sum(q["task"]=="difference" for q in cases.values())==96 and
          all(q["task"] in ("difference","read") and q["answer_type"]=="integer" for q in cases.values()),
          "unexpected panel")
    charts = {(q["image_id"],q["image_sha256"]) for q in cases.values()}
    check(len(charts)==len({x for x,_ in charts})==len({h for _,h in charts})==(32 if old else 96),
          "image identity drift")
    if old:
        report, prior = contrast
        check(sha(manifest)==report["manifest"] and list(cases)==list(prior) and
              all(all(prior[k][f]==v for f,v in q.items()) for k,q in cases.items()), "v30 case drift")
    arms, rows, runs = {}, {}, {}
    for arm,folder in folders.items():
        scores,layout,run = read_run(folder,cases,load(REFERENCE),adapters[arm],manifest)
        if not arms:
            fixed = layout
        check(layout==fixed and list(layout)==list(cases), "prompt mismatch")
        if old:
            check(run==report["runs"][arm] and all(
                prior[k]["outputs"][arm]==scores[k] for k in cases), "v30 scores changed")
        path = folder/"predictions.jsonl"
        preds = read_cases(path)
        check(sha(path)==run["predictions"], "prediction stream changed")
        runs[arm] = run
        arms[arm], data = evaluate(cases,preds,scores)
        for key,item in data.items():
            row = rows.setdefault(key,dict(panel=name,case_id=key,reads=item["reads"],arms={}))
            check(row["reads"]==item["reads"], "different dispatch across models")
            row["arms"][arm] = {mode:item[mode] for mode in MODES}
    return dict(manifest=sha(manifest),runs=runs,images=len(charts),arms=arms), list(rows.values())


def score(root,replay):
    from build_shift_v31 import build, V30
    check(sha(REFERENCE)==REF_SHA and all(sha(V30/k)==v for k,v in V30_PINS.items()), "changed reference")
    rows,_ = build(root)
    manifest = root/"data/manifest.jsonl"
    check(rows==list(read_cases(manifest).values()), "v31 cases changed")
    adapters = {"base":None, **load(V30/"scores/dev.json")["adapters"]}
    past = load(V30/"scores/contrast.json")
    check(adapters==past["adapters"] and set(adapters)=={"base","parent","plain","margin"},
          "adapter identity changed")
    folders = {m:V30/("extra" if m in ("parent","plain") else "transfer")/m for m in adapters}
    v30,old = benchmark("v30",V30/"transfer/data/combined.jsonl",folders,adapters,
                        (past,read_cases(V30/"scores/contrast.jsonl")))
    runs = {m:root/"runs"/m for m in ("base","parent","margin")}
    v31,new = benchmark("v31",manifest,runs,adapters)
    report = dict(scope="Offline replay only. No service or network measurement, selection or release.",
                  protocol="Match exact question and image ID plus SHA-256. Subtract in prompt order. "
                           "Require two integer JSON answers and both requested units. Raw excludes "
                           "fences and numeric strings. Formatted uses format_chart_output first.",
                  scoring="Reference answers and direct scores enter after dispatch only. All 96 requests "
                          "per panel count, including refusals. Strict means exact signed value and unit.",
                  cost="Per arm. Uncached reads count each reference to a stored generation. Unique reads "
                       "count distinct requests reused on the same image. Token sums are from local logs.",
                  script=sha(Path(__file__)),reference=REF_SHA,previous=V30_PINS,adapters=adapters,
                  dependencies={f:sha(P/f) for f in ("build_shift_v31.py","score_prompt_v10.py",
                      "score_transfer_v6.py","score_dev.py","format_chart_output.py")},
                  panels=dict(v30=v30,v31=v31))
    archive(root/"scores", {"route.json":encode(report),"route.jsonl":lines(old+new)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    for panel,info in score(args.root,args.replay)["panels"].items():
        for arm,result in info["arms"].items():
            print(panel,arm,[(mode,result[mode]["correct"],result[mode]["refused"]) for mode in MODES])
