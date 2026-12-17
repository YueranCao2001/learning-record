"""Independent checks for prompt lengths, error attribution, and paired direct losses."""
import argparse
from collections import Counter
from pathlib import Path

from score_controls_v28 import score
from score_transfer_v6 import parse
from transfer_layout_v19 import archive, check, encode, load, read_cases, sha


def lengths(raw,original,given):
    def pair(k):
        return [raw[key][k] for key in (original,given)]
    return {"input":pair("input_tokens"),"output":pair("generated_tokens")}


def summarize(items,arm):
    return dict(images=len(items),scenes=len({q["id"][:2] for q in items}),
                written_reads=sum(q[arm]["from_parent_reads"]==q["expected"] for q in items),
                given=sum(q[arm]["given"]==q["expected"] for q in items))


def review(root,replay):
    controls = score(root,True)
    records = list(read_cases_by_id(root/"scores/controls.jsonl"))
    prompts = read_cases(root/"pilot/given.jsonl")
    links = load(root/"pilot/controls.json")["links"]
    arms = {"base":"base-","parent":""}
    raw = {arm:read_cases(root/("probe/"+prefix+"given/predictions.jsonl")) for arm,prefix in arms.items()}
    changes,phrases,compensate = [],set(),[]
    for row,link in zip(records,links,strict=True):
        key = f'{link["scene"]:02d}-{link["view"]}'
        check(row["id"]==key and row["parent_reads"]==link["reads"],"join mismatch")
        a,b = link["from_reads"],link["given"]
        check((a==b)==(link["reads"]==link["true_operands"]),"incorrect reuse")
        if a==b:
            continue
        old,new = prompts[a],prompts[b]
        check(dict(old,case_id=b,question=new["question"],condition="given")==new and
              old["question"]!=new["question"],"unexpected variant")
        phrases.add(old["question"])
        sizes = {arm:lengths(preds,a,b) for arm,preds in raw.items()}
        equal = all(s["input"][0]==s["input"][1] for s in sizes.values())
        same_output = all(s["output"][0]==s["output"][1] for s in sizes.values())
        changes.append(dict(row,tokens=sizes,same_input_length=equal,same_output_length=same_output))
        if row["parent"]["manual"]==row["expected"]:
            compensate.append(key)
    # Filter only on the input. Output length is measured after inference.
    equal = [q for q in changes if q["same_input_length"]]
    texts = read_cases(root/"pilot/text.jsonl")
    statuses = {}
    for arm,prefix in arms.items():
        out = read_cases(root/("probe/"+prefix+"text/predictions.jsonl"))
        parsed = parse({k:dict(v,answer_type="integer") for k,v in texts.items()},out)
        details = {}
        for key,q in texts.items():
            label = parsed[key]["formatted"]["status"]
            if label!="correct":
                details[key] = dict(status=label,ends_with_eos=out[key]["ends_with_eos"],
                                    expected=q["expected"],raw=out[key]["output"])
        statuses[arm] = dict(counts=dict(Counter(a["formatted"]["status"] for a in parsed.values())),
                             errors=details)
        check(statuses[arm]["counts"].get("correct",0)==sum(controls["text"][arm].values()),"text score drift")
    gained,lost = [],[]
    for row in records:
        correct = {m:row[m]["direct"]==row["expected"] for m in arms}
        if correct["parent"]!=correct["base"]:
            (gained if correct["parent"] else lost).append(row["id"])
    report = dict(script=sha(Path(__file__)),source=sha(root/"scores/controls.json"),
                  scope="Post hoc. Repeated views are not independent. Never repair malformed outputs.",
                  different={m:summarize(changes,m) for m in arms},distinct_read_prompts=len(phrases),
                  equal_input={m:summarize(equal,m) for m in arms},equal_io=sum(q["same_output_length"] for q in equal),
                  direct_base_to_parent=dict(gained=gained,lost=lost),cancelled_errors=compensate,
                  cases=changes,text=statuses)
    archive(root/"scores",{"review.json":encode(report)},replay)
    return report


def read_cases_by_id(path):
    import json
    for line in path.read_bytes().splitlines():
        yield json.loads(line)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    summary = review(args.root,args.replay)
    for k in ("different","equal_input","equal_io","direct_base_to_parent","cancelled_errors"):
        print(k,summary[k])
