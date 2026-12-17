"""Matched v19 rehearsal. Only the second presentation may change position."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
import sys

from build_layout_v18 import translated
from build_point_v18 import P, V8, check, encode, lines, load, read, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

V18 = P/"results/2026-12-16/point-v18"
PLAN = P/"layout-plan-v19.json"
ARMS = ("repeat", "shift")
SEED, STEPS, LR = 608, 128, 4e-6
DIFF = {1, 2, 3, 4, 5, 10, 13, 15, 18, 19, 20, 22}


def pool():
    audit = load(V18/"data/audit.json")
    paths = [V18/"data"/(arm+".jsonl") for arm in ("point", "difference")]
    check(all(sha(f) == audit["manifests"][f.stem] for f in paths), "changed v18 inputs")
    selected = []
    for x, y in zip(*(read(f) for f in paths), strict=True):
        check(x["case_id"] == y["case_id"] and x["image_sha256"] == y["image_sha256"]
              and x["split"] == y["split"] == "train", "different images")
        if x.get("scene") is None:
            check(x == y, "rehearsal mismatch")
        selected.append(y if x.get("scene") in DIFF else x)
    check(len({q["image_sha256"] for q in selected}) == len(selected) == 64, "source count")
    check(Counter(q["task"] for q in selected) == dict(read=32, difference=24, highest=8),
          "wrong training mix")
    for task in ("read", "difference"):
        scenes = [q for q in selected if q["task"] == task and q.get("offset") == 0]
        check(Counter(q["high_rank"] for q in scenes) == {i:3 for i in range(1,5)}
              and Counter((q["chart_type"], q["moving"]) for q in scenes) ==
              {(t,m):n for t,n in (("bar",4), ("line",2)) for m in ("high","low")}, "scene imbalance")
    return selected


def design(sources, arm):
    check(arm in ARMS, "unknown treatment")
    order = list(range(len(sources)*2))
    Random(SEED).shuffle(order)
    # Control the chronological order even after train_lora shuffles its manifest.
    rows = [None]*len(order)
    for i, q in enumerate(sources):
        slots = sorted([i, i+len(sources)], key=order.index)
        for second, slot in enumerate(slots):
            move = bool(second and arm == "shift")
            key = f"layout-v19-{i+1:02d}-{second}"
            rows[slot] = dict(q, case_id=key, source_id=q["case_id"], second=bool(second),
                              layout="down" if move else "original",
                              image_path=f"images/{i+1:02d}-{'down' if move else 'original'}.png")
    return rows


def render(source, sources):
    from PIL import Image
    from build_difference_v3 import GEOMETRY
    size, _, bg, _ = GEOMETRY["train"]
    images = {}
    for i, q in enumerate(sources, 1):
        raw = (source/q["image_path"]).read_bytes()
        check(sha256(raw).hexdigest() == q["image_sha256"], "v18 image mismatch")
        with Image.open(BytesIO(raw)) as im:
            check(im.size == size and im.format == "PNG", "input resolution")
            shifted = translated(im, "down", bg)
            buf = BytesIO()
            shifted.save(buf, format="PNG")
            with Image.open(BytesIO(buf.getvalue())) as decoded:
                check(decoded.tobytes() == shifted.tobytes(), "PNG changed pixels")
        images[f"images/{i:02d}-original.png"] = raw
        images[f"images/{i:02d}-down.png"] = buf.getvalue()
    return images


def dataset(root, source=None, replay=False):
    folder = root/"data"
    sources = pool()
    if source:
        images = render(source, sources)
        (folder/"images").mkdir(parents=True, exist_ok=False)
        for name, raw in images.items():
            (folder/name).write_bytes(raw)
    arms, files = {}, {}
    for arm in ARMS:
        rows = design(sources, arm)
        file = folder/(arm+".jsonl")
        if not source:
            digests = {q["image_path"]:q["image_sha256"] for q in read(file)}
        for row in rows:
            name = row["image_path"]
            digest = sha(folder/name) if source else digests[name]
            if row["layout"] == "original":
                check(row["image_sha256"] == digest, "source modified")
            if not replay:
                check(sha(folder/name) == digest, "changed PNG")
            row["image_sha256"] = digest
            check(files.setdefault(name, digest) == digest, "inconsistent digest")
        if source:
            file.write_bytes(lines(rows))
        check(file.read_bytes() == lines(rows), "manifest modified")
        arms[arm] = rows
    check(len(files) == len(set(files.values())) == 128, "duplicate chart")
    audit = dict(parent=sha(V8/"train/local/train-receipt.json"), script=sha(Path(__file__)),
                 source=sha(V18/"data/audit.json"), inverse_checked=64, offset_pixels=[0,8],
                 mix=dict(Counter(q["task"] for q in arms["shift"])), diff_scenes=sorted(DIFF),
                 manifests={a:sha(folder/(a+".jsonl")) for a in ARMS})
    archive(folder, {"audit.json":encode(audit)}, replay=not source)
    return arms, audit


def inputs(root, images=False):
    plan = load(PLAN)
    for path, digest in plan["inputs"].items():
        check(sha(P/path) == digest, "unregistered change: "+path)
    check(sha(root/"data/audit.json") == plan["audit"], "unregistered inputs")
    arms, audit = dataset(root, replay=not images)
    return load(V8/"train/local/train-receipt.json"), arms, audit


def receipt(root, arm, replay):
    parent,arms,audit = inputs(root,not replay)
    config = dict(seed=SEED,steps=STEPS,lr=LR,manifest_sha256=audit["manifests"])
    ids = [case["case_id"] for case in arms[arm]]
    record = check_training(root,arm,config,ids,{"arms":{}},replay)
    check(record["arm"]==arm and record["plan"]==sha(PLAN) and record["wrapper"]==sha(Path(__file__))
          and record["response"]=="multiline" and record["target"]==sha(P/"train_response_v4.py")
          and record["optimizer_restarted"] is True,"unregistered training")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(parent[field]==record[field],"training setting changed: "+field)
    check(record["parent"]==parent["artifact_sha256"] and
          record["parameter_sha256_before"]==parent["parameter_sha256_after"],"wrong starting state")
    return record


def train(root, arm, snapshot, start):
    import train_lora
    from peft import PeftModel
    parent,_,_ = inputs(root,True)
    manifest = root/"data"/(arm+".jsonl")
    check(all(sha(start/name)==v for name,v in parent["artifact_sha256"].items()),"wrong parent")
    dest = root/"train"/arm
    check(not dest.exists(),"expected a new training folder")

    def resume(base, config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(n,x) for n,x in model.named_parameters() if x.requires_grad]
        check(train_lora.parameter_digest(params)==parent["parameter_sha256_after"],"parent load mismatch")
        return model

    orig = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    try:
        train_lora.make_batch = rebuild(orig[0])
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(manifest),
                    "--steps",str(STEPS),"--lr",str(LR),"--seed",str(SEED),"--output",str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch,train_lora.get_peft_model,sys.argv = orig
    path = dest/"train-receipt.json"
    result = load(path)
    result.update(arm=arm,parent=parent["artifact_sha256"],optimizer_restarted=True,plan=sha(PLAN),
                  wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),response="multiline")
    path.write_bytes(encode(result))
    receipt(root,arm,False)


def compare(records, arms):
    for x, y in zip(arms["repeat"], arms["shift"], strict=True):
        skip = {"layout","image_path","image_sha256"}
        check({k:v for k,v in x.items() if k not in skip} == {k:v for k,v in y.items() if k not in skip},
              "supervision mismatch")
        check((x["image_sha256"] != y["image_sha256"]) == x["second"], "wrong view")
    seen = set()
    source = {x["case_id"]:x for x in arms["shift"]}
    for x, y in zip(*(records[a]["step_logs"] for a in ARMS), strict=True):
        check(all(x[k] == y[k] for k in ("step","case_id","supervised_tokens")), "step mismatch")
        q = source[x["case_id"]]
        check(q["second"] == (q["source_id"] in seen), "presentation order")
        seen.add(q["source_id"])


def development(root,replay):
    parent,arms,_ = inputs(root,not replay)
    records = {arm:receipt(root,arm,replay) for arm in ARMS}
    compare(records,arms)
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",local=V8/"dev/local")
    paths.update({arm:root/"dev"/arm for arm in ARMS})
    adapters = dict(local=parent["artifact_sha256"])
    adapters.update({arm:r["artifact_sha256"] for arm,r in records.items()})
    report,paired = screen(paths,adapters,settings)
    alone,_ = screen({k:paths[k] for k in ("base",ARMS[1])},{ARMS[1]:adapters[ARMS[1]]},settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(candidate=ARMS[1],plan=sha(PLAN),adapters=adapters,
                  receipts={arm:sha(root/"train"/arm/"train-receipt.json") for arm in ARMS},
                  may_check_transfer=alone["selected"]==ARMS[1])
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    for arm in ARMS:
        change = report["original"]["checks"][arm]["changes"]
        print(arm,sum(x["passed"] for x in change.values()),"/7")
    print("May open fresh panel:",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.source:
        check(not (args.arm or args.parent or args.model_snapshot or args.replay), "use --source alone")
        print(dataset(args.root, args.source)[1])
    elif args.arm and args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.arm,args.model_snapshot,args.parent)
    elif not (args.arm or args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --arm --parent --model-snapshot for training, no extra paths for scoring")
