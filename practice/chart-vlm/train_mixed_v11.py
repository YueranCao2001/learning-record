"""One v6 full restart: replace the 16 labelled read rehearsals with direct differences."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sys

from build_offset import encode
from build_short_contrast import check, lines, read, sha
from build_transfer_v6 import catalog
from score_response_v4 import DAY, P, V3, archive, check_training, load, screen
from train_response_v4 import rebuild

V6 = DAY/"mask-v6"
SEED, STEPS, LR = 608, 32, 4e-6
MANIFEST = "76368e4ae6c5bc468d6e0c418744dc5d91c2aa70ed99074957022d5dce7af584"
PINS = {
    V6/"train/full/train-receipt.json": "0899d6d54b900955c5e1599eab4213e928416d6d3c6e2a09aa1795d935a4c03f",
    V6/"train/rehearsed/train-receipt.json": "73dca51684b4146dd5c003f9b1f2e4d451d81305398b0a0f79fc770fc32963cd",
    V3/"data/train/manifest.jsonl": "b23d861046a7d85f641ee10c6b9b281ae272bcaf33cacf1fbafd1880cad4c815",
    DAY/"contrast/data/below.jsonl": "a8a8ae98fceef2415cfc35d9f7f9ffbf66c678c8453877c33aabf269def9422d",
    P/"build_transfer_v6.py": "e52a533cd3ff8abae17a7e06831d0253882d0a1dcab46d9b8aeab3445a408d36",
    P/"response-plan-v4.json": "d5f67d7f6baaa5a1322cd944d07087a52fc5c54785c173405305c4ca16b878e2",
    P/"score_response_v4.py": "029f44fbf45ef9fe71bc5571950d2ff96b5a948e90ad9508c206261ab42b0f04",
    P/"train_lora.py": "0fadc497e82b9efa421e5a5ece311ada0f69137ee85e6bda6f4cd084ad251ac3",
    P/"train_response_v4.py": "8c4c95279323b717b0616778ca31cf9b5a7d55b44c9789e4000f138ea192477d",
}


def mixed(source, labels):
    """Use the old target and its nearest *other* value, breaking ties left to right."""
    values = source["values"]
    check(source["split"] == "train" and source["task"] == "read" and len(set(values)) == len(values) == 5,
          "expected a five-category training read")
    i = labels.index(source["read_label"])
    check(values[i] == source["expected"], "source target mismatch")
    if not source["value_labels"]:
        return source.copy()
    j = min((k for k in range(5) if k != i), key=lambda k: (abs(values[i]-values[k]), k))
    hi, lo = sorted((i,j), key=values.__getitem__, reverse=True)
    high, low = labels[hi], labels[lo]
    row = source.copy()
    del row["read_label"]
    row.update(task="difference", indices=[hi,lo], operand_labels=[high,low], operands=[values[hi],values[lo]],
               expected=values[hi]-values[lo], question=f"读图计算，{high}比{low}多多少{source['unit']}？")
    return row


def design():
    for path,digest in PINS.items():
        check(sha(path) == digest, "changed source: "+path.name)
    parent, ref = [load(V6/"train"/arm/"train-receipt.json") for arm in ("full","rehearsed")]
    original = [r for r in read(V3/"data/train/manifest.jsonl") if r["task"] == "read"]
    check(sha256(lines(original)).hexdigest() == ref["manifest_sha256"] and
          parent["artifact_sha256"] == ref["parent"] and
          parent["parameter_sha256_after"] == ref["parameter_sha256_before"], "v6 lineage")
    names = catalog()
    rows = [mixed(r,names[r["source_group"]][2]) for r in original]
    check(sha256(lines(rows)).hexdigest() == MANIFEST, "mixed data drift")
    counts = Counter((r["chart_type"],r["tick_step"],r["task"]) for r in rows)
    check(counts == {(chart,step,task):4 for chart in ("bar","line") for step in (10,20)
                     for task in ("read","difference")}, "unbalanced rehearsal")
    changed = [dict(case_id=a["case_id"], original_label=a["read_label"], original_value=a["expected"],
                    operand_labels=b["operand_labels"], operands=b["operands"], expected=b["expected"])
               for a,b in zip(original,rows,strict=True) if a != b]
    audit = dict(scope="Training only. Retain the v6 rehearsal images, order and original targets.",
                 rule="On labelled charts query the nearest distinct value too. Resolve ties left to right.",
                 sources={p.relative_to(P).as_posix():h for p,h in PINS.items()},
                 wrapper=sha(Path(__file__)), original=ref["manifest_sha256"], manifest=MANIFEST,
                 parent=parent["artifact_sha256"], seed=SEED, steps=STEPS, lr=LR, changed=changed)
    return rows,audit,parent,ref


def verify(root, images=False):
    rows,audit,parent,ref = design()
    folder = root/"data"
    check((folder/"manifest.jsonl").read_bytes() == lines(rows) and
          (folder/"audit.json").read_bytes() == encode(audit), "unexpected mixed inputs")
    if images:
        for r in rows:
            check(sha(folder/r["image_path"]) == r["image_sha256"], "image mismatch")
    return rows,audit,parent,ref


def build(root, reads):
    rows,audit,_,_ = design()
    check(sha(reads/"manifest.jsonl") == audit["original"], "expected v6 read manifest")
    folder = root/"data"
    check(not folder.exists(), "choose an empty data directory")
    for r in rows:
        src = reads/r["image_path"]
        check(src.resolve().is_relative_to(reads.resolve()) and src.suffix == ".png" and
              sha(src) == r["image_sha256"], "wrong source image")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in rows:
        copyfile(reads/r["image_path"],folder/r["image_path"])
    archive(folder, {"manifest.jsonl":lines(rows), "audit.json":encode(audit)}, False)
    verify(root,True)
    print("Mixed rehearsal:", len(rows), "images,", len(audit["changed"]), "task changes", MANIFEST)


def train(root, snapshot, start):
    import train_lora
    from peft import PeftModel

    _,audit,parent,_ = verify(root,True)
    check(all(sha(start/f) == h for f,h in audit["parent"].items()), "expected v6 full weights")
    dest = root/"train/mixed"
    check(not dest.exists(), "choose a new training directory")

    def resume(base, config):
        model = PeftModel.from_pretrained(base, start, is_trainable=True, local_files_only=True)
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params) == parent["parameter_sha256_after"], "wrong initialization")
        return model

    old = train_lora.make_batch, train_lora.get_peft_model, sys.argv
    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py", "--model-snapshot", str(snapshot), "--manifest", str(root/"data/manifest.jsonl"),
                    "--steps", str(STEPS), "--lr", str(LR), "--seed", str(SEED), "--output", str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = old
    receipt = dest/"train-receipt.json"
    record = load(receipt)
    record.update(arm="mixed",parent=audit["parent"],audit=sha(root/"data/audit.json"),optimizer_restarted=True,
                  wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),response="multiline")
    receipt.write_bytes(encode(record))
    training(root,False)


def match(ref, record, audit):
    keys = ("model_id","revision","weight_sha256","trainer_sha256","optimizer","seed","execution","steps",
            "parameter_sha256_before","trainable_parameters","lora","target","optimizer_restarted","response","parent")
    check(all(record[k] == ref[k] for k in keys), "rehearsal setup changed")
    # The answer span is identical apart from the number of decimal digits.
    deltas = {r["case_id"]:len(str(r["expected"]))-len(str(r["original_value"])) for r in audit["changed"]}
    for old,new in zip(ref["step_logs"],record["step_logs"],strict=True):
        check(old["case_id"] == new["case_id"] and old["step"] == new["step"], "order changed")
        check(old["supervised_tokens"] + deltas.get(old["case_id"],0) == new["supervised_tokens"],
              "unexpected change in answer span")


def training(root, replay):
    rows,audit,parent,ref = verify(root,not replay)
    config = dict(seed=SEED, steps=STEPS, lr=LR, manifest_sha256=dict(mixed=MANIFEST))
    record = check_training(root,"mixed",config,[r["case_id"] for r in rows],{"arms":{}},replay)
    check(record["arm"] == "mixed" and record["audit"] == sha(root/"data/audit.json") and
          record["wrapper"] == audit["wrapper"], "training provenance changed")
    match(ref,record,audit)
    return dict(full=parent,rehearsed=ref,mixed=record)


def score(root, replay):
    records = training(root,replay)
    paths = dict(base=V3/"dev/base",full=V6/"dev/full",rehearsed=V6/"dev/rehearsed",mixed=root/"dev/mixed")
    settings = load(P/"response-plan-v4.json")
    for name,h in settings["sources"].items():
        check(sha(P/name) == h, "screening dependency changed: "+name)
    adapters = {k:v["artifact_sha256"] for k,v in records.items()}
    comparison,paired = screen(paths,adapters,settings)
    only,_ = screen(dict(base=paths["base"],mixed=paths["mixed"]),dict(mixed=adapters["mixed"]),settings)
    comparison.pop("selected")
    comparison["original"].pop("selected",None)
    comparison.update(scope="Only mixed can advance. Historical checkpoint rankings are descriptive.",
                      candidate="mixed", adapter=adapters["mixed"], receipt=sha(root/"train/mixed/train-receipt.json"),
                      audit=sha(root/"data/audit.json"), supervised_tokens={k:r["supervised_tokens"]
                      for k,r in records.items()}, predictions={k:sha(d/"predictions.jsonl") for k,d in paths.items()},
                      may_check_transfer=only["selected"] == "mixed")
    archive(root/"scores",{"dev.json":encode(comparison),"dev.jsonl":paired},replay)
    passed = sum(v["passed"] for v in comparison["original"]["checks"]["mixed"]["changes"].values())
    print("Mixed dev",passed,"/7. May check transfer:",comparison["may_check_transfer"])
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--build",action="store_true")
    parser.add_argument("--reads",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.build and args.reads and not (args.parent or args.model_snapshot or args.replay):
        build(args.root,args.reads)
    elif args.model_snapshot and args.parent and not (args.build or args.reads or args.replay):
        train(args.root,args.model_snapshot,args.parent)
    elif not (args.build or args.reads or args.parent or args.model_snapshot):
        score(args.root,args.replay)
    else:
        parser.error("choose --build --reads PATH, --model-snapshot PATH --parent PATH, or scoring [--replay]")
