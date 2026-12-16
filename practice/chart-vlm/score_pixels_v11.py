"""Compare a pixel-only verifier to direct v8 answers, never to select a model.

Extraction accepts only detached RGB pixels, an unmodified question, and a font.
Scoring joins the references and model predictions in a later operation.
"""
import argparse
from collections import Counter
import io
from pathlib import Path
from time import perf_counter_ns

from build_offset import encode
from build_short_contrast import V3
from score_operand_v9 import compact, transition
from score_prompt_v10 import parse
from score_triangle_v11 import DATA, DAY, P, MANIFEST, archive, check, inputs, lines, load, read, read_cases, sha

PANEL = {"triangles":DATA/MANIFEST, "seen":DAY/"panel-v10/data/combined.jsonl",
         "dev":V3/"data/dev/manifest.jsonl"}
PINS = {"triangles":"682d9c116da99d88550c54916d7924d2930d5676980863b3b830aa2b49bf6acf",
        "seen":"c9d4c2050f09bae1865f49207638a3c7b0dcfb841498f7a1685cc2cee5ce316d",
        "dev":"3ba138792b3c76a89e4623b321fb37bb1b994c00bcf633ae15a38224ac9e5039"}


def panel(name):
    check(sha(PANEL[name])==PINS[name], "source drift")
    rows = read_cases(PANEL[name])
    cases = {k:c for k,c in rows.items() if c["task"]=="difference" and c.get("condition","compare")=="compare"}
    check(len(cases)==(12 if name=="dev" else 96), "wrong case count")
    return cases


def extract(root, folders, font):
    import PIL
    from PIL import Image
    from read_pixels_v11 import read_difference
    import hashlib

    check(sha(font)==load(DATA/"audit.json")["font"],"font changed")
    result = {}
    for name,folder in folders.items():
        items = []
        for key,c in panel(name).items():
            file = (folder/c["image_path"]).resolve()
            check(file.is_relative_to(folder.resolve()), "unexpected location")
            raw = file.read_bytes()
            check(hashlib.sha256(raw).hexdigest()==c["image_sha256"],"wrong pixels")
            with Image.open(io.BytesIO(raw)) as im:
                rgb = Image.frombytes("RGB",im.size,im.convert("RGB").tobytes())
            start = perf_counter_ns()
            observed = read_difference(rgb,c["question"],font)
            elapsed = perf_counter_ns()-start
            items.append(dict(case_id=key,image_sha256=c["image_sha256"],reader=observed,ns=elapsed))
        result[name+".jsonl"] = lines(items)
        print(name, "accepted",sum(r["reader"]["answer"] is not None for r in items),"/",len(items))
    result["receipt.json"] = encode(dict(reader=sha(P/"read_pixels_v11.py"), runner=sha(Path(__file__)),
                                         sources=PINS, font=sha(font), pillow=PIL.__version__,
                                         outputs={n:hashlib.sha256(data).hexdigest() for n,data in result.items()}))
    archive(root/"pixel/raw", result, False)


def select_answer(model, reader):
    """Use an accepted value if the model supplied the same nonempty unit. No reference input."""
    if (type(reader["answer"]) is int and reader["answer"]>0 and type(model["observed"]) is int
            and model["observed_unit"]
            and model["observed_unit"]==reader["unit"]):
        return reader["answer"],model["observed_unit"],True
    return model["observed"],model["observed_unit"],False


def join(cases, raw, preds):
    check(list(cases)==list(raw),"mismatched raw records")
    direct = parse(cases,{k:preds[k] for k in cases})
    rows = []
    for key,c in cases.items():
        item = raw[key]
        check(item["image_sha256"]==c["image_sha256"] and type(item["ns"]) is int and item["ns"]>0,
              "image or interval mismatch")
        reader = item["reader"]
        before = compact(direct[key])
        answer,unit,used = select_answer(before,reader)
        exact = (reader.get("operands")==c["operands"] and reader.get("unit")==c["unit"])
        if reader["answer"] is not None:
            a,b = reader["operands"]
            check(type(a) is int and type(b) is int and type(reader["answer"]) is int
                  and reader["answer"]==a-b,"bad pixel subtraction")
        correct = (answer,unit)==(c["expected"],c["unit"])
        rows.append(dict(case_id=key,role=c.get("role","hl"),value_labels=c["value_labels"],used=used,
                         operands_exact=exact, correct_by_cancellation=used and correct and not exact,
                         direct=dict(observed=before["observed"],correct=before["correct"]),
                         final=dict(observed=answer,observed_unit=unit,correct=correct), ns=item["ns"]))
    return rows


def stats(rows):
    return dict(moves=transition((r["direct"],r["final"]) for r in rows),
                used=sum(r["used"] for r in rows), operands_exact=sum(r["operands_exact"] for r in rows),
                cancellation=sum(r["correct_by_cancellation"] for r in rows),
                mean_ms=round(sum(r["ns"] for r in rows)/(len(rows)*1e6),3))


def score(root,replay):
    _,_,adapter = inputs()
    folder = root/"pixel/raw"
    receipt = load(folder/"receipt.json")
    check(receipt["sources"]==PINS and receipt["runner"]==sha(Path(__file__))
          and receipt["reader"]==sha(P/"read_pixels_v11.py")
          and receipt["font"]==load(DATA/"audit.json")["font"], "pixel receipt mismatch")
    paths = dict(triangles=root/"runs/local",seen=DAY/"prompt-v10/runs/local",dev=DAY/"local-gaps-v8/dev/local")
    files,report = {},{}
    for name,path in paths.items():
        file = folder/(name+".jsonl")
        check(sha(file)==receipt["outputs"][file.name], "raw pixel output drift")
        raw = read_cases(file)
        preds = path/"predictions.jsonl"
        check(load(path/"run-receipt.json")["adapter_sha256"]==adapter, "unexpected LoRA weights")
        rows = join(panel(name),raw,read_cases(preds))
        report[name] = dict(model=sha(preds),all=stats(rows),
                            axis=stats([r for r in rows if not r["value_labels"]]),
                            labels=stats([r for r in rows if r["value_labels"]]),
                            refusals=dict(Counter(r["reader"].get("reason") for r in raw.values()
                                                  if r["reader"]["answer"] is None)))
        if name=="triangles":
            main = [dict(r,case_id=r["case_id"].removesuffix("-hl")) for r in rows if r["role"]=="hl"]
            report[name]["long"] = stats(main)
            files["paired.jsonl"] = lines(main)
        files[name+".jsonl"] = lines(rows)
        print(name,report[name]["all"])
    files["summary.json"] = encode(dict(scope="Assisted only. Cannot pass a LoRA gate.",
                                        receipt=sha(folder/"receipt.json"),panels=report))
    archive(root/"pixel/scores",files,replay)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--triangles",type=Path)
    parser.add_argument("--seen",type=Path)
    parser.add_argument("--dev",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    sources = {k:getattr(args,k) for k in PANEL}
    if args.font:
        check(not args.replay and all(sources.values()),"extraction requires three image folders")
        extract(args.root,sources,args.font)
    else:
        check(not any(sources.values()), "supply the font to run pixel extraction")
        score(args.root,args.replay)
