"""Exploratory scene 08 audit after negative answers. Never changes the v10 decision."""
import argparse
from dataclasses import replace
from pathlib import Path

from build_offset import encode
from build_prompt_v10 import DAY, MANIFEST, P, check, lines, load, questions, read, sha
from score_operand_v9 import ARMS, compact, count, transition
from score_prompt_v10 import DATA, inputs, read_cases, read_run, score
from score_response_v4 import archive

NAMES = ("首轮", "热身轮", "体验轮", "互动轮", "问答轮")
KINDS = ("compare", "subtract", "values")


def design():
    rows = []
    for r in read(DATA/MANIFEST):
        if r["scene"] != 8 or r["condition"] != "compare":
            continue
        for label in ("original", "renamed"):
            key = r["image_id"]+"-"+label
            names = r["operand_labels"] if label == "original" else [NAMES[i] for i in r["indices"]]
            high, low = names
            qs = questions(high,low,r["unit"])
            qs["values"] = f"请用「{high}」的数值减去「{low}」的数值，单位为{r['unit']}。"
            for q in KINDS:
                if label == "original" and q != "values":
                    continue  # Reuse the two main answers, never redraw a response.
                rows.append({**r, "image_path":"images/"+key+".png", "case_id":key+"-"+q,
                             "label_set":label, "condition":q, "question":qs[q], "operand_labels":names})
    check(len(rows) == len({r["case_id"] for r in rows}) == 48, "expected 48 follow-up questions")
    return rows


def generate(folder, font):
    import PIL
    from PIL import Image, ImageChops
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size, plot, bg, _ = GEOMETRY["train"]
    source = next(s for s in SOURCES["train"]["line"] if s.group == "v3-tasting")
    check(tuple(map(len,source.labels)) == tuple(map(len,NAMES)), "category character counts changed")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    rows = design()
    boxes = {}
    for r in rows:
        path = folder/r["image_path"]
        if not path.exists():
            step = r["tick_step"]
            layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step == 20,bg)
            src = source if r["label_set"] == "original" else replace(source,labels=NAMES)
            render(path,r["chart_type"],src,layout,r["values"],r["color"],font)
            if r["label_set"] == "original":
                check(sha(path) == r["image_sha256"], "failed to reproduce original image")
            else:
                old = path.with_name(r["image_id"]+"-original.png")
                with Image.open(old) as a, Image.open(path) as b:
                    box = ImageChops.difference(a.convert("RGB"),b.convert("RGB")).getbbox()
                check(box and box[1] > plot[3], "changed pixels outside category labels")
                boxes[r["image_id"]] = list(box)
        r["image_sha256"] = sha(path)
    (folder/MANIFEST).write_bytes(lines(rows))
    receipt = dict(scope="Post hoc naming diagnostic only. No training decision.",
                   source=sha(DATA/MANIFEST), script=sha(Path(__file__)), font=sha(font),
                   pillow=PIL.__version__, manifest=sha(folder/MANIFEST), difference_boxes=boxes)
    (folder/"audit.json").write_bytes(encode(receipt))
    return verify(folder)


def verify(folder):
    receipt = load(folder/"audit.json")
    ref = load(DATA/"audit.json")
    check(receipt["manifest"] == sha(folder/MANIFEST) and receipt["source"] == ref["manifest"]
          and receipt["font"] == ref["font"] and receipt["pillow"] == ref["pillow"]
          and receipt["script"] == sha(Path(__file__)), "follow-up drift")
    expected = design()
    images = {r["image_path"]:r["image_sha256"] for r in read(folder/MANIFEST)}
    check(len(images) == len(set(images.values())) == 24, "image count")
    boxes = receipt["difference_boxes"]
    check(set(boxes) == {r["image_id"] for r in expected} and
          all(393 < box[1] < box[3] <= 480 for box in boxes.values()), "pixel audit drift")
    for r in expected:
        if r["label_set"] == "renamed":
            r["image_sha256"] = images[r["image_path"]]
        if (folder/"images").exists():
            check(r["image_sha256"] == sha(folder/r["image_path"]), "image drift")
    check(lines(expected) == (folder/MANIFEST).read_bytes(), "changed follow-up prompts")
    return receipt


def metric(items):
    return dict(**count(items), negative=sum(type(item["observed"]) is int and item["observed"] < 0
                                             for item in items))


def summarize(rows):
    result = {}
    for arm in ARMS:
        cells = {}
        for label in ("original","renamed"):
            cells[label] = {q:metric([r[arm][label][q] for r in rows]) for q in KINDS}
            cells[label]["subtract_to_values"] = transition(
                (r[arm][label]["subtract"], r[arm][label]["values"]) for r in rows)
        cells["original_to_renamed"] = {q:transition(
            (r[arm]["original"][q],r[arm]["renamed"][q]) for r in rows) for q in KINDS}
        result[arm] = cells
    return result


def audit(root, replay):
    score(root, True)
    _, ref, adapter = inputs()
    folder = root/"naming"
    source = folder/"data"
    verify(source)
    original = {r["case_id"]:r for r in read(root/"scores/paired.jsonl") if r["scene"] == 8}
    cases = read_cases(source/MANIFEST)
    rows, runs, layout = {}, {}, {}
    for key,r in original.items():
        rows[key] = dict(case_id=key, operands=r["operands"], expected=r["expected"], value_labels=r["value_labels"])
        for arm in ARMS:
            rows[key][arm] = dict(original=dict(r[arm]),renamed={})
    for arm in ARMS:
        scores,layout[arm],runs[arm] = read_run(folder/"runs"/arm, cases, ref,
                                                adapter if arm == "local" else None, source/MANIFEST)
        for k,c in cases.items():
            rows[c["image_id"]][arm][c["label_set"]][c["condition"]] = compact(scores[k])
    check(layout["base"] == layout["local"] and len(rows) == 12, "unpaired controls")
    rows = list(rows.values())
    result = dict(main=sha(root/"scores/paired.jsonl"), audit=sha(source/"audit.json"), runs=runs,
                  new_generations=sum(x["n"] for x in runs.values()), overall=summarize(rows),
                  by_view={view:summarize([r for r in rows if r["value_labels"] == labels])
                           for view,labels in (("axis",False),("labels",True))})
    archive(folder/"scores", {"summary.json":encode(result), "paired.jsonl":lines(rows)}, replay)
    for arm,s in result["overall"].items():
        for name in ("original","renamed"):
            print(arm,name,[(q,s[name][q]["correct"],s[name][q]["negative"]) for q in KINDS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--font", type=Path)
    action.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.font:
        inputs()
        folder = args.root/"naming"
        check(not folder.exists(), "choose a new directory")
        check(generate(folder/"data",args.font) == generate(folder/"rebuild",args.font), "render drift")
    else:
        audit(args.root, args.replay)
