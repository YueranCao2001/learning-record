"""Factorial follow-up on the same 24 scenes. No training, prompt change or selection."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

from build_views_v16 import ARMS, P, check, encode, lines, load, read, sha, verify
from probe_ratio_v14 import REF_SHA, REFERENCE
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive

EXTRA = ("targets","others")
VIEWS = ("axis","targets","others","labels")
EDGES = (("axis","targets"), ("others","labels"), ("axis","others"), ("targets","labels"),
         ("axis","labels"))


def layout_of(probes):
    cases = []
    for i in range(0,len(probes),6):
        q = probes[i]
        check(q["role"]=="diff" and not q["value_labels"] and len(set(q["indices"]))==2,"base scene")
        for name in EXTRA:
            key = f"views-v16-select-{q['scene']:02d}-{name}"
            indices = [j for j in range(5) if (j in q["indices"])==(name=="targets")]
            case = {k:v for k,v in q.items() if k not in {"image_sha256","value_labels"}}
            case.update(case_id=key, image_path="images/"+key+".png", template_family="v16-"+name,
                        labelled_indices=indices, view=name)
            cases.append(case)
    check(len(cases)==48,"expected 24 complete scenes")
    return cases


def render(folder,probes,cases,font):
    from PIL import Image,ImageDraw,ImageChops
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout, render as chart, TEXT, get_font
    size,plot,bg,_ = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    left,top,right,bottom = plot
    dx = (right-left)/5
    style = dict(font=get_font(font,17),fill=TEXT,stroke_width=2,stroke_fill=bg,anchor="mm")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for i in range(24):
        base,full = probes[6*i],probes[6*i+3]
        original,annotated = BytesIO(),BytesIO()
        step = base["tick_step"]
        for src,stream in ((base,original),(full,annotated)):
            layout = Layout(src["template_family"],size,plot,step,step*8,src["value_labels"],step==20,bg)
            chart(stream,src["chart_type"],sources[src["source_group"]],layout,src["values"],src["color"],font)
            check(digest(stream.getvalue())==src["image_sha256"],"source reproduction failed")
        before,after = Image.open(original),Image.open(annotated)
        scale = (bottom-top)/(step*8)
        masks = []
        for q in cases[2*i:2*i+2]:
            img = before.copy()
            draw = ImageDraw.Draw(img)
            for index in q["labelled_indices"]:
                value = q["values"][index]
                x = left+round((index+0.5)*dx)
                y = bottom-round(value*scale)-15
                draw.text((x,y),str(value),**style)
            path = folder/q["image_path"]
            img.save(path,format="PNG")
            q["image_sha256"] = sha(path)
            masks.append(ImageChops.difference(img,before))
        # Verify every changed channel belongs to exactly one of the two sets of numbers.
        check(all(m.getbbox() for m in masks) and not ImageChops.darker(*masks).getbbox(),"overlapping ink")
        check(ImageChops.lighter(*masks).tobytes()==ImageChops.difference(before,after).tobytes(),"ink mismatch")


def digest(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def data(root,font=None,replay=False):
    arms,info = verify(root/"data",not replay)
    probes = arms["probe"]
    qs = layout_of(probes)
    folder = root/"partial/data"
    manifest = folder/"manifest.jsonl"
    if font:
        check(not replay and not folder.exists() and sha(font)==info["font"],"new path and original font required")
        render(folder,probes,qs,font)
    else:
        for q,stored in zip(qs,read(manifest),strict=True):
            q["image_sha256"] = stored["image_sha256"]
            if not replay:
                check(sha(folder/q["image_path"])==q["image_sha256"],"partial pixels changed")
    check(len({c["image_sha256"] for c in probes+qs})==96,"identical views")
    audit = dict(scope="Complementary numeric annotations on the fixed 24 probe series.",
                 font=info["font"],script=sha(Path(__file__)),renderer=sha(P/"build_release_data.py"),
                 probe=info["manifests"]["probe"],manifest=digest(lines(qs)))
    archive(folder,{"manifest.jsonl":lines(qs),"audit.json":encode(audit)},not font)
    return manifest,qs


def summarize(rows):
    check(len(rows)==24 and [r["scene"] for r in rows]==list(range(1,25)),"scene mismatch")
    result = {}
    for arm in ARMS:
        scores = {v:{r["scene"]:r["outputs"][arm][v]["status"]=="correct" for r in rows} for v in VIEWS}
        totals = {k:sum(s.values()) for k,s in scores.items()}
        edges = {}
        for x,y in EDGES:
            delta = changes(scores[x],scores[y])
            delta.update(net=delta["gained"]-delta["lost"])
            check(delta["net"]==totals[y]-totals[x],"change accounting")
            edges[x+"_to_"+y] = delta
        patterns = Counter("".join(str(int(scores[k][i])) for k in VIEWS) for i in range(1,25))
        # Interaction is descriptive: gain from showing target numbers with vs without the other labels.
        effect = (totals["labels"]-totals["others"])-(totals["targets"]-totals["axis"])
        result[arm] = dict(correct=totals,changes=edges,patterns=dict(sorted(patterns.items())),interaction=effect)
    return result


def evaluate(root,replay=False):
    from score_views_v16 import score
    base = score(root,True)
    dev = load(root/"scores/dev.json")
    check(not dev["may_check_transfer"],"follow-up only after failed development")
    manifest,qs = data(root,replay=replay)
    cases = {q["case_id"]:q for q in qs}
    check(sha(REFERENCE)==REF_SHA,"changed settings reference")
    scores,runs,layouts = {},{},{}
    for arm in ARMS:
        scores[arm],layouts[arm],runs[arm] = read_run(root/"partial"/arm,cases,load(REFERENCE),
                                                      dev["adapters"][arm],manifest)
        check(layouts[arm]==layouts[ARMS[0]],"partial inputs differ")
        index = {r["case_id"]:r["input_tokens"] for r in read(root/"probe"/arm/"predictions.jsonl")}
        for q in qs:
            for view in ("axis","labels"):
                key = f"views-v16-probe-{q['scene']:02d}-{view}-diff"
                check(index[key]==layouts[arm][q["case_id"]],"view changed the prompt length")
    full = read(root/"scores/probe.jsonl")
    rows = []
    for i in range(24):
        a,b = full[6*i],full[6*i+3]
        x,y = qs[2*i:2*i+2]
        for q in (b,x,y):
            check(all(a[k]==q[k] for k in ("scene","question","values","indices","unit","expected")),
                  "different scene")
        row = {k:a[k] for k in ("scene","chart_type","tick_step","question","expected","unit","operands")}
        row["outputs"] = {arm:dict(axis=a["outputs"][arm]["raw"],labels=b["outputs"][arm]["raw"],
                                    targets=scores[arm][x["case_id"]]["raw"],others=scores[arm][y["case_id"]]["raw"])
                          for arm in ARMS}
        rows.append(row)
    results = summarize(rows)
    for arm in ARMS:
        for v in ("axis","labels"):
            check(results[arm]["correct"][v]==base["arms"][arm]["raw"][v]["diff"]["correct"],"anchor drift")
        print(arm,results[arm]["correct"],"interaction",results[arm]["interaction"])
    report = dict(scope="Post-decision raw generation on the same questions. No candidate selection.",
                  views=VIEWS,base=sha(root/"scores/probe.jsonl"),manifest=sha(manifest),runs=runs,arms=results)
    archive(root/"scores",{"partial.json":encode(report),"partial.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.font:
        from train_views_v16 import development
        check(not development(args.root,True)["may_check_transfer"],"not a selection panel")
        data(args.root,args.font)
        data(args.root)
    else:
        evaluate(args.root,args.replay)
