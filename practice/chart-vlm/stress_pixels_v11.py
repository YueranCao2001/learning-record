"""Synthetic counterfactual checks for a frozen reader, independent of model scores."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import random

from build_offset import encode
from build_triangle_v11 import P, check, lines, read, sha
from score_response_v4 import archive

READER = "c2a1668ccb831a2d0584ff6cf767e8eded136e6cac435eb924f59e2ad55d1390"
LABELS = ("蓝莓酥","榛仁饼","南瓜派","樱桃卷","桂花糕")
LOT = ("bar","line"), (False,True), (11,19), range(4)
TESTS = ("original","high_plus_one","other_plus_three","swap_labels","wrong_unit","resize","erased_label")


def trials():
    rng = random.Random(121611)
    for i,(kind,printed,step,repeat) in enumerate(product(*LOT),1):
        maximum = step * (6 if repeat%2==0 else 9)
        high,low,other = rng.sample(range(5),3)
        values = rng.sample(range(6,maximum-9,7),5)
        if values[high] < values[low]:
            high,low = low,high
        j = max(range(5),key=lambda x:values[x])
        if j != high:
            values[j],values[high] = values[high],values[j]
        k = min(range(5),key=lambda x:values[x])
        if k != low:
            values[k],values[low] = values[low],values[k]
        for test in TESTS:
            nums,labels = list(values),list(LABELS)
            if test=="high_plus_one":
                nums[high]+=1
            if test=="other_plus_three":
                nums[other]+=3
            if test=="swap_labels":
                labels[high],labels[other] = labels[other],labels[high]
            unit = "件" if test=="wrong_unit" else "份"
            question = f"请算出「{LABELS[high]}」比「{LABELS[low]}」多出的数量，单位为{unit}。"
            truth = [nums[labels.index(name)] for name in (LABELS[high],LABELS[low])]
            yield dict(scene=i,kind=kind,printed=printed,step=step,maximum=maximum,values=nums,labels=labels,
                       question=question,operands=truth,test=test)


def run(folder,font):
    from PIL import Image
    from build_release_data import Layout, Source, render
    from read_pixels_v11 import read_difference

    output = []
    for t in trials():
        layout = Layout("changed",(838,540),(113,137,781,443),t["step"],t["maximum"],t["printed"],False,"#FFF9EF")
        src = Source("new","各类点心分发数量","份",tuple(t["labels"]))
        buf = BytesIO()
        render(buf,t["kind"],src,layout,t["values"],"#146D63",font)
        buf.seek(0)
        with Image.open(buf) as img:
            image = Image.frombytes("RGB",img.size,img.convert("RGB").tobytes())
        if t["test"]=="resize":
            image = image.resize((734,473),Image.Resampling.BICUBIC)
        if t["test"]=="erased_label":
            image.paste((255,249,239),(110,454,783,488))
        raw = read_difference(image,t["question"],font)
        output.append(dict(trial=t, pixels_sha256=sha256(image.tobytes()).hexdigest(), raw=raw))
    archive(folder,{"runs.jsonl":lines(output)},False)


def audit(root,font,replay):
    from score_triangle_v11 import DATA, load
    check(sha(P/"read_pixels_v11.py")==READER,"unexpected reader")
    folder = root/"pixel/stress"
    if not replay:
        check(font and sha(font)==load(DATA/"audit.json")["font"],"expected original font")
        run(folder,font)
    rows = read(folder/"runs.jsonl")
    counts = {test:Counter() for test in TESTS}
    for record,trial in zip(rows,trials(),strict=True):
        check(record["trial"]==trial,"trial drift")
        raw = record["raw"]
        if raw["answer"] is None:
            status = "refused"
        elif (raw["operands"]==trial["operands"] and raw["answer"]==trial["operands"][0]-trial["operands"][1]
              and raw["unit"]=="份" and trial["test"]!="wrong_unit"):
            status = "exact"
        else:
            status = "wrong"
        counts[trial["test"]][status]+=1
    summary = dict(scope="Same rendering family. No GPU or model predictions.",reader=READER,
                   script=sha(Path(__file__)),runs=sha(folder/"runs.jsonl"),outcomes=counts)
    archive(folder,{"summary.json":encode(summary)},replay)
    print(counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.font,args.replay)
