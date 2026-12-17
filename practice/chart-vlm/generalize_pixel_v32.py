"""Scope of the frozen PNG reader on v31. No fallback, retries or model inference."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from pixel_half_v32 import FONT, recognize, y_at
from score_shift_v31 import MANIFEST_PIN, score
from transfer_layout_v19 import P, archive, check, encode, load, read, sha

V31 = P/"results/2026-12-17/shift-v31"
PINS = {
    "pixel_half_v32.py":"eaebbd935dc65e2302efdca62048316143b99b9905892d432dddd25254a536a3",
    "pixels_margin_v30.py":"658eed5cbe97fa56dba741003d12320e7ef70456f10e25a580bc36103bf3e999",
    "build_difference_v3.py":"3f0fb9313da02ff8eb88578a2284a94c59afdddcc9733ee5109410e05c001fd3",
    "build_release_data.py":"3662c4d4ff8eddc6d62f5dc65e2c2f178abd849ade4968fc42c9364e2fa611f8",
}
PIXELS = "3f731d7ba67d31f036cf012910b9f545c5c4320446adfe9c8019bf66a0a7a147"
VIEWS = ("original","labeled","corner")


def sources():
    check(all(sha(P/f)==sig for f,sig in PINS.items()),"frozen reader changed")
    check(sha(V31/"data/pixels.json")==PIXELS,"source geometry changed")
    report = score(V31,True)  # Re-score archived model predictions and check adapter and input identities.
    cases = read(V31/"data/manifest.jsonl")
    originals,labels = cases[::6],cases[3::6]
    check(len(originals)==len(labels)==48 and report["manifest"]==MANIFEST_PIN,"pilot coverage")
    pairs = read(V31/"scores/shift.jsonl")
    outputs = {q["case_id"]:q["margin"]["scores"]["diff"] for q in pairs}
    check(len(outputs)==96 and set(outputs)=={q["case_id"] for q in originals+labels},"model pairing")
    return originals,labels,outputs,report


def corner(png):
    from PIL import Image
    with Image.open(BytesIO(png)) as image:
        check(image.mode=="RGB" and image.getpixel((0,0))==(249,251,255),"unexpected corner")
        image.putpixel((0,0),(248,251,255))
        stream = BytesIO()
        image.save(stream,format="PNG")
    return stream.getvalue()


def observe(png,question,font):
    result = recognize(png,question,font)
    if result["status"]=="decline":
        return result["reason"]
    check(result["status"]=="ok","unknown response")
    return {k:result[k] for k in ("values","indices","answer","unit")}


def measure(pilot,font,originals,labels):
    check(sha(pilot)==MANIFEST_PIN and sha(font)==FONT,"wrong manifest or font")
    records = []
    for q,labeled in zip(originals,labels,strict=True):
        a,b = [(pilot.parent/r["image_path"]).read_bytes() for r in (q,labeled)]
        check(sha256(a).hexdigest()==q["image_sha256"] and sha256(b).hexdigest()==labeled["image_sha256"]
              and q["question"]==labeled["question"],"input panel mismatch")
        # Fixed three separate inputs, one call each, regardless of the other outcomes.
        outputs = [observe(raw,q["question"],font) for raw in (a,b,corner(a))]
        records.append(dict(case_id=q["case_id"],**dict(zip(VIEWS,outputs,strict=True))))
    return records


def ambiguity(row,points):
    """Post-hoc only. Count ambiguous centers independently of the recognizer's answer."""
    limit = row["top_tick"]
    counts = Counter(y_at(v,limit) for v in range(1,limit))
    check(len(points)==5 and [p[1] for p in points]==[y_at(v,limit) for v in row["values"]],
          "center or scale drift")
    uncertain = [i for i,(_,y) in enumerate(points) if counts[y]>1]
    if set(uncertain)&set(row["indices"]):
        return "target"
    return "distractors_only" if uncertain else "none"


def correct(answer,row):
    if isinstance(answer,str):
        check(bool(answer),"missing decline reason")
        return False
    check(set(answer)=={"values","indices","answer","unit"} and len(answer["values"])==5 and
          all(type(v) is int for v in answer["values"]) and type(answer["answer"]) is int,"bad response")
    i,j = answer["indices"]
    check(i!=j and 0<=min(i,j)<=max(i,j)<5 and
          answer["answer"]==answer["values"][i]-answer["values"][j],"inconsistent subtraction")
    return answer["answer"]==row["expected"] and answer["unit"]==row["unit"]


def summarize(rows):
    def count(view):
        declines = Counter(r[view] for r in rows if isinstance(r[view],str))
        return dict(accepted=len(rows)-sum(declines.values()),declines=dict(declines),
                    correct=sum(correct(r[view],r) for r in rows))
    def model(key):
        return {part:sum(r[key][part] for r in rows) for part in ("raw","formatted")}
    accepted = [r for r in rows if not isinstance(r["original"],str)]
    return dict(n=len(rows),geometries=len({q["geometry"] for q in rows}),
                ambiguity=dict(Counter(q["ambiguity"] for q in rows)),
                pixel={v:count(v) for v in VIEWS},
                original_accepted_then_corner_declined=sum(isinstance(r["corner"],str) for r in accepted),
                margin_direct=model("margin"),margin_labeled=model("margin_labels"),
                margin_direct_on_accepted=sum(r["margin"]["formatted"] for r in accepted))


def run(root,pilot=None,font=None):
    originals,labels,outputs,report = sources()
    folder = root/"scores"
    replay = pilot is None
    check(replay==(font is None),"supply both pilot and font")
    if replay:
        records = load(folder/"scope.json")["records"]
    else:
        check(not (folder/"scope.json").exists(),"scope already exists")
        records = measure(pilot,font,originals,labels)
    measured = load(V31/"data/pixels.json")
    detail = []
    for q,other,r in zip(originals,labels,records,strict=True):
        check(q["case_id"]==r["case_id"] and set(r)=={"case_id",*VIEWS},"scope row mismatch")
        scene = measured["scenes"][q["scene"]-1]
        position = measured["positions"].index(q["position"])
        check(scene["images"][2*position:2*position+2]==[q["image_sha256"],other["image_sha256"]],
              "inconsistent image pair")
        ambiguity_class = ambiguity(q,scene["measurement"]["centers"][position])
        check((ambiguity_class!="none")==
              (r["original"]=="ambiguous or unsupported integer height"),"height diagnosis drift")
        def verdict(row):
            return {mode:outputs[row["case_id"]][mode]["status"]=="correct" for mode in ("raw","formatted")}
        detail.append(dict(**r,geometry=q["geometry"],step=q["tick_step"],unit=q["unit"],expected=q["expected"],
                           ambiguity=ambiguity_class,margin=verdict(q),margin_labels=verdict(other)))
    result = dict(scope="Eight v31 layouts, three shifts each, at two scales. Repeated observations. "
                  "One call per input. Corner changes red at (0,0) from 249 to 248, without changing the chart. "
                  "No model result on modified pixels. Replay checks archived observations only.",
                  script=sha(Path(__file__)),reader=PINS,font=FONT,manifest=MANIFEST_PIN,pixels=PIXELS,
                  shift=sha(V31/"scores/shift.json"),adapter=report["adapters"]["margin"],
                  summary=summarize(detail),by_step={str(s):summarize([q for q in detail if q["step"]==s])
                                                     for s in (10,20)},records=records)
    archive(folder,{"scope.json":encode(result)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if not ((args.replay and not args.pilot and not args.font) or
            (not args.replay and args.pilot and args.font)):
        parser.error("use --pilot and --font for a new run, or --replay")
    print(run(args.root,args.pilot,args.font)["summary"])
