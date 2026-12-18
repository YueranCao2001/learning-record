"""Predeclare secondary questions separately from the 48 primary diagnostic items."""
from pathlib import Path
import argparse
import shutil

from build_ticks_v38 import build
from train_ticks_v38 import PLAN, inputs
from transfer_layout_v19 import archive, check, encode, lines, sha

PIN = "4d259b442eb2c6af0dbb55ca14ffcd3cd60f752061501f49307cc3dee8bbd986"
DIAGNOSTIC = "2286d48e6635bcbc242ba6065d70fdf96d30fe98eadb8103aecacef385da2657"


def probes(root, replay):
    _,train,_ = inputs(root,"ticks",not replay)
    check(sha(PLAN)==PIN and sha(root/"diagnostic/data/audit.json")==DIAGNOSTIC,"panel mismatch")
    direct = build(root)
    folder = root/"diagnostic/data"
    extra, seen = [], []
    for q in direct:
        if q["position"] != "inside":
            continue
        value, label, unit = q["expected"], q["read_label"], q["unit"]
        for part,question,expected in [
                ("lower",f"图中{label}对应的数值紧邻的下方刻度是多少{unit}？",value-value%20),
                ("offset",f"图中{label}的数值比紧邻的下方刻度高多少{unit}？",value%20)]:
            extra.append(dict(q,case_id=q["case_id"]+"-"+part,role=part,question=question,
                              expected=expected,reference=q["case_id"]))
    # One point per step-20 image, first occurrence in the fixed shuffle.
    used = set()
    for i in range(0,len(train),4):
        q = train[i]
        if q["tick_step"]!=20 or q["image_sha256"] in used:
            continue
        used.add(q["image_sha256"])
        name = q["image_path"]
        target = folder/name
        check(target.parent==folder/"images" and target.suffix==".png","invalid training path")
        if not replay:
            check(not target.exists(),"data collision")
            shutil.copyfile(root/"data"/name,target)
        if not replay or target.exists():
            check(sha(target)==q["image_sha256"],"training image drift")
        for r in train[i:i+3]:
            seen.append(dict(r,case_id="seen-"+r["case_id"],reference="seen-"+q["case_id"]))
    rows = direct+extra+seen
    check(len(direct)==48 and len(extra)==32 and len(seen)==72 and len({q["case_id"] for q in rows})==152,
          "question coverage drift")
    meta = dict(scope="Primary 48 first. Secondary questions do not enter selection or release.",
                script=sha(Path(__file__)),plan=PIN,diagnostic=DIAGNOSTIC,images=40,
                primary=len(direct),new_auxiliary=len(extra),training_probe=len(seen))
    archive(folder,{"combined.jsonl":lines(rows),"probes.json":encode(meta)},replay)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(len(probes(args.root,args.replay)))
