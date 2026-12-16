"""Frozen high-middle-low chart diagnostic. All questions are independent."""
import argparse
from pathlib import Path

from build_offset import encode
from build_prompt_v10 import MANIFEST, history as earlier, questions
from build_halfstep_v8 import check_overlap
from build_transfer_v6 import DAY, P, POINT, catalog, check, design as templates, lines, read, sha
from score_response_v4 import load

# Template, positions (high, middle, low), readings, distractors from left to right.
SCENES = (
    (0,(2,4,1),(63,61,55),(27,72)),
    (2,(0,2,3),(34,26,23),(54,17)),
    (6,(4,3,0),(44,36,31),(21,68)),
    (11,(4,0,2),(47,39,32),(58,24)),
    (4,(0,3,4),(69,64,62),(19,42)),
    (0,(1,2,4),(35,33,26),(63,48)),
    (8,(3,0,2),(66,59,54),(75,31)),
    (6,(1,4,3),(55,48,39),(23,61)),
    (1,(4,1,0),(98,85,82),(111,38)),
    (5,(3,2,0),(124,121,102),(84,141)),
    (7,(0,4,3),(128,112,102),(76,43)),
    (10,(2,0,4),(83,66,53),(122,37)),
    (3,(2,3,1),(131,123,117),(65,145)),
    (5,(0,4,1),(122,107,104),(55,138)),
    (9,(4,3,1),(122,111,98),(37,83)),
    (10,(1,0,3),(90,75,58),(113,27)),
)
EDGES = (("hl",0,2), ("hm",0,1), ("ml",1,2))
ROLES = ("h","m","l")


def history():
    return earlier() + [DAY/"panel-v10/data/combined.jsonl", DAY/"prompt-v10/naming/data/combined.jsonl"]


def design():
    original,_ = templates()
    sources = catalog()
    rows = []
    for scene,(which,positions,triplet,other) in enumerate(SCENES,1):
        for j,suffix in enumerate(("a","b")):
            ref = original[2*which+j]
            labels = sources[ref["source_group"]][2]
            step,unit = ref["tick_step"],ref["unit"]
            remaining = iter(other)
            nums = [triplet[positions.index(i)] if i in positions else next(remaining) for i in range(5)]
            h,m,l = triplet
            check(0 < h-m < step and 0 < m-l < step and all(n%step for n in triplet),"gap or tick")
            check(len(set(nums)) == 5 and max(nums) < 8*step and min(nums)>0, "plotted values")
            pair = f"triangle-v11-{scene:02d}"
            key = pair+"-"+suffix
            common = {k:v for k,v in ref.items() if k not in ("operands","operand_labels","gap_kind","indices")}
            common.update(pair_id=pair, image_id=key, scene=scene, triplet=list(triplet),
                          image_path="images/"+key+".png", values=nums)
            for role,a,b in EDGES:
                indices = [positions[a],positions[b]]
                names = [labels[i] for i in indices]
                qs = questions(*names,unit)
                rows.append({**common, "indices":indices, "operand_labels":names, "case_id":key+"-"+role,
                             "role":role, "question":qs["compare"], "operands":[nums[i] for i in indices],
                             "expected":triplet[a]-triplet[b]})
            for role,i in zip(ROLES,positions,strict=True):
                rows.append({**common, "case_id":key+"-"+role, "role":role, "task":"read",
                             "read_label":labels[i], "question":POINT.format(labels[i],unit), "expected":nums[i]})
    return rows


def metadata(folder):
    return dict(scope="Training sources only. Do not use these observations as development or release scores.",
                design=sha(Path(__file__)), templates=sha(P/"build_transfer_v6.py"),
                control=sha(P/"build_prompt_v10.py"), renderer=sha(P/"build_release_data.py"),
                catalog=sha(P/"build_difference_v3.py"), history={f.relative_to(P).as_posix():sha(f) for f in history()},
                manifest=sha(folder/MANIFEST))


def verify(folder):
    expected = design()
    rows = read(folder/MANIFEST)
    images = {r["image_path"]:r["image_sha256"] for r in rows}
    check(len(rows)==len({r["case_id"] for r in rows})==192, "request count")
    check(len(images)==len(set(images.values()))==32, "image count")
    for r in expected:
        r["image_sha256"] = images[r["image_path"]]
        if (folder/"images").exists():
            check(sha(folder/r["image_path"])==r["image_sha256"], "changed pixels")
    check((folder/MANIFEST).read_bytes()==lines(expected),"changed design")
    old = {tuple(r["operands"]) for f in history() for r in read(f) if isinstance(r.get("operands"),list)}
    pairs = {tuple(r["operands"]) for r in rows if "operands" in r}
    check(len(pairs)==48 and not pairs.intersection(old), "repeated operand pair")
    check(len({tuple(r["values"]) for r in rows})==16, "duplicate series")
    check_overlap(rows,history())
    info = load(folder/"audit.json")
    check(all(info[k]==v for k,v in metadata(folder).items()), "audit drift")
    return info


def generate(folder,font):
    import PIL
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    visual = design()
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in visual[::6]:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]]==r["operand_labels"] and r["unit"]==src.unit
              and r["color"] in palette,"renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for r in visual:
        r["image_sha256"] = sha(folder/r["image_path"])
    (folder/MANIFEST).write_bytes(lines(visual))
    (folder/"audit.json").write_bytes(encode(dict(**metadata(folder),pillow=PIL.__version__,font=sha(font))))
    return verify(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(),"use an empty output path")
        check(generate(args.root/"data",args.font)==generate(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")["manifest"])
