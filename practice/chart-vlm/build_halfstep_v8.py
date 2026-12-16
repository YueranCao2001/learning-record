"""Move one requested point by one unit on training-source charts. No outputs or tuning."""
import argparse
from pathlib import Path

from build_offset import encode
from build_transfer_v6 import (DAY, FILES, P, check, design as templates, history, lines, read, sha)
from score_response_v4 import load

# Four template indices and two grid offsets per template. All values below are in tenths of one tick.
LAYOUTS = (
    (0, (14, 30, 35, 51, 65)),
    (3, (66, 18, 52, 30, 35)),
    (6, (30, 58, 14, 69, 35)),
    (10, (61, 13, 35, 49, 30)),
)
OFFSETS = (-1,0,1)


def past():
    paths = history()+[DAY/name/"data/combined.jsonl" for name in ("transfer-v6","panel-v7")]
    paths += [DAY/"spread-v7/data/manifest.jsonl"]
    return paths


def design():
    original,questions = templates()
    cases,probes = [],[]
    for idx,(which,values) in enumerate(LAYOUTS,1):
        source = original[2*which]
        hi,lo = source["indices"]
        tick = source["tick_step"]
        check(values[hi]==35 and values[lo]==30,"unexpected positions")
        for level in ("on","off"):
            template = f"half-v8-{idx:02d}-{level}"
            series = [n*tick//10 for n in values]
            if level=="off":
                series[lo] += tick//5
            for offset,tag in zip(OFFSETS,("minus","mid","plus"),strict=True):
                nums = series.copy()
                gap = tick//2+offset
                nums[hi] = nums[lo]+gap
                check(len(set(nums))==5 and max(nums)<8*tick and min(nums)>0,"invalid chart")
                pair = template+"-"+tag
                for j,suffix in enumerate(("a","b")):
                    k = 2*which+j
                    key = pair+"-"+suffix
                    props = dict(image_path=f"images/{key}.png",gap_kind="short",offset=offset,
                                 lower_tick=level,block=template+"-"+suffix)
                    cases.append({**original[k],**props,"case_id":key,"pair_id":pair,"values":nums,
                                  "operands":[nums[hi],nums[lo]],"expected":gap})
                    for pos,(role,value) in enumerate((("high",nums[hi]),("low",nums[lo]))):
                        probes.append({**questions[2*k+pos],**props,"case_id":key+"-"+role,
                                       "pair_id":pair+"-"+role,"expected":value})
    return cases,probes


def check_overlap(cases,folders):
    previous = [r for f in folders for r in read(f)]
    for field in ("values","image_sha256"):
        seen = {str(r[field]) for r in previous if field in r}
        check(not seen.intersection(str(r[field]) for r in cases),"duplicate "+field)


def metadata(folder):
    return dict(scope="Training-source diagnostic. Same questions, new numeric series.",
                design=sha(Path(__file__)), source=sha(P/"build_transfer_v6.py"),
                renderer=sha(P/"build_release_data.py"), catalog=sha(P/"build_difference_v3.py"),
                history={p.relative_to(P).as_posix():sha(p) for p in past()},
                files={f:sha(folder/f) for f in FILES})


def verify(folder):
    cases,probes = design()
    main = read(folder/"manifest.jsonl")
    hashes = {r["image_path"]:r["image_sha256"] for r in main}
    check(len(hashes)==len(set(hashes.values()))==48 and len(probes)==96,"image count")
    check(len({tuple(r["values"]) for r in main})==24,"series count")
    for r in cases+probes:
        r["image_sha256"] = hashes[r["image_path"]]
        if (folder/"images").exists():
            check(sha(folder/r["image_path"])==r["image_sha256"],"image mismatch")
    for name,rows in zip(FILES,(cases,probes,cases+probes),strict=True):
        check((folder/name).read_bytes()==lines(rows),"panel drift")
    check_overlap(cases,past())
    info = load(folder/"audit.json")
    check(all(info[k]==v for k,v in metadata(folder).items()),"input audit changed")
    return info


def generate(folder,font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    cases,probes = design()
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in cases:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]]==r["operand_labels"] and r["unit"]==src.unit
              and r["color"] in palette,"renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for r in cases+probes:
        r["image_sha256"] = sha(folder/r["image_path"])
    for name,rows in zip(FILES,(cases,probes,cases+probes),strict=True):
        (folder/name).write_bytes(lines(rows))
    info = dict(**metadata(folder),pillow=PIL.__version__,font=sha(font))
    (folder/"audit.json").write_bytes(encode(info))
    return verify(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(),"choose a new directory")
        check(generate(args.root/"data",args.font)==generate(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")["files"])
