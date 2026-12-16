"""Two new numeric realizations per training-source template. No model outputs used."""
import argparse
from pathlib import Path
from random import Random

from build_offset import encode
from build_transfer_v6 import (DAY, FILES, P, catalog, check, design as templates, history, lines,
                               rank_order, read, replay as replay_v6, sha)
from score_response_v4 import load

OLD = DAY/"transfer-v6/data"
SEED = 161207


def numeric(scene, shifted, rng, occupied, used_values):
    hi, lo = scene["indices"]
    step = scene["tick_step"]
    kind = scene["gap_kind"]
    for _ in range(10000):
        if kind == "short":
            gap = rng.randint(2, step-1)
        elif kind == "equal":
            gap = step
        else:
            gap = rng.randint(2, 4)*step
        lower = rng.randint(1, 7-gap//step)*step
        if shifted:
            lower += rng.randint(1, step-1)
        if lower + gap > step*8-4:
            continue
        values = rng.sample(range(5,step*8-3),5)
        values[hi],values[lo] = lower+gap,lower
        if min(b-a for a,b in zip(sorted(values),sorted(values)[1:])) < 2:
            continue
        tag = (scene["source_group"],rank_order(dict(values=values)))
        if tag not in occupied and tuple(values) not in used_values:
            occupied.add(tag)
            used_values.add(tuple(values))
            return values
    raise ValueError("no valid new series")


def design():
    check(sha(P/"build_transfer_v6.py")=="e52a533cd3ff8abae17a7e06831d0253882d0a1dcab46d9b8aeab3445a408d36",
          "template source")
    replay_v6(OLD)
    old = [r for f in history()+[OLD/"combined.jsonl"] for r in read(f)]
    used = {tuple(r["values"]) for r in old if "values" in r}
    sources = catalog()
    occupied = {(r["source_group"],rank_order(r)) for r in old
                if r.get("source_group") in sources and len(r.get("values",[]))==5}
    rng = Random(SEED)
    main, probes = templates()
    cases, extra = [], []
    for shifted in (False, True):
        variant = "off" if shifted else "on"
        for i,scene in enumerate(main[::2]):
            series = numeric(scene,shifted,rng,occupied,used)
            high,low = (series[j] for j in scene["indices"])
            pair = f"stop-v7-{variant}-{i+1:02d}"
            for j,suffix in enumerate(("a","b")):
                k = 2*i+j
                key = pair+"-"+suffix
                common = dict(image_path=f"images/{key}.png", lower_tick=variant)
                cases.append({**main[k],**common,"case_id":key,"pair_id":pair,"values":series,
                              "operands":[high,low],"expected":high-low})
                for idx,(role,value) in enumerate((("high",high),("low",low))):
                    extra.append({**probes[2*k+idx],**common,"case_id":key+"-"+role,
                                  "pair_id":pair+"-"+role,"expected":value})
    images = {r["image_sha256"] for r in old if "image_sha256" in r}
    return cases, extra, images


def metadata(folder):
    return dict(scope="Matched training-source diagnostic. Reuses text and positions, never release evidence.",
                seed=SEED, templates=sha(OLD/"combined.jsonl"), design=sha(Path(__file__)),
                renderer=sha(P/"build_release_data.py"), catalog=sha(P/"build_difference_v3.py"),
                files={f:sha(folder/f) for f in FILES})


def verify(folder):
    cases,probes,old = design()
    main = read(folder/FILES[0])
    hashes = {r["image_path"]:r["image_sha256"] for r in main}
    check(len(set(hashes.values()))==len(hashes)==48 and not old.intersection(hashes.values()), "duplicate image")
    for r in cases+probes:
        r["image_sha256"] = hashes[r["image_path"]]
        if (folder/"images").exists():
            check(sha(folder/r["image_path"])==r["image_sha256"], "wrong image")
    for name,rows in zip(FILES,(cases,probes,cases+probes),strict=True):
        check((folder/name).read_bytes()==lines(rows), "unexpected cases or order")
    info = load(folder/"audit.json")
    check(all(info[k]==v for k,v in metadata(folder).items()), "modified panel")
    return info


def generate(folder,font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    cases,probes,_ = design()
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in cases:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]]==r["operand_labels"] and r["unit"]==src.unit
              and r["color"] in palette, "renderer mismatch")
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
        check(not args.root.exists(),"use a new directory")
        check(generate(args.root/"data",args.font)==generate(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")["files"])
