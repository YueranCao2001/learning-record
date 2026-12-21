"""v66 training charts: change tick density, then move both operands by the same amount.

Each view has two reads and a direct difference. The original v65 history is
replayed before rendering. A pinned projection suffices for image-free replay.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

import transfer_sprint_v52 as grid
from transfer_sprint_v52 import DAY, XS, archive, check, cooccurrences, encode, lines, load, read, sha

SEED = 661221
DENSE, COARSE = 32,16
PLOT, SIZE = grid.plot(DENSE),grid.canvas(DENSE)
VIEWS = ("coarse","dense","shift")
STRATA = (("bar",10),("bar",20),("line",10),("line",20))
MARKED = {1,8,10,15,17,24,26,31}
COLORS = ("#184F79","#913D26")
# Across all 32 scenes, each of the 27 distinct gaps occurs at most twice.
GAPS = {10:(10,17,12,19,15,11,20,14,13,18,16,12,17,15,11,19),
        20:(30,39,24,32,27,40,23,34,21,31,26,37,29,36,33,28)}
NAMES = "新澜 泉屿 岚川 泊松 嘉岑 南稷 桐堤 雪埠 芳涧 晨栩 星岭 栎桥 韵林 宁芷 晴越 东棠 江篱 芦渡 云桥 竹峪".split()
SOURCES = (("站","沿途各站乘车人数","人"),("馆","各馆图书借出量","本"),
           ("铺","各铺月饼销量","盒"),("仓","各仓配件出货量","件"),
           ("店","沿街各店画册销量","本"),("场","各场门票售出量","张"),
           ("苑","沿线各苑快递签收量","件"),("区","各区问卷回收量","份"))
HISTORY_SHA = "1d34b5ff702f8f98f5308b8a3816c899b6f65bca37c6c1c9a0b99f3c4e04802e"
VISIBLE_SHA = "4bd8a3471f43cff24640d0b0d83885d486e04e2d9b41c9b2f92c74a099c196a2"
PROJECTION_SHA = "0e149d6d87f99e4eba09822545a1de14970d038866a69cd7fa857d82631ee6c7"
GRID_SHA = "66f05ef7eb76eb92bd48182ab24b39333e332f321022487a2e5714547685d55e"


def domain(step):
    low,high = {10:(240,313),20:(480,620)}[step]
    return sorted(v for v in grid.unique(step,DENSE) if low<=v<=high)


def validate_projection(pairs):
    check(len(pairs)==827 and sha256(encode(sorted(pairs))).hexdigest()==PROJECTION_SHA,
          "v65 co-occurrence projection changed")
    return pairs


def inventory():
    """Project all previously visible pairs, including distractors, onto the two training domains."""
    import transfer_shift_v66 as gate
    check(gate.HISTORY_SHA==HISTORY_SHA,"changed v65 history")
    state,_,_ = gate.previous_panels(*gate.history_lock())
    visible,series,images,labels,_,_ = state
    check(tuple(map(len,state[:4]))==(17533,4315,6234,2473)
          and sha256(encode(sorted(visible))).hexdigest()==VISIBLE_SHA,"incomplete v65 inventory")
    pools = [set(domain(k)) for k in (10,20)]
    blocked = {(a,b) for a,b in visible if any(a in pool and b in pool for pool in pools)}
    return validate_projection(blocked),series,images,labels


def targets(blocked,rng):
    used = set()
    for i in range(32):
        kind,step = STRATA[i%4]
        gap = GAPS[step][i//2]
        values = domain(step)
        pairs = [(v,v-gap) for v in values if v-gap in values and (v,v-gap) not in blocked and (v,v-gap) not in used]
        shifts = [(a,b) for a,b in combinations(pairs,2) if len(set(a+b))==4 and b[0]-a[0]>=5]
        check(shifts,"insufficient unseen translated pairs")
        # Prefer moderate moves. Alternate the direction within each chart/tick stratum.
        a,b = rng.choice([s for s in shifts if s[1][0]-s[0][0]<=2*step] or shifts)
        if (i//4+i%4)%2:
            a,b = b,a
        used.update((a,b))
        yield i+1,kind,step,a,b


def sample(blocked):
    rng = Random(SEED)
    specs = list(targets(blocked,rng))
    protected = {pair for *_,a,b in specs for pair in (a,b)}
    seen = set()
    for scene,kind,step,a,b in specs:
        slots = list(range(5))
        rng.shuffle(slots)
        h,l = slots[:2]
        pool = [v for v in domain(step) if v<=30*step and min(abs(v-n) for n in a+b)>=3]
        for _ in range(3000):
            fillers = rng.sample(pool,3)
            if min(abs(x-y) for x,y in combinations(fillers,2))<3:
                continue
            before = [0]*5
            for k,v in zip(slots,(*a,*fillers),strict=True):
                before[k] = v
            after = before.copy()
            after[h],after[l] = b
            pairs = set(combinations(sorted(before,reverse=True),2)) | set(combinations(sorted(after,reverse=True),2))
            if not pairs & seen and pairs & protected=={a,b}:
                seen.update(pairs)
                yield scene,kind,step,before,after,h,l
                break
        else:
            raise ValueError(f"no disjoint distractors at scene {scene}")


def design(blocked):
    rows = []
    for scene,kind,step,before,after,h,l in sample(blocked):
        suffix,title,unit = SOURCES[(scene-1)%8]
        start = (scene-1)//8*5
        labels = [name+suffix for name in NAMES[start:start+5]]
        pair = f"shift-v66-{scene:02d}"
        for view in VIEWS:
            image = pair+"-"+view
            values = after if view=="shift" else before
            tick = step*2 if view=="coarse" else step
            common = dict(split="train",scene=scene,source_group=pair,view=view,pair_id=pair,
                          chart_type=kind,pair_kind="density_and_translation",title=title,labels=labels,
                          template_family=f"shift-v66-{tick}-{view}",color=COLORS[((scene-1)//4+scene)%2],
                          unit=unit,top_tick=DENSE*step,tick_step=tick,intervals=DENSE*step//tick,
                          value_labels=scene in MARKED,values=values,indices=[h,l],answer_type="integer",
                          image_id=image,image_path=f"images/{image}.png")
            for role,j in (("high",h),("low",l)):
                rows.append(dict(common,case_id=image+"-"+role,role=role,task="read",point=j,
                                 read_label=labels[j],expected=values[j],
                                 question=f"读图回答，{labels[j]}有多少{unit}？"))
            rows.append(dict(common,case_id=image+"-diff",role="diff",task="difference",
                             expected=values[h]-values[l],operands=[values[h],values[l]],
                             operand_labels=[labels[h],labels[l]],
                             question=f"读图计算，{labels[h]}比{labels[l]}多多少{unit}？"))
    return rows


def ordinate(q,value):
    return grid.y_at(value,q["top_tick"],DENSE)


def validate(rows,blocked):
    charts = rows[::3]
    pairs = {tuple(q["operands"]) for q in rows[2::3]}
    gaps = Counter(q["expected"] for q in rows[5::9])
    check(len(rows)==len({q["case_id"] for q in rows})==288 and len(charts)==96
          and len({q["image_path"] for q in charts})==96
          and len({name for q in charts for name in q["labels"]})==160
          and all(not re.search(r"\d",q["question"]) for q in rows),"incomplete chart questions")
    check(len(pairs)==64 and not pairs & blocked and len(cooccurrences(rows))==544
          and len({tuple(sorted(q["values"])) for q in charts})==64,"target or series reuse")
    check(len(gaps)==27 and max(gaps.values())==2,"gap concentration")
    for i in range(32):
        a,b,c = charts[i*3:i*3+3]
        check([q["view"] for q in (a,b,c)]==list(VIEWS) and a["values"]==b["values"]
              and a["tick_step"]==2*b["tick_step"]==2*c["tick_step"]
              and (b["chart_type"],b["tick_step"])==STRATA[i%4],"invalid density pair")
        h,l = b["indices"]
        delta = [v-u for u,v in zip(b["values"],c["values"],strict=True)]
        check(delta[h]==delta[l]!=0 and delta.count(0)==3 and
              all(set(q["values"])<=set(domain(b["tick_step"])) for q in (a,b,c)),
              "invalid translation or ambiguous integer position")
    return gaps


def render(folder,rows,font):
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import TEXT,get_font
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    check(size==grid.SIZE and set(COLORS)==set(palette) and
          load(DAY/"recall-v51/transfer/data/audit.json")["environment"]==dict(pillow=PIL.__version__,font=sha(font)),
          "renderer drift")
    faces = {k:get_font(font,k) for k in (17,20,21,32)}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    left,top,right,bottom = PLOT
    for q in rows[::3]:
        image = Image.new("RGB",SIZE,bg)
        draw = ImageDraw.Draw(image)
        boxes = []
        def text(x,y,s,n,anchor,stroke=0):
            kwargs = dict(font=faces[n],anchor=anchor,stroke_width=stroke)
            box = draw.textbbox((x,y),s,**kwargs)
            check(0<=box[0]<box[2]<=SIZE[0] and 0<=box[1]<box[3]<=SIZE[1]
                  and (stroke or grid.gap(box,[95,top-7,706,bottom+8])>0)
                  and all(grid.gap(box,prior)>0 for prior in boxes),"overlapping labels")
            boxes.append(box)
            draw.text((x,y),s,fill=TEXT,stroke_fill=bg,**kwargs)
        tx,ty,uy = grid.header(q["top_tick"]//DENSE,DENSE)
        text(tx,ty,q["title"],32,"lm" if q["top_tick"]==640 else "mm")
        text(left,uy,"单位："+q["unit"],20,"lm")
        for tick in range(0,q["top_tick"]+1,q["tick_step"]):
            y = ordinate(q,tick)
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            text(left-12,y,str(tick),17,"rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,name in zip(XS,q["labels"],strict=True):
            text(x,bottom+23,name,21,"mm")
        points = [(x,ordinate(q,v)) for x,v in zip(XS,q["values"],strict=True)]
        if q["chart_type"]=="bar":
            for x,y in points:
                draw.rectangle((x-32,y,x+32,bottom-1),fill=q["color"])
        else:
            draw.line(points,fill=q["color"],width=5)
            for x,y in points:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=q["color"],outline=bg,width=1)
        if q["value_labels"]:
            for (x,y),v in zip(points,q["values"],strict=True):
                text(x,y-19,str(v),17,"mm",2)
        image.save(folder/q["image_path"],format="PNG")


def check_pixels(folder,rows):
    """Measure bar tops, marker centers, tick positions and the unchanged data layer."""
    from PIL import Image,ImageColor,ImageChops
    for q in rows[::3]:
        ink = ImageColor.getrgb(q["color"])
        with Image.open(folder/q["image_path"]) as image:
            check(image.mode=="RGB" and image.size==SIZE,"canvas drift")
            pixels = image.load()
            for x,v in zip(XS,q["values"],strict=True):
                y = ordinate(q,v)
                col = [j for j in range(SIZE[1]) if pixels[x,j]==ink]
                expected = range(y,PLOT[3]) if q["chart_type"]=="bar" else range(y-6,y+7)
                check(col==list(expected),"bar or marker geometry drift")
            ticks = [j for j in range(SIZE[1]) if pixels[104,j]==(195,204,209)]
            check(ticks==[ordinate(q,k) for k in range(q["top_tick"],0,-q["tick_step"])],"grid drift")
            r,g,b = ImageChops.difference(image,Image.new("RGB",SIZE,ink)).split()
            mask = ImageChops.lighter(ImageChops.lighter(r,g),b).point(lambda v: int(v==0))
            if q["view"]=="coarse":
                coarse = mask.tobytes()
            elif q["view"]=="dense":
                check(mask.tobytes()==coarse,"density changed the data layer")


def build(root,font=None,images=False):
    check(root.name=="shift-v66" and sha(Path(grid.__file__))==GRID_SHA,"wrong root or grid source")
    folder = root/"data"
    if font is not None:
        check(not folder.exists(),"choose an empty data directory")
        blocked,series,old_images,names = inventory()
    else:
        # Only pairs with both values in a valid band can occur in these charts.
        # The projection is pinned in source so replay does not need to rerun v1-v65.
        prior = load(folder/"audit.json")
        blocked = validate_projection({tuple(map(int,s.split(","))) for s in prior["excluded_pairs"]})
    charts = design(blocked)
    gaps = validate(charts,blocked)
    if font is not None:
        check(not names.intersection(x for q in charts for x in q["labels"])
              and not {tuple(sorted(q["values"])) for q in charts}&{tuple(sorted(v)) for v in series},
              "prior category or series reused")
        render(folder,charts,font)
        hashes = {q["image_path"]:sha(folder/q["image_path"]) for q in charts[::3]}
        check(not old_images.intersection(hashes.values()),"training image previously seen")
    else:
        hashes = {q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
    check(len(hashes)==len(set(hashes.values()))==96 and
          all(re.fullmatch("[0-9a-f]{64}",v) for v in hashes.values()),"image drift")
    rows = [dict(q,image_sha256=hashes[q["image_path"]]) for q in charts]
    if images or (folder/"images").exists():
        check(all(sha(folder/q["image_path"])==q["image_sha256"] for q in rows[::3]),"training image drift")
    if images or font is not None:
        check_pixels(folder,rows)
    payload = lines(rows)
    audit = dict(scope="Training only. Two densities and an equal translation of both operands.",
                 program=sha(Path(__file__)),seed=SEED,manifest=sha256(payload).hexdigest(),
                 history=HISTORY_SHA,visible_pairs=17533,visible_digest=VISIBLE_SHA,
                 excluded_pairs=[f"{a},{b}" for a,b in sorted(blocked)],projection_sha256=PROJECTION_SHA,
                 scenes=32,images=96,questions=288,marked_scenes=8,plain_scenes=24,
                 canvas=list(SIZE),plot=list(PLOT),tick_pixels=dict(coarse=28,dense=14,shift=14),
                 gaps={str(k):v for k,v in sorted(gaps.items())},distinct_gaps=len(gaps),
                 numeric_targets=64,known_target_overlap=0,incidental_overlap=len(cooccurrences(rows)&blocked),
                 visible_training_pairs=len(cooccurrences(rows)),unique_inverse_points=320,verified_pixels=480,
                 series_overlap=0,image_overlap=0,labels=160)
    archive(folder,{"manifest.jsonl":payload,"audit.json":encode(audit)},font is None)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    parser.add_argument("--images",action="store_true",help="Recheck encoded pixels with Pillow")
    args=parser.parse_args()
    print("Training questions",len(build(args.root,args.font,args.images)))

