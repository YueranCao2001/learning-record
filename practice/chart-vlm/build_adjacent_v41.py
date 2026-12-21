"""Rebuild a disjoint diagnostic of two nearby chart points on the original eight intervals."""
import argparse
import re
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random

from history_v41 import inventory
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

PLAN = P / "adjacent-plan-v41.json"
STEPS = (10, 20, 30)
REGIMES = ((1, 2), (2, 1), (2, 5), (7, 1))
COLORS = ("#184F79", "#913D26")
PLOT = (96, 120, 704, 392)
SIZE = (752, 480)
STATIONS = (
    "晴屿 北辰 柳岸 寒溪 晓松", "石塘 银杏 棋盘 云谷 渔村",
    "青岭 曲水 海棠 晴川 岩桥", "飞鹤 桐影 桃源 锦池 绿萝",
    "月湖 山亭 柳溪 凌波 黄鹂", "朱雀 新亭 芳池 松岚 紫荆",
    "古渡 沙港 竹林 梅溪 枫湾", "松泉 春潮 南屏 飞泉 叠翠",
    "梅苑 陶巷 渔火 云屏 雨花", "鱼池 双江 庭竹 芳溪 雅园",
    "杏洲 兰浦 秋枫 双泉 白石", "荷桥 长廊 栖霞 青屏 榆林",
    "新洲 凌云 秋浦 丝竹 紫藤", "新溪 鹤岗 迎春 川桥 芦洲",
    "观澜 林海 渔歌 石燕 兰田", "青池 虎溪 莲洲 百草 龙泉",
    "初阳 木槿 双鹭 文峰 潮港", "湖滨 渔塘 鸣泉 望潮 彩云",
    "兰溪 雁南 西岭 荷田 芙蓉", "丹枫 锦江 梧桐 长松 白鹭",
    "红枫 绿汀 惠风 朝晖 珠溪", "灵峰 柳洲 柏林 杨柳 月浦",
    "清竹 港湾 荷塘 新田 山海", "灯影 青莲 长岭 映月 东泉",
)


def triples(lo,gap,delta):
    hi=lo+gap
    return {(hi,lo),(hi+delta,lo),(hi,lo-delta)}

def candidates(step,gap,delta,blocked):
    return [a for a in range(step//2+delta,8*step-step//2-gap-delta+1) if not triples(a,gap,delta)&blocked]

def solve(steps,regimes,visible,targets):
    available={}
    for step in steps:
        for gap,delta in regimes:
            pool=candidates(step,gap,delta,visible if step==30 else targets)
            if len(pool)<2:
                return
            key=lambda n: (len(visible&triples(n,gap,delta)),abs(n+gap/2-4*step),n)
            available[step,gap,delta]=sorted(pool,key=key)
    order=sorted(available,key=lambda k:len(available[k]))
    def find(i,seen):
        if i==len(order):
            return {}
        k=order[i]
        step,gap,delta=k
        for a,b in combinations(available[k],2):
            x,y=triples(a,gap,delta),triples(b,gap,delta)
            if x&y or (x|y)&seen:
                continue
            rest=find(i+1,seen|x|y)
            if rest is not None:
                rest[k]=(a,b)
                return rest
    return find(0,set())


def y_at(value, step):
    return PLOT[3] - round(value * ((PLOT[3]-PLOT[1]) / (8*step)))


def inverse(step):
    positions = {y_at(v, step): v for v in range(8*step+1)}
    check(len(positions) == 8*step+1, "axis cannot be inverted")
    return positions


def new_labels(historical):
    labels = [[word+"站" for word in group.split()] for group in STATIONS]
    unique = {label for group in labels for label in group}
    check(len(unique) == 120 and not unique & historical, "reused label")
    return labels


def scene_spec(i, step, slot, hi, lo, delta, reserved, rng, labels):
    # Put the targets next to each other, both in category order and rank.
    # No distractor crosses either moving point or duplicates a registered target pair.
    top = 8*step
    choices = [v for v in range(step//2, top-step//2+1)
               if v < lo-delta-2 or v > hi+delta+2]
    rng.shuffle(choices)
    def valid(nums):
        keep = (lo-delta, lo, hi, hi+delta)
        return (min(abs(a-b) for a,b in combinations(nums, 2)) >= 3 and
                not any((max(a,b),min(a,b)) in reserved for a in nums for b in (*nums, *keep) if a != b))
    others = list(next(triple for triple in combinations(choices, 3) if valid(triple)))
    pos = (slot // 2 + (i % 2)) % 4
    high, low = (pos, pos+1) if (slot//2 + slot%2) % 2 else (pos+1, pos)
    kind = "line" if slot % 2 else "bar"
    result = []
    for variant, h, l in (("anchor", hi, lo), ("high", hi+delta, lo), ("low", hi, lo-delta)):
        values = others.copy()
        values[pos:pos] = [h, l] if high == pos else [l, h]
        key = f"adjacent-v41-{i:02d}-{variant}"
        common = dict(scene=i, variant=variant, delta=delta, split="diagnostic",
                      source_group=f"route-{i:02d}", labels=labels, title="沿线各站上车人数",
                      unit="人", answer_type="integer", value_labels=False, top_tick=top,
                      tick_step=step, chart_type=kind, template_family=f"v41-{step}-axis",
                      color=COLORS[(slot//2 + slot%2 + slot//4) % 2], values=values,
                      pair_id=f"adjacent-v41-{i:02d}", pair_kind="value_change",
                      image_id=key, image_path=f"images/{key}.png")
        for role, index in (("high", high), ("low", low)):
            label = labels[index]
            result.append(dict(common, case_id=key+"-"+role, role=role, task="read",
                               read_label=label, point=index, expected=values[index],
                               question=f"读图回答，{label}有多少人上车？"))
        a, b = labels[high], labels[low]
        result.append(dict(common, case_id=key+"-diff", role="diff", task="difference",
                           operands=[h,l], operand_labels=[a,b], indices=[high,low], expected=h-l,
                           question=f"读图计算，{a}比{b}多多少人上车？"))
    return result


def design(visible, targets, labels, series, seed):
    names = new_labels(labels)
    plan = solve(STEPS, REGIMES, visible, targets)
    check(plan is not None, "no complete matched panel")
    reserved = {pair for (_,gap,delta), lows in plan.items() for low in lows
                for pair in triples(low,gap,delta)}
    check(len(reserved) == 72 and not reserved & targets, "target overlap")
    rng = Random(seed)
    data = []
    for step in STEPS:
        for j,(gap,delta) in enumerate(REGIMES):
            for idx,lo in enumerate(plan[step,gap,delta]):
                i = len(data)//9+1
                data.extend(scene_spec(i,step,2*j+idx,lo+gap,lo,delta,reserved,rng,names[i-1]))
    sequences = {tuple(q["values"]) for q in data}
    check(len(sequences)==72 and not sequences & series, "series reuse")
    return data


def audit(data, visible, targets):
    details = {}
    for step in STEPS:
        back = inverse(step)
        chosen = [q for q in data if q["role"] == "diff" and q["tick_step"] == step]
        pairs = {tuple(q["operands"]) for q in chosen}
        check(len(pairs) == len(chosen) == 24 and not pairs & targets, "pair reuse")
        check(step != 30 or not pairs & visible, "strict overlap")
        widths = []
        for q in chosen:
            high,low = q["operands"]
            v = q["values"]
            i,j = q["indices"]
            check(len(set(v))==5 and v[i]==high and v[j]==low and abs(i-j)==1 and
                  not any(low < value < high for value in v), "non-adjacent points")
            check(all(back[y_at(k,step)] == k for k in v), "non-invertible point")
            widths.append(y_at(low,step)-y_at(high,step))
        details[str(step)] = dict(n=len(pairs), min_pixels=min(widths), max_pixels=max(widths),
                                  earlier_visible=sorted(pairs & visible),
                                  earlier_targets=sorted(pairs & targets),
                                  capacity=[dict(gap=g,delta=d,protected=len(candidates(step,g,d,targets)),
                                                 strict=len(candidates(step,g,d,visible)))
                                            for g,d in REGIMES])
    return details


def materialize(folder, data, font):
    from build_release_data import Layout, Source, render
    from build_difference_v3 import GEOMETRY
    import PIL
    expected = load(PLAN)["render"]
    check({"font":sha(font),"pillow":PIL.__version__} == expected, "render environment mismatch")
    check(GEOMETRY["train"] == (SIZE,PLOT,"#F9FBFF",COLORS), "original layout drift")
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in data[::3]:
        step = q["tick_step"]
        source = Source(q["source_group"],q["title"],q["unit"],tuple(q["labels"]))
        layout = Layout(q["template_family"],SIZE,PLOT,step,step*8,False,step == 20,"#F9FBFF")
        render(folder/q["image_path"],q["chart_type"],source,layout,q["values"],q["color"],font)


def build(root, font=None):
    plan = load(PLAN)
    check(plan["steps"] == list(STEPS) and plan["regimes"] == list(map(list,REGIMES)), "plan mismatch")
    for name, digest in plan["inputs"].items():
        check(sha(P/name) == digest, "dependency drift: "+name)
    visible,targets,labels,series,images,history = inventory()
    data = design(visible,targets,labels,series,plan["seed"])
    metrics = audit(data,visible,targets)
    folder = root/"data"
    if font is not None:
        check(not folder.exists(), "output already exists")
        materialize(folder,data,font)
        materialize(root/"rebuild",data,font)
        hashes = {q["image_path"]:sha(folder/q["image_path"]) for q in data[::3]}
        check(all(sha(root/"rebuild"/k)==v for k,v in hashes.items()), "rebuild mismatch")
    else:
        hashes = {q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in hashes.items()), "changed image")
    check(len(hashes)==len(set(hashes.values()))==72 and not images & set(hashes.values())
          and all(re.fullmatch("[a-f0-9]{64}",v) for v in hashes.values()), "image coverage")
    payload = lines([dict(q,image_sha256=hashes[q["image_path"]]) for q in data])
    report = dict(scope=plan["scope"], plan=sha(PLAN), manifest=sha256(payload).hexdigest(),
                  scenes=24, images=72, questions=len(data), new_labels=120, image_overlap=0,
                  series_overlap=0, label_value_overlap=0, steps=metrics, history=history)
    archive(folder, {"manifest.jsonl":payload,"audit.json":encode(report)}, font is None)
    print(report["manifest"],{k:len(v["earlier_visible"]) for k,v in metrics.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--font",type=Path)
    action.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    build(args.root,args.font)
