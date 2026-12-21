"""Training charts with a fixed maximum, a translated pair and two palettes."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

from build_adjacent_v41 import SIZE, PLOT, COLORS, PLAN
from build_dense_v44 import DAY, HISTORY
from build_evidence_v42 import inputs
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

SEED = 491221
RECENT = (*HISTORY, "dense-v44/data/manifest.jsonl", "scale-v46/data/manifest.jsonl",
          "contrast-v48/transfer/data/combined.jsonl")
GAPS = {10: (2, 5, 7, 11, 12, 14, 15, 17, 19, 21, 25, 30, 35, 40, 45, 50),
        20: (3, 6, 10, 12, 15, 20, 24, 25, 30, 35, 40, 45, 50, 60, 70, 90)}
SOURCES = (
    ("各类茶具出货量", "个", "闻香杯 品茗杯 公道杯 玻璃壶 紫砂壶"),
    ("各款点心礼盒销量", "盒", "莲花酥 桂圆糕 奶黄酥 榛果糖 花生糕"),
    ("各主题画展入场人数", "人", "松风展 云舟展 秋叶展 岩彩展 竹语展"),
    ("各类家具入库量", "件", "边角柜 长条凳 双人椅 折叠桌 小书架"),
    ("各站上车人数", "人", "春帆站 茶岛站 潮音站 杉田站 白沙站"),
    ("沿途各馆图书归还量", "本", "风荷馆 飞鱼馆 田野馆 百果馆 海贝馆"),
    ("沿线各店出售的花茶", "盒", "云朵店 飞泉店 浅湾店 红棉店 橡树店"),
    ("各批次印制的海报", "张", "春晓批 云锦批 长夏批 秋晴批 暮冬批"),
)


def prior():
    visible, blocked, labels, series, images, history, _ = inputs()
    for name in RECENT:
        for q in read(DAY/name):
            pairs = set(combinations(sorted(q["values"], reverse=True), 2))
            visible.update(pairs)
            blocked.update(pairs)
            labels.update(q["labels"])
            images.add(q["image_sha256"])
            series.add(tuple(q["values"]))
    names = [s for _, _, group in SOURCES for s in group.split()]
    check(len(set(names)) == len(names) == 40 and not set(names) & labels,
          f"source label reused {set(names) & labels}")
    return visible, blocked, series, images, history


def allocate(blocked, rng):
    used, plan = set(), []
    for step, gaps in GAPS.items():
        for n, kind in enumerate(("bar", "line")):
            for i, gap in enumerate(gaps):
                excluded = blocked | used
                lows = [v for v in range(step//2, step*8-step//2-gap+1)
                        if (v+gap, v) not in excluded]
                shifts = [(a,b) for a,b in combinations(lows, 2) if b-a >= 2]
                check(shifts, f"no fresh pair for step {step}, gap {gap} and {kind}")
                rng.shuffle(shifts)
                # Prefer easy-to-locate points while varying the translation.
                first, second = min(shifts, key=lambda p: (
                    sum(v % 5 != 0 for v in p),
                    abs(p[1]-p[0] - step*(1+i%3)/2)))
                if (n+i)%2:
                    first, second = second, first
                used.update(((first+gap,first), (second+gap,second)))
                plan.append((step, kind, (i+2*n+step//10)%4 == 0, gap, first, second))
    check(len(used) == 128 and not used & blocked, "operand leak")
    rng.shuffle(plan)
    return plan, used


def design(blocked, series):
    rng = Random(SEED)
    plan, targets = allocate(blocked, rng)
    used, seen, rows = set(), set(), []
    for scene, (step, kind, marked, gap, lo, other) in enumerate(plan, 1):
        options = list(range(4)) if kind == "bar" else list(range(4, 8))
        a, b = (lo+gap, lo), (other+gap, other)
        pool = [v for v in range(step//2, 8*step-step//2+1)
                if min(abs(v-j) for j in (*a,*b)) >= 3]
        for _ in range(10000):
            src = rng.choice(options)
            title, unit, names = SOURCES[src]
            labels = names.split()
            context = rng.sample(pool, 3)
            if min(abs(v-w) for v,w in combinations(context,2)) < 3:
                continue
            order = rng.sample(range(5), 5)
            i, k = order.index(0), order.index(1)
            views = [[(*pair, *context)[j] for j in order] for pair in (a,b)]
            if views[0].index(max(views[0])) != views[1].index(max(views[1])):
                continue
            points = {pt for vs in views for pt in zip(labels, vs)}
            if points & used or any(tuple(vs) in series or tuple(vs) in seen for vs in views):
                continue
            if any(set(combinations(sorted(vs,reverse=True), 2)) & targets != {pair}
                   for vs,pair in zip(views,(a,b))):
                continue
            break
        else:
            raise ValueError(f"could not allocate scene {scene}")
        used.update(points)
        seen.update(map(tuple, views))
        for role, values in zip(("original", "shifted"), views):
            pair = f"pairs-v49-{scene:02d}-{role}"
            for view, color in zip(("a","b"), COLORS):
                image = pair+"-"+view
                family = f"v3-train-{step}-{'labels' if marked else 'axis'}"
                common = dict(split="train", scene=scene, role=role, view=view, color=color,
                              chart_type=kind, source_group=f"pairs-source-{src}", title=title,
                              template_family=family, tick_step=step, top_tick=8*step,
                              value_labels=marked, pair_id=pair, pair_kind="palette_change",
                              image_id=image, image_path=f"images/{image}.png", labels=labels,
                              values=values, unit=unit, answer_type="integer", indices=[i,k])
                rows.append(dict(common, case_id=image+"-diff", task="difference", expected=gap,
                                 operands=[values[i],values[k]], operand_labels=[labels[i], labels[k]],
                                 question=f"读图计算，{labels[i]}比{labels[k]}多多少{unit}？"))
                for side, j in (("high",i), ("low",k)):
                    rows.append(dict(common, case_id=image+"-"+side, point=j, task="read",
                                     expected=values[j], read_label=labels[j],
                                     question=f"读图回答，{labels[j]}有多少{unit}？"))
                rows.append(dict(common, case_id=image+"-highest", task="highest", unit=None,
                                 answer_type="label", expected=labels[values.index(max(values))],
                                 question="写出图里数量最多的那一项的名称。"))
    check(len(used) == 448 and len(seen) == 128, "point or series overlap")
    return rows


def draw(folder, data, font):
    import PIL
    from build_release_data import Layout, Source, render
    check(load(PLAN)["render"] == dict(font=sha(font), pillow=PIL.__version__), "renderer drift")
    (folder/"images").mkdir(parents=True, exist_ok=False)
    for q in data[::4]:
        source = Source(q["source_group"], q["title"], q["unit"], tuple(q["labels"]))
        layout = Layout(q["template_family"], SIZE, PLOT, q["tick_step"], q["top_tick"],
                        q["value_labels"], q["tick_step"] == 20, "#F9FBFF")
        render(folder/q["image_path"], q["chart_type"], source, layout, q["values"], q["color"], font)


def build(root, font=None, images=False):
    visible, blocked, series, old_images, history = prior()
    data = design(blocked, series)
    folder = root/"data"
    if font:
        check(not folder.exists(), "refuse to replace data")
        draw(folder, data, font)
        digests = {q["image_path"]: sha(folder/q["image_path"]) for q in data[::4]}
    else:
        digests = {q["image_path"]: q["image_sha256"] for q in read(folder/"manifest.jsonl")}
        if images or (folder/"images").exists():
            check(all(sha(folder/q["image_path"]) == digests[q["image_path"]] for q in data[::4]),
                  "training image drift")
    hashes = set(digests.values())
    check(len(digests) == len(hashes) == 256 and not hashes & old_images
          and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes), "image drift")
    rows = [dict(q, image_sha256=digests[q["image_path"]]) for q in data]
    payload = lines(rows)
    pairs = {tuple(q["operands"]) for q in rows[::4]}
    audit = dict(seed=SEED, scope="training only", program=sha(Path(__file__)),
                 manifest=sha256(payload).hexdigest(), history=history,
                 previous={k:sha(DAY/k) for k in RECENT}, images=256, questions=1024,
                 scenes=64, axis_scenes=48, marked_scenes=16, new_labels=40, new_label_values=448,
                 unique_operands=len(pairs), prior_target_overlap=len(pairs & blocked),
                 prior_visible_overlap=len(pairs & visible), series_overlap=0, image_overlap=0)
    archive(folder, {"manifest.jsonl":payload, "audit.json":encode(audit)}, font is None)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font", type=Path)
    mode.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    print("Questions", len(build(args.root, args.font)))
