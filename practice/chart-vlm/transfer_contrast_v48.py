"""Transfer, exact replay and historical vetoes for the frozen v48 visual contrast adapter.

Keep all 16 source strata and all 192 v40 questions, replacing the category
names and data. Every queried numeric pair is absent even as a distractor
pair in any earlier chart. Passing this panel never authorizes publication.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import history_v41
import transfer_gap_v43 as v43
import transfer_vision_v40 as v40
from transfer_vision_v40 import (
    MANIFEST, P, SCENES, SEED, archive, authorize, check, choose,
    cooccurrences, encode, lines, load, options, rank_order, read,
    regression, relation, reload_check, render_panel, run_panel, sha, tick_audit,
    unique,
)

ARM = "contrast"
PLAN = P/"contrast-plan-v48.json"
DAY = P/"results/2026-12-21"
V40 = P/"results/2026-12-18/vision-v40"
V41 = DAY/"adjacent-v41"
V42 = DAY/"evidence-v42"
V43 = DAY/"gap-v43"
V44 = DAY/"dense-v44"
V45 = DAY/"project-v45"
V46 = DAY/"scale-v46"
V47 = DAY/"anchor-v47"
ANCHOR_PLAN = P/"anchor-plan-v47.json"
ANCHOR_STOPS = {"s048":48,"s024":24,"s008":8}
STOPS = {"s064":64,"s016":16}
TEMPLATES = V40/"transfer/data"/MANIFEST
INTERVALS = (23,)
PINS = {
    **v43.PINS,
    P/"transfer_gap_v43.py": "24af13024292dc197c9b276942fc0f654e9609dd1bf38cf6fb901a279d282b55",
    P/"score_gap_v43.py": "9ad45003f48c05d41cb162b22140e19be353c523afd3fa0dacee42a38df1969c",
    P/"gap-plan-v43.json": "ab2b2e19c66303deb91c71f4ffb6c8bef2bc3e2adb57c044ea8b8e8151de8912",
    V43/"data/manifest.jsonl": "0a8fd3fa33ad95548ffe669d0f92f98580aa5c1d70c4559df41af81851b635be",
    V43/"data/audit.json": "a09e98f1384fcd27a8a03d95659225fec7e931225921c10d15a777564fc14dd8",
    V43/"transfer/data/combined.jsonl": "b362f935e0404a303f260b6b9a594e734c347ce34f194d530500225cfe8a25cb",
    V43/"transfer/data/audit.json": "65886ac5c8a882f6c0fc7ab6b80de10488bab02426b956d60aba25ebfc205913",
    V43/"scores/dev.json": "4cc7980a4eb54121cc6749bf4fc8d6c5359dd46ddde4bfdc8a49ddc66ecb85c0",
    V43/"scores/checkpoints.json": "623ec6ce37ca393b8d00095ac801f490a0458bdf70ebece7b729198251784403",
    V43/"scores/transfer.json": "8f9e3061703fa43e16f0f9ef78b942106112f2e683245e0e24d816a4103d9571",
    V43/"scores/triad.json": "47b56673e8cc1c3d8745843f8cfd8d646f0cce51bc7a5ff5a61115a23b5a15c2",
    V43/"train/s128/train-receipt.json": "98733f26c1e6dba95f1b26562fe3f895d554a6f23bae2a86c4223740140ce1cc",
    V43/"train/s064/train-receipt.json": "cbafc2dadb0d42577d3a49b8e1bfc3cec2a63e02f1bd29568e4f69cef3ae838b",
    V43/"train/s016/train-receipt.json": "64a71e8c6d4380c966cfda014cc3225facf0357b6d000f00bc3193960be8eb75",
    V43/"train/s256/train-receipt.json": "cc979a57a43004d41ffeca990016c82dea73af87cb97846ae974b0c13d9a3e14",
    P/"build_dense_v44.py": "cd9122ecfa6de22f7c41c6e275523393785a39b03102f342cdf0e1cb3f90ec43",
    P/"score_dense_v44.py": "a2b2129d2b7fc0ba18d05ae4c810ed40d48d28b7a1364284e8dc2589607d0880",
    P/"dense-plan-v44.json": "399d8073f3f3d71fd30eecb0d4e8a35a97e7f8063105407be17f8f37784194be",
    V44/"data/manifest.jsonl": "feff6c81b358e24a9ac318ab8e95abe058f45b225207db90dbe7bfc04e246e79",
    V44/"data/audit.json": "5a052345502010c4afb83d86ad062b8759506492eefcc9faa828c89b4cae32ca",
    V44/"scores/dev.json": "ab0a9b94c7eb2cdcc6c5abb946acc412890e11445d5f4d51f50ce7eaec01c300",
    V44/"scores/checkpoints.json": "30a36f34734f0dcfaf4c96e5e67cb3925d2ae0772c73a42586e8018f2bdd915f",
    V44/"train/s032/train-receipt.json": "d28295853004d4140673d23db5738a72e0f6ae294f3bc5926c975e16dcfe4167",
    V44/"train/s064/train-receipt.json": "6dfe861ce851f2f371c66fca1de42045e21283f5cf037fa02d87b8b7c2826cf0",
    P/"score_project_v45.py": "4dc5a5725eabc2c5fb9f05a863737de0a71d854f4d3279b062282c1320069532",
    P/"project-plan-v45.json": "8e582fd651c816117868d19d7ea9b520b1da26d467d00ec2f5850af0c2a9b823",
    V45/"scores/dev.json": "41a7f99156179177ec834f2cc5c0e8ea4c83e5cf6ff249e1749501d5ba38d212",
    V45/"scores/checkpoints.json": "a9f8e43b841bf7ee6c5d3532488da4c130850bfb1207e23bd32b2088f436d8bf",
    V45/"train/s032/train-receipt.json": "45c7bbd3cdd402f65bafa0aee8e93c8a4bdaf0449341f342afcba74e8dc2c737",
    V45/"train/s064/train-receipt.json": "6d218d3879d5d5756328c92e36b164c6455a12cfc5e5d2484b42f4080326acbc",
    V46/"data/manifest.jsonl": "936c8d83e22d37fc6651663916db1748b7dbcbc0d8a7b10d4aa0b544945c5d4b",
    P/"score_anchor_v47.py": "c2e1f1bb5be95f54733601e7cfee3248042abcdc21e2c34f11835905bb7b1b67",
    P/"anchor-plan-v47.json": "317e11a22cf67713529dec0f0896dcde2aaca4bb226c7c5ac1f068749956986d",
    P/"build_scale_v46.py": "7b6d7cddc9e2883267b8009939bbd194949057fec6b9cc0e10719b49ddae9748",
    P/"scale-plan-v46.json": "90df57881db99ca7ae6022f9fc269a5b23f56fa2f1044c88a7dfcf4e5085e015",
    V46/"data/audit.json": "4d4a34c66091309f98a046cf9b7af87989bae2f64324cde373c2f743718aa2ed",
    V47/"train/s048/train-receipt.json": "921929ed6caba7bc8c9b262f28ac490ce5584e96db5013db59833da36b6afca7",
    V47/"train/s024/train-receipt.json": "bee2580ad38b7bd8bbd4bfc1b9dceea4cd0eee79e8a55c41b519282e56ccbbac",
    V47/"train/s008/train-receipt.json": "cc2ee6c9c16866b29d52e98c8492bffe9b91a304d1a99cc84a2fb6f21ee101a4",
    V47/"scores/dev.json": "07b11e5160f697a49009232eca5ec900bfd01e066e81dfb844f338006b2d3706",
    V47/"scores/checkpoints.json": "7a1667dd9c5b9b053528bdf8d175a8d54bb39b5e7022cac687e57eb65b226e5d",
}
TITLES = (
    "各款杯盖入库量", "各类讲义印刷量", "各站下车人数", "每场点心销量",
    "各款门票印制量", "各款花盆采购量", "各批行李寄存量", "各站进站人数",
    "各款饭盒库存量", "各类照片冲印量", "各季衣物寄送量", "每场曲奇销量",
    "各类简报发放量", "每班客票售出量", "各批展品运输量", "各周茶点订购量",
)
NEW_LABELS = (
    "旋转盖 吸管盖 弹跳盖 推拉盖 防漏盖",
    "声乐课 绘画课 体操课 围棋课 口语课",
    "宏福站 松柏站 明珠站 燕山站 阳朔站",
    "春分场 谷雨场 小满场 夏至场 大暑场",
    "鸟园票 温室票 画廊票 灯会票 夜游票",
    "陶土盆 玻璃盆 水泥盆 树脂盆 竹编盆",
    "甲号批 乙号批 丙号批 丁号批 戊号批",
    "文昌站 玉兰站 文华站 沙田站 益民站",
    "圆饭盒 方饭盒 双层盒 三层盒 保温盒",
    "花鸟照 人物照 风景照 建筑照 美食照",
    "春季初 春季末 夏季末 秋季末 冬季末",
    "立秋场 处暑场 白露场 秋分场 寒露场",
    "教育报 财经报 科技报 体育报 娱乐报",
    "晨光班 早高班 午间班 傍晚班 晚间班",
    "首批次 二批次 三批次 四批次 末批次",
    "周次甲 周次乙 周次丙 周次丁 周次戊",
)


def dev_veto(parent,folder,arm,plan,development):
    """Both old checkpoints must stop at development, with the two difference gates failed."""
    version = folder.name.split("-")[-1]
    closed = ("transfer","repeat","regression","independent","scores/transfer.json","scores/transfer.jsonl",
              "scores/reload.json","scores/regression.json","train/"+arm,"dev/"+arm)
    check(not any((folder/name).exists() for name in closed),version+" advanced beyond development")
    dev = development(folder,True)
    trial = load(folder/"scores/checkpoints.json")
    check(encode(dev)==(folder/"scores/dev.json").read_bytes()
          and dev["plan"]==sha(plan)
          and dev["selection"]==sha(folder/"scores/checkpoints.json")
          and dev["adapters"]=={"parent":parent} and dev["may_check_transfer"] is False
          and dev["candidate"] is trial["selected"] is trial["original"]["selected"] is None,
          version+" development veto missing")
    checks = trial["original"]["checks"]
    failed = {"axis_only_difference.strict_correct","difference.strict_correct"}
    check(set(checks)=={"s032","s064"} and all(
        a["eligible"] is False and len(a["changes"])==7
        and {key for key,item in a["changes"].items() if not item["passed"]}==failed
        for a in checks.values()), version+" failed gates changed")


def verify_scale(rows):
    """The 2 x 2 scale intervention adds exposure, never a new training or selection arm."""
    closed = ("train","dev","transfer","repeat","regression","independent","scores/dev.json",
              "scores/transfer.json","scores/reload.json","scores/regression.json")
    check(not any((V46/k).exists() for k in closed), "v46 not diagnostic-only")
    groups = {r["scene"] for r in rows}
    counts = Counter(r["image_sha256"] for r in rows)
    check(len(rows)==96 and len(groups)==8 and len(counts)==32 and set(counts.values())=={3},
          "v46 diagnostic coverage")
    check(len({label for q in rows for label in q["labels"]})==40, "v46 label count")
    expected = Counter((view,role) for view in ("s1","s2","d1","d2") for role in ("high","low","diff"))
    for scene in groups:
        block = [r for r in rows if r["scene"]==scene]
        check(len(block)==12 and len({q["image_sha256"] for q in block})==4 and
              len({tuple(q["labels"]) for q in block})==len({tuple(q["values"]) for q in block})==1,
              "v46 unpaired scene")
        check(Counter((q["variant"],q["role"]) for q in block)==expected
              and all(len({q["image_sha256"] for q in block if q["variant"]==view})==1
                      for view in ("s1","s2","d1","d2")), "v46 unmatched conditions")


def anchor_veto(parent):
    """Use the complete registered v47 decision, including both protection checks."""
    from score_anchor_v47 import development
    from score_response_v4 import eligibility
    from transfer_layout_v19 import RULES
    closed = ("train/anchor","dev/anchor","transfer","repeat","regression","independent",
              "scores/transfer.json","scores/transfer.jsonl","scores/triad.json","scores/reload.json",
              "scores/regression.json","scores/v3.json","scores/v4.json","scores/v5.json")
    check(not any((V47/k).exists() for k in closed), "v47 advanced beyond development")
    plan = load(ANCHOR_PLAN)
    check(plan["arms"]==list(ANCHOR_STOPS) and plan["stops"]==ANCHOR_STOPS and plan["parent"]==parent,
          "v47 registration changed")
    dev = development(V47, True)
    path = V47/"scores/dev.json"
    selection = V47/"scores/checkpoints.json"
    trial = load(selection)
    ranking = trial["original"]
    check(encode(dev)==path.read_bytes() and dev["adapters"]=={"parent":parent}
          and dev["plan"]==sha(ANCHOR_PLAN) and dev["selection"]==sha(selection)
          and dev["candidate"] is trial["selected"] is None and dev["may_check_transfer"] is False,
          "v47 development veto missing")
    check(set(ranking["checks"])==set(ranking["dev_ranking"])==set(ANCHOR_STOPS)
          and len(ranking["dev_ranking"])==3
          and set(trial["protection"])=={"base",*ANCHOR_STOPS}
          and all(row["changes"].keys()==RULES and row["eligible"] is
                  all(item["passed"] is True for item in row["changes"].values())
                  for row in ranking["checks"].values())
          and eligibility(ranking,trial["protection"]) is None, "v47 eligible or incomplete")
    return dict(stage="development",development=sha(path),selection=sha(selection))


def previous_veto():
    """Recompute the locked v43 choice and terminal veto from archived responses."""
    check(all(sha(f)==pin for f,pin in PINS.items()),"prior source changed")
    closed = ("repeat","regression","independent","scores/reload.json","scores/regression.json")
    check(not any((V43/k).exists() for k in closed),"v43 proceeded past transfer")
    frozen = v43.panel(V43)
    veto = v43.score(V43,frozen,True)
    dev = load(V43/"scores/dev.json")
    check(dev["candidate"]=="gap" and dev["checkpoint"]=="s064"
          and veto["candidate"]=="gap" and veto["adapter"]==dev["adapters"]["gap"]
          and veto["may_check_reload"] is False and veto["transfer_checks"]==
              dict(axis=True,labels=True,probes=False)
          and veto["metrics"]["probes"]["formatted"]["correct"]==dict(base=50,gap=49),
          "v43 probe veto missing")
    from score_dense_v44 import development as dense
    from score_project_v45 import development as project
    dev_veto(veto["adapter"],V44,"dense",P/"dense-plan-v44.json",dense)
    dev_veto(veto["adapter"],V45,"project",P/"project-plan-v45.json",project)
    anchor_veto(veto["adapter"])
    return veto["adapter"]


def require_candidate(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), ARM)
    from score_contrast_v48 import development
    dev = development(root, True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes()
          and dev["plan"]==sha(PLAN), "replayed development differs")
    plan = load(PLAN)
    check(plan["arms"]==list(STOPS) and plan["stops"]==STOPS
          and dev["checkpoint"] in STOPS, "unregistered checkpoint or order")
    history = load(V40/"scores/dev.json")["adapters"]
    previous = [load(folder/"train"/arm/"train-receipt.json")["artifact_sha256"]
                for folder,path in ((V43,v43.PLAN),(V44,P/"dense-plan-v44.json"),(V45,P/"project-plan-v45.json"),(V47,ANCHOR_PLAN))
                for arm in load(path)["arms"]]
    check(plan["candidate"]==ARM and dev["adapters"]["parent"]==plan["parent"]==previous_veto(),
          "wrong parent or candidate")
    check(all(adapter["adapter_model.safetensors"]!=h["adapter_model.safetensors"]
              for h in [*history.values(),*previous]), "reused adapter")
    check(adapter["adapter_config.json"]!=plan["parent"]["adapter_config.json"],
          "missing visual adapter configuration")
    check(plan["manifest"]==dict(gap=PINS[V43/"data/manifest.jsonl"],dense=PINS[V44/"data/manifest.jsonl"]),
          "training pools changed")
    return adapter


def inventory(root):
    """Both training pools are frozen in their original archives. v48 adds no new charts."""
    check(not (root/"data/manifest.jsonl").exists(), "unexpected v48 training manifest")
    visible, _, labels, series, images, history = history_v41.inventory()
    check(history==load(V41/"data/audit.json")["history"], "archived inventory changed")
    source = {}
    paths = {"v41":V41/"data/manifest.jsonl","v42":V42/"data/manifest.jsonl",
             "v43":V43/"data/manifest.jsonl","v43_transfer":V43/"transfer/data"/MANIFEST,
             "v44":V44/"data/manifest.jsonl","v46":V46/"data/manifest.jsonl"}
    for key,path in paths.items():
        check(sha(path)==PINS[path],"exposure manifest changed: "+key)
        rows = read(path)
        if key=="v46":
            verify_scale(rows)
        check(rows and all(len(r["values"])==5 and r["image_sha256"] for r in rows), "missing chart values")
        if key=="v42":
            check(len(rows)==144 and len({r["scene"] for r in rows})==16 and
                  load(V42/"data/audit.json")["manifest"]==sha(path), "v42 evidence coverage")
        check(len({r["case_id"] for r in rows})==len(rows)
              and all(len(r["labels"])==5 and len(set(r["labels"]))==5 for r in rows),
              "missing chart labels or duplicate IDs")
        visible.update(cooccurrences(rows))
        series.update(tuple(r["values"]) for r in rows)
        images.update(r["image_sha256"] for r in rows)
        for r in rows:
            labels.update(r.get("labels",[]))
            labels.update(r.get("operand_labels",[]))
            if r.get("read_label"):
                labels.add(r["read_label"])
        source[key]=sha(path)
    return visible,series,images,labels,history,source


def inputs(root):
    adapter = require_candidate(root)
    visible,series,images,labels,history,source = inventory(root)
    names = {name for group in NEW_LABELS for name in group.split()}
    check(len(names)==80 and not names & labels, "prior category exposed")
    sources = dict(candidate=ARM, adapter=adapter, plan=sha(PLAN), development=sha(root/"scores/dev.json"),
                   script=sha(Path(__file__)), inventory=history["sources_sha256"], manifests=source,
                   pins={f.relative_to(P).as_posix():pin for f,pin in PINS.items()},
                   scorer=sha(P/"score_contrast_v48.py"), visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,sources


pool_audit = v43.pool_audit
verify_font = v43.verify_font


def allocate(refs,blocked,seen):
    trials = []
    for n in range(10,23):
        entry = pool_audit(refs,n,blocked)
        check(entry["distinct_pairs"]<entry["required"], "old scale not ruled out")
        trials.append(dict(entry,assigned=False))
    for n in INTERVALS:
        pools = {}
        for ref in refs:
            domain = unique(ref["tick_step"],n)
            pools[ref["scene"]] = [option for option in options(ref,n,blocked,set())
                                   if set(option[1])<=domain]
        order = sorted(refs,key=lambda r:len(pools[r["scene"]]))
        entry = pool_audit(refs,n,blocked)
        assignment = choose(order,n,pools,seen)
        trials.append(dict(entry,legal_triples=[len(pool) for pool in pools.values()],assigned=assignment is not None))
        if assignment is not None:
            return n,assignment,trials
    raise ValueError("no legal transfer on the registered canvas")


def sources():
    original = load(TEMPLATES.parent/"audit.json")["geometry"]["metrics"]
    groups = {}
    for ref,text in zip(read(TEMPLATES)[::12],NEW_LABELS,strict=True):
        labels = text.split()
        check(len(labels)==5 and all(1<=len(s)<=3 for s in labels),"new label coverage")
        # Use a conservative glyph box. The pinned renderer verifies actual ink against it.
        groups[f"v48-{ref['scene']:02d}"] = dict(original[ref["source_group"]],labels=labels,
                title=TITLES[ref["scene"]-1],title_boxes={"lm":[-1,-20,355,20],"mm":[-180,-20,180,20]},
                label_boxes=[[-35,-13,35,14] for _ in labels])
    return groups


def substitute(ref, values, n, groups):
    step = ref["tick_step"]
    scene = ref["scene"]
    source = f"v48-{scene:02d}"
    labels = groups[source]["labels"]
    ranks = SCENES[scene-1][1]
    triplet = [values[k] for k in ranks]
    q = dict(ref, values=values, triplet=triplet, top_tick=n*step, source_group=source, labels=labels,
             title=groups[source]["title"])
    q.pop("image_sha256")
    check(rank_order(q)==rank_order(ref) and len(set(values))==5 and n in INTERVALS
          and all(a!=b for a,b in zip(values,ref["values"],strict=True))
          and set(values)<=unique(step,n) and all(x%step for x in triplet), "changed rank, axis or point")
    for field in ("case_id","image_id","pair_id","image_path"):
        q[field] = ref[field].replace("triangle-v40-", "triangle-v48-")
        check(q[field]!=ref[field], "wrong template id")
    if q["task"]=="difference":
        hi,lo = q["operands"] = [values[k] for k in q["indices"]]
        names = q["operand_labels"] = [labels[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi>lo and relation(hi-lo,step)==relation(ref["expected"],step), "gap stratum changed")
        previous = ref["operand_labels"]
    else:
        check(q["task"]=="read" and q["role"] in ("h","m","l"),"unexpected read")
        k = ranks["hml".index(q["role"])]
        q["read_label"],q["expected"] = labels[k],values[k]
        names, previous = [labels[k]], [ref["read_label"]]
    for old,new in zip(previous,names,strict=True):
        check(q["question"].count("「"+old+"」")==1,"template name mismatch")
        q["question"] = q["question"].replace("「"+old+"」","「"+new+"」")
    return q


def design(blocked,seen):
    templates = read(TEMPLATES)
    n,series,attempts = allocate(templates[::12],blocked,seen)
    groups = sources()
    rows = [substitute(r,series[r["scene"]],n,groups) for r in templates]
    check(len(rows)==len({q["case_id"] for q in rows})==192 and len({q["image_path"] for q in rows})==32,
          "question coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows)==
          {(task,flag):48 for task in ("difference","read") for flag in (False,True)},"strata")
    sequences = {tuple(q["values"]) for q in rows}
    check(len(sequences)==16 and not sequences & seen,"series overlap")
    pairs = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    check(sum(q["task"]=="difference" and q["expected"]<q["tick_step"] for q in rows)==76, "short-gap count")
    check(len(pairs)==48 and not pairs & blocked, "historical target overlap")
    changes = [dict(scene=q["scene"],role=q["role"],before=r["expected"],after=q["expected"])
               for q,r in zip(rows,templates,strict=True) if q["task"]=="difference"
               and not q["value_labels"] and q["expected"]!=r["expected"]]
    visible = cooccurrences(rows)
    return rows,dict(seed=SEED,intervals=n,attempts=attempts,changed_gaps=changes,changed_ranks=[],
                     new_category_names=80,blocked_pairs=len(blocked),new_series=len(sequences),new_pairs=len(pairs),
                     unique_inverse_points=80,visible_pairs=len(visible),incidental_overlap=len(visible & blocked),
                     known_target_overlap=0,overlap_scope="All prior co-occurrences disallowed as targets. "
                     "Incidental overlap counts visible pairs including distractors.")


def geometry(rows,groups):
    details,ticks = v43.geometry(rows,groups)
    details["before"] = list(v40.plot(22))
    return details,ticks


def panel(root,font=None):
    blocked,seen,old_images,metadata = inputs(root)
    rows,extra = design(blocked,seen)
    folder = root/"transfer/data"
    expected = load(TEMPLATES.parent/"audit.json")["environment"]
    groups = sources()
    extra["geometry"],extra["ticks"] = geometry(rows,groups)
    if font is not None:
        import PIL
        check(not folder.parent.exists(),"transfer already opened")
        check(expected=={"font":sha(font),"pillow":PIL.__version__},"render settings changed")
        verify_font(font,groups)
        rebuild = root/"transfer/rebuild"
        for dest in (folder,rebuild):
            check(render_panel(dest,rows,font,extra["geometry"])==expected,"render settings drift")
        images = {q["image_path"]:sha(folder/q["image_path"]) for q in rows[::6]}
        check(all(sha(rebuild/k)==v for k,v in images.items()),"render mismatch")
    else:
        images = {q["image_path"]:q["image_sha256"] for q in read(folder/MANIFEST)}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in images.items()),"image drift")
    check(len(images)==len(set(images.values()))==32 and not set(images.values()) & old_images
          and all(re.fullmatch("[0-9a-f]{64}",h) for h in images.values()), "image coverage")
    manifest = lines([dict(q,image_sha256=images[q["image_path"]]) for q in rows])
    result = dict(scope="Transfer veto for the frozen visual contrast adapter only. No selection or release.",
                  environment=expected,sources=metadata,manifest=sha256(manifest).hexdigest(),**extra)
    archive(folder,{MANIFEST:manifest,"audit.json":encode(result)},font is None)
    return result


def score(root,frozen,replay):
    from audit_triad_v23 import summarize
    report = run_panel(root,frozen,replay,ARM)
    folder = root/"scores"
    archive(folder,{"triad.json":encode(summarize(read(folder/"transfer.jsonl")))},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--font",type=Path)
    group.add_argument("--score",action="store_true")
    group.add_argument("--reload",action="store_true")
    group.add_argument("--regression",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.font and args.replay:
        cli.error("cannot render in replay mode")
    frozen = panel(args.root,args.font)
    print("Transfer manifest",frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root,frozen,args.replay or not args.score)
        if args.reload or args.regression:
            reload = reload_check(args.root,transfer,args.replay or args.regression)
            if args.regression:
                regression(args.root,reload,args.replay)
