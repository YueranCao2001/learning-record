"""Summarize joint correctness under an axis change, preserving the paired experimental unit."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from range_ruler_v35 import score
from transfer_layout_v19 import archive, check, encode, read, sha


def combine(rows):
    out = []
    for n in range(1,17):
        part = [r for r in rows if r["scene"]==n]
        check(len(part)==3 and {r["role"] for r in part}=={"high","low","diff"},"incomplete scene")
        meta = {t:part[0][t] for t in ("family","position","chart_type","unit","values")}
        check(all(r[t]==v for r in part for t,v in meta.items()),"inconsistent scene")
        by = {r["role"]:r for r in part}
        order = ("high","low","diff")
        truth = [by[t]["expected"] for t in order]
        check(truth[0]-truth[1]==truth[2],"bad targets")
        item = dict(scene=n,**meta,truth=truth)
        for top in ("240","320"):
            obs = [by[t]["answers"]["ruler"][top] for t in order]
            ok = [a["correct"] for a in obs]
            values = [a["value"] for a in obs]
            check(all(type(v) is int and a["unit"]==meta["unit"] and (v==y)==a["correct"]
                      for v,y,a in zip(values,truth,obs,strict=True)),"invalid numeric response or unit")
            item[top] = dict(values=values,correct=ok,reads=sum(ok[:2]),both=all(ok[:2]),direct=ok[2],
                             consistent=values[0]-values[1]==values[2],subtracted=values[0]-values[1]==truth[2],
                             all_three=all(ok))
        out.append(item)
    return out


def draw(scenes):
    root = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="900",height="802",
                      viewBox="0 0 900 802",role="img")
    ET.SubElement(root,"title").text = "v35 同一数列的两种纵轴上限，16 组逐题结果"
    g = ET.SubElement(root,"g",{"font-family":"Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    def box(x,y,w,h,fill):
        ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=fill,rx="4")
    def label(x,y,s,size=16,ink="#16324A",anchor="middle",bold=False):
        ET.SubElement(g,"text",x=str(x),y=str(y),fill=ink,**{"font-size":str(size),"text-anchor":anchor,
            "font-weight":"700" if bold else "400"}).text=str(s)
    box(0,0,900,802,"#FFFFFF")
    label(22,39,"纵轴上限变了，读数和差值一起变好吗？",24,anchor="start",bold=True)
    label(22,69,"v35 · 每行同一张图的两次渲染，步长固定为 20。三列依次列出独立提问的高点、低点、差值。",15,anchor="start")
    label(45,135,"编号")
    label(117,135,"位置")
    for x,name in [(268,"真值"),(508,"上限 240"),(755,"上限 320")]:
        label(x,108,name,18,bold=True)
        for j,role in enumerate(("高点","低点","差值")):
            label(x+(j-1)*73,136,role,14,"#456277")
    for i,row in enumerate(scenes):
        y = 149+36*i
        if not i//2%2:
            box(17,y,866,36,"#F0F5F8")
        label(45,y+24,"%02d"%row["scene"])
        label(117,y+24,"整格" if row["position"]=="tick" else "格内",15)
        for j,v in enumerate(row["truth"]):
            label(268+(j-1)*73,y+24,v)
        for x,t in ((508,"240"),(755,"320")):
            for j,v in enumerate(row[t]["values"]):
                ok = row[t]["correct"][j]
                label(x+(j-1)*73,y+24,str(v) if ok else str(v)+" ×",16,
                      "#075D52" if ok else "#A73427",bold=not ok)
    label(23,756,"× 表示答错。每行三问独立生成，直答没有看到另两个读数。",15,anchor="start")
    label(23,781,"同一对场景共享问题和差值，整格与格内场景的其他数值不同。",14,"#456277","start")
    return ET.tostring(root,encoding="utf-8")+bytes([10])


def review(root,replay):
    report = score(root,True)
    folder = root/"scores"
    scenes = combine(read(folder/"range.jsonl"))
    metrics = {}
    for top,tag in (("240","before"),("320","after")):
        totals = {k:sum(s[top][k] for s in scenes) for k in ("reads","both","direct","consistent","subtracted","all_three")}
        for k,m in (("reads","read"),("direct","diff")):
            check(totals[k]==report["groups"]["all"][m]["ruler"][tag],"aggregates disagree")
        metrics[top] = totals
    data = dict(source=sha(folder/"range.jsonl"),script=sha(Path(__file__)),metrics=metrics,scenes=scenes)
    archive(folder,{"range-view.json":encode(data),"range.svg":draw(scenes)},replay)
    return metrics


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print(review(args.root,args.replay))
