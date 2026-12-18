"""Descriptive v34 probe contrasts. Always keep both colours and all questions of a scene together."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import score_paired_v34 as paired
from transfer_layout_v19 import archive, check, encode, sha


def signs(deltas):
    """Exact signed-sum histogram. A tie still has two exchange assignments."""
    histogram = Counter({0:1})
    for d in deltas:
        new = Counter()
        for value,n in histogram.items():
            new[value+d] += n
            new[value-d] += n
        histogram = new
    n = sum(histogram.values())
    check(n==2**len(deltas), "exchange count drift")
    tail = sum(count for k,count in histogram.items() if abs(k)>=abs(sum(deltas)))
    return dict(assignments=n, at_least_abs=tail, fraction=tail/n,
                distribution=[[k,histogram[k]] for k in sorted(histogram)])


def flags(scene, m):
    high,low = scene["operands"]
    check(high>low and high-low==scene["expected"], "scene arithmetic drift")
    answers = [scene[m][v] for v in paired.VIEWS]
    def hits(role, truth):
        return [type(q["values"][role]) is int and q["values"][role]==truth for q in answers]
    diff,h,l = hits("diff",high-low),hits("high",high),hits("low",low)
    reads = [x and y for x,y in zip(h,l,strict=True)]
    triples = [x and y for x,y in zip(diff,reads,strict=True)]
    check(all(q["direct_correct"] is d and q["both_reads"] is r
              for q,d,r in zip(answers,diff,reads,strict=True)), "strict answer drift")
    return dict(direct_correct=diff, high_correct=h, low_correct=l, read_correct=h+l,
                both_correct=[all(diff)], both_reads=reads, all_three=triples, both_all_three=[all(triples)])


def effect(before, after):
    rows = []
    for scene,(a,b) in enumerate(zip(before,after,strict=True),1):
        gained = sum(not x and y for x,y in zip(a,b,strict=True))
        lost = sum(x and not y for x,y in zip(a,b,strict=True))
        rows.append(dict(scene=scene,before=sum(a),after=sum(b),gained=gained,lost=lost,net=gained-lost))
    ds = [r["net"] for r in rows]
    totals = {k:sum(r[k] for r in rows) for k in ("before","after","gained","lost","net")}
    remaining = [totals["net"]-d for d in ds]
    for r,value in zip(rows,remaining,strict=True):
        r["net_without_scene"] = value
    scenes = dict(won=sum(d>0 for d in ds), tied=ds.count(0), lost=sum(d<0 for d in ds))
    return dict(n=sum(map(len,before)),**totals,scenes=scenes,rows=rows,
                leave_one_out=dict(min=min(remaining),max=max(remaining)), sign_flips=signs(ds))


def compare(probe):
    scenes,all_cases = probe["scenes"],probe["groups"]["all"]
    check([s["scene"] for s in scenes]==list(range(1,17)) and all_cases["n"]==16
          and all_cases["images"]==32 and len({uid for s in scenes for uid in s["ids"]})==32,
          "expected 16 complete, distinct probe pairs")
    cells = [(s["chart_type"],s["tick_step"],s["regime"]) for s in scenes]
    check(set(cells)==set(product(("bar","line"),(10,20),paired.REGIMES)), "unbalanced probe")
    flags_by_arm = {m:[flags(s,m) for s in scenes] for m in paired.ARMS}
    results = {}
    for baseline in ("direct","parent"):
        name = baseline+"_to_joint"
        metrics = results[name] = {}
        for key in flags_by_arm["joint"][0]:
            row = effect(*([s[key] for s in flags_by_arm[m]] for m in (baseline,"joint")))
            check(row["before"]==all_cases["models"][baseline][key] and
                  row["after"]==all_cases["models"]["joint"][key], "paired total drift")
            original = all_cases["comparisons"][name].get(key)
            if original is not None:
                check(all(row[k]==original[k] for k in ("n","gained","lost","net")), "paired transition drift")
            metrics[key] = row
    return results


def score(root, replay):
    report = paired.score(root,True)
    folder = root/"scores"
    check((folder/"paired.json").read_bytes()==encode(report), "paired report changed")
    result = dict(scope="Probe only. Joint minus each reference. No reselection, gate or release decision.",
                  design="16 scene pairs. Counts are strict answers. Both_correct counts scenes with two correct "
                         "direct answers. Read_correct counts both endpoints on both colours.",
                  assumptions="Descriptive sensitivity under independent within-scene exchange of model labels. "
                              "Both colours and all questions move together. Each histogram gives [net, assignments]. "
                              "The fraction counts absolute sums at least as large as observed, including ties. "
                              "Exchangeability is not established. No population or multiplicity-adjusted inference.",
                  script=sha(Path(__file__)),paired=sha(folder/"paired.json"),
                  comparisons=compare(report["panels"]["probe"]))
    archive(folder,{"scenes.json":encode(result)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = score(args.root,args.replay)
    for name,metrics in report["comparisons"].items():
        for key,d in metrics.items():
            print(name,key,"net",d["net"],d["scenes"],"leave one out",d["leave_one_out"])
