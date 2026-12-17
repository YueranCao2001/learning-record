"""Count opportunities only. No question text, candidate list, chart, or model call.

   python -B -S count_upper_v26.py --root <axis-v26> --replay

Read the 95 v26 histories, the two v26 training manifests, and its frozen transfer
manifest. A slot is one (source, label, step, high). Its other value is high-2*step.
Rows for 12 intervals include rows for 10. They must not be added together.
"""
from collections import Counter
import argparse
from pathlib import Path
from transfer_layout_v19 import archive, encode
from build_axis_v26 import (all_pairs, catalog, check, history, inventory, load,
                            panel, parent_pools, read, sha)


def inputs(root):
    series,_,points,_,blocked,meta = inventory()
    audit = load(root/"data/audit.json")
    check(sha(root/"data/audit.json")=="2ae42c574937c63d9cc91419db7450c2e80a890f9f3e5b4b78e0db3386fe9bef"
          and meta["histories"]==audit["histories"] and meta["protected"]==audit["protected"],
          "history changed")
    paths = [root/"data"/(arm+".jsonl") for arm in ("repeat","axis")]
    paths += [root/"transfer/data/combined.jsonl"]
    digests = [sha(p) for p in paths]
    check(digests==[audit["manifests"][a] for a in ("repeat","axis")]+[
          "2eadad8d3b77d146a622772dec2c8692e1b3096f8705ff3469c425da771ffb04"],"input changed")
    names = catalog()
    current = [q for p in paths for q in read(p)]
    old = panel.historical_pairs([q for f in history() for q in read(f)]+current)
    parents = set().union(*(all_pairs(q["values"]) for p in parent_pools() for q in read(p)))
    now = set().union(*(all_pairs(q["values"]) for q in current))
    blocked.update(old|now)
    for q in current:
        group = q["source_group"]
        points.update((group,label,v) for label,v in zip(names[group][2],q["values"],strict=True))
        series.add(tuple(sorted(q["values"])))
    info = dict(history=len(meta["histories"]),inputs=digests,old_targets=len(old),
                parent_pairs=len(parents),current_pairs=len(now),blocked=len(blocked),
                old_unordered_series=len(series))
    return points,series,blocked,old,parents,now,info


def shared_context(limit,low,high,blocked,series):
    # One witness of four non-crossing distractors is sufficient, never emitted.
    # All pairs within both charts have distance >= 3 and evade protected history.
    pool = [n for n in range(4,limit-3) if (n<=low-3 or n>=high+3)
            and all((max(n,t),min(n,t)) not in blocked for t in (low,high))]
    def feasible(spare,used):
        if len(used)==4:
            return all(tuple(sorted(used+[v])) not in series for v in (low,high))
        for i,x in enumerate(spare):
            if len(spare)-i<4-len(used):
                break
            successors = [n for n in spare[i+1:] if n-x>=3 and (n,x) not in blocked]
            if feasible(successors,used+[x]):
                return True
        return False
    return feasible(pool,[])


def balanced_capacity(pool):
    """Maximum equal per-source count with unique numeric pairs, strictly crossing 8."""
    matched = {}
    def augment(group,visited):
        for h in sorted(pool[group]):
            if h not in visited:
                visited.add(h)
                if h not in matched or augment(matched[h],visited):
                    matched[h] = group
                    return True
        return False
    check(bool(pool), "empty matching")
    capacity = 0
    while all(augment(g,set()) for g in pool):
        capacity += 1
    return capacity


def counts(points,series,blocked,old,parents,now,step,bins):
    names = catalog()
    bands = ("tick","below","above","other")
    slots = {group:Counter() for group in names}
    crossing = {g:set() for g in names}
    menu_crossing = {g:set() for g in names}
    blockers = {band:Counter() for band in bands}
    numeric = set()
    for high in range(8*step+1,bins*step):
        low = high-2*step
        pair = high,low
        band = {0:"tick",1:"above",step-1:"below"}.get(high%step,"other")
        why = blockers[band]
        why["considered"] += 1
        valid = {g:sum((g,label,low) not in points and (g,label,high) not in points
                       for label in labels) for g,(_,_,labels) in names.items()}
        if not any(valid.values()):
            why["no_fresh_label"] += 1
            continue
        if not shared_context(bins*step,low,high,blocked,series):
            why["no_shared_context"] += 1
            continue
        # Sensitivity: in a paired design the two readings never appear together.
        # Main results conservatively blacklist the cross-image pair as well.
        for g,n in valid.items():
            slots[g]["before_cross_pair_veto"] += n
        if pair in blocked:
            reason = ("old_target" if pair in old else "parent" if pair in parents
                      else "current" if pair in now else "older_protected_panel")
            why[reason] += 1
            continue
        why["admissible"] += 1
        numeric.add(pair)
        for g,n in valid.items():
            if not n:
                continue
            slots[g]["numeric"] += 1
            slots[g]["total"] += n
            slots[g][band] += n
            slots[g]["strict_cross"] += n*int(low<8*step)
            # Optional exact v26 offset menu with interior anchor treatment.
            anchor = (high+step//2)//step
            delta = high-anchor*step
            menu = anchor<bins and delta in (0,-1,1,-step//2+1,-3,-2,2,3,step//2-1)
            slots[g]["v26_menu"] += n*int(menu)
            if low<8*step:
                crossing[g].add(high)
                if menu:
                    menu_crossing[g].add(high)
    keys = ("total","numeric","strict_cross",*bands,"v26_menu","before_cross_pair_veto")
    return dict(step=step,bins=bins,distinct_pairs=len(numeric),reasons=blockers,
                strict_cross_balanced_per_source=balanced_capacity(crossing),
                menu_cross_balanced_per_source=balanced_capacity(menu_crossing),
                sources={g:{k:row[k] for k in keys} for g,row in slots.items()})


def run(root, replay):
    *data, info = inputs(root)
    result = [counts(*data, s, b) for s in (10, 20) for b in (10, 12)]
    report = dict(scope="Data feasibility only. A high and its lower counterpart differ "
                        "by two ticks and need one common label. Slots may share numeric "
                        "pairs. Balance is an upper bound before joint scene assignment.",
                  script=sha(Path(__file__)), audit=info, counts=result)
    archive(root/"scores", {"capacity.json": encode(report)}, replay)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for row in run(args.root, args.replay):
        print(row["step"], row["bins"], row["distinct_pairs"],
              row["strict_cross_balanced_per_source"], row["menu_cross_balanced_per_source"])
