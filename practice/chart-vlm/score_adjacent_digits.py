"""Replay the two-choice and full-vocabulary diagnostics, independently of free generation."""
import argparse
from pathlib import Path

from build_offset import check, check_hash, encode, load_json
from build_small_fit import frozen
from run_small_digits import HEADERS
from score_adjacent import training
from score_small_fit import last_digits, read
from train_adjacent import REFERENCE, prepare

OLD = REFERENCE.parents[1]
OLD_SHA = "2e57e0578183d0717aecc00976d07a368ea386858a1e87ffbe14e50b0c9d6e47"


def breakdown(rows):
    """A tied pair is not a strict win, even if argmax tie-breaking favors the right digit."""
    observations = []
    for row in rows:
        for k, t, n, item in zip(row["case_ids"], row["choices"], reversed(row["choices"]),
                                 row["scores"], strict=True):
            scores, best = item["digits"], item["top"]
            check(type(best) is int and best >= 0, "invalid top token")
            if 15 <= best < 25:
                check(best == 15 + scores.index(max(scores)), "greedy tie-breaking drift")
            observations.append((k, scores[t]-scores[n], best == 15+t, best))
    blocked = {k: top for k, delta, hit, top in observations if delta > 0 and not hit}
    return dict(n=len(observations), wins=sum(d > 0 for _, d, _, _ in observations),
                ties=sum(d == 0 for _, d, _, _ in observations),
                top_correct=sum(hit for _, _, hit, _ in observations),
                winning_pair_but_wrong_top=blocked, lost_to_zero_or_five=sum(
                    top in (15, 20) for top in blocked.values()))


def score(root, replay):
    _, _, _, ref, _ = prepare()
    meta, _, cases, *_ = frozen()
    training(root, replay)
    check_hash(OLD / "digits/pairs.jsonl", OLD_SHA)
    new = load_json(root / "train/train-receipt.json")
    reports = {}
    samples = {}
    for name, folder, run in (("previous", OLD, ref), ("adjacent", root, new)):
        stats, _ = last_digits(folder, meta, cases, run["checkpoints"], ref)
        records = read(folder / "digits/pairs.jsonl")
        if name == "previous":
            samples["base"] = [r for r in records if r["arm"] == "base"]
        else:
            check(samples["base"] == [r for r in records if r["arm"] == "base"], "base drift")
        samples[name] = [r for r in records if r["arm"] == "e4"]
        reports[name] = stats
    groups = {}
    for mode in HEADERS:
        groups[mode] = {}
        for side in ("fit", "control"):
            groups[mode][side] = {name: breakdown([r for r in rows if r["mode"] == mode and r["side"] == side])
                                  for name, rows in samples.items()}
    path = root / "digits/compare.json"
    output = encode(dict(base_repeat_forwards=2*len(samples["base"]), individual=groups, pairs=reports))
    if replay:
        check(path.read_bytes() == output, "digit report drift")
    else:
        with path.open("xb") as f:
            f.write(output)
    for mode in HEADERS:
        for side, arms in groups[mode].items():
            print(mode, side, "strict wins and full-vocabulary hits out of 16",
                  {name: [a["wins"], a["top_correct"]] for name, a in arms.items()})
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
