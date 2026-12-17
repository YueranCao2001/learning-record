"""Paired v29 diagnosis on v28's seen blue/red pilot. Never used for selection."""
import argparse
from pathlib import Path
import re

from audit_palette_v28 import COLORS, pilot, statistics
from plot_teacher_v29 import svg
from transfer_layout_v19 import (P, REFERENCE, archive, changes, check, encode, lines, load,
                                 read_cases, read_run, sha)


OLD = P/"results/2026-12-17/palette-v28"
PILOT = "d0296f8872712efd6b08ae5e7d3cb209eb58452e061e7f9a44e2b502356e8af7"
MANIFEST = "6b36e878c85b5e2d922ed48375388dcf91681b74892909d49cdba1e4487bdac5"
ARMS = ("parent", "plain", "align")
CONTRASTS = (("parent", "align"), ("plain", "align"), ("parent", "plain"))


def identities(dev, parent):
    adapters = dev["adapters"]
    check(dev["candidate"] == "align" and set(adapters) == set(ARMS) and adapters["parent"] == parent,
          "wrong candidate or parent")
    for hashes in adapters.values():
        check(set(hashes) == {"adapter_model.safetensors", "adapter_config.json"} and
              all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()), "bad adapter fingerprint")
    check(len({h["adapter_model.safetensors"] for h in adapters.values()}) == 3, "duplicate weights")
    return adapters


def view_counts(part, model):
    """Part is fixed by the parent only, never by the arm being measured."""
    cells = [q[model][v] for q, v in part.values()]
    errors = [c["values"]["diff"] - q["expected"] for q, v in part.values()
              if (c := q[model][v])["values"]["diff"] is not None]
    return dict(n=len(cells), direct_correct=sum(c["correct"]["diff"] for c in cells),
                endpoint_correct=sum(c["correct"][k] for c in cells for k in ("high", "low")),
                both_reads=sum(c["both_reads"] for c in cells),
                wrong_despite_reads=sum(c["wrong_despite_reads"] for c in cells),
                manual_correct=sum(c["manual_correct"] for c in cells),
                consistent_wrong=sum(c["consistent_wrong"] for c in cells),
                under=sum(e < 0 for e in errors), over=sum(e > 0 for e in errors),
                invalid=len(cells)-len(errors))


def moves(before, after):
    change = changes(before, after)
    change["net"] = change["gained"] - change["lost"]
    return change


def compare(part, left, right):
    def flags(model, key):
        return {uid: (s[model][v]["correct"]["diff"] if key == "direct" else s[model][v][key])
                for uid, (s, v) in part.items()}
    result = moves(flags(left, "direct"), flags(right, "direct"))
    result["both_reads"] = moves(flags(left, "both_reads"), flags(right, "both_reads"))
    changed = set(result["gained_ids"] + result["lost_ids"])
    result["detail"] = [
        dict(case_id=uid, scene=s["scene"], view=v, expected=s["expected"],
             parent_both=s["parent"][v]["both_reads"], before=s[left][v]["values"],
             after=s[right][v]["values"])
        for uid, (s, v) in part.items() if uid in changed]
    return result


def summarize(rows):
    stats = statistics(rows, ARMS)
    scenes = stats["scenes"]
    direct = {q["case_id"]: (scenes[q["scene"]-1], q["view"]) for q in rows if q["role"] == "diff"}
    check(len(direct) == 48, "missing direct case")
    parts = {"all": direct}
    for name, flag in (("parent_both", True), ("parent_other", False)):
        parts[name] = {uid: (s, v) for uid, (s, v) in direct.items() if s["parent"][v]["both_reads"] is flag}
    views = {name: {m: view_counts(part, m) for m in ARMS} for name, part in parts.items()}
    pairs = {m: {s["scene"]: s[m]["status"] == "both_correct" for s in scenes} for m in ARMS}
    contrasts = {}
    for left, right in CONTRASTS:
        report = {name: compare(part, left, right) for name, part in parts.items()}
        report["both_colours"] = moves(pairs[left], pairs[right])
        check(all(report["all"][k] == report["parent_both"][k] + report["parent_other"][k]
                  for k in ("n", "kept", "gained", "lost", "missed")), "unpaired parent strata")
        contrasts[left+"_to_"+right] = report
    return dict(**stats, views=views, comparisons=contrasts)


def paired(root, replay):
    from train_teacher_v29 import development
    path = OLD/"pilot/combined.jsonl"
    check(sha(path) == MANIFEST and sha(OLD/"scores/pilot.json") == PILOT, "v28 pilot drift")
    original, rows, layout = pilot(OLD, True)
    dev = development(root, True)
    check(encode(dev) == (root/"scores/dev.json").read_bytes(), "development result drift")
    adapters = identities(dev, original["parent"])
    cases = read_cases(path)
    ids = [q["case_id"] for q in rows]
    check(len(ids) == 144 and ids == list(cases) == list(layout), "missing or reordered pilot answers")
    runs = {"parent": original["run"]}
    for m in ARMS[1:]:
        answers, lengths, runs[m] = read_run(root/"post"/m, cases, load(REFERENCE), adapters[m], path)
        check(list(answers) == ids and lengths == layout, "prompt or answer alignment changed")
        for q in rows:
            q["outputs"][m] = answers[q["case_id"]]
    stats = summarize(rows)
    check(all(a["parent"] == b["parent"] for a, b in zip(stats["scenes"], original["scenes"], strict=True))
          and stats["views"]["parent_both"]["parent"]["n"] == 32, "parent results changed")
    result = dict(scope="Seen v28 pilot only. No selection, transfer, regression or release decision.",
                  definitions="Formatted strict integer and unit. The same 48 direct views are split by both "
                              "parent endpoints correct (32) or other (16) for every contrast. Own endpoints "
                              "and subtraction are diagnostic only. Both colours counts 24 paired scenes.",
                  manifest=MANIFEST, pilot=PILOT, dev=sha(root/"scores/dev.json"), adapters=adapters,
                  runs=runs, script=sha(Path(__file__)), plot=sha(Path(__file__).with_name("plot_teacher_v29.py")),
                  **stats)
    archive(root/"scores", {"paired.json": encode(result), "paired.jsonl": lines(rows),
                            "paired.svg": svg(result)}, replay)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = paired(args.root, args.replay)
    for key, group in result["comparisons"].items():
        print(key, " ".join(f'{name} +{d["gained"]}/-{d["lost"]} of {d["n"]}' for name, d in group.items()))
