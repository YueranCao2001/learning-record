"""Bundle the original ten missed charts with paired inputs and both arms' verified outputs."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

from run_joint_answer import ARMS, ORDERS, PROJECT, check, check_hash, design
from run_digit_shift import read_rows
from score_joint_answer import score


def answers(row):
    result = [[None, None, row["direct"]]]
    for name in ORDERS:
        data = row[name]
        result.append([data[k] for k in ("high", "low", "answer")] if data["valid"] else [None] * 3)
    result.append([row["separate"][k] for k in ("high", "low", "computed")])
    return result


def render(root, data, labels, compact):
    score(root, True)
    cases, jobs, _, _ = design()
    tables = {(arm, mode): {r["case_id"]: r for r in read_rows(
        root / "scores" / f"{arm}-{mode}-questions.jsonl")} for arm in ARMS for mode in ("plain", "both")}
    payload = {}
    for key, case in cases.items():
        tr = [*case["operands"], case["expected"]]
        missed = [tables[arm, "both"][key]["direct"] != tr[2] for arm in ARMS]
        check(missed[0] == missed[1], "different original failures")
        if not missed[0]:
            continue
        names = case["operand_labels"]
        item = dict(label=key[-5:] + " · " + " / ".join(names), names=names, truth=tr,
                    question=case["question"], images={}, answers={arm: {} for arm in ARMS})
        for mode, base in (("plain", data), ("both", labels)):
            job = jobs[key + "/" + mode + "/reads_first"]
            path = base / job["image"]
            check_hash(path, job["sha256"])
            item["images"][mode] = b64encode(path.read_bytes()).decode("ascii")
            for arm in ARMS:
                item["answers"][arm][mode] = answers(tables[arm, mode][key])
        payload[key] = item
    check(len(payload) == 10 and "unit-dev-05-01" in payload, "wrong review set")
    template = (PROJECT / "joint_view.html").read_text("utf8")
    check(template.count("__JOINT_PAYLOAD__") == 1, "template placeholder")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    view = template.replace("__JOINT_PAYLOAD__", encoded)
    if compact:
        check(len(view.encode()) < 1_000_000, "oversized preview")
        return view
    shell = (PROJECT / "tick_view.html").read_text("utf8")
    head = shell.split("<!-- comparison-start -->")[0]
    tail = shell.split("<!-- comparison-end -->")[-1]
    return head.replace("图表刻度对照", "双标注错题复查") + view + tail


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "data", "labels", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--compact", action="store_true")
    args = cli.parse_args()
    page = render(args.root, args.data, args.labels, args.compact)
    with args.output.open("xb") as handle:
        handle.write(page.encode())
