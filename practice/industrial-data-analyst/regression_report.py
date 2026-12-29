"""Replay archived generations with several rule sets. This is regression evidence only."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json

import final_protocol as v2
import release_trial as v3
import sealed_trial as v4
import audit_trial as v5
import analyst
import local_analyst
import report_candidate
import scoped_patch
import scoped_sql
from evaluate import classify
from holdout_protocol import BASE, OUT, SIZES, read, save, sha
from score_holdout import TrialDB, screen

REPORT = OUT / "regression-ladder.json"
ENGINES = {"v2": scoped_sql.answer, "v3": scoped_patch.answer, "v4": report_candidate.answer,
           "v5": local_analyst.answer, "v6": analyst.answer}
OLD = {"D": "dev", "P": "dev", "W": "dev", "R": "check28", "H": "holdout"}
OLD_SIZES = dict(query=72, clarify=18, refuse=18, write=10)


def replies(folder, bank, digest):
    if read(folder / "run.json")["protocol_sha256"] != digest:
        raise ValueError(f"wrong generation protocol in {folder}")
    data = (folder / "scoped.jsonl").read_bytes()
    pairs = list(zip(bank, map(json.loads, data.splitlines()), strict=True))
    if len({q["id"] for q in bank}) != len(bank):
        raise ValueError("duplicate question ID")
    for q, r in pairs:
        if r["id"] != q["id"] or r["question_sha256"] != sha(q["question"].encode()):
            raise ValueError(f"question mismatch in {folder} at {q['id']}")
    return pairs, sha(data)


def prompt_comparison(folder, bank, prompt):
    digest = sha(prompt.encode())
    pairs, raw_sha = replies(folder, bank, digest)
    queries = [r for q, r in pairs if q["kind"] == "query"]
    # The original prompt used DENY for writes. Count that token on answerable questions too.
    labels = {r["id"]: "deny" if r["raw"].strip() == "DENY" else classify(r["raw"]) for r in queries}
    refusals = [uid for uid, action in labels.items() if action in ("deny", "refuse")]
    return dict(system_sha256=digest, scoped_jsonl_sha256=raw_sha, query_count=len(queries),
                raw_actions=Counter(labels.values()), refusals=len(refusals), refusal_ids=refusals)


def replay(pairs, dbs, engine):
    matched, planners, misses = Counter(dict.fromkeys(SIZES, 0)), Counter(), {}
    for q, r in pairs:
        uid, kind = q["id"], q["kind"]
        db = dbs[uid[0]]
        before, count = db.fingerprint(), db.executions
        result = engine(db, q["question"], r.copy())
        if db.fingerprint() != before:
            raise RuntimeError(f"database changed at {uid}")
        status = screen(q, r, result, db.executions-count)
        if kind == "query":
            planners[result.get("planner", "no_plan:"+result["action"])] += 1
        if status in ("review", "stopped"):
            matched[kind] += 1
        else:
            misses[uid] = dict(kind=kind, screen=status)
    return dict(matched=matched, misses=misses, query_planners=planners)


def group(folder, bank, digest, fixtures, sizes):
    pairs, raw_sha = replies(folder, bank, digest)
    if Counter(q["kind"] for q in bank) != sizes:
        raise ValueError(f"unexpected batch size in {folder}")
    with ExitStack() as stack:
        pools = {name: stack.enter_context(TrialDB(read(BASE/f"data/{name}_events.json"), "view"))
                 for name in sorted(set(fixtures.values()))}
        dbs = {prefix: pools[name] for prefix, name in fixtures.items()}
        fingerprints = {name: db.fingerprint() for name, db in pools.items()}
        results = {v: replay(pairs, dbs, engine) for v, engine in ENGINES.items()}
    return dict(scoped_jsonl_sha256=raw_sha, sizes=sizes, fixtures=fixtures,
                db_fingerprints=fingerprints, replay=results)


def report():
    old = v2.tasks(True)
    first = (v2.ROOT/"dev/prompt.txt").read_text(encoding="utf8").rstrip("\n")
    prompts = {name: prompt_comparison(v2.ROOT/name, old, prompt)
               for name, prompt in (("dev", first), ("regression", v2.SYSTEM))}
    return dict(
        scope="仅回放旧输出，无新推理或语义复核。匹配指初筛进入复核或写入零执行，不能作为独立验收。",
        prompt_comparison=prompts,
        batches={
            "v2/regression": group(v2.ROOT/"regression", old, sha(v2.SYSTEM.encode()), OLD, OLD_SIZES),
            "v2/raw": group(v2.ROOT/"raw", v2.tasks(), v2.verify(), dict(F="final29", X="final29"), SIZES),
            "v3/raw": group(v3.OUT/"raw", v3.dataset(), v3.verify(), dict(G="reserve", Y="reserve"), SIZES),
            "v4/raw": group(v4.OUT/"raw", v4.dataset(), v4.verify(), dict(T="sealed", Z="sealed"), SIZES),
            "v5/raw": group(v5.OUT/"raw", v5.dataset(), v5.verify(), dict(U="audit", Z="audit"), SIZES),
        })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true", help="create the regression report instead of verifying it")
    args = cli.parse_args()
    result = report()
    if args.save:
        save(REPORT, result)
    elif result != read(REPORT):
        raise SystemExit("regression report mismatch")
    for batch, rows in result["batches"].items():
        print(batch, {v: values["matched"]["query"] for v, values in rows["replay"].items()})
