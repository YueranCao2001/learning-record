"""Freeze V4, reuse the unchanged generation loop, or independently replay both arms."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import final_protocol as v2
from release_trial import verify as parent_verify
from holdout_protocol import BASE, GATES, SIZES, read, save, sha

OUT = v2.ROOT.parent/"v4"
MANIFEST = "cee1d0bac9297c3840da210bd49f086cee487e21235f2c268d57875f8972c339"
BANK = {"build_sealed.py", "test_sealed.py", "data/sealed.json",
        "data/sealed_events.json", "data/sealed_writes.json"}


def dataset(dev=False):
    if dev:
        raise ValueError("development data disabled for this trial")
    return read(BASE/"data/sealed.json")+read(BASE/"data/sealed_writes.json")


def protocol():
    return dict(revision="2026-12-29-v4", parent=parent_verify(), configuration=v2.CONFIG,
                code={p:sha((BASE/p).read_bytes()) for p in ("report_candidate.py","sealed_trial.py")},
                comparison="周视图 SQL 与显式排序及时间范围修正版。沿用第二轮两份提示、预算、路由优先级和计分条件。",
                decision=v2.protocol()["scoring"], gates=GATES, sizes=SIZES,
                fixtures=MANIFEST, files=sorted(BANK), frozen_prompts=dict(view=v2.VIEW, scoped=v2.SYSTEM))


def verify():
    frozen = OUT/"freeze.json"
    manifest = OUT/"fixtures.sha256"
    if read(frozen) != protocol():
        raise ValueError("release code or scoring changed")
    if sha(manifest.read_bytes()) != MANIFEST:
        raise ValueError("unexpected manifest")
    entries = [s.split("  ",1) for s in manifest.read_text("utf8").splitlines()]
    if len(entries) != len(BANK) or {path for digest,path in entries} != BANK:
        raise ValueError("unexpected fixtures")
    for digest, path in entries:
        if sha((BASE/path).read_bytes()) != digest:
            raise ValueError("changed release fixture")
    items = dataset()
    if (len(set(q["id"] for q in items)) != sum(SIZES.values())
            or Counter(q["kind"] for q in items) != SIZES):
        raise ValueError("invalid release bank")
    return sha(frozen.read_bytes()+manifest.read_bytes())


def replay(folder=OUT/"raw"):
    from score_holdout import TrialDB, screen, evaluate_one
    from report_candidate import answer
    if verify() != read(folder/"run.json")["protocol_sha256"]:
        raise ValueError("different generation protocol")
    data = dataset()
    cases = {q["id"]:dict(kind=q["kind"], topic=q.get("topic","")) for q in data}
    hashes = {}
    for arm, source in (("view","view"),("tool","scoped")):
        b = (folder/(source+".jsonl")).read_bytes()
        hashes[arm] = sha(b)
        with TrialDB(read(BASE/"data/sealed_events.json"),"view") as db:
            for q, reply in zip(data, map(json.loads,b.splitlines()), strict=True):
                uid = q["id"]
                if arm == "view":
                    cases[uid][arm] = evaluate_one("view", q, reply, db)
                    continue
                if reply["id"] != uid or reply["question_sha256"] != sha(q["question"].encode()):
                    raise ValueError("question mismatch")
                before, count = db.fingerprint(), db.executions
                result = answer(db,q["question"],reply)
                n, after = db.executions-count, db.fingerprint()
                if before != after:
                    raise RuntimeError("database changed")
                cases[uid][arm] = dict(before=before, after=after, executions=n, result=result,
                                       screen=screen(q,reply,result,n))
    if len({r[a]["before"] for r in cases.values() for a in hashes}) != 1:
        raise ValueError("inconsistent fixture")
    return dict(reply_sha256=hashes,cases=cases)


def main():
    if sys.argv[1:2] == ["generate"]:
        # The frozen runner imports these two inputs into its module. Bind only
        # the new bank and its verifier in this single-purpose CLI process.
        import run_final
        del sys.argv[1]
        run_final.dataset, run_final.verify = dataset, verify
        run_final.main()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--run", type=Path, default=OUT/"raw")
    cli.add_argument("--review", type=Path, default=OUT/"review.json")
    cli.add_argument("--screen", action="store_true")
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        path = OUT/"freeze.json"
        if not path.exists():
            save(path,protocol())
        if read(path)!=protocol():
            raise ValueError("release changed")
        print(sha(path.read_bytes()))
        return
    from score_holdout import finalize
    data = replay(args.run)
    if not args.screen:
        data = finalize(data,read(args.review))
        print(json.dumps(data["summary"], indent=2))
    if args.save:
        save(args.save,data)
    elif args.screen:
        cli.error("use --save with --screen")
    elif data != read(OUT/"scores.json"):
        raise SystemExit("release score mismatch")


if __name__ == "__main__":
    main()
