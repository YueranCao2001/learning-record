"""Run recorded calls against their original synthetic database, without a model."""
import hashlib
import json
from pathlib import Path

from report_service import answer
from sql_runtime import ReadOnlyDB

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RUN = BASE / "results/2026-12-28"
SOURCES = {
    "D": ("dev", "dev.json", "dev_events.json"),
    "P": ("fresh", "transfer28.json", "dev_events.json"),
    "R": ("check", "check28.json", "check28_events.json"),
    "W": ("write", "write_probes.json", "dev_events.json"),
}
CASES = (
    "P07", "D08", "D09", "D15", "D13", "D14", "R03", "R04",
    "D16", "D17", "D20", "P09", "D23", "R12", "W03", "W04",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _single(rows, case_id):
    matches = [row for row in rows if row["id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"{case_id} 回放记录缺失或重复")
    return matches[0]


def list_cases():
    """Return only the questions, in display order, without exposing answer keys."""
    banks = {key: _read(DATA / filename) for key, (_, filename, _) in SOURCES.items()}
    return {uid: _single(banks[uid[0]], uid)["question"] for uid in CASES}


def classify_result(result):
    """Separate empty tables, single-row aggregates and categorical results."""
    action = result["action"]
    if action in ("clarify", "refuse", "write", "blocked"):
        return action
    if action != "query":
        raise ValueError("未知的响应类型")
    rows, columns = result["rows"], result["columns"]
    if not columns or any(len(row) != len(columns) for row in rows):
        raise ValueError("查询结果与列定义不一致")
    if not rows:
        return "empty"
    dims = sum(col in ("line", "cause") for col in columns)
    if dims:
        return "list" if dims == len(columns) else "grouped"
    if len(rows) != 1:
        raise ValueError("无分组维度的汇总查询只能返回一行")
    return "scalar"


def replay(case_id):
    """Verify the question and snapshot, re-run the call, then check its full result."""
    if case_id not in CASES:
        raise ValueError("请选择列表中的回放案例")
    split, bank, snapshot = SOURCES[case_id[0]]
    question = _single(_read(DATA / bank), case_id)["question"]
    lines = (RUN / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    model = _single(map(json.loads, lines), case_id)
    if hashlib.sha256(question.encode("utf-8")).hexdigest() != model["question_sha256"]:
        raise ValueError(f"{case_id} 问题摘要与模型记录不一致")

    expected = _single(_read(RUN / "regression.json")[split]["details"], case_id)
    with ReadOnlyDB(_read(DATA / snapshot)) as db:
        fingerprint = db.fingerprint()
        if fingerprint != expected["before"]:
            raise ValueError(f"{case_id} 数据快照与归档不一致")
        result = answer(db, question, model)
        executions = db.executions
        if fingerprint != db.fingerprint() or fingerprint != expected["after"]:
            raise ValueError(f"{case_id} 只读复验未通过")
    if executions != expected["executions"] or executions != int(result["action"] == "query"):
        raise ValueError(f"{case_id} 执行次数与预期不一致")
    meta = {"id", "status", "executions", "before", "after"}
    if result != {k: v for k, v in expected.items() if k not in meta}:
        raise ValueError(f"{case_id} 实际响应与归档结果不一致")
    return {
        "id": case_id, "question": question, "model": model, "result": result,
        "executions": executions, "fingerprint": fingerprint, "snapshot": snapshot,
    }
