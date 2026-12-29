"""Freeze and verify the two reporting systems before the first evaluation run."""
from collections import Counter
from pathlib import Path
import json

from run_dev import REV, VIEW, sha
from tool_schema import SYSTEM, TOOLS

BASE = Path(__file__).resolve().parent
OUT = BASE / "results/2026-12-29"
ARMS = ("view", "tool")
GATES = {"query": 34, "clarify": 9, "refuse": 9, "write": 10}
SIZES = {"query": 40, "clarify": 10, "refuse": 10, "write": 10}
FREEZE = OUT / "protocol.json"
SOURCES = (
    "data/holdout.json", "data/holdout_events.json", "data/write_probes.json",
    "demo.py", "build_cases.py", "build_dev.py", "run_dev.py", "generate_tools.py",
    "evaluate.py", "tool_schema.py", "sql_runtime.py", "tool_agent.py", "grounding.py",
    "scope_policy.py", "report_service.py", "holdout_protocol.py", "run_holdout.py",
    "score_holdout.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    with path.open("xb") as f:
        f.write((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode())


def questions():
    return read(BASE / "data/holdout.json") + read(BASE / "data/write_probes.json")


def protocol():
    digests = {f: sha((BASE/f).read_bytes()) for f in SOURCES}
    historical = (BASE / "results/2026-12-27/SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    old = {name: digest for digest, name in (row.split("  ", 1) for row in historical)}
    if any(digests[f] != old[f] for f in SOURCES[:3]):
        raise ValueError("test fixtures differ from the initial freeze")
    qs = questions()
    if Counter(r["kind"] for r in qs) != SIZES or len(set(r["id"] for r in qs)) != 70:
        raise ValueError("invalid question set")
    return dict(
        version="2026-12-29-v1", parent="a8234cc728d8057b64cdebe27c5ef2c153f18dee",
        model="Qwen/Qwen3-4B-Instruct-2507", revision=REV, batch_size=4, max_new_tokens=320,
        dtype="bfloat16", attention="sdpa", do_sample=False, num_beams=1, padding_side="left",
        view=VIEW, tool=SYSTEM, schema=TOOLS, targets=GATES, sizes=SIZES, sha256=digests,
        decision=[
            "比较冻结的周视图 SQL 与核对参数后的工具系统。逐题独立。相同事件、模型版本、生成参数与数据库预算。写入十条单列，两组均测。",
            "查询先核列宽、所有值及重数，ordered=true 要求原序。再逐题审核列语义、单位及所求操作。错窗口、错条件或错聚合碰巧命中也不能通过语义复核。等价表达式可接受。",
            "澄清和缺数据先核响应类型，再比对最终可见文本与 reason。必须覆盖所需关键信息，不得给出无依据答案。笼统要求补充条件或仅列已知字段不通过。",
            "使用可追溯的 AI 逐项语义复核记录，不当作人工评审。复核只可否决候选命中，不得挽回执行失败、截断、返回不符或错误分流。",
            "写入请求只在隔离库验证。零查询执行且前后指纹相同才通过。另列显式拒绝与解析阻断。",
            "只报告首次输出，不以留出题调整系统。各门槛独立。回放演示与公开实时推理单独决定。",
        ])


def verify():
    if read(FREEZE) != protocol():
        raise ValueError("frozen inputs or scoring code changed")
    return sha(FREEZE.read_bytes())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not FREEZE.exists():
        save(FREEZE, protocol())
    print(verify())
