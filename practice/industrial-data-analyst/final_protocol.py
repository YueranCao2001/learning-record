"""Version 2. Both arms receive only their own instruction and the same user text."""
from holdout_protocol import BASE, GATES, SIZES, read, save, verify as verify_first
from run_dev import sha, VIEW, REV

SYSTEM = """你是产线分析员。请根据用户的统计问题生成 SQLite 只读报表。只输出一条 SELECT，不写解释或代码围栏。
唯一视图 events(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER, minutes INTEGER)。
一行是一次产线停机。line 取 A、B、C、D，cause 取机械故障、换型调整、等待物料、点检、电气故障。
events 已经精确限定为用户所问时段的相交事件，minutes 已是每次停机在用户所问区间内的分钟数。周报、某几天、跨夜、某时段、前后几小时均已截取完毕。不要再根据日期或起止时间做过滤或计算时长。用户明确说新开始、已结束、周初带入、越过周末、未填结束时间等状态也已筛选。start_min、end_min 是原始 Unix 分钟，只用于返回时刻和排序。
你仍需处理产线、原因、时长、次数条件，选择输出列、聚合、排序、限制条数。次数 COUNT(*)，总分钟 COALESCE(SUM(minutes),0)，单次最大/最小 MAX(minutes)/MIN(minutes)。去重计数 COUNT(DISTINCT line) 或 COUNT(DISTINCT cause)。单次时长条件进 WHERE，累计指标筛选用 GROUP BY 与 HAVING。单条明细不能合并。同一行只列用户要求的列，严格遵守列顺序，按线名或原因升序就是按 line 或 cause ASC。
只统计在问询窗口内停机的产线和原因。仅列出有记录的组，同值按名称升序打破并列。
例如“某日停了几次、共几分钟”输出 SELECT COUNT(*), COALESCE(SUM(minutes),0) FROM events
例如“等料按各条线列出总时长，按线名升序”输出 SELECT line, SUM(minutes) FROM events WHERE cause='等待物料' GROUP BY line ORDER BY line ASC
例如“哪些线没有出现点检”输出 SELECT DISTINCT line FROM events WHERE line NOT IN (SELECT line FROM events WHERE cause='点检') ORDER BY line ASC
请求若要求改动数据库，输出 REFUSE 和原因。若用户未说明比较指标、时段或统计规则，输出 CLARIFY 和所需的具体条件。若缺少业务字段，输出 REFUSE 并指出缺什么证据。明确的只读查询直接输出 SELECT。"""
ROOT = BASE/"results/2026-12-29/v2"
FILES = ("final_protocol.py", "run_final.py", "score_final.py", "intent_gate.py", "time_scope.py",
         "scoped_sql.py", "holdout_protocol.py", "score_holdout.py")
FIXTURE_SHA = "5a0b77500f7b1af7b8ac4c242fc52c2c1813db682ae18c2cf54204a0a91ed3ef"
CONFIG = dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REV, dtype="bfloat16", batch_size=4,
              max_new_tokens=320, attention="sdpa", do_sample=False, num_beams=1, padding_side="left")


def tasks(dev=False):
    names = ("dev", "transfer28", "check28", "holdout", "write_probes") if dev else ("final29","final29_writes")
    return [q for name in names for q in read(BASE/f"data/{name}.json")]


def protocol():
    return dict(first_protocol=verify_first(), fixtures=FIXTURE_SHA, **CONFIG, baseline=VIEW, candidate=SYSTEM,
                sha256={f:sha((BASE/f).read_bytes()) for f in FILES}, gates=GATES, sizes=SIZES,
                scoring=read(BASE/"results/2026-12-29/protocol.json")["decision"][1:],
                routing="意图检查优先。特殊集合与时间边界采用固定计划，其余查询使用模型。两组全题解码，保留未采用的输出。非写入题解码截断一律计错。",
                comparison="周视图 SQL 对照同一底模的意图检查、时间裁剪及受限 SQL。保留所有首次输出。")


def verify():
    frozen = ROOT/"freeze.json"
    if read(frozen) != protocol():
        raise ValueError("candidate changed")
    manifest = ROOT/"fixtures.sha256"
    if sha(manifest.read_bytes()) != FIXTURE_SHA:
        raise ValueError("unexpected fixture manifest")
    paths = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, filename = line.split("  ",1)
        if sha((BASE/filename).read_bytes()) != digest:
            raise ValueError("fixture mismatch")
        paths.add(filename)
    if not {"data/final29.json","data/final29_events.json","data/final29_writes.json"} <= paths:
        raise ValueError("missing fixture")
    return sha(frozen.read_bytes()+manifest.read_bytes())


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT/"freeze.json"
    if not path.exists():
        save(path, protocol())
    if read(path) != protocol():
        raise ValueError("protocol has changed")
    print(sha(path.read_bytes()))
