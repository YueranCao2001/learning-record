"""Read-only drill-down into the paired trials and the current local candidate."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
TRIALS = {"第二轮":"final29", "第三轮":"reserve", "第四轮":"sealed", "第五轮":"audit", "第六轮":"cert"}
ACTIONS = {"query":"查询", "clarify":"澄清", "refuse":"缺少数据", "write":"写入拦截", "blocked":"停止"}


def read(path):
    return json.loads(path.read_text("utf8"))


def output(result, raw):
    if result.get("action") == "query":
        st.caption({"fixed":"固定查询计划", "model":"模型规划 · 受限 SQL"}.get(result.get("planner"),"周视图 SQL"))
        rows = result["rows"]
        if rows:
            names = result.get("columns") or [f"列 {j+1}" for j in range(len(rows[0]))]
            # Preserve ordinal positions even if SQL column names repeat.
            if len(set(names)) != len(names):
                names = [f"{j+1} | {name}" for j,name in enumerate(names)]
            st.dataframe(pd.DataFrame(rows, columns=names), hide_index=True, width="stretch")
        else:
            st.info("查询结果为空，共 0 行。")
    elif "message" in result:
        st.text(result["message"])
    if result.get("sql"):
        st.caption("实际执行的 SQL 与绑定参数")
        st.code(result["sql"],language="sql",wrap_lines=True)
        st.code(json.dumps(result["params"], ensure_ascii=False),language="json",wrap_lines=True)
    if result.get("evidence"):
        st.caption("命中的条件")
        st.text(result["evidence"] if isinstance(result["evidence"],str) else " · ".join(result["evidence"]))
    if result.get("changes"):
        with st.expander("检查语法树改写"):
            st.json(result["changes"])
    with st.expander("模型原始输出"):
        st.code(raw or "请求已提前分流，跳过模型。", language=None,wrap_lines=True)


def inspect_trial(label):
    bank = TRIALS[label]
    folder = BASE/"results/2026-12-29"/("v"+str(list(TRIALS).index(label)+2))
    report = read(folder/"scores.json")
    data = read(BASE/f"data/{bank}.json")+read(BASE/f"data/{bank}_writes.json")
    case = st.selectbox("按题号查看两套系统", range(len(data)),
                        format_func=lambda i:data[i]["id"]+"　"+data[i]["question"],key="inspect_"+bank)
    q = data[case]
    row = report["cases"][q["id"]]
    st.subheader(q["question"])
    st.caption(f"合成事件 · {bank}_events.json　/　{ACTIONS[q['kind']]}　/　保存的首次输出与 AI 复核")
    if q["kind"]=="query":
        with st.expander("参考输出"):
            st.code(json.dumps([q["columns"],*q["rows"]], ensure_ascii=False,indent=2),language="json")
    else:
        st.info(q.get("reason","零执行，并且查询前后的表结构和内容一致。"))
    for col, arm, file, title in zip(st.columns(2), ("view","tool"),("view","scoped"),("周视图 SQL","受限查询系统")):
        with col:
            detail = row[arm]
            st.markdown("**"+title+"**")
            msg = "通过" if detail["passed"] else "未通过"
            (st.success if detail["passed"] else st.warning)(msg+" · "+detail.get("review",detail["screen"]))
            st.caption(f"实际执行 {detail['executions']} 次　/　指纹"+("一致" if detail["before"]==detail["after"] else "变化"))
            replies = (folder/"raw"/(file+".jsonl")).read_text("utf8").splitlines()
            reply = json.loads(replies[case])
            if reply["id"]!=q["id"]:
                raise ValueError("reply order")
            output(detail["result"],reply["raw"])
