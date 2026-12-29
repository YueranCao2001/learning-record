"""Run with python -m streamlit run app.py from this directory."""
import json
from html import escape
from pathlib import Path
from threading import Lock

import streamlit as st

import chart_views as chart
import live_report
import trial_panel
from case_replay import classify_result, list_cases, replay
from dashboard_data import CAUSES, DAYS, LINES, build_dashboard

HERE = Path(__file__).resolve().parent
ALL = "全部"
VIEWS = {"timeline": "事件明细", "by_line": "产线", "daily": "每日", "by_cause": "原因"}
ROUTES = {"grouped": "分组统计", "scalar": "汇总值", "list": "去重名单", "empty": "空结果",
          "clarify": "需要补充条件", "refuse": "缺少数据或能力", "write": "拒绝写入", "blocked": "调用未通过检查"}


def header():
    st.html(HERE / "app.css")
    left, right = st.columns([2.35, 1], vertical_alignment="center")
    left.html("""
    <div class="brand">
    <div class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
    <div><div class="eyebrow">OPERATIONS　/　2026 W52</div><h1>产线停机分析</h1></div>
    <span class="tag">合成数据 · 只读</span></div>""")
    return right.segmented_control("页面", ("运行看板", "问答回放", "本机提问"),
                                   default="运行看板", key="page", label_visibility="collapsed")


def panel(title, sub):
    st.html(f'<div class="panelhead"><h2>{escape(title)}</h2><small>{escape(sub)}</small></div>')


def notice(title, message):
    st.html(f'<div class="status"><b>{escape(title)}</b>{escape(message)}</div>')


def draw(fig, name):
    st.plotly_chart(fig, key=name, theme=None, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def evidence(result, fingerprint=None):
    st.caption("只读 SQL · 值通过命名参数传入。lo 和 hi 是从 Unix 纪元起算的整数分钟。")
    st.code(result["sql"], language="sql", wrap_lines=True)
    st.code(json.dumps(result["params"], ensure_ascii=False), language="json", wrap_lines=True)
    if fingerprint:
        st.caption("查询前后数据与表结构指纹一致")
        st.code(fingerprint, language=None, wrap_lines=True)


def download(frame, name):
    st.download_button("导出 CSV", chart.csv_bytes(frame), file_name=name+".csv",
                       mime="text/csv", on_click="ignore")


def reset():
    for key in ("first", "last", "line", "cause"):
        st.session_state[key] = {"first": DAYS[0], "last": DAYS[-1]}.get(key, ALL)


def as_day(day):
    return day[5:].replace("-", "/")+"　周"+"一二三四五六日"[DAYS.index(day)]


def kpis(d):
    top = d["by_cause"][0]
    longest = max(d["timeline"], key=lambda r: r["minutes"])
    daily_count = sum(r["stops"] for r in d["daily"])
    leaders = "、".join(r["cause"] for r in d["by_cause"] if r["minutes"] == top["minutes"])
    tiles = [
        ("累计停机", f"{d['minutes']:,}", "产线分钟", f"{len(d['by_line'])} 条产线发生停机"),
        ("区间停机", str(d["stops"]), "次", f"按日分别计数共 {daily_count} 次"),
        ("最长单次停机", str(longest["minutes"]), "分钟",
         f"{longest['line']} 线 · {longest['cause']} · {longest['start'][5:10].replace('-', '/')}"),
        ("时长占比最高", f"{top['minutes']/d['minutes']:.1%}", "",
         f"{leaders} · {top['minutes']} 分钟" if "、" not in leaders else leaders+" 并列"),
    ]
    st.html('<div class="kpis">' + "".join(
        f'<section><small>{label}</small><strong>{val}</strong><em>{unit}</em><footer>{detail}</footer></section>'
        for label, val, unit, detail in tiles) + "</div>")


def charts(d):
    kpis(d)
    a, b = st.columns(2)
    with a.container(key="linepanel"):
        panel("各产线累计时长", "产线分钟 · 仅列有停机的产线")
        draw(chart.lines_chart(d), "lines")
    with b.container(key="daypanel"):
        panel("每日停机趋势", "产线分钟 · 按午夜拆分")
        draw(chart.daily_chart(d), "days")
    a, b = st.columns(2)
    with a.container(key="piepanel"):
        panel("原因构成", "累计分钟 / 时长占比")
        pie, legend = st.columns([.9, 1.1], vertical_alignment="center")
        with pie:
            draw(chart.causes_chart(d), "pie")
        legend.html("".join(
            f"""<div class="keyrow"><i style="background:{chart.COLORS[r['cause']]}"></i>
            <span>{r['cause']}</span><b>{r['minutes']:,}</b><small>{r['minutes']/d['minutes']:.1%}</small></div>"""
            for r in d["by_cause"]))
    with b.container(key="timepanel"):
        panel("停机时间线", "颜色对应原因 · 悬停查看起止时刻")
        draw(chart.timeline_chart(d), "timeline")
    excess = sum(r["stops"] for r in d["daily"]) - d["stops"]
    note = (f"按天相加会多算 {excess} 次。跨午夜的停机在涉及的每一天各计一次，区间内只计一次。"
            if excess else "当前范围内没有停机跨过两个统计日。")
    if len(d["by_line"]) > 1:
        def leaders(key):
            peak = max(r[key] for r in d["by_line"])
            names = "、".join(r["line"] for r in d["by_line"] if r[key] == peak)
            return names + " 线（" + str(peak) + (" 分钟）" if key == "minutes" else " 次）")
        notice("指标对照", f"累计时长最长的是 {leaders('minutes')}，停机次数最多的是 {leaders('stops')}。")
    st.caption(note + " 不同产线可同时停机，时长按产线累加。")


def dashboard():
    left, right, line, cause, clear = st.columns([1, 1, 1, 1.15, .64], vertical_alignment="bottom")
    start = left.selectbox("开始日期 · UTC+8", DAYS, format_func=as_day, key="first")
    end = right.selectbox("结束日期 · 含当天", DAYS, index=6, format_func=as_day, key="last")
    selected = line.selectbox("产线", (ALL, *LINES), format_func=lambda x: x+"产线" if x == ALL else x+" 线", key="line")
    reason = cause.selectbox("停机原因", (ALL, *CAUSES), key="cause")
    clear.button("重置", on_click=reset, key="reset", width="stretch")
    if start > end:
        st.warning("结束日期不能早于开始日期，请重新选择。")
        return
    events = json.loads((HERE/"data/dev_events.json").read_text(encoding="utf-8"))
    d = build_dashboard(events, start, end, LINES if selected == ALL else [selected],
                        CAUSES if reason == ALL else [reason])
    if d["stops"]:
        charts(d)
        with st.container(key="records"):
            title, export = st.columns([4, 1], vertical_alignment="bottom")
            key = title.selectbox("核对图表数据", list(VIEWS), key="dataset", format_func=VIEWS.get)
            frame = chart.table(d[key])
            with export:
                download(frame, f"{key}_{start}_{end}_{selected}_{reason}")
            st.dataframe(frame, hide_index=True, width="stretch", height="auto")
            st.caption("明细时间已截取到所选日期内。未结束的记录暂算至区间右端，不能据此推断设备已恢复。")
    else:
        notice("没有匹配记录", "当前日期、产线和原因组合下查不到停机事件。请调整筛选条件。")
    with st.expander("查看本次筛选的 SQL、绑定参数与数据指纹"):
        st.caption("从 dev_events.json 对应的只读库查询事件。程序按 [开始日零点, 结束日次日零点) 截取时长并分组。")
        evidence(d, d["fingerprint"])


def show_answer(record):
    result = record["result"]
    kind = classify_result(result)
    with st.container(key="insight"):
        panel(ROUTES[kind], f"{record.get('snapshot', 'dev_events.json')}　·　执行查询 {record['executions']} 次")
        st.html(f'<div class="prompt">{escape(record["question"])}</div>')
        if result["action"] != "query":
            notice("未执行查询", result["message"])
        else:
            args = result["args"]
            st.caption(f"查询时段　{args['window_start']} 至 {args['window_end']}　·　不含结束时刻　·　UTC+8")
            if kind == "empty":
                notice("查询完成 · 0 行", "没有符合条件的条目。空名单不等于返回数值 0。")
            elif kind == "scalar":
                for col, label, val in zip(st.columns(len(result["columns"])), result["columns"], result["rows"][0]):
                    col.metric(chart.LABEL[label], val)
    if kind in ("grouped", "list", "scalar"):
        frame = chart.table(result["rows"], result["columns"])
        with st.container(key="answer"):
            if kind == "grouped":
                a, b = st.columns([1.3, 1])
                with a:
                    metrics = result["columns"][1:]
                    metric = (metrics[0] if len(metrics)==1 else
                              st.radio("展示指标", metrics, format_func=chart.LABEL.get, horizontal=True))
                    panel(chart.LABEL[metric], "保留 SQL 返回顺序")
                    draw(chart.answer_chart(result, metric), "answer_plot")
            else:
                b = st.container()
            with b:
                panel("结果表", f"共 {len(frame)} 行")
                st.dataframe(frame, hide_index=True, width="stretch")
                download(frame, record.get("id", "local")+"_answer")
    with st.expander("查看调用过程与查询依据", expanded=True):
        left, right = st.columns(2)
        with left:
            st.caption("原始模型输出 · "+record["model"]["stop"])
            st.code(record["model"]["raw"], language=None, wrap_lines=True)
            if "error" in result:
                st.caption("未通过检查的原因")
                st.code(result["error"], language=None, wrap_lines=True)
            if "args" in result:
                st.caption("核对后的参数")
                st.code(json.dumps(result["args"], ensure_ascii=False, indent=2), language="json", wrap_lines=True)
        with right:
            if result["action"] == "query":
                evidence(result, record.get("fingerprint"))
            else:
                st.caption("本次没有可展示的 SQL 或查询结果。")


def playback():
    mode = st.radio("回放来源", ["开发案例",*trial_panel.TRIALS],horizontal=True,key="trial")
    if mode in trial_panel.TRIALS:
        trial_panel.inspect_trial(mode)
        return
    questions = list_cases()
    uid = st.selectbox("选择开发案例", list(questions), key="case",
                       format_func=lambda k: k+"　"+questions[k].split("？")[0])
    st.caption("回放已保存的 Qwen3-4B 输出，每次重新校验原始快照和完整结果。这里不运行模型，问题自带筛选范围。")
    show_answer(replay(uid))


@st.cache_resource
def device():
    return Lock()


def live():
    st.caption("单次本机推理 · Qwen3-4B-Instruct-2507 · 仅使用 12 月 21 日至 27 日的开发快照。请勿填写真实业务数据。")
    if not live_report.configured():
        st.info("尚未启用本机模型。看板与回放均可离线使用。启用实时提问需要本机 CUDA、固定版本模型和推理依赖，配置见 dashboard.md。")
        return
    scoped = st.toggle("使用最新的受限 SQL 方案", key="use_scoped",
                       help="打开后展示实际执行的 SQL 和筛选依据。关闭时使用 12 月 28 日的历史工具。")
    question = st.text_area("输入停机问题", "本周 A 和 C 两条线因等待物料合计停机多少分钟？只返回合计分钟数。",
                            max_chars=500, key="question")
    if st.button("运行本机模型", type="primary"):
        st.session_state.pop("reply", None)
        lock = device()
        if not lock.acquire(blocking=False):
            st.warning("当前设备正忙，请稍后重试。")
            return
        try:
            with st.spinner("正在加载本地模型并核对参数…"):
                st.session_state.reply = (live_report.ask(question,scoped=True) if scoped
                                          else live_report.ask(question))
                st.session_state.reply_backend = scoped
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
        finally:
            lock.release()
    reply = st.session_state.get("reply")
    if reply and reply["question"] == question and st.session_state.get("reply_backend")==scoped:
        if scoped:
            st.caption(f"开发快照 · 查询 {reply['executions']} 次 · 时间参数为 Unix 分钟 · 本地时间 UTC+8")
            trial_panel.output(reply["result"],reply["model"]["raw"])
        else:
            show_answer(reply)
    else:
        st.session_state.pop("reply", None)


st.set_page_config(page_title="产线停机分析", layout="wide")
page = header()
try:
    if page == "问答回放":
        playback()
    elif page == "本机提问":
        live()
    elif page == "运行看板":
        dashboard()
    else:
        st.info("请选择一个页面。")
except (ValueError, RuntimeError, OSError, KeyError):
    st.error("数据或调用未通过校验，已停止展示。请检查快照和归档是否与代码版本一致。")
