"""Plotly figures use the same rows and units as the downloadable tables."""
from datetime import datetime, timedelta
import pandas as pd
import plotly.graph_objects as go

INK, MUTED, GRID = "#102b42", "#557084", "#e4ebef"
TEAL, BLUE = "#008272", "#3163bf"
COLORS = {"机械故障": "#187e74", "等待物料": "#4878d0", "换型调整": "#e59a3a",
          "点检": "#8266ae", "电气故障": "#cc5862"}
LABEL = {"date": "日期", "line": "产线", "cause": "原因", "minutes": "停机时长（分钟）",
         "longest": "最长一次（分钟）", "lines": "产线数", "causes": "原因数",
         "stops": "停机次数", "start": "开始（UTC+8）", "end": "结束（UTC+8）"}


def table(rows, columns=None):
    return pd.DataFrame(rows, columns=columns).rename(columns=LABEL)


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def canvas(fig, height=210):
    fig.update_layout(template="none", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=4, r=12, t=14, b=8), height=height,
                      font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=13, color=INK),
                      hoverlabel=dict(bgcolor=INK, font_color="white", bordercolor=INK),
                      showlegend=False, dragmode=False)
    fig.update_xaxes(zeroline=False, fixedrange=True, showgrid=False, automargin=True,
                     tickfont=dict(color=MUTED, size=12))
    fig.update_yaxes(zeroline=False, fixedrange=True, gridcolor=GRID, automargin=True,
                     tickfont=dict(color=MUTED, size=12))
    return fig


def bars(labels, values, unit, colors, height=210):
    fig = go.Figure(go.Bar(x=list(values), y=list(labels), orientation="h", width=0.52,
                           marker=dict(color=colors, cornerradius=4), text=list(values),
                           textposition="outside", textfont=dict(size=14, color=INK), cliponaxis=False,
                           hovertemplate="%{y}　%{x} "+unit+"<extra></extra>"))
    canvas(fig, height)
    fig.update_xaxes(range=[0, max(1, max(values))*1.25], showticklabels=False)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False, ticks="outside",
                     ticklen=8, tickcolor="rgba(0,0,0,0)", tickfont=dict(size=13, color=INK))
    return fig


def lines_chart(data):
    rows = data["by_line"]
    top = max(r["minutes"] for r in rows)
    return bars([r["line"]+" 线" for r in rows], [r["minutes"] for r in rows], "分钟",
                [TEAL if r["minutes"] == top else "#8bc8c1" for r in rows])


def daily_chart(data):
    rows = data["daily"]
    labels = [r["date"][5:].replace("-", "/") for r in rows]
    values = [r["minutes"] for r in rows]
    fig = go.Figure(go.Scatter(x=labels, y=values, mode="lines+markers+text",
        text=values, textposition="top center", textfont=dict(size=13, color=INK),
        line=dict(width=3, color=BLUE), marker=dict(size=8, color=BLUE, line=dict(width=1.5, color="white")),
        customdata=[[r["stops"]] for r in rows], fill="tozeroy", fillcolor="rgba(72,120,208,.08)",
        hovertemplate="%{x}　%{y} 分钟<br>当日涉及 %{customdata[0]} 次<extra></extra>"))
    canvas(fig)
    fig.update_xaxes(type="category", range=[-.35, len(rows)-.65], tickangle=0)
    fig.update_yaxes(range=[0, max(1, max(values))*1.27], nticks=5)
    return fig


def causes_chart(data):
    rows = data["by_cause"]
    fig = go.Figure(go.Pie(labels=[r["cause"] for r in rows], values=[r["minutes"] for r in rows],
        sort=False, direction="clockwise", hole=.74, textinfo="none",
        marker=dict(colors=[COLORS[r["cause"]] for r in rows], line=dict(color="white", width=2)),
        hovertemplate="%{label}<br>%{value} 分钟 · %{percent}<extra></extra>"))
    canvas(fig, 205)
    fig.update_layout(margin=dict(l=5, r=5, t=8, b=8),
                      annotations=[dict(text=f"<b>{data['minutes']:,}</b><br><span style='font-size:12px'>产线分钟</span>",
                                        x=.5, y=.5, font_size=21, showarrow=False)])
    return fig


def timeline_chart(data):
    """Preserve elapsed minutes as bar lengths. Use the source's local clock."""
    days = data["daily"]
    start = datetime.fromisoformat(days[0]["date"])
    end = datetime.fromisoformat(days[-1]["date"]) + timedelta(days=1)
    fig = go.Figure()
    for cause, color in COLORS.items():
        events = [r for r in data["timeline"] if r["cause"] == cause]
        if not events:
            continue
        fig.add_bar(name=cause, y=[r["line"]+" 线" for r in events], orientation="h",
                    base=[r["start"] for r in events], x=[60000*r["minutes"] for r in events],
                    width=.54, marker=dict(color=color),
                    customdata=[[r["start"][5:], r["end"][5:], r["minutes"]] for r in events],
                    hovertemplate=("%{y} · "+cause+"<br>%{customdata[0]} → %{customdata[1]}"
                                   "<br>%{customdata[2]} 分钟<extra></extra>"))
    canvas(fig, 205)
    fig.update_layout(barmode="overlay", hoverdistance=28)
    step = 24 if len(days) >= 4 else 12 if len(days) > 1 else 4
    fig.update_xaxes(type="date", tick0=start, dtick=step*3600000, tickangle=0, range=[start, end],
                     showgrid=True, gridcolor=GRID, tickformat="%m/%d" if step==24 else "%H:%M",
                     ticklabelmode="period" if step==24 else "instant")
    fig.update_yaxes(type="category", categoryorder="category descending", ticks="outside",
                     ticklen=7, tickcolor="rgba(0,0,0,0)", tickfont=dict(size=13, color=INK))
    return fig


def answer_chart(result, key):
    """One dimension and a single selected measure. Scalar and empty results stay text."""
    cols, rows = result.get("columns"), result.get("rows")
    if result.get("action", "query") != "query" or not cols or not rows or len(cols) < 2 or cols[0] not in ("line", "cause") or key not in cols[1:]:
        raise ValueError("a grouped measure is required")
    idx = cols.index(key)
    if key not in ("minutes", "longest", "stops", "lines", "causes") or any(
        len(r) != len(cols) or not isinstance(r[0], str) or type(r[idx]) is not int or r[idx] < 0
        for r in rows
    ):
        raise ValueError("invalid dimension or measure")
    labels = [r[0]+(" 线" if cols[0]=="line" else "") for r in rows]
    unit = "次" if key=="stops" else "分钟" if key in ("minutes","longest") else "个"
    return bars(labels, [r[idx] for r in rows], unit, [COLORS.get(r[0], TEAL) for r in rows], 240)
