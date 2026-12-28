"""Check explicit Chinese reporting constraints. No case IDs or reference rows here."""
import re
import unicodedata
from datetime import datetime, timedelta

from demo import END, START
from tool_agent import validate

FMT = "%Y-%m-%d %H:%M"
WEEK = datetime.strptime(START, FMT), datetime.strptime(END, FMT)
NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
NUMBER = r"([一二两三四五六七八九]|\d{1,4})"
DAY = r"(?:(\d{1,2})月)?(\d{1,2})[日号]"
CLOCK = r"(\d{1,2}):(\d{2})"
SPAN = re.compile(DAY + CLOCK + r"(?:至|到|[-~])(?:次日|(?:" + DAY + r")?)" + CLOCK)


def number(s):
    return NUM[s] if s in NUM else int(s)


def parse_window(text):
    """Recognize explicit windows within the simulated week, reject unsupported dates."""
    left, right = WEEK
    if re.search(r"(?:上周|下周|昨天|明天|上月|下月)", text):
        raise ValueError("relative date outside supported calendar")
    years = re.findall(r"(\d{4})年", text)
    if any(int(year) != left.year for year in years):
        raise ValueError("year outside supported calendar")
    match = SPAN.search(text)
    if match:
        m1, d1, h1, t1, m2, d2, h2, t2 = match.groups()
        start = datetime(left.year, int(m1 or left.month), int(d1), int(h1), int(t1))
        end = datetime(left.year, int(m2 or start.month), int(d2 or d1), int(h2), int(t2))
        if end <= start and d2 is None and "次日" in text:
            end += timedelta(days=1)
        return start, end
    if re.search(CLOCK, text):
        raise ValueError("incomplete time span")
    days = re.findall(DAY, text)
    if len(days) == 1:
        month, day = days[0]
        date = datetime(left.year, int(month or left.month), int(day))
        return date, date + timedelta(days=1)
    if days:
        raise ValueError("ambiguous date interval")
    match = re.search(r"(?:本周|这周)(最后|最初|头|前)" + NUMBER + r"(小时|分钟)", text)
    if match:
        direction, n, unit = match.groups()
        delta = timedelta(minutes=number(n) * (60 if unit == "小时" else 1))
        return (right - delta, right) if direction == "最后" else (left, left + delta)
    if re.search(r"本周|这周|周内", text):
        return left, right
    return None


def unresolved(text):
    if re.search(r"(这|那|上述|前述)(?:[一二两三四几]|\d+)?条(?:产)?线", text) and not re.search(r"[A-D](?:产)?线", text):
        return "lines"
    if re.search(r"超长|长时间|短时|过久", text) and not re.search(r"\d+(?:分钟|小时)", text):
        return "threshold"
    ranking = re.search(r"排(?:个)?名|排行|排名|影响最|最严重|最糟|表现最|孰轻孰重", text)
    if ranking and not re.search(r"时长|时间|分钟|次数|频率|频繁|最久|最长|最短|数量", text):
        return "metric"
    return None


def reconcile(question, name, args):
    """Override only explicit constraints or ask for clarification. Leave a trace upstream."""
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    if name in ("deny_write", "missing_data"):
        return name, args
    gap = unresolved(text)
    if gap:
        return "ask_user", {"slot": gap}
    if name != "report":
        return name, args
    a = dict(args)
    try:
        window = parse_window(text)
    except ValueError:
        return "ask_user", {"slot": "time"}
    if window:
        start, end = window
        if not WEEK[0] <= start < end <= WEEK[1]:
            return "ask_user", {"slot": "time"}
        a["window_start"], a["window_end"] = start.strftime(FMT), end.strftime(FMT)

    # Named filters and requested output dimensions are independent.
    if re.search(r"[A-D](?:产)?线", text):
        scope = list(dict.fromkeys(re.findall(r"[A-D](?=(?:产)?线|[、,和与及])", text)))
        a["lines"] = scope
    elif a.get("lines") and set(a["lines"]) == set("ABCD"):
        a.pop("lines")
    elif a.get("lines"):
        return "ask_user", {"slot": "lines"}

    if re.search(r"(?:只|仅)(?:需)?(?:列|给|返回|显示|输出)(?:不重复的|符合条件的)?(?:产线名称|线名|产线)(?=$|[。;]|,按|,去重)", text):
        a.update(group="line", metrics=[], sort="name")
    elif re.search(r"(?:列|返回|给出|输出)(?:符合的)?(?:产)?线名[、,]", text):
        a["group"] = "line"
    elif len(a.get("lines", [])) == 1 and not re.search(r"各线|每条线|线名|按线|分组", text):
        a["group"] = "none"
        a.pop("sort", None)

    if a.get("group") in ("line", "cause"):
        top = re.search(r"(?:前|最多的?|最少的?|最长的?|最短的?)" + NUMBER + r"(?:条(?:产)?线|个原因|名|种)", text)
        if top:
            a["limit"] = number(top[1])
    validate(name, a)
    return name, a
