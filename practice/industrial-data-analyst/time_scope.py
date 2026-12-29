"""Explicit time spans for one simulated UTC+8 reporting week.

A day range includes both calendar days. Clock endpoints are half-open. A
point predicate on an event must use parse_point rather than window.
"""
from datetime import datetime
import re
import unicodedata

from demo import END, START, minute


LO, HI = minute(START), minute(END)
DAY = 1440
YEAR, MONTH = int(START[:4]), int(START[5:7])
WEEK = r"(?:本周|这周|这一周|这个星期|本星期|这星期|本礼拜|本报告周|本周内|统计周|报告周|这一星期|本星期内)"
LEFT = rf"(?:{WEEK}(?:起始(?:时刻)?|起点|左边界|开始(?:时刻)?)|周初|周起点|周报起点|窗口起点)"
RIGHT = rf"(?:{WEEK}(?:终点|截止(?:时刻)?|结束(?:时刻)?|右边界)|周末(?:结束|截止|边界)?|周终|周报终点|窗口终点)"
SEP = r"(?:起?到|起?至|~|[-–—]+)"
JOIN = r"(?:和|与|及|、|或)"
NUM = r"(?:\d{1,2}|[零〇一二两三四五六七八九十]{1,3})"
# Keep 一共 and 四条线 from accidentally selecting Monday and Thursday.
WEEKDAY = r"(?:周|星期|礼拜)([一二三四五六日天1-7])(?!共|条|种|次|个|项|小时|分钟|天内|均|起|样|般)"
DATE = re.compile(
    rf"(?<![:\d])(?:(?P<year>\d{{4}})年)?(?:(?P<month>{NUM})月)?(?P<day>{NUM})"
    rf"(?:日|号|(?=(?:{SEP}|{JOIN})(?:{NUM}月)?{NUM}[日号]))"
    rf"|(?<![:\d])(?:(?P<iso_year>\d{{4}})[-/])?(?P<iso_month>\d{{1,2}})[-/](?P<iso_day>\d{{1,2}})(?!:|\d*分钟|\d*次|\d*小时)"
    rf"|(?P<weekday>{WEEKDAY})"
)
TOD = r"(?:凌晨|清晨|早晨|早上|早|上午|中午|下午|午后|傍晚|晚上|晚间|晚)"
CLOCK = re.compile(
    rf"(?P<period>{TOD})?(?P<hour>{NUM})(?::(?P<digits>\d{{2}})(?!\d|:)"
    rf"|(?:点(?!检)|时(?!长|间))(?P<minutes>半|一刻|三刻|{NUM}分?)?)"
    r"|(?P<midnight>午夜|子夜)"
)
NEXT = r"(?:次日|第二天|隔天|翌日|次天)"
LIMIT = re.compile(
    r"(?P<direction>起始的?|开头的?|最开始的?|最初的?|头|前|最末的?|末尾的?|最后的?|后|首|第一|末)"
    rf"(?P<count>半|\d{{1,4}}|{NUM})?个?(?P<unit>小时|分钟|天|日)"
)
ASK = "请明确所问日期和起止时刻，跨日时请注明结束日期。"
OUTSIDE = "请提供模拟周 12 月 21 日 00:00 至 28 日 00:00 内的有效时间范围。"


def _normalize(source):
    # Avoid changing the text quoted to the user, even when whitespace varies.
    chars, offsets = [], []
    for i, char in enumerate(source):
        for c in unicodedata.normalize("NFKC", char):
            if not c.isspace():
                chars.append(c)
                offsets.append(i)
    return "".join(chars), offsets


def _number(s):
    if s.isdecimal():
        return int(s)
    s = s.replace("两", "二").replace("〇", "零")
    if "十" in s:
        a, _, b = s.partition("十")
        if len(a) > 1 or len(b) > 1 or "十" in b:
            raise ValueError(ASK)
        return (_number(a) if a else 1)*10 + (_number(b) if b else 0)
    return int("".join(str("零一二三四五六七八九".index(c)) for c in s))


def _day(match):
    fields = match.groupdict()
    if fields["weekday"]:
        d = fields["weekday"][-1]
        return LO + ("一二三四五六日".index(d.replace("天","日")) if not d.isdecimal() else int(d)-1)*DAY
    year = int(match["year"] or match["iso_year"] or YEAR)
    month = _number(match["month"] or match["iso_month"] or str(MONTH))
    day = _number(match["day"] or match["iso_day"])
    try:
        date = datetime(year, month, day)
    except ValueError:
        raise ValueError(OUTSIDE) from None
    return minute(date.strftime("%Y-%m-%d 00:00"))


def _clock(match):
    if match["midnight"]:
        return 0
    hour = _number(match["hour"])
    text = match["digits"] or match["minutes"] or "0"
    if text in ("半","一刻","三刻"):
        m = {"半":30, "一刻":15, "三刻":45}[text]
    else:
        m = _number(text.removesuffix("分"))
    period = match["period"]
    if period and hour > 12:
        raise ValueError(ASK)
    if period == "中午" and 3 < hour < 11:
        raise ValueError(ASK)
    if period in ("午后", "下午", "傍晚", "晚上", "晚间", "晚", "中午") and 0 < hour < 12 and not (period == "中午" and hour == 11):
        hour += 12
    if period == "凌晨" and hour == 12:
        hour = 0
    if period in ("晚上", "晚间", "晚") and hour == 12:
        hour = 24
    if m >= 60 or hour > 24 or (hour == 24 and m):
        raise ValueError(ASK)
    return hour*60 + m


def _skip_modifiers(text, p):
    noise = re.compile(r"(?:的|当天|当日|从|早班|夜班|晚班|白班|时段|班次|[:(,])*").match(text, p)
    return noise.end()


def parse_point(text: str) -> int:
    """Read one explicit clock or week boundary. A repeated date is not inferred."""
    text, _ = _normalize(text)
    date = DATE.search(text)
    if date:
        clock = CLOCK.match(text, _skip_modifiers(text, date.end()))
        if clock:
            value = _day(date) + _clock(clock)
            if LO <= value <= HI:
                return value
            raise ValueError(OUTSIDE)
    if re.search(LEFT, text):
        return LO
    if re.search(RIGHT, text):
        return HI
    raise ValueError(ASK)


def _span(anchor, end, match):
    count = match["count"]
    if not count and match["direction"] not in ("第一", "首", "末", "头"):
        raise ValueError(ASK)
    if count == "半" and match["unit"] == "分钟":
        raise ValueError(ASK)
    unit = {"小时":60, "分钟":1, "天":DAY, "日":DAY}[match["unit"]]
    delta = unit//2 if count=="半" else unit*_number(count or "1")
    if not 0 < delta <= end-anchor:
        raise ValueError(ASK)
    if match["direction"].startswith(("最后", "最末", "末", "后")):
        return end-delta, end
    return anchor, anchor+delta


def window(question: str) -> tuple[int, int, str]:
    """Return [start, end) in Unix minutes and the original supporting phrase."""
    text, offsets = _normalize(question)

    def result(lo, hi, left, right):
        if not LO <= lo < hi <= HI:
            raise ValueError(OUTSIDE if min(lo, hi)<LO or max(lo, hi)>HI else ASK)
        return lo, hi, question[offsets[left]:offsets[right-1]+1]

    if re.search(r"上周|下周|上星期|下星期|昨天|今天|明天|前天|后天|上月|下月|最近|过去几天", text):
        raise ValueError(ASK)
    if any(int(y) != YEAR for y in re.findall(r"(\d{4})年", text)):
        raise ValueError(OUTSIDE)
    dates = list(DATE.finditer(text))
    clocks = list(CLOCK.finditer(text))
    if len(dates) > 2 or len(clocks) > 2 or re.search(r"\d+:\d+:\d+", text):
        raise ValueError(ASK)

    if boundary := re.search(rf"{LEFT}{SEP}", text):
        p, base = boundary.end(), LO
        if until := DATE.match(text, p):
            base, p = _day(until), until.end()
        if stop := CLOCK.match(text, p):
            return result(LO, base+_clock(stop), boundary.start(), stop.end())
    if dates:
        first = dates[0]
        day = _day(first)
        begin, p = first.span()
        if len(dates) == 1 and first["weekday"] and first[0].endswith("六"):
            if sun := re.compile(r"(?:、|和|或|与)?[日天]").match(text, p):
                if clocks:
                    raise ValueError(ASK)
                return result(day, day+2*DAY, begin, sun.end())
        clock = CLOCK.match(text, _skip_modifiers(text, p))
        if clock:
            lo = day + _clock(clock)
            link = re.compile(SEP).match(text, clock.end())
            if not link:
                raise ValueError(ASK)
            p = link.end()
            if right := re.compile(RIGHT).match(text, p):
                return result(lo, HI, begin, right.end())
            if next_day := re.compile(NEXT).match(text, p):
                other, p = day+DAY, next_day.end()
            elif second := DATE.match(text, p):
                other, p = _day(second), second.end()
            else:
                other = day
            last = CLOCK.match(text, _skip_modifiers(text, p))
            if not last:
                raise ValueError(ASK)
            hi = other + _clock(last)
            if other == day and hi < lo and last["period"] == "凌晨" and _clock(clock) >= 720:
                hi += DAY
            if (other == day and hi <= lo and not last["period"] and clock["period"] in ("下午", "晚上", "午后")
                    and 0 < _clock(last) < 720):
                hi += 720
            if dates[-1].end() > last.end():
                raise ValueError(ASK)
            return result(lo, hi, begin, last.end())
        if len(dates) == 2:
            last = dates[-1]
            between = text[p:last.start()]
            hi = _day(last)+DAY
            if clocks or not (re.fullmatch(SEP, between) or
                              (re.fullmatch(JOIN, between) and hi == day+2*DAY)):
                raise ValueError(ASK)
            return result(day, hi, begin, last.end())
        if re.match(r"(?:至|~|到(?=\d|次日|星期|周))", text[p:]):
            raise ValueError(ASK)
        if part := LIMIT.match(text, _skip_modifiers(text, p)):
            return result(*_span(day, day+DAY, part), begin, part.end())
        if clocks or re.search(r"凌晨|早晨|早上|上午|下午|傍晚|晚上|夜里|白天|早班|晚班|夜班", text):
            raise ValueError(ASK)
        return result(day, day+DAY, begin, p)

    if clocks or re.search(r"\d+月|\d+:\d+|前半周|后半周|周中|早班|晚班|夜班|工作日|首尾两天|半夜|昨晚|今早|今日|明日|昨日|本周开始前(?:\d+|一)个?小时", text):
        raise ValueError(ASK)
    anchor = re.compile(rf"(?:{WEEK}|周初|周末)(?:开始后|结束前)?(?:的)?")
    for a in anchor.finditer(text):
        if part := LIMIT.match(text, a.end()):
            return result(*_span(LO, HI, part), a.start(), part.end())
    if part := re.search(r"(?:周初|周末)(\d{1,3}|[一二三四五六七八九十两])个?(小时|分钟)", text):
        duration = _number(part[1]) * (60 if part[2] == "小时" else 1)
        if part[0].startswith("周初"):
            return result(LO, LO+duration, part.start(), part.end())
        return result(HI-duration, HI, part.start(), part.end())
    weekend = re.search(r"(?<!到)(?<!至)(?:本|这)?周末(?!结束|截止|边界)", text)
    if weekend:
        return result(HI-2*DAY, HI, weekend.start(), weekend.end())
    return LO, HI, ""
