"""Date parsing and relevance windows."""
from __future__ import annotations

import datetime as dt
import re

try:  # optional
    import dateparser
except Exception:  # pragma: no cover
    dateparser = None

from .store import WEEKDAYS


# ---- date helpers -------------------------------------------------------------------------------
def to_date(s) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(s)[:10]) if s else None
    except Exception:
        return None


def iso_or_none(s):
    d = to_date(s)
    return d.isoformat() if d else None


def parse_weekdays(s):
    if not s:
        return None
    s = str(s).lower().strip()
    if s in ("daily", "everyday", "every day", "all"):
        return "daily"
    if s in ("weekday", "weekdays"):
        return "mon,tue,wed,thu,fri"
    days = [d for d in (x.strip()[:3] for x in re.split(r"[,\s/;-]+", s)) if d in WEEKDAYS]
    return ",".join(dict.fromkeys(days)) or None


def applies_on(row, d: dt.date) -> bool:
    start, end = to_date(row["date_start"]), to_date(row["date_end"])
    if row["weekdays"]:
        if start and d < start:
            return False
        if end and d > end:
            return False
        wd = row["weekdays"]
        return wd == "daily" or WEEKDAYS[d.weekday()] in wd.split(",")
    if start and end:
        return start <= d <= end
    if start:
        return d == start
    return False


def fmt_when(r) -> str:
    """' (2026-11-06..2026-11-08 mon,tue)' for a row's relevance window; '' when it has no dates."""
    if not r["date_start"]:
        return ""
    end = f'..{r["date_end"]}' if r["date_end"] and r["date_end"] != r["date_start"] else ""
    return f' ({r["date_start"]}{end}{" " + r["weekdays"] if r["weekdays"] else ""})'


def question_dates(q: str, now: dt.datetime) -> list[dt.date]:
    """Rule-based date range for the question; [] when it has no recognisable date phrase."""
    ql = q.lower()
    today = now.date()
    if re.search(r"\bthis week\b", ql):
        mon = today - dt.timedelta(days=today.weekday())
        return [mon + dt.timedelta(days=i) for i in range(7)]
    if re.search(r"\bnext week\b", ql):
        mon = today - dt.timedelta(days=today.weekday()) + dt.timedelta(days=7)
        return [mon + dt.timedelta(days=i) for i in range(7)]
    months = {m: i + 1 for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
         "november", "december"])}
    m = re.search(r"\bin (" + "|".join(months) + r")\b", ql)
    if m:
        mo = months[m.group(1)]
        y = min((today.year - 1, today.year, today.year + 1),  # the year in which that month is nearest to today
                key=lambda yr: abs((dt.date(yr, mo, 15) - today).days))
        first = dt.date(y, mo, 1)
        last = (dt.date(y + (mo == 12), mo % 12 + 1, 1) - dt.timedelta(days=1))
        return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    out: list[dt.date] = []
    if re.search(r"\btoday\b|\btonight\b", ql):
        out.append(today)
    if re.search(r"\btomorrow\b", ql):
        out.append(today + dt.timedelta(days=1))
    if re.search(r"\byesterday\b", ql):
        out.append(today - dt.timedelta(days=1))
    for i, name in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]):
        if re.search(rf"\b{name}\b", ql):  # tense is unknown, so take the latest past and the next occurrence
            ahead = (i - today.weekday()) % 7
            out += [today + dt.timedelta(days=ahead), today + dt.timedelta(days=ahead - 7 if ahead else -7)]
    if not out and dateparser is not None:
        try:
            from dateparser.search import search_dates
            found = search_dates(q, settings={"RELATIVE_BASE": now.replace(tzinfo=None),
                                              "PREFER_DATES_FROM": "future"}) or []
            for text, d in found:
                if len(text) >= 4 and re.search(r"\d|today|tomorrow", text.lower()):
                    out.append(d.date())
        except Exception:
            pass
    return sorted(set(out))


def parse_ts(ts: str) -> dt.datetime:
    try:
        return dt.datetime.fromisoformat(ts)
    except Exception:
        return dt.datetime.now()


def conflict_note(r) -> str:
    """Marks an outside value that differs from something the user said."""
    if not r["conflicts_with"]:
        return ""
    return f' [UNCONFIRMED outside claim, differs from the user\'s own statement m{r["conflicts_with"]}]'
