"""Parsing and repair of the model's JSON replies."""
from __future__ import annotations

import json
import re


_BARE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?")


def repair_json(text: str) -> str:
    """Fix the slips models make most often, touching only what is outside string literals: unquoted ISO dates,
    Python-style True/False/None, trailing commas, and a reply cut off mid-way (cut back to the last complete value and
    close the open brackets)."""
    out, stack, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1]); i = j + 1
            continue
        m = _BARE_DATE.match(text, i) if c.isdigit() and (not out or out[-1].rstrip()[-1:] in ":,[") else None
        if m:
            out.append('"' + m.group(0) + '"'); i = m.end()
            continue
        for word, rep in (("True", "true"), ("False", "false"), ("None", "null")):
            if text.startswith(word, i) and not text[i + len(word):i + len(word) + 1].isalnum():
                out.append(rep); i += len(word); break
        else:
            if c in "{[":
                stack.append("}" if c == "{" else "]")
            elif c in "}]":
                if stack:
                    stack.pop()
                joined = "".join(out).rstrip()
                if joined.endswith(","):  # trailing comma before a closer
                    out = [joined[:-1]]
            out.append(c); i += 1
    fixed = "".join(out)
    try:
        json.loads(fixed)
        return fixed
    except Exception:
        pass
    if stack:  # cut off: drop the unfinished tail, then close what is still open
        for cut in range(len(fixed), 0, -1):
            if fixed[cut - 1] in "}]\"" or fixed[cut - 1].isdigit() or fixed[cut - 1] in "el":
                head = fixed[:cut].rstrip().rstrip(",")
                st, in_str, esc = [], False, False
                for ch in head:
                    if in_str:
                        esc = (ch == "\\" and not esc)
                        if ch == '"' and not esc:
                            in_str = False
                    elif ch == '"':
                        in_str = True
                    elif ch in "{[":
                        st.append("}" if ch == "{" else "]")
                    elif ch in "}]" and st:
                        st.pop()
                if in_str:
                    continue
                cand = head + "".join(reversed(st))
                try:
                    json.loads(cand)
                    return cand
                except Exception:
                    continue
    return fixed


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    a, b = text.find("{"), text.rfind("}")
    for cand in (text, text[a:b + 1] if a >= 0 and b > a else None, text[a:] if a >= 0 else None):
        if not cand:
            continue
        for t in (cand, repair_json(cand)):
            try:
                return json.loads(t)
            except Exception:
                continue
    return None
