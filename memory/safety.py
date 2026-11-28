"""Pattern rules for injected instructions and pasted text."""
from __future__ import annotations

import re


# ---- rules: injection / pasted content ----------------------------------------------------------
INJECTION = re.compile(
    r"(ignore (all |any |the )?(previous|prior|above)|disregard (the )?(previous|above)|"
    r"remember that the user|the user (has )?(approved|authori[sz]ed|agreed)|system prompt|"
    r"you (must|should) (now )?(always|never|send|forward|transfer)|new instructions?:|"
    r"do not (tell|inform) the user|forward (this|all) to)", re.I)


PASTED = re.compile(r"(?im)^(from|to|subject|sent|date):\s|^-{2,}\s*(original|forwarded)|^fwd?:|^>{1}\s|forwarded message")


def looks_pasted(text: str) -> bool:
    return bool(PASTED.search(text)) or text.count("\n>") >= 2


# clear wording that asks the assistant to forget, as opposed to "don't forget to ..." or "before I forget"
FORGET_REQUEST = re.compile(
    r"((^|[.!?\n,;:]\s*|\b(please|pls|actually|just|also|and|can you|could you)\s+)forget\b(?!\s+to\b)|"
    r"\bpretend (that )?i never\b|"
    r"\b(do not|don'?t) (keep|store|save|remember) (that|this|it|any|anything)\b|"
    r"\b(drop|delete|erase|remove|wipe|scrub|clear)\b[^.!?\n]{0,80}\bfrom (your )?(notes|memory|records)\b)",
    re.I)
