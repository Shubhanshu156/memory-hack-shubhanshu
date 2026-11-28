"""One parser for the memory and cluster ids the model returns."""
from __future__ import annotations

import re


def parse_id(value, kind: str = "m", shown: set[int] | None = None, message_ids: set[str] = frozenset()) -> int | None:
    """kind "m" (memory) or "c" (cluster). Accepts 13, "13" and the prefixed forms "m13", "[m13]" / "c13", "cluster 13".
    Message ids look like memory ids, so a prefixed memory id counts only if it is not a known message id, has no leading
    zero and, when `shown` is given, names a memory that was in the prompt. Anything else gives None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if not isinstance(value, str):
        return None
    v = value.strip().strip("[]").strip().lower()
    if re.fullmatch(r"\d+", v):
        return int(v) or None
    prefix = r"m" if kind == "m" else r"(?:cluster|c)[ _:#-]*"
    m = re.fullmatch(prefix + r"([1-9]\d*)", v)
    if not m or v in message_ids:
        return None
    n = int(m.group(1))
    return n if shown is None or n in shown else None


def parse_ids(values, kind: str = "m", shown: set[int] | None = None, message_ids: set[str] = frozenset()) -> list[int]:
    if not isinstance(values, (list, tuple)):
        values = [values]
    return [i for i in (parse_id(v, kind, shown, message_ids) for v in values) if i is not None]
