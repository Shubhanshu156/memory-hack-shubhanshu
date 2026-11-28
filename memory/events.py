"""Turning app events into text."""
from __future__ import annotations

import json


# ---- rendering messages -------------------------------------------------------------------------
def render_event(msg: dict) -> tuple[str, str, str]:
    """-> (sender, channel_or_recipient, text) for any app event."""
    d = msg.get("data", {}) or {}
    op = msg.get("op", "")
    sender = d.get("from") or d.get("author") or ("user" if msg.get("source") == "user" else msg.get("source", ""))
    where = d.get("channel") or (d.get("to") if isinstance(d.get("to"), str) else ",".join(d.get("to", []) or [])) or ""
    if op == "add_message":
        text = d.get("text", "")
    elif op == "add_email":
        text = f"Email subject: {d.get('subject', '')}. {d.get('body', '')}"
    elif op in ("add_event", "update_event", "cancel_event"):
        text = f"Calendar {op}: " + json.dumps(d, ensure_ascii=False)
    elif op == "rsvp_event":
        text = f"RSVP {d.get('response', '')} for event {d.get('id', '')}. {d.get('note', '') or ''}"
    else:
        text = f"{op}: " + json.dumps(d, ensure_ascii=False)
    return str(sender), str(where), text[:6000]
