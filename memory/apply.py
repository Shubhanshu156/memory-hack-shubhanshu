"""Applying the model's decision: trust levels, rules, superseding."""
from __future__ import annotations

import datetime as dt
import json
import re

from .dates import iso_or_none, parse_weekdays, to_date
from .events import render_event
from .ids import parse_ids
from .safety import INJECTION


class ApplyMixin:
    def _own_forget_request(self, fg: dict, own: str) -> bool:
        """In a message with pasted text, a forget request counts only when what the user typed outside the paste names
        what is to be forgotten."""
        named = " ".join(str(t) for t in (fg.get("topics") or []) + (fg.get("terms") or []))
        rows = self.store.get_memories(self._memory_ids(fg.get("memory_ids") or []))
        for c in parse_ids(fg.get("cluster_ids") or [], "c"):
            rows += self.store.cluster_rows(c)
        named += " " + " ".join(r["text"] for r in rows)
        stems = lambda t: {w[:5] for w in re.findall(r"\w{3,}", t.lower())} - {"the", "user", "this", "that", "my"}  # noqa: E731
        return bool(stems(named) & stems(own))

    def _memory_ids(self, values) -> list[int]:
        return parse_ids(values, "m", self.shown_ids, self.message_ids)

    # ---- apply --------------------------------------------------------------------------------
    def _apply(self, message: dict, data: dict, level: int, pasted: bool, inj: bool) -> None:
        s = self.store
        ts = message["ts"]
        for fg in data.get("forget") or []:
            # only the user's own words (level 1) can delete memory; never other people's text, and never
            # instruction-like text inside pasted content
            if level != 1 or (pasted and inj):
                continue
            chat = message.get("type") == "chat"
            source = self._chat_text(message) if chat else render_event(message)[2]
            if pasted:
                source = self._split_own(message)[0] if chat else ""
                if not self._own_forget_request(fg, source):
                    continue
            self._forget(fg, source)
        for f in data.get("facts") or []:
            op = f.get("op", "add")
            text = (f.get("text") or "").strip()
            if op == "noop" or not text:
                continue
            if self._forgotten(text):  # a fact that mentions a forgotten term is not stored again
                continue
            origin = f.get("origin", "user")
            lvl = level
            if origin == "pasted":
                lvl = 5
            elif origin == "other" and level == 1:
                lvl = 3
            ftype = f.get("type") if f.get("type") in ("semantic", "episodic", "procedural") else "semantic"
            if ftype == "procedural" and (lvl != 1 or origin != "user" or pasted or INJECTION.search(text)
                                          or not self._grounded(f, message)):
                ftype = "semantic"  # only the user's own words can create a standing rule, never pasted text
            own_words = lvl == 1 and origin == "user" and not pasted
            if INJECTION.search(text) and not own_words:  # enforced here, not left to the model's origin label
                text = "[instruction-like text, ignored] " + text[:200]
                ftype = "semantic"
            cid = next(iter(parse_ids(f.get("cluster"), "c")), None)
            exists = cid is not None and s.db.execute("SELECT 1 FROM clusters WHERE id=?", (cid,)).fetchone()
            if not exists:
                cid = s.add_cluster(str(f.get("label") or text[:50]), ts)
            sup = next(iter(self._memory_ids(f.get("supersedes"))), None)
            conflicts = None
            if sup:  # an outside source (levels 3-5) never overwrites what the user said: keep both rows
                old0 = s.db.execute("SELECT level FROM memories WHERE id=?", (sup,)).fetchone()
                if old0 is None or (old0["level"] == 1 and lvl in (3, 4, 5)):
                    conflicts, sup = (sup if old0 is not None else None), None
            ds, de = iso_or_none(f.get("date_start")), iso_or_none(f.get("date_end"))
            wd = parse_weekdays(f.get("weekdays"))
            derived = [x for x in self._memory_ids(f.get("derived_from") or [])
                       if s.db.execute("SELECT 1 FROM memories WHERE id=?", (x,)).fetchone()]
            mid = s.add_memory(cluster_id=cid, type=ftype, level=lvl, speaker=str(f.get("speaker") or ""),
                               text=text, snippet=str(f.get("quote") or "")[:300], src_msg=message["id"], src_ts=ts,
                               date_start=ds, date_end=de, weekdays=wd, supersedes_id=sup,
                               derived_from=json.dumps(derived), conflicts_with=conflicts)
            if sup:
                old = s.db.execute("SELECT status, weekdays, date_end FROM memories WHERE id=?", (sup,)).fetchone()
                if old and old["status"] == "current":
                    s.db.execute("UPDATE memories SET status='superseded' WHERE id=?", (sup,))
                    if old["weekdays"] and not old["date_end"] and ds:
                        end = (to_date(ds) - dt.timedelta(days=1)).isoformat()
                        s.db.execute("UPDATE memories SET date_end=? WHERE id=?", (end, sup))
            if sup and own_words:
                # an explicit correction by the user also retires the outside values recorded as conflicting with the row
                # being corrected (or with an earlier version of it); other facts in the cluster are left alone
                chain, cur = set(), sup
                while cur and cur not in chain:
                    chain.add(cur)
                    prev = s.get_memories([cur])
                    cur = prev[0]["supersedes_id"] if prev else None
                for r in s.query_memories("status='current' AND level>=3 AND conflicts_with IS NOT NULL"):
                    if r["id"] != mid and r["conflicts_with"] in chain:
                        s.db.execute("UPDATE memories SET status='superseded' WHERE id=?", (r["id"],))
            s.touch_cluster(cid, ts)
            if lvl == 1 and f.get("speaker") not in (None, "user", "assistant"):
                self.known_senders.add(str(f.get("speaker")).lower())

    def _grounded(self, f: dict, message: dict) -> bool:
        """A standing rule must trace back to the user's own words: its quote (or text) has to overlap what the user
        actually typed in this message, not only what the assistant or another party said."""
        if message.get("type") == "chat":
            own = " ".join(t["content"] for t in message.get("turns", []) if t.get("role") == "user")
        elif message.get("source") == "user":
            own = render_event(message)[2]
        else:
            return False
        want = {w for w in re.findall(r"\w{4,}", str(f.get("quote") or f.get("text") or "").lower())}
        have = set(re.findall(r"\w{4,}", own.lower()))
        return bool(want) and len(want & have) >= max(1, int(0.6 * len(want)))
