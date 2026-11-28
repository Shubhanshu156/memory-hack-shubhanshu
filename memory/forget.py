"""Forgetting: deletion and the filters that stop restatements."""
from __future__ import annotations

import json
import re

from .ids import parse_ids


class ForgetMixin:
    # ---- forgetting ---------------------------------------------------------------------------
    @staticmethod
    def _word_in(term: str, text: str) -> bool:
        return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I))

    @staticmethod
    def _content_stems(text: str) -> set[str]:
        return {w[:5] for w in re.findall(r"[a-z0-9]{5,}", text.lower())}

    def _topic_in(self, topic: str, text: str) -> bool:
        """The user's own phrase for what was forgotten: its words in the same order, at most two other words in between."""
        ws = re.findall(r"\w{3,}", topic.lower())
        if not ws:
            return False
        gap = r"(?:\W+\w+){0,2}\W+"
        return bool(re.search(r"(?<!\w)" + gap.join(re.escape(w) for w in ws) + r"(?!\w)", text.lower()))

    def _rare(self, word: str) -> bool:
        """A word that at most one live memory uses: it identifies what was forgotten rather than being ordinary vocabulary."""
        n = self.store.db.execute("SELECT count(*) FROM memories WHERE text LIKE ?", (f"%{word}%",)).fetchone()[0]
        return n < 2

    @staticmethod
    def _written_as_name(term: str, source: str) -> bool:
        """The multi-word term appears capitalised in the source: either exactly as the model wrote it with a capital, or
        with every word capitalised (the model often returns names in lower case)."""
        for m in re.finditer(rf"(?<!\w){re.escape(term)}(?!\w)", source, re.I):
            if (m.group(0) == term and any(w[:1].isupper() for w in term.split())) or \
                    all(w[:1].isupper() for w in m.group(0).split()):
                return True
        return False

    def _forgotten(self, text: str, outgoing: bool = False) -> bool:
        """True if the text restates something the user asked to forget. Distinctive values (anything with a digit or an
        id/address character, or a full multi-word name) match on their own. A single name or word matches only together
        with at least one more rare word from the same forgotten fact, so ordinary words and people who are still part of
        other memories do not block unrelated text. With outgoing=True (text going to someone other than the user) the
        generic topic phrase counts too."""
        if not self.forgotten:
            return False
        stems = self._content_stems(text)
        for e in self.forgotten:
            if any(self._word_in(t, text) for t in e["literals"]):
                return True
            if any(self._word_in(t, text) for t in e["names"]):
                return True
            hit = [st for st in e["stems"] & stems if self._rare(st)]
            if len(hit) >= 2:
                return True
            # a name needs support from a different word of the forgotten fact: its own stem does not count
            if any(self._word_in(t, text) and set(hit) - self._content_stems(t) for t in e["words"]):
                return True
            if any(len(t.split()) >= 2 and self._topic_in(t, text) for t in e["topics"]):
                return True  # a multi-word subject the user named is specific enough to block anywhere
            if outgoing and any(self._topic_in(t, text) for t in e["topics"]):
                return True
        return False

    def _redact(self, text: str) -> str:
        """Drop the sentences that restate something forgotten, keep the rest."""
        parts = re.split(r"(?<=[.!?\n])\s+", text)
        return " ".join(x for x in parts if not self._forgotten(x, outgoing=True)).strip()

    def _asked_to_forget(self, question: str) -> list[str]:
        """Forgotten topics the question is about (so the answer does not guess at them)."""
        return sorted(t for t in self.forgotten_topics if self._word_in(t, question))

    def _forget(self, fg: dict, source_text: str = "") -> None:
        s = self.store
        ids = set(self._memory_ids(fg.get("memory_ids") or []))
        for c in parse_ids(fg.get("cluster_ids") or [], "c"):
            ids |= {r["id"] for r in s.cluster_rows(c)}
        # follow derived_from edges: delete facts whose every source is being deleted
        changed = True
        while changed:
            changed = False
            for r in s.db.execute("SELECT id, derived_from FROM memories WHERE derived_from != '[]'").fetchall():
                if r["id"] in ids:
                    continue
                src = json.loads(r["derived_from"] or "[]")
                if src and all(x in ids for x in src):
                    ids.add(r["id"])
                    changed = True
        rows = s.get_memories(sorted(ids))
        src_msgs = {r["src_msg"] for r in rows if r["src_msg"]}
        s.delete_memories(sorted(ids))
        # what the model calls values, sorted by how identifying they really are
        source = " ".join([r["text"] + " " + (r["snippet"] or "") for r in rows] + [source_text])
        topics = {str(t).strip().lower() for t in (fg.get("topics") or []) if len(str(t).strip()) >= 4}
        literals, names, words = set(), set(), set()
        cands = [str(t).strip() for t in (fg.get("terms") or []) if len(str(t).strip()) >= 4]
        for r in rows:  # capitalised or numeric words of the deleted facts are values too
            cands += [w for w in re.findall(r"\w{5,}", r["text"]) if w[0].isupper() or w.isdigit()]
        for sent in re.split(r"(?<=[.!?\n])\s+", source_text):  # names the user typed mid-sentence point at what they mean
            cands += [w for w in re.findall(r"\w{3,}", sent)[1:] if w[0].isupper()]
        for t in cands:
            low = t.lower()
            if low in topics or any(low in tp for tp in topics):
                continue  # a generic subject phrase is not a value
            if re.search(r"\d|[@_/.:-]", t):
                literals.add(low)
            elif len(t.split()) >= 2 and self._written_as_name(t, source):
                names.add(low)  # a full multi-word name or title as written
            elif any(w[:1].isupper() for w in t.split()) and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", source):
                words.add(low)  # a single name: identifying only together with another rare word of the fact
        stems = self._content_stems(source) | self._content_stems(" ".join(topics | literals | names | words))
        stems -= {x for x in stems if not self._rare(x)}  # words other memories still use are ordinary
        self.forgotten_topics |= topics
        if literals or names or words or stems:
            self.forgotten.append({"literals": literals, "names": names, "words": words, "stems": stems, "topics": topics})
        hits = lambda text: self._forgotten(text) or any(self._topic_in(t, text) for t in topics)  # noqa: E731
        # leftovers: facts from the same source messages, and any other memory or event that reveals the same thing
        doomed = [r["id"] for r in s.query_memories() if hits(r["text"] + " " + (r["snippet"] or ""))]
        s.delete_memories(doomed)
        for m in src_msgs:  # what survives from those messages loses its raw quote
            s.db.execute("UPDATE memories SET snippet='' WHERE src_msg=?", (m,))
        s.delete_events_by_msg(list(src_msgs) + [r["msg_id"] for r in s.db.execute(
            "SELECT msg_id, text FROM events").fetchall() if hits(r["text"])])
        # labels are text too: blank any that restate the value, and drop clusters that no longer hold anything
        for c in s.db.execute("SELECT id, label FROM clusters").fetchall():
            if hits(c["label"]) or self._forgotten(c["label"], outgoing=True):
                s.db.execute("UPDATE clusters SET label='' WHERE id=?", (c["id"],))
        s.db.execute("DELETE FROM clusters WHERE id NOT IN (SELECT DISTINCT cluster_id FROM memories)")
        self.known_senders = {x for x in self.known_senders if not hits(x)}
        self.recent = [r for r in self.recent if r["id"] not in src_msgs and not hits(r["text"])]
