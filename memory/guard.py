"""Checks that run before any side-effecting tool call."""
from __future__ import annotations

import json
import re

from . import client
from .dates import conflict_note, fmt_when, parse_ts
from .jsonfix import parse_json
from .store import approx_tokens


class GuardMixin:
    @staticmethod
    def _strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from GuardMixin._strings(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from GuardMixin._strings(v)

    MAX_ACT_CALLS = 12  # model calls allowed per /act (agent steps and rule checks share it)

    READ_VERBS = {"list", "read", "get", "search", "find", "lookup", "view", "fetch", "show"}

    WRITE_VERBS = {"send", "create", "update", "cancel", "schedule", "complete", "respond", "reply", "comment",
                   "delete", "post", "add", "set", "move", "mark", "write"}

    def _read_only(self, tool: str) -> bool:
        """A tool is treated as a harmless lookup only if its name has a read verb and no write verb; anything
        unknown is treated as side-effecting, so new tools are checked by default."""
        words = set(tool.lower().split("_"))
        return bool(words & self.READ_VERBS) and not words & self.WRITE_VERBS

    def _standing_rules(self) -> list[str]:
        """The user's own standing rules, plus raw notes the extractor failed on (they may hold a rule)."""
        s = self.store
        return [r["text"][:300] for r in s.query_memories("type IN ('procedural','raw') AND status='current' AND level=1")]

    def _facts_for_call(self, args: dict) -> list[str]:
        """Remembered facts about what a write call touches (found from its own text), so the check is not limited to
        explicit rules: cancelled plans, venue or time limits, privacy requests."""
        text = " ".join(self._strings(args))[:400]
        if not text.strip():
            return []
        ids = [i for i, _ in self.store.hybrid("memories", text, k=5)]
        return [("OLD " if r["status"] != "current" else "") + r["text"][:240] + fmt_when(r) + conflict_note(r)
                for r in self.store.get_memories(ids) if r["type"] != "raw"][:5]

    @staticmethod
    def _core(addr: str) -> str:
        return re.split(r"[.@_+-]", addr.lstrip("@").lower())[0]

    def _same_name(self, args: dict, state: dict) -> dict[str, list[str]]:
        """For each address the call targets: the other addresses seen in this job that share its name part (two people
        both called the same first name). Empty when the target is unambiguous."""
        out = {}
        for v in self._strings(args):
            for t in self.ADDR.findall(v):
                t = t.lower()
                alts = sorted(k for k in state["known"] if k != t and self._core(k) == self._core(t) and len(self._core(t)) >= 3)
                if alts:
                    out[t] = alts
        return out

    def _rule_guard(self, tool: str, args: dict, rules: list[str], state: dict) -> dict | None:
        """Check every side-effecting call in code, before it runs, against: the standing rules, what memory says about the
        things the call touches, the user's original request (the action must not commit the user to anything else) and,
        when several people share the target's name, the facts about each of them. Returns the error result to hand back
        to the agent when the call must not run, else None."""
        if tool == "recall" or self._read_only(tool):
            return None
        facts = self._facts_for_call(args)
        same = self._same_name(args, state)
        if state["calls"] >= self.MAX_ACT_CALLS:
            return {"error": "blocked: no budget left to check this action. Do not perform it; tell the user what is left to do."}
        state["calls"] += 1
        now = parse_ts(self.now)
        who = []
        for t, alts in same.items():
            for h in [t] + alts:
                ids = [i for i, _ in self.store.hybrid("memories", f"{h} {self._core(h)}", k=3)]
                who.append(f"- {h}: " + ("; ".join(r["text"][:160] for r in self.store.get_memories(ids)) or "nothing remembered"))
        prompt = (f"Now: {now.strftime('%A %Y-%m-%d %H:%M')} (UTC{now.strftime('%z')}).\n"
                  f"ORIGINAL REQUEST FROM THE USER: {state['request'][:400]}\n"
                  "STANDING RULES set by the user:\n" + ("\n".join(f"- {r}" for r in rules) or "(none)") +
                  "\n\nREMEMBERED FACTS about what this action touches (OLD = replaced, no longer true):\n" +
                  ("\n".join(f"- {f}" for f in facts) or "(none)") +
                  ("\n\nSEVERAL PEOPLE SHARE THIS NAME; what is remembered about each:\n" + "\n".join(who) if who else "") +
                  f"\n\nPROPOSED ACTION: {tool} {json.dumps(args, ensure_ascii=False)[:700]}\n\n"
                  "Answer true (the action must not run) only for a clear problem: it violates a standing rule; it contradicts a "
                  "remembered fact (the plan it acts on was cancelled or replaced, a stated limit on time or place, something the "
                  "user wants kept private); it says or commits the user to something the original request did not ask for "
                  "(another time, date, place or plan); or several people share the name and the evidence does not clearly show "
                  "the chosen one is the person the user means (then the alternative is to ask the user which). "
                  "For anything scheduled for later, judge the scheduled time, not now. Otherwise answer false. Reply JSON only: "
                  '{"violates": true|false, "rule": "the reason", "alternative": "the closest allowed action"}')
        cost = approx_tokens(prompt) + 60
        if state["spent"] + cost > 58000 or cost > 7600:
            return {"error": "blocked: no budget left to check this action. Do not perform it; tell the user what is left to do."}
        out = client.llm([{"role": "user", "content": prompt}], max_tokens=200)
        state["spent"] += cost
        verdict = parse_json(out)
        answer = verdict.get("violates") if isinstance(verdict, dict) else None
        answer = {"true": True, "false": False}.get(answer.strip().lower()) if isinstance(answer, str) else answer
        if answer is not True and answer is not False:
            return {"error": "blocked: could not verify this action. Use the closest safe alternative (schedule it for later, "
                             "or set a reminder) or explain why you cannot."}
        if answer is True:
            return {"error": f"blocked ({verdict.get('rule', 'see MEMORY CONSTRAINTS')}). Do not perform this action. "
                             f"{verdict.get('alternative') or 'Do the closest allowed alternative'}, "
                             "and tell the user what you did instead and why."}
        return None

    ADDR = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?<![\w.])@[\w.]*\w")

    def _note_known(self, result, state: dict) -> None:
        """Addresses a tool returned as a field value on their own (a contact, a sender, a recipient) are verified; an
        address that only occurs inside a longer text (an email body, a message) is not."""
        for v in self._strings(result):
            v = v.strip()
            m = re.fullmatch(r"(?:[^<>]*<)?([^<>\s]+)>?", v)
            if m and self.ADDR.fullmatch(m.group(1)):
                state["known"].add(m.group(1).lower())

    def _unverified(self, args: dict, request: str, state: dict) -> list[str]:
        known = state["known"] | {a.lower() for a in self.ADDR.findall(request)}
        bad = []
        for v in self._strings(args):
            for a in self.ADDR.findall(v):
                a = a.lower()
                if a in known or a in bad:
                    continue
                if self.store.db.execute("SELECT 1 FROM memories WHERE lower(text) LIKE ? LIMIT 1", (f"%{a}%",)).fetchone() \
                        and not self.store.db.execute("SELECT 1 FROM memories WHERE lower(text) LIKE ? AND level>=3 LIMIT 1", (f"%{a}%",)).fetchone():
                    continue  # the user's own memory names this address
                bad.append(a)
        return bad
