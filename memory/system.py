"""MemorySystem: shared state plus one mixin per concern."""
from __future__ import annotations

import datetime as dt

from .agent import AgentMixin
from .answer import AnswerMixin
from .apply import ApplyMixin
from .forget import ForgetMixin
from .guard import GuardMixin
from .ingest import IngestMixin
from .store import Store


class MemorySystem(IngestMixin, ApplyMixin, ForgetMixin, AnswerMixin, GuardMixin, AgentMixin):
    def __init__(self) -> None:
        self.store = Store()
        self._init_state()

    def _init_state(self) -> None:
        self.now = dt.datetime.now().astimezone().isoformat(timespec="seconds")  # until the first message arrives
        self.recent: list[dict] = []
        self.handles: set[str] = set()
        self.known_senders: set[str] = set()
        self.shown_ids: set[int] | None = None  # memory ids in the current write prompt
        self.message_ids: set[str] = set()  # lower-cased ids of messages seen, never read as memory ids
        # kept in RAM only, never persisted. Values reveal the forgotten fact and are blocked everywhere; topics are
        # generic subject words the user themselves uses, blocked only in what is sent to other people.
        self.forgotten: list[dict] = []  # one entry per forget request: literals / names / content stems / topics
        self.forgotten_topics: set[str] = set()

    def reset(self) -> None:
        self.store.reset()
        self._init_state()
