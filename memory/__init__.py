"""Memory system (see MEMORY.md for the design).

Write path : source level (rules) -> injection rules -> event log -> promotion rules -> retrieve
             candidate clusters -> ONE model call -> validate -> apply (SQLite).
Answer path: parse dates -> hybrid retrieval (+rerank) -> abstention gate -> ONE model call
             -> forgotten-terms check.
Forget     : only the user's own words can trigger it. The model names the memory/cluster ids; code deletes
             them and everything derived only from them, and keeps the forgotten terms (in RAM, never
             persisted) to filter later answers and outgoing messages.
"""
from .jsonfix import parse_json
from .store import approx_tokens
from .system import MemorySystem

__all__ = ["MemorySystem", "approx_tokens", "parse_json"]
