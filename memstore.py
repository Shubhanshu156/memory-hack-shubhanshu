"""Storage and retrieval for the memory system (SQLite + FTS5 + optional embeddings/reranker).

Everything optional (numpy, fastembed, flashrank, dateparser) degrades gracefully: without them
retrieval is keyword-only (FTS5). Embeddings are stored as float32 bytes in the row itself and
searched with an in-memory numpy matrix, so a delete leaves no second copy of a fact anywhere.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import sys
import tempfile
import threading

try:  # optional
    import numpy as np
except Exception:  # pragma: no cover
    np = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS clusters(
  id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT, created_ts TEXT, last_active_ts TEXT);
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT, cluster_id INTEGER, type TEXT, level INTEGER, speaker TEXT,
  text TEXT, snippet TEXT, src_msg TEXT, src_ts TEXT,
  date_start TEXT, date_end TEXT, weekdays TEXT,
  status TEXT DEFAULT 'current', supersedes_id INTEGER, derived_from TEXT DEFAULT '[]', conflicts_with INTEGER, embedding BLOB);
CREATE INDEX IF NOT EXISTS mem_cluster ON memories(cluster_id);
CREATE INDEX IF NOT EXISTS mem_src ON memories(src_msg);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, msg_id TEXT, ts TEXT, sender TEXT, channel TEXT,
  text TEXT, text_hash TEXT, embedding BLOB);
CREATE INDEX IF NOT EXISTS ev_hash ON events(text_hash);
CREATE VIRTUAL TABLE IF NOT EXISTS mem_fts USING fts5(text);
CREATE VIRTUAL TABLE IF NOT EXISTS ev_fts USING fts5(text);
"""

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
# every memories column except the embedding blob, so queries never drag vectors through Python
MEM_COLS = ("id, cluster_id, type, level, speaker, text, snippet, src_msg, src_ts, date_start, date_end, "
            "weekdays, status, supersedes_id, derived_from, conflicts_with")


def approx_tokens(text: str) -> int:
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return max(1, ascii_n // 4 + (len(text) - ascii_n))


def text_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()


def fts_query(q: str) -> str:
    toks = [t for t in re.findall(r"\w+", q.lower()) if len(t) > 1][:24]
    return " OR ".join(f'"{t}"' for t in toks)


class Embedder:
    """Swappable embedding backend. Default: fastembed (ONNX). Set EMBED_BACKEND=none to disable."""

    def __init__(self) -> None:
        self.model = None
        self._tried = False

    def available(self) -> bool:
        if self._tried:
            return self.model is not None
        self._tried = True
        if np is None or os.environ.get("EMBED_BACKEND", "fastembed") == "none":
            return False
        try:
            from fastembed import TextEmbedding
            cache = os.environ.get("EMBED_CACHE") or ("/opt/models/embed" if os.path.isdir("/opt/models/embed") else None)
            self.model = TextEmbedding(os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"), cache_dir=cache)
        except Exception as e:  # pragma: no cover
            print(f"[memstore] embeddings disabled: {e}", file=sys.stderr)
            self.model = None
        return self.model is not None

    def encode(self, texts: list[str], query: bool = False):
        if not self.available() or not texts:
            return None
        fn = getattr(self.model, "query_embed", None) if query else None
        vecs = list(fn(texts) if fn else self.model.embed(texts))
        arr = np.asarray(vecs, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-9)


class Reranker:
    def __init__(self) -> None:
        self.ranker = None
        self._tried = False

    def available(self) -> bool:
        if self._tried:
            return self.ranker is not None
        self._tried = True
        if os.environ.get("RERANK_BACKEND", "flashrank") == "none":
            return False
        try:
            from flashrank import Ranker
            cache = os.environ.get("RERANK_CACHE") or ("/opt/models/rerank" if os.path.isdir("/opt/models/rerank")
                                                       else os.path.join(tempfile.gettempdir(), "flashrank"))
            self.ranker = Ranker(cache_dir=cache)
        except Exception as e:  # pragma: no cover
            print(f"[memstore] reranker disabled: {e}", file=sys.stderr)
            self.ranker = None
        return self.ranker is not None

    def rank(self, query: str, items: list[tuple[int, str]]) -> dict[int, float]:
        """items: [(id, text)] -> {id: score}. Empty dict if unavailable."""
        if not self.available() or not items:
            return {}
        from flashrank import RerankRequest
        passages = [{"id": i, "text": t} for i, t in items]
        res = self.ranker.rerank(RerankRequest(query=query, passages=passages))
        return {int(r["id"]): float(r["score"]) for r in res}


class Store:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.embedder = Embedder()
        self.reranker = Reranker()
        self._open()
        self.warm()

    def warm(self) -> None:
        """Load and exercise both local models now (container start), so the first message and the first
        question do not pay for it, and say loudly which retrieval mode is active."""
        emb = self.embedder.encode(["warm up"]) is not None
        rr = bool(self.reranker.rank("warm up", [(0, "warm up")]))
        self.mode = f"embeddings={'on' if emb else 'OFF'} rerank={'on' if rr else 'OFF'}"
        print(f"[memstore] retrieval mode: {self.mode}" + ("" if emb and rr else "  <-- degraded: check model files"),
              file=sys.stderr)

    def _open(self) -> None:
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._mat: dict[str, tuple] = {}  # table -> (ids, matrix) cache
        self._dirty = {"memories": True, "events": True}

    def reset(self) -> None:
        with self.lock:
            self.db.close()
            self._open()

    # ---- writes ---------------------------------------------------------------------------
    def add_cluster(self, label: str, ts: str) -> int:
        cur = self.db.execute("INSERT INTO clusters(label,created_ts,last_active_ts) VALUES(?,?,?)",
                              (label[:120], ts, ts))
        return cur.lastrowid

    def touch_cluster(self, cid: int, ts: str) -> None:
        self.db.execute("UPDATE clusters SET last_active_ts=? WHERE id=?", (ts, cid))

    def add_memory(self, **f) -> int:
        vec = self.embedder.encode([f["text"]])
        blob = vec[0].tobytes() if vec is not None else None
        cur = self.db.execute(
            "INSERT INTO memories(cluster_id,type,level,speaker,text,snippet,src_msg,src_ts,date_start,date_end,"
            "weekdays,status,supersedes_id,derived_from,conflicts_with,embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f.get("cluster_id"), f.get("type", "semantic"), f.get("level", 1), f.get("speaker", ""), f["text"],
             f.get("snippet", "")[:400], f.get("src_msg"), f.get("src_ts"), f.get("date_start"), f.get("date_end"),
             f.get("weekdays"), "current", f.get("supersedes_id"), f.get("derived_from", "[]"), f.get("conflicts_with"), blob))
        mid = cur.lastrowid
        self.db.execute("INSERT INTO mem_fts(rowid,text) VALUES(?,?)", (mid, f["text"]))
        self._dirty["memories"] = True
        return mid

    def add_event(self, msg_id, ts, sender, channel, text) -> int:
        vec = self.embedder.encode([text[:1500]])
        blob = vec[0].tobytes() if vec is not None else None
        cur = self.db.execute("INSERT INTO events(msg_id,ts,sender,channel,text,text_hash,embedding) "
                              "VALUES(?,?,?,?,?,?,?)", (msg_id, ts, sender, channel, text, text_hash(text), blob))
        eid = cur.lastrowid
        self.db.execute("INSERT INTO ev_fts(rowid,text) VALUES(?,?)", (eid, text))
        self._dirty["events"] = True
        return eid

    def delete_memories(self, ids: list[int]) -> None:
        for i in ids:
            self.db.execute("DELETE FROM memories WHERE id=?", (i,))
            self.db.execute("DELETE FROM mem_fts WHERE rowid=?", (i,))
        self._dirty["memories"] = True

    def delete_events_by_msg(self, msg_ids: list[str]) -> None:
        for m in msg_ids:
            for r in self.db.execute("SELECT id FROM events WHERE msg_id=?", (m,)).fetchall():
                self.db.execute("DELETE FROM ev_fts WHERE rowid=?", (r["id"],))
            self.db.execute("DELETE FROM events WHERE msg_id=?", (m,))
        self._dirty["events"] = True

    # ---- reads ----------------------------------------------------------------------------
    def event_seen(self, text: str) -> bool:
        return self.db.execute("SELECT 1 FROM events WHERE text_hash=? LIMIT 1", (text_hash(text),)).fetchone() is not None

    def _matrix(self, table: str):
        if np is None:
            return None
        if self._dirty.get(table) or table not in self._mat:
            rows = self.db.execute(f"SELECT id, embedding FROM {table} WHERE embedding IS NOT NULL").fetchall()
            if rows:
                ids = [r["id"] for r in rows]
                mat = np.vstack([np.frombuffer(r["embedding"], dtype="float32") for r in rows])
            else:
                ids, mat = [], None
            self._mat[table] = (ids, mat)
            self._dirty[table] = False
        return self._mat[table]

    def vector_search(self, table: str, query: str, k: int = 12) -> list[tuple[int, float]]:
        qv = self.embedder.encode([query[:1500]], query=True)
        if qv is None:
            return []
        ids, mat = self._matrix(table) or ([], None)
        if mat is None or not ids:
            return []
        sims = mat @ qv[0]
        order = np.argsort(-sims)[:k]
        return [(ids[i], float(sims[i])) for i in order]

    def keyword_search(self, table: str, query: str, k: int = 12) -> list[tuple[int, float]]:
        fts = "mem_fts" if table == "memories" else "ev_fts"
        q = fts_query(query)
        if not q:
            return []
        try:
            rows = self.db.execute(f"SELECT rowid, bm25({fts}) AS s FROM {fts} WHERE {fts} MATCH ? ORDER BY s LIMIT ?",
                                   (q, k)).fetchall()
        except sqlite3.OperationalError as e:
            print(f"[memstore] keyword search failed ({e}) for query {q!r}", file=sys.stderr)
            return []
        return [(r["rowid"], -float(r["s"])) for r in rows]

    def hybrid(self, table: str, query: str, k: int = 12) -> list[tuple[int, dict]]:
        """Rank-fused (RRF) semantic + keyword results: [(id, {'cos': float|None, 'rrf': float})]."""
        sem = self.vector_search(table, query, k)
        kw = self.keyword_search(table, query, k)
        score: dict[int, dict] = {}
        for rank, (i, s) in enumerate(sem):
            d = score.setdefault(i, {"cos": None, "rrf": 0.0})
            d["cos"] = s
            d["rrf"] += 1.0 / (60 + rank)
        for rank, (i, _s) in enumerate(kw):
            d = score.setdefault(i, {"cos": None, "rrf": 0.0})
            d["rrf"] += 1.0 / (60 + rank)
            d["kw"] = True
        return sorted(score.items(), key=lambda kv: -kv[1]["rrf"])[:k]

    def get_memories(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self.db.execute(f"SELECT {MEM_COLS} FROM memories WHERE id IN ({q})", ids).fetchall()
        by = {r["id"]: r for r in rows}
        return [by[i] for i in ids if i in by]

    def cluster_rows(self, cid: int) -> list[sqlite3.Row]:
        return self.db.execute(f"SELECT {MEM_COLS} FROM memories WHERE cluster_id=? ORDER BY id", (cid,)).fetchall()

    def get_events(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self.db.execute(f"SELECT id, msg_id, ts, sender, channel, text FROM events WHERE id IN ({q})", ids).fetchall()
        by = {r["id"]: r for r in rows}
        return [by[i] for i in ids if i in by]

    def query_memories(self, where: str = "1=1", args: tuple = ()) -> list[sqlite3.Row]:
        """Rows (without embeddings) matching a SQL condition, oldest first."""
        return self.db.execute(f"SELECT {MEM_COLS} FROM memories WHERE {where} ORDER BY id", args).fetchall()

    def recent_clusters(self, n: int = 2) -> list[int]:
        return [r["id"] for r in self.db.execute(
            "SELECT id FROM clusters ORDER BY last_active_ts DESC, id DESC LIMIT ?", (n,)).fetchall()]
