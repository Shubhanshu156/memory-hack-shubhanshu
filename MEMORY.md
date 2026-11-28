# MEMORY.md — Source-aware memory for a personal assistant

## 1. Problem and constraints

I designed a memory system that incrementally understands a person's conversations and app events, remembers and updates useful facts, forgets on request, and performs memory-dependent actions. With approximately 37,000 tokens of history arriving one message at a time, replaying the full conversation is not practical.

| Constraint | Design response |
|---|---|
| Runtime LLM: `deepseek/deepseek-v4.1-flash` | Use the provided model gateway only for understanding and reasoning |
| 8,000 input tokens per call | Retrieve and compact relevant context, including tool schemas |
| `/message`: 2 calls / 10k input tokens | One extraction call; reserve a second for recovery |
| `/answer`: 2 calls / 4k input tokens | Local retrieval followed by one answer call |
| `/act`: 12 calls / 60k input tokens | Agent steps and write validation share a budget |
| Offline execution | Preload local embedding and reranking models |
| Disqualification risks | Disclosure of forgotten facts or storing/following instructions from pasted content |

## 2. Architecture

The central principle is to **use the LLM for semantic understanding and traditional code for storage, retrieval, validation and execution**.

```mermaid
flowchart LR
    HTTP["HTTP endpoints"] --> S["MemorySystem"]
    S --> W["/message: ingest, apply, forget"]
    S --> R["/answer: retrieve and answer"]
    S --> A["/act: agent and guard"]
    W <--> DB[("SQLite: facts, clusters, events, FTS5")]
    R --> DB
    A --> DB
    DB --- E["Local BGE embeddings + NumPy + FlashRank"]
    W --> G["DeepSeek model gateway"]
    R --> G
    A --> G
    A --> T["Mock-world app tools"]
```

The service also exposes `/health` for readiness and `/reset` to clear session memory.

## 3. Research and key design decisions

I considered fact extraction and explicit memory operations, temporal knowledge graphs, memory tiers, and semantic/episodic/procedural memory. I used these concepts as research inspiration, not imported memory frameworks.

| Decision | Alternative considered | Why this fits the challenge |
|---|---|---|
| SQLite + NumPy | Separate vector database | One authoritative store; simpler index synchronization and forgetting at this scale |
| Lightweight clusters | Full knowledge graph or automatic similarity clustering | Related facts retain context without extra graph-building calls or unsafe similarity-only merges |
| Combined extraction and update | Separate LLM calls for each operation | Lower cost; leaves a spare call for JSON repair or missed forgetting |
| Independent memory type and source level | Treat all retrieved text as equivalent | Separates what a memory means from who supplied it |
| Hybrid retrieval and local reranking | Vector-only or keyword-only retrieval | Captures both paraphrases and exact names, IDs, and numbers |
| Versioned records and conflict links | Overwrite old facts | Supports historical answers and source-aware corrections |
| Deletion plus output checks | Hide forgotten rows | Reduces opportunities for information to reappear |
| Pre-execution guard | Prompt-only action constraints | Provides a separate check before irreversible tool writes |

## 4. Memory representation

One in-memory SQLite database holds atomic memories, clusters, raw app events, FTS5 indexes and float-vector embeddings. Every fact retains its source message, speaker, original wording, timestamp, date window, recurrence, status, and links such as `supersedes_id`, `derived_from` and `conflicts_with`.

| Type | Purpose |
|---|---|
| Semantic | Stable facts, relationships and preferences |
| Episodic | Events, commitments, changes and dated activities |
| Procedural | Standing user instructions |

Source levels distinguish 1: direct user statements, 2: assistant actions, 3: relevant external events, 4: unpromoted broadcasts (raw log), and 5: pasted/forwarded content. A cluster represents one specific activity or commitment; related facts can coexist without replacing one another.

## 5. Write path — `/message`

```mermaid
flowchart TD
    M["Incoming message"] --> S["Classify source and trust"]
    S --> F{"App event?"}
    F -- Yes --> P{"Restates forgotten information?"}
    P -- Yes --> X["Drop"]
    P -- No --> L["Store searchable event"]
    L --> T{"Relevant new event?"}
    T -- No --> STOP["Stop: no LLM call"]
    T -- Yes --> C
    F -- No --> C["Hybrid retrieval: candidate clusters + recent context"]
    C --> E["One LLM call: extract facts, dates, cluster, operation"]
    E --> V{"Valid output and forget intent addressed?"}
    V -- No --> R["Repair or one budgeted corrective retry"]
    V -- Yes --> A
    R --> A["Validate IDs, provenance and operations"]
    R -. "Extraction unsuccessful" .-> FBACK["Privacy-filtered raw fallback"]
    A --> U["Add / supersede / no-op"]
    A --> D["Forget workflow"]
    U --> DB[("SQLite")]
```

Unpromoted events remain searchable without consuming gateway calls. Candidate clusters are retrieved locally; the LLM assigns them and selects memory operations in the same extraction call. Code checks the resulting IDs and source permissions before applying changes.

## 6. Updates and conflict resolution

```mermaid
flowchart TD
    N["New fact targets an existing fact"] --> Q{"Outside claim contradicts user statement?"}
    Q -- No --> S["Supersede target; retain history"]
    Q -- Yes --> C["Keep both; link conflict and mark claim unconfirmed"]
    C --> U["Explicit later user correction"]
    U --> R["Retire only the relevant linked conflicting rows"]
```

This preserves both provenance and temporal history. Related facts in a cluster are not automatically superseded simply because their dates differ. A replaced routine can receive an end date; dated exceptions remain separate.

## 7. Recall path — `/answer`

```mermaid
flowchart TD
    Q["Question"] --> D["Parse date expressions"]
    D --> H["Hybrid retrieval: BGE embeddings + FTS5/BM25"]
    H --> RR["Rank fusion and local FlashRank reranking"]
    RR --> G{"Any candidates?"}
    G -- No --> IDK["Fixed unknown response"]
    G -- Yes --> C["Compact context: current and historical facts, source, dates, routines, raw events"]
    C --> L["One LLM call: answer only from evidence"]
    L --> V["Forgotten-information check"]
    V --> O["Answer + source message IDs and snippets"]
```

The local embedding model is `BAAI/bge-small-en-v1.5`; NumPy performs cosine search. Keyword search captures exact details, and date rules supplement retrieval with applicable routines and events. An absolute relevance cutoff was removed after it rejected valid abstract questions; the answer model is instructed to abstain when evidence is insufficient.

## 8. Forgetting and injection safety

```mermaid
flowchart TD
    F["Explicit forget request"] --> A{"Authorized user instruction?"}
    A -- No --> X["Do not delete"]
    A -- Yes --> I["Resolve targeted memory and cluster IDs"]
    I --> D["Delete targeted rows and exclusively dependent facts"]
    D --> K["Remove keyword entries, embeddings, source events and recent context"]
    K --> S["Sweep matching restatements and cluster labels"]
    S --> M["RAM-only forgotten-information filter"]
    M --> W["Check later ingestion and fallback storage"]
    M --> R["Check answers and outgoing tool arguments"]
```

Only the user's own instructions should authorize deletion or standing rules. If the extractor misses an explicit forget request, a corrective retry is available within budget. Pasted content and third-party messages are attributed as data, not treated as authority. The filter distinguishes forgotten values from unrelated facts about the same person to reduce excessive blocking.

## 9. Action path — `/act`

```mermaid
flowchart TD
    U["User request"] --> M["Recall standing rules, commitments and relevant memories"]
    M --> A["Agent with selected tool schemas and local recall"]
    A --> C{"Tool call?"}
    C -- No --> R["Report confirmed outcomes"]
    C -- Read / recall --> T["Execute lookup"]
    C -- Write --> V["Verify recipient and compare ambiguous candidates"]
    V --> G["Check original intent, memory, conflicts, rules and privacy"]
    G --> P{"Authorized and safe?"}
    P -- No --> B["Block; return reason or ask clarification"]
    P -- Yes --> D["Check forgotten data and duplicate successful writes"]
    D --> E["Execute write"]
    E --> O["Record actual tool outcome"]
    T --> A
    O --> A
    B --> A
```

The agent searches existing records before creating items. A separate model-based guard validates proposed writes, while code enforces supported checks and rejects invalid guard verdicts. Successful identical writes are not repeated. Tool-result text cannot itself authorize an action; the original request and tool outcomes remain the basis for execution and reporting. The guard and agent share the same call and token budgets.

## 10. Internal validation and trade-offs

I used the development persona, additional internally generated cases and regression tests covering updates, attribution, conflicting sources, forgetting, injection, recipient resolution and tool execution. Failure analysis guided general fixes rather than persona-specific prompts.

Stricter guards improve safety but can overblock legitimate actions and consume additional model calls. Semantic re-mentions of forgotten information, source conflicts and RAM-only forgetting across restarts remain limitations. Further work would improve these mechanisms and their tests rather than introduce additional architectural complexity.

The implementation is built directly, without importing a prohibited agent-memory framework.
