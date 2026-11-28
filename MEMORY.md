# MEMORY.md

DRAFT - written from the design decisions made in the coding session (see PLAN-TEMP.md for the reasoning behind each one). The participant must review and rewrite this in their own words.

## 1. What I store, and what I throw away
- **One model call per message** extracts durable facts: plans, appointments, deadlines, changes, preferences, relationships, numbers/IDs, commitments, to-dos, and things the user told other people. Chit-chat and noise are dropped.
- Every fact records **who said it and where it came from**, using five source levels: 1 the user's own words, 2 the assistant's own actions, 3 inbound events that are directed at or relevant to the user, 4 broadcast events, 5 pasted or forwarded content. Facts also have a type: semantic (stable fact), episodic (event or plan), procedural (the user's standing rule).
- **Pasted and other people's text is data**, stored as "X said Y". It can never become a fact about the user or a standing rule. Only the user's own words (level 1) can create a procedural rule or trigger a delete. Instruction-like text is neutralised in code (not only by prompt), at every level except the user's own unpasted words.
- **Every app event is also kept raw** in a searchable event log (no model call), so a small fact that was never promoted ("when did the build last fail?") can still be found. Only events that are directed at the user, name them, come from a known sender, or strongly match a tracked memory go to the model.

## 2. How it is stored
- One SQLite database (in memory). Tables: `memories`, `clusters`, `events`, plus FTS5 keyword indexes. Each memory row has its cluster, type, source level, speaker, text, the original quote, source message id and time, a relevance window (`date_start`, `date_end`, `weekdays`), its status (current or superseded), `supersedes_id` and `derived_from`.
- **Clusters** group facts about one specific event, project or ongoing activity, and are chosen by the same model call (no clustering algorithm). When unsure, a new cluster is started, so a wrong merge cannot overwrite something else.
- **Embeddings** (bge-small via fastembed, a swappable backend) are stored as bytes in the same row and searched in memory with numpy; no separate vector database, so a delete leaves no second copy.

## 3. What happens at recall time
- Hybrid retrieval: embedding similarity plus BM25 keywords, merged by rank, then reranked with FlashRank (local, ONNX). The question's date phrase (if any) is parsed by rules and used to pull facts whose relevance window covers those dates, including routines for those weekdays.
- The model sees the current fact and the one it replaced (so it can say what changed), who told it, and when, within a 3,000-token self-imposed prompt limit (cap is 4,000). Raw events are shown separately as lower trust.
- **"I don't know":** if nothing at all is retrieved, a fixed reply is returned with no model call. Otherwise the model is told to answer only when the memory directly answers. A score threshold was tried and removed: reranker scores for abstract questions overlap with those of unrelated text, so no cutoff separated them.

## 4. How a fact changes
- When the model sees a new fact that replaces an old one it names the old memory id (`supersedes`). The old row is kept, marked superseded, and still shown as "REPLACED" so answers can say what changed. A routine that is replaced gets its end date set to the day before the new one starts.
- An outside source (levels 3-5) can never supersede something the user said about themselves; both rows are kept. This is a known tension: a friend's cancellation of a shared plan is stored next to the user's own plan, and the answer step has to reconcile them.

## 5. What a delete removes
- Only the user's own words can delete (never other people's text, never instruction-like text inside pasted content). The model names the memory or cluster ids it refers to, plus the values and the generic topic; code does the deleting: those rows, every fact derived only from them, the matching FTS keyword rows, the embedding (it lives in the same row, so no second copy exists), the raw event-log entries and recent-context copies from the same source messages, any other row or event that restates the same thing, cluster labels that repeat the value (blanked) and clusters left empty.
- **How "restating it" is decided** (one entry per forget request, kept in RAM only): a value with a digit or an id/address character, or a full multi-word name, blocks on its own; a single name or word blocks only together with another rare word from the same forgotten fact; ordinary words that other live memories still use never block. This is what stops one forgotten fact from blocking unrelated true answers. The generic topic phrase additionally counts for outgoing text (messages, tool arguments).
- Re-entry paths are closed: a fact, an inbound event or a raw-fallback note that restates something forgotten is not stored (the fallback and a reply keep only the sentences that do not restate it); a reply that restates it is redacted, not replaced by a fake "done".
- Limits: matching is by words, so a paraphrase with no shared rare word is not caught; the forgotten entries are plain text in RAM (not hashed); and a forgotten value that is also an ordinary word stays blocked only in combination.

## 6. The agent
- `/act` first runs a local memory check (no model call): standing rules, relevant and dated facts, upcoming commitments the calendar may not show, recent facts, and raw notes the extractor failed on. These become the agent's constraints.
- The agent then runs a tool-calling loop (up to 11 steps, 56k-token self limit) with all tool schemas when they fit the budget, plus a `recall` tool. It must look before it writes and update instead of duplicating. Before any tool call, every string argument is checked against what was forgotten. After about 5 lookups it is told to decide.
- **Code-level safeguards on writes** (a model could ignore a prompt): (1) a recipient address or handle that appeared only inside message text (an email body) and not as a field of a contact/sender result, in the request, or in the user's own memory, is refused; (2) a second small model call checks every side-effecting call against the standing rules and against remembered facts about what it touches (a cancelled plan, a venue or time limit, something kept private); it blocks on a clear violation and fails closed if its answer is unusable or the call budget is gone; (3) the conversation sent to the model is shrunk (oldest tool results first) so no call goes over the input cap.
- It does not act on cancelled or forgotten plans, follows standing rules (checked against the current time), and says what it did and what it skipped.

## 7. Cost
- One model call per message that reaches the model (events that are not promoted cost nothing), with one retry only when the output is unusable (the retry adds a short corrective turn and is skipped if both calls would not fit the 10k budget; common slips such as unquoted dates, trailing commas or a cut-off reply are repaired before that). One call per answer (none when nothing is retrieved). Up to 12 calls per job, shared by the agent steps and the write checks. Embeddings and reranking are local and free. A full practice run costs about 2-3 cents.

## 8. Tools I coded with
- Claude Code with Claude Sonnet 5.5 (`claude-sonnet-5-5`), including review subagents on the same model. Runtime model: `deepseek/deepseek-v4.1-flash` through the gateway only. Raw sessions are in `prompt_history/`.

## 9. With another day
- Run the real LLM judge repeatedly and tune on it; today's numbers come from the crude offline judge and a single practice persona, and scores move several points between identical runs.
- Switch to a stronger embedding model (Qwen3-Embedding-0.6B was planned) after measuring RAM and time, and cross-check the model's dates with `dateparser` (installed, not yet wired in).
- Handle paraphrased leaks of forgotten facts, and reconcile cancellations that arrive from other people without overwriting the user's own statement.
- Known weak spots: a message the extractor fails on is stored raw; recurrence is weekly only; facts in a long history rely on the model to pick the right cluster.

## 10. Audit log (working notes, refine later)
Each line: problem found -> cause -> what changed -> how it is checked. Tests: `python -m unittest tests.test_regressions` (scripted model, no network).
- **Forgotten value came back** (raw fallback, inbound event, cluster label) -> those paths never ran the forget check, and labels were never cleaned -> all three now check, labels are blanked, empty clusters dropped. Tests: forgetting group.
- **Valid answers blocked** (about 1 in 8 sampled wrong answers) -> the filter treated every model-listed word as a value, so a name or common word from a forgotten fact blocked unrelated text -> entry-based matching with a rarity test (section 5). Tests: term-filter group.
- **Broken JSON from the model** (unquoted dates, cut-off output) made two identical calls fail and the raw text was stored -> tolerant repair, corrective retry within the 2-call/10k budget. Tests: JSON group.
- **Pasted text could create a rule if the model mislabelled it** -> a rule now needs: user's own level-1 words, not pasted, no instruction wording, and a quote that overlaps what the user typed. Tests: injection group.
- **Writes driven by tool-result text** -> recipient verification (section 6). **Constraints not in a standing rule were ignored** (a venue that opens at 9 pm, a cancelled meeting, a shift) -> the write check now sees remembered facts. Tests: act group.
- **Per-call and cumulative limits** are enforced in code and tested (message path, answer path, act path including write checks).
- **Evaluation method:** from now on results are read from the LLM judge's verdicts only (deterministic check scores are ignored), the judge is a small model with reasoning off, and generated test packs are reviewed by hand before a failure is blamed on the system. Generated packs live outside the repo.
- **Still open:** model reasoning errors (date arithmetic, counting, treating someone's claim as the user's confirmation) are only partly helped by prompts; recipient choice between two similar names relies on the model plus the write check.
