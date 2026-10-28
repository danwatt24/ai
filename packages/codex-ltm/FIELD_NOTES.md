# Codex LTM Field Notes

This file is a repo-local memory aid for the Codex LTM integration. It records
the current direction, important boundaries, and unresolved questions. It is
not release notes or a rigid roadmap.

## Purpose

- Add persistent, searchable memory to an existing agent instead of building
  and maintaining another agent, model loop, or chat UI first.
- Use Codex hooks and session records to backfill existing conversations and
  automatically capture new interactions.
- Keep the memory layer usable across hosted and local models. Qwen was a useful
  first local model, not an architectural commitment.
- Preserve every raw interaction while keeping recall selective, traceable, and
  optional for the model.
- Incubate the integration in this monorepo while keeping its responsibility
  recognizable enough that it could later become a standalone repository,
  package, or Codex plugin.

## Current Direction

- Codex supplies the agent loop, UI, tools, approvals, and conversation
  lifecycle. This package should integrate with those facilities rather than
  recreate them.
- `codex-ltm` is the first agent adapter and incubation point, not the intended
  owner of the user's long-term memory. Codex, Cursor, Copilot, and other agents
  should eventually translate their native events into the same memory system.
- User-level configuration under `~/.codex` should invoke versioned code from
  this package so memory can operate across repositories.
- Existing Codex JSONL sessions provide both historical interaction data and
  useful telemetry such as timestamps, thread IDs, turn IDs, response IDs,
  token usage, cache usage, and reasoning-token counts.
- The current long-running Codex conversation is a valuable initial dataset. It
  naturally contains compression, corrections, terminology drift, model
  changes, topic switching, and forgotten decisions.
- The same memory archive should remain available when the underlying model is
  changed. Differences in how models reconstruct the same history are part of
  the experiment rather than data loss.

## Verified Current State

- A user-level Codex hook invokes the package through the repository's root npm
  script, so the integration works when a session is running in another
  repository.
- The `Stop` hook incrementally reads the canonical Codex transcript JSONL from
  its last persisted byte offset and inserts newly appended source records into
  SQLite.
- Cursor state is persisted per source session. The cursor advances only after
  the newly read records have been parsed and stored successfully, making a
  later hook invocation a retry boundary rather than silently skipping data.
- Interaction insertion is idempotent on source, session ID, and ordinal. A
  repeated `Stop` event can safely traverse already observed input.
- Persistent ingestion has been exercised across multiple turns. New user
  messages, agent commentary, and final answers were appended without rebuilding
  the database or rereading the complete transcript.
- The database currently lives inside `packages/codex-ltm` while the schema is
  disposable and changing quickly. Moving it to user-owned storage remains a
  later boundary change, not a prerequisite for validating ingestion.
- Recall has not yet been wired into this adapter. The current milestone is a
  durable, ordered, agent-specific transcript projection that recall can build
  upon.

## Recall Model

- Implicit recall should run before inference because the main model may believe
  it has enough context when relevant history is actually missing.
- Explicit recall should remain available for intentional, deeper, or corrective
  searches.
- Recall is not expected to find every relevant interaction. Imperfect and
  selective recall allows conversations to develop rather than reconstructing
  all history on every turn.
- Retrieval may eventually seek direct, contradictory, and lateral or
  orthogonal memories. Empty retrieval lanes are valid when no such history
  exists.
- Record which memory IDs were supplied to each turn. Supplying a memory does
  not prove the model used it, so provenance should distinguish retrieval from
  influence.

## Topic Boundaries

- A topic boundary is a semantic event; a context reset is a resource-management
  decision. They should not be treated as the same operation automatically.
- A soft boundary can tell the model that the current prompt starts a new topic
  and that it should not force relationships to earlier discussion unless the
  connection is explicit or strongly relevant.
- A hard reset or truncation should be driven separately by token pressure,
  latency, cache state, explicit user intent, or accumulated irrelevant context.
- A local lightweight model may eventually classify transitions as `continue`,
  `branch`, `return`, `unrelated`, or `uncertain`, with confidence and topic IDs.
- Topic detection should begin as annotation and telemetry. It should not be
  trusted to destroy or evict context until its behavior has been observed.
- Codex hooks can inject context and record a detected transition, but they do
  not currently rewrite or truncate the existing conversation window.

## Package Boundary

- This package owns Codex-specific event ingestion, backfilling, hook behavior,
  and translation between Codex lifecycle data and long-term memory concepts.
- The older `@repo/ltm` package is useful reference material, but its agent loop,
  model client, context window, and UI-oriented orchestration are not assumed to
  belong here.
- Isolation is conceptual rather than hermetic. This monorepo is intentionally a
  sandbox, so shared packages, root-managed dependencies, and adapted snippets
  are acceptable when they genuinely help.
- Avoid hidden coupling that an eventual extraction would not reveal through a
  normal build: assumptions about the current working directory, hardcoded
  checkout paths, writes into another package's storage, required startup order,
  or imports with unrelated side effects.
- Missing npm dependencies and shared imports can be rediscovered mechanically
  during extraction. Prematurely duplicating useful code solely for hypothetical
  independence is not a goal.

## Agent-Agnostic Memory

- Persistent memory should belong to the user rather than to an individual
  agent, model, repository, or conversation provider.
- Agent integrations act as translation boundaries. Each adapter converts its
  native hooks and session records into a shared interaction model, then
  translates recalled context into whatever injection mechanism that agent
  supports.
- A future user-scoped location such as `~/.memory/interactions.db` is a better
  ownership boundary than storage inside this checkout. The package-local debug
  log and any early package-local database remain acceptable while the data
  model is still being explored.
- Normalized records should retain namespaced provenance including the source
  agent, source session or thread ID, source event or turn ID, workspace, and
  model identity. Internal IDs must not assume that identifiers from different
  agents are globally unique.
- Shared storage allows one agent or model to recall interactions originally
  created through another. Switching agents should not reset the user's
  experiential history.
- SQLite with WAL mode should be sufficient for early concurrent access. If
  multiple integrations eventually require stronger write coordination, a
  small local memory service can become the single writer without changing the
  conceptual ownership model.

## Hook Placement

- Active hooks are expected to be user-level because the memory system should
  follow the user across repositories.
- The implementation belongs in source control here; `~/.codex` should contain
  only the configuration or minimal bridge needed to invoke it.
- Do not enable equivalent user-level and repo-level hooks simultaneously.
  Codex combines matching hook sources, which could capture each event twice.
- Hook processes run with the active session's working directory, so this
  package must resolve its own code and assets without assuming the session is
  running from this repository.
- `Stop` is currently the synchronization trigger, not the authoritative event
  payload. It points the adapter at the transcript, and the transcript remains
  the source from which ordered records are ingested.
- Delayed ingestion is intentional. Interactions still present in the owning
  session's context do not need to become immediately recallable by that same
  session.
- `UserPromptSubmit` remains a possible future injection point for implicit
  recall, but it is not required for canonical ingestion.

## Storage Implementation

- SQLite is the current canonical store for normalized chronology. The adapter
  uses `better-sqlite3` for the driver and Drizzle for schema definitions,
  inferred insert/select types, and typed query construction.
- Drizzle replaces repeated SQL column lists and handwritten row assertions; it
  does not change SQLite's role or make the ORM the domain boundary.
- Drizzle Kit's `push` workflow is sufficient while the database is disposable.
  Migration history is intentionally deferred until preserving a particular
  database becomes more valuable than deleting it and replaying transcripts.
- The `interactions` table preserves source identity, ordinal, session and turn
  IDs, model, role, content type, content, timestamp, and recall eligibility.
- The `cursors` table records source, session, transcript path, byte offset, and
  update time. Source/session is the logical cursor identity; transcript path is
  additionally unique within a source.
- Commentary is preserved as source data even though normal retrieval may later
  exclude it, rank it below user/final messages, or pass a complete response
  span through a smaller model before injection.

## Data Considerations

- Preserve raw source interactions even if normalized records and derived
  indexes are also created.
- Preserve messages and lifecycle events in source order rather than forcing
  each user message into a one-to-one prompt/response pair during ingestion.
- Treat Codex JSONL as an external ingestion format rather than a stable internal
  domain model. Parsing and backfill logic should tolerate format evolution.
- Stable source identifiers should make backfills idempotent and prevent live
  hooks from duplicating records already imported from session history.
- SQLite remains a strong candidate for canonical local history and chronology.
  Semantic and graph stores remain projections for retrieval and relationships,
  not replacements for original content.
- Token and cache records can be correlated with turn and model metadata to
  measure the actual cost and latency effects of context growth, recall,
  compaction, model switches, and topic boundaries.

## Recall Eligibility

- `recallable` is session-relative policy, not a claim that a record is globally
  invisible. A row may be available to other sessions or agents while remaining
  unavailable to the Codex session that still has it in active context.
- The owning source session should filter its own history with `recallable = 1`.
  Records from another source or session are independently eligible for recall.
- New interactions default to not recallable by their owning session. This
  prevents implicit recall from duplicating information that should still be in
  the live context window.
- Codex transcript `compacted` records provide the natural signal for promoting
  older rows to recallable. The `Stop` synchronizer already observes these
  records, so a separate compaction hook may not be necessary.
- The exact promotion boundary remains unresolved because compaction can retain
  selected context. The first implementation can mark the clearly displaced
  prefix, then refine the policy using `retained_context` if the transcript
  supplies enough stable provenance.

## Response Spans

- A completed answer may respond to more than one user message. An interrupted
  turn can be followed by another prompt before Codex produces a final answer,
  and Codex may retain both prompts plus an abort marker in its active context.
- Treat the ordered message and event stream as canonical. A response span is a
  derived conversational unit, not a relationship that must be permanently
  assigned while backfilling or handling a hook.
- A response span begins immediately after one `final_answer` and ends with the
  next `final_answer`, inclusive. It may contain multiple user prompts, abort
  markers, commentary, tool calls, and tool results.
- When recall matches any row within a span, reconstruction can expand backward
  to the preceding `final_answer` boundary and forward through the following
  `final_answer`. This recovers the context surrounding the match without
  attaching the same answer independently to multiple prompts.
- If no earlier final answer exists, reconstruction begins at the start of the
  session. If no later final answer exists, the span is incomplete and should be
  marked as such or excluded from normal recall.
- Preserve abort markers and partial work as provenance. They do not need to be
  indexed or injected with the same priority as user prompts and final answers,
  but they remain available when faithful reconstruction requires them.
- Source turn IDs remain useful provenance and correlation keys, but they are
  not sufficient conversational boundaries because one response span can cross
  multiple source turns.

## Near-Term Questions

- How should `compacted` transcript records map to the exact interaction range
  that becomes recallable by the owning session?
- Which content types should be indexed for initial retrieval: user prompts and
  final answers only, or commentary as a lower-priority evidence lane?
- How should existing JSONL sessions be discovered and backfilled while reusing
  the same parser, idempotent inserts, and cursor semantics as live ingestion?
- What is the smallest useful retrieval path that proves stored interactions can
  be selected, reconstructed as response spans, and injected through a hook?
- Where should canonical memory data live so it is user-scoped but independent
  of this checkout?
- How should implicit recall be injected through `UserPromptSubmit` without
  overwhelming the model or degrading the existing context?
- What telemetry is needed to compare soft topic boundaries, hard resets,
  compaction, and unmodified Codex behavior?
- Which local model is reliable enough for narrow background tasks such as query
  expansion and topic-boundary classification?

## Guiding Principle

Use the existing agent as the live environment and let every interaction become
evidence. Preserve history exhaustively, retrieve it selectively, measure the
effects, and formalize boundaries only after the experiments reveal where those
boundaries actually belong.
