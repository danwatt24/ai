# Codex LTM field notes

`codex-ltm` connects Codex sessions to local memory. It captures conversations,
provides explicit transcript search and supplies relevant topic conclusions to
the primary model. The standalone `external-memory` library owns graph storage.

## Local setup

The root [package.json](../../package.json) links `file:../external-memory`.
Check out that repository beside this one, install its dependencies and run
`npm run build` there. Install this workspace's dependencies from the repo root.
Rebuild the sibling package after changing its source.

Register [the hook](src/index.ts) once at user level for `Stop` and
`UserPromptSubmit`. Use the absolute path to this repository because Codex
can invoke the hook from another workspace.

```sh
npm --silent --prefix "/absolute/path/to/ai.github" run codex-hook
```

## What runs on each turn

- **Stop** reads new records from the session transcript starting at the saved
  byte offset. The cursor advances after processing succeeds. Replaying a record
  is safe because source, session and ordinal identify it.
- **UserPromptSubmit** runs [Luna](src/knowledge/recall.ts) with hooks disabled.
  Luna selects from graph conclusions and uses the previous completed exchange
  to resolve references. The primary model receives a short briefing with topic
  IDs or `no_match`. Worker failures are logged and leave the prompt unchanged.
- **Explicit recall** searches user messages and final answers. Results expand
  to response spans delimited by final answers, so one span may contain several
  prompts. Keyword search normally excludes the caller's active context.
  Direct span and session reads remain available.

## Storage and recovery

[Database paths](src/db/index.ts) resolve relative to this package. Keep local
databases, backups and diagnostic logs out of version control.

- `interactions.db` stores messages, cursors and the search index. On a fresh
  installation, run `npm run db:push` from this package to initialize the
  interaction tables. On an existing database, review proposed changes first.
  [InteractionsDb](src/db/interactionsDb.ts) manages the FTS index and trigger
  outside the Drizzle schema.
- `knowledge.db` stores entities, conclusions, revisions and source references.
  A conversation source points to a local span in `interactions.db`. Preserve
  both databases to keep those references usable.
- [Opening the graph](src/knowledge/openKnowledgeGraph.ts) can apply migrations,
  even on a read. The adapter snapshots the graph after applied migrations and
  successful knowledge writes, keeping the latest ten copies in `backups/`.
  A backup error can follow a committed write. Check before retrying.
- `debug.jsonl` records hook and retrieval diagnostics and can contain private
  prompts. Delivery of a memory does not establish that it influenced an answer.

See [recall](skills/recall/SKILL.md) for transcript queries,
[knowledge](skills/knowledge/SKILL.md) for graph maintenance and
[knowledge recovery](skills/knowledge-recovery/SKILL.md) for troubleshooting
and restoration.
