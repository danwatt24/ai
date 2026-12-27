# Codex LTM

`codex-ltm` connects Codex sessions to local memory. It captures conversations,
provides explicit transcript search and supplies relevant topic conclusions to
the primary model. The `external-memory` library stores the graph and
handles interaction ingestion, search and response spans.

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

- **Stop** reads the transcript from the saved byte offset. The
  [adapter](src/processors.ts) extracts messages and the latest compaction's
  retained context. XM commits messages, consumed bytes and recall eligibility
  together. Skipped records also count toward the byte offset.
- **UserPromptSubmit** runs [Luna](src/knowledge/recall.ts) with hooks disabled.
  Luna selects from graph conclusions and uses the previous completed exchange
  to resolve references. The primary model receives a short briefing with topic
  IDs (`relevant`) or `no_match`. Both indicate that recall succeeded.
- **Explicit recall** searches user messages and final answers. Results expand
  to response spans delimited by final answers, so one span may contain several
  prompts. The adapter supplies the Codex source and `CODEX_THREAD_ID` so
  search excludes ineligible matches in the active session. Use
  `--include-active` outside Codex. Direct span and session reads remain
  available without an active thread.

## Hook failures

When either hook catches an error, it logs details to `debug.jsonl` and
returns a nonblocking `systemMessage` warning to Codex. If recall fails,
the prompt proceeds without Luna's briefing. If saving an exchange fails,
the next `Stop` can resume from the last saved byte offset.

A hook that never starts cannot send a warning. If both recall markers
are absent on a prompt where you expect Luna, check the active working
directory and recent hook logs.

### Hooks stop after a workspace rename

An open Codex thread can retain the old working directory even after the
project and saved thread show the new folder. Both hooks can then fail at
startup in 0 ms, before the adapter logs anything to `debug.jsonl`. An
absolute hook command still needs a valid working directory.

1. Confirm the project points to the renamed folder. Compare it with the
   active turn's `cwd` and sandbox writable roots. If a shell starts, run
   `pwd -P` without overriding the working directory.
2. Fully quit and reopen Codex, then resume the same thread. Check that
   ordinary sandboxed commands work in the new directory.
3. Send a prompt and check for a new `memory.recalled` entry in `debug.jsonl`.
   After the reply finishes, verify the `Stop` entry and the session's
   `cursors.byte_offset` in `interactions.db`. If the transcript is intact,
   ingestion can catch up from the saved offset. Leave the cursor in place.

During the External Memory rename, a temporary symlink at the old path
restored both hooks, but the sandbox rejected a symlinked writable root.
After a full restart, the active thread used the new path and sandboxed
commands worked again.

## Storage and recovery

[Database paths](src/db/index.ts) resolve relative to this package. Keep local
databases, backups and diagnostic logs out of version control.

- `interactions.db` stores messages, cursors and the full-text index. XM
  initializes and migrates it when the adapter opens it, including on reads.
  Keep a copy before migrating. Replaying transcripts can reconstruct text,
  but the original message IDs anchor graph references.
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
