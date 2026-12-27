import { InteractionsDb, interactionsDbPath, knowledgeDbPath } from "./db";
import { knowledgeRecall } from "./knowledge/recall";
import { processor } from "./processors";
import type { Backfill, Hook } from "./types";
import { logger, readJsonlFromOffset } from "./utils";

const chunks: Buffer[] = [];

for await (const chunk of process.stdin) {
  chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
}

const input = Buffer.concat(chunks).toString("utf8");
const event = JSON.parse(input) as Hook.Event;
if (event.hook_event_name === "UserPromptSubmit") {
  await knowledgeRecall(event, knowledgeDbPath, interactionsDbPath);
}
if (event.hook_event_name === "Stop") {
  try {
    await logger(event);
    const interactions = new InteractionsDb(interactionsDbPath);
    let cursor = interactions.getCursor("codex", event.session_id);
    if (!cursor) {
      cursor = {
        source: "codex",
        sessionId: event.session_id,
        transcriptPath: event.transcript_path,
        cwd: event.cwd,
        byteOffset: 0,
        updatedAt: new Date().toISOString(),
      };
      interactions.upsertCursor(cursor);
    }

    const endOffset = await readJsonlFromOffset(
      cursor.transcriptPath,
      cursor.byteOffset,
      (parsed: Backfill.Line) => {
        switch (parsed.type) {
          case "event_msg":
            processor.message(parsed, event, interactions);
            break;
          case "compacted":
            processor.compacted(parsed, event, interactions);
            break;
        }
      },
    );
    cursor.byteOffset = endOffset;
    cursor.cwd = event.cwd;
    interactions.upsertCursor(cursor);
  } catch (error) {
    await logger(error).catch(console.error);
    console.log(
      JSON.stringify({
        systemMessage: "Codex LTM couldn't finish saving this exchange. Check debug.jsonl.",
      }),
    );
  }
}
