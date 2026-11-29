import { fileURLToPath } from "node:url";
import { RelationalDb } from "./db";
import { implicitRecall } from "./implicitRecall";
import { processor } from "./processors";
import type { Backfill, Hook } from "./types";
import { logger, readJsonlFromOffset } from "./utils";

const chunks: Buffer[] = [];

for await (const chunk of process.stdin) {
  chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
}

const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));

const input = Buffer.concat(chunks).toString("utf8");
const event = JSON.parse(input) as Hook.Event;
if (event.hook_event_name === "UserPromptSubmit") {
  await implicitRecall(event, new RelationalDb(dbPath));
}
if (event.hook_event_name === "Stop") {
  await logger(event);
  const interactions = new RelationalDb(dbPath);
  let cursor = interactions.getCursor("codex", event.session_id);
  if (!cursor) {
    cursor = {
      source: "codex",
      sessionId: event.session_id,
      transcriptPath: event.transcript_path,
      byteOffset: 0,
      updatedAt: new Date().toISOString(),
    };
    interactions.upsertCursor(cursor);
  }

  try {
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
    interactions.upsertCursor(cursor);
  } catch (error) {
    await logger(error);
    throw error;
  }
}
