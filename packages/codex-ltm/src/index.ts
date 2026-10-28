import { fileURLToPath } from "node:url";
import { RelationalDb, type Interaction } from "./db";
import type { Backfill, Hook } from "./types";
import { logger, readJsonlFromOffset } from "./utils";

const chunks: Buffer[] = [];

for await (const chunk of process.stdin) {
  chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
}

const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));

const input = Buffer.concat(chunks).toString("utf8");
const event = JSON.parse(input) as Hook.Event;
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
        if (parsed.type !== "event_msg" || !parsed.payload.item) return;
        const item = parsed.payload.item;
        let contentType: Interaction["contentType"] = "user";
        let role: Interaction["role"] = "unknown";
        switch (item.type) {
          case "AgentMessage":
            contentType = item.phase;
            role = "agent";
            break;
          case "UserMessage":
            role = "user";
            break;
          default:
            return;
        }

        interactions.insert({
          ordinal: parsed.ordinal,
          sessionId: event.session_id,
          turnId: parsed.payload.turn_id,
          model: event.model,
          role,
          content: parsed.payload.item.content[0].text,
          contentType,
          createdAt: parsed.timestamp,
          source: "codex",
        });
      },
    );
    cursor.byteOffset = endOffset;
    interactions.upsertCursor(cursor);
  } catch (error) {
    await logger(error);
    throw error;
  }
}
