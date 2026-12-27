import type { InsertInteraction, Interaction } from "external-memory";
import { codexSource, openInteractionRecall } from "./db";
import type { Backfill, Hook } from "./types";
import { readJsonlFromOffset } from "./utils";

function retainedMessages(parsed: Backfill.CompactedLine) {
  const { replacement_history, retained_context } = parsed.payload;
  const messages: Pick<Interaction, "role" | "content">[] = [];

  for (const item of replacement_history) {
    if (item.type !== "message") continue;
    if (item.role !== "user" && item.role !== "assistant") continue;
    messages.push({
      role: item.role === "assistant" ? "agent" : "user",
      content: item.content[0].text,
    });
  }

  const replacementUsers = new Set(
    messages.filter((message) => message.role === "user").map((message) => message.content),
  );
  const { user_messages = [], assistant_messages = [] } = retained_context || {};
  for (const message of user_messages) {
    if (!replacementUsers.has(message.text)) {
      messages.push({ role: "user", content: message.text });
    }
  }
  for (const message of assistant_messages) {
    messages.push({ role: "agent", content: message.text });
  }

  return messages;
}

export async function captureInteractions(event: Extract<Hook.Event, { hook_event_name: "Stop" }>) {
  const ir = openInteractionRecall();
  const source = codexSource(event.session_id);
  const cursor = ir.getCursor(source);
  const interactions: InsertInteraction[] = [];
  let latest: Backfill.CompactedLine | undefined;

  const bytesRead = await readJsonlFromOffset(
    event.transcript_path,
    cursor.position,
    (line: Backfill.Line) => {
      if (line.type === "compacted") {
        latest = line;
        return;
      }
      if (line.type !== "event_msg") return;
      const item = line.payload.item;
      if (item?.type !== "UserMessage" && item?.type !== "AgentMessage") return;
      interactions.push({
        ordinal: line.ordinal,
        turnId: line.payload.turn_id,
        model: event.model,
        content: item.content[0].text,
        contentType: item.type === "UserMessage" ? "user" : item.phase,
        createdAt: line.timestamp,
      });
    },
  );

  if (!bytesRead) return;
  ir.transaction(() => {
    ir.ingest({
      cursor,
      interactions,
      bytesRead,
      transcriptPath: event.transcript_path,
      cwd: event.cwd,
    });
    // Each compaction describes the full retained context at that boundary.
    if (latest) {
      ir.setRecallable({
        source,
        beforeOrdinal: latest.ordinal,
        exclude: retainedMessages(latest),
      });
    }
  });
}
