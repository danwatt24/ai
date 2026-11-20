import type { Interaction, RelationalDb } from "./db";
import type { Backfill, Hook } from "./types";
import { hashContent } from "./utils";

function message(
  parsed: Backfill.EventMessageLine,
  event: Hook.Event,
  interactions: RelationalDb,
) {
  if (!parsed.payload.item) return;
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

  const content = parsed.payload.item.content[0].text;
  interactions.insert({
    ordinal: parsed.ordinal,
    sessionId: event.session_id,
    turnId: parsed.payload.turn_id,
    model: event.model,
    role,
    content,
    contentType,
    contentHash: hashContent(content),
    createdAt: parsed.timestamp,
    source: "codex",
  });
}

function compacted(
  parsed: Backfill.CompactedLine,
  event: Hook.Event,
  interactions: RelationalDb,
) {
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
    messages
      .filter((message) => message.role === "user")
      .map((message) => message.content),
  );
  const { user_messages = [], assistant_messages = [] } =
    retained_context || {};
  for (const message of user_messages) {
    if (!replacementUsers.has(message.text)) {
      messages.push({ role: "user", content: message.text });
    }
  }
  for (const message of assistant_messages) {
    messages.push({ role: "agent", content: message.text });
  }

  interactions.markRecallableBefore("codex", event.session_id, parsed.ordinal);
  for (const message of messages.reverse()) {
    interactions.excludeNewestMatching({
      ...message,
      source: "codex",
      sessionId: event.session_id,
      beforeOrdinal: parsed.ordinal,
      contentHash: hashContent(message.content),
    });
  }
}

export const processor = {
  message,
  compacted,
};
