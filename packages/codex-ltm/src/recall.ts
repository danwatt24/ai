import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { RelationalDb } from "./db";
import { logger } from "./utils";

const { positionals, values: args } = parseArgs({
  allowPositionals: true,
  options: {
    session: { type: "string" },
    raw: { type: "boolean", default: false },
  },
});
const query = positionals.join(" ");
const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));
const interactions = new RelationalDb(dbPath);
const matches = interactions.search(query, args.session);
const memories = new Map<
  number,
  {
    span: ReturnType<RelationalDb["getResponseSpan"]>;
    matchedIds: number[];
  }
>();

for (const match of matches) {
  const span = interactions.getResponseSpan(match);

  let memory = memories.get(span.id);
  if (!memory) {
    memory = { span, matchedIds: [] };
    memories.set(span.id, memory);
  }
  memory.matchedIds.push(match.id);
}

await logger({
  type: "memory.recalled",
  query,
  memories: [...memories.values()].map(({ span, matchedIds }) => ({
    spanId: span.id,
    matchedIds,
  })),
});

const recalled = [...memories.values()].map(({ span }) => {
  const messages = span.messages.filter(
    (message) => args.raw || message.contentType !== "commentary",
  );

  return {
    spanId: span.id,
    startDate: span.messages[0].createdAt,
    endDate: span.messages[span.messages.length - 1].createdAt,
    complete: span.complete,
    commentaryOmitted: messages.length < span.messages.length,
    messages: messages.map((message) => ({
      role: message.role === "agent" ? "assistant" : message.role,
      content: message.content,
    })),
  };
});

console.log(JSON.stringify({ query, memories: recalled }, null, 2));
