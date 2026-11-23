import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { RelationalDb } from "./db";
import { logger } from "./utils";

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: { session: { type: "string" } },
});
const query = positionals.join(" ");
const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));
const interactions = new RelationalDb(dbPath);
const matches = interactions.search(query, values.session);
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

const recalled = [...memories.values()].map(({ span }) => ({
  spanId: span.id,
  startDate: span.messages[0].createdAt,
  endDate: span.messages[span.messages.length - 1].createdAt,
  complete: span.complete,
  messages: span.messages.map((message) => ({
    role: message.role === "agent" ? "assistant" : message.role,
    content: message.content,
  })),
}));

console.log(JSON.stringify({ query, memories: recalled }, null, 2));
