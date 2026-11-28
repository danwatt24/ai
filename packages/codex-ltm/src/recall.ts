import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { RelationalDb } from "./db";
import { logger } from "./utils";

const { positionals, values: args } = parseArgs({
  allowPositionals: true,
  options: {
    session: { type: "string" },
    detail: { type: "string" },
    span: { type: "string" },
  },
});
const query = positionals.join(" ");
const detail = args.detail ?? (args.span ? "conversation" : "preview");
if (!["preview", "conversation", "raw"].includes(detail)) {
  throw new Error("Detail must be preview, conversation, or raw");
}
if (args.span && detail === "preview") {
  throw new Error("Use conversation or raw detail when reading a span");
}
const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));
const interactions = new RelationalDb(dbPath);
const memories = new Map<
  number,
  {
    span: ReturnType<RelationalDb["getResponseSpan"]>;
    matchedIds: number[];
    excerpts: { role: string; content: string }[];
  }
>();

if (args.span) {
  const span = interactions.getResponseSpanById(Number(args.span));
  memories.set(span.id, { span, matchedIds: [], excerpts: [] });
} else {
  const matches = interactions.search(query, args.session);
  for (const match of matches) {
    const span = interactions.getResponseSpan(match);

    let memory = memories.get(span.id);
    if (!memory) {
      memory = { span, matchedIds: [], excerpts: [] };
      memories.set(span.id, memory);
    }
    memory.matchedIds.push(match.id);
    memory.excerpts.push({
      role: match.role === "agent" ? "assistant" : match.role,
      content: match.excerpt,
    });
  }
}

const results = [...memories.values()];
const recalled = results.map(({ span, excerpts }) => {
  const metadata = {
    spanId: span.id,
    startDate: span.messages[0].createdAt,
    endDate: span.messages[span.messages.length - 1].createdAt,
    complete: span.complete,
  };
  if (detail === "preview") return { ...metadata, excerpts };

  const messages = span.messages.filter(
    (message) => detail === "raw" || message.contentType !== "commentary",
  );
  return {
    ...metadata,
    commentaryOmitted: messages.length < span.messages.length,
    messages: messages.map((message) => ({
      role: message.role === "agent" ? "assistant" : message.role,
      content: message.content,
    })),
  };
});

const output = JSON.stringify({ query, detail, memories: recalled }, null, 2);
const outputCharacters = output.length + 1;

await logger({
  type: "memory.recalled",
  operation: args.span ? "expand" : "search",
  query,
  detail,
  sessionId: args.session,
  memories: results.map(({ span, matchedIds }) => ({
    spanId: span.id,
    matchedIds,
  })),
  outputCharacters,
  outputBytes: Buffer.byteLength(`${output}\n`),
  estimatedOutputTokens: Math.ceil(outputCharacters / 4),
});

console.log(output);
