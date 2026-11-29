import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { RelationalDb } from "./db";
import { previewMemory, searchMemories } from "./memories";
import { logger } from "./utils";

const { positionals, values: args } = parseArgs({
  allowPositionals: true,
  options: {
    detail: { type: "string" },
    span: { type: "string" },
    sort: { type: "string" },
    "include-active": { type: "boolean", default: false },
  },
});
const query = positionals.join(" ");
const sessionId = args["include-active"]
  ? undefined
  : process.env.CODEX_THREAD_ID;
if (!args.span && !args["include-active"] && !sessionId) {
  throw new Error("Search requires CODEX_THREAD_ID; use --include-active outside Codex");
}
const sort = args.sort ?? "relevance";
if (sort !== "relevance" && sort !== "recent") {
  throw new Error("Sort must be relevance or recent");
}
const detail = args.detail ?? (args.span ? "conversation" : "preview");
if (!["preview", "conversation", "raw"].includes(detail)) {
  throw new Error("Detail must be preview, conversation, or raw");
}
if (args.span && detail === "preview") {
  throw new Error("Use conversation or raw detail when reading a span");
}
const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));
const interactions = new RelationalDb(dbPath);
const results = args.span
  ? [{ span: interactions.getResponseSpanById(Number(args.span)), matchedIds: [], excerpts: [] }]
  : searchMemories(interactions, query, sessionId, 5, sort);
const recalled = results.map(({ span, excerpts }) => {
  const metadata = {
    spanId: span.id,
    startDate: span.messages[0].createdAt,
    endDate: span.messages[span.messages.length - 1].createdAt,
    complete: span.complete,
  };
  if (detail === "preview") return previewMemory({ span, excerpts });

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
  sort,
  sessionId,
  includeActive: args["include-active"],
  memories: results.map(({ span, matchedIds }) => ({
    spanId: span.id,
    matchedIds,
  })),
  outputCharacters,
  outputBytes: Buffer.byteLength(`${output}\n`),
  estimatedOutputTokens: Math.ceil(outputCharacters / 4),
});

console.log(output);
