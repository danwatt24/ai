import { parseArgs } from "node:util";
import { InteractionsDb, interactionsDbPath } from "./db";
import { previewMemory, searchMemories } from "./memories";
import { logger } from "./utils";

const { positionals, values: args } = parseArgs({
  allowPositionals: true,
  options: {
    detail: { type: "string" },
    span: { type: "string" },
    sort: { type: "string" },
    session: { type: "string" },
    limit: { type: "string" },
    from: { type: "string" },
    to: { type: "string" },
    "include-active": { type: "boolean", default: false },
  },
});
const query = positionals.join(" ");
const sessionId = args["include-active"] ? undefined : process.env.CODEX_THREAD_ID;
if (!args.span && !args.session && !args["include-active"] && !sessionId) {
  throw new Error("Search requires CODEX_THREAD_ID; use --include-active outside Codex");
}
const sort = args.sort ?? "relevance";
if (sort !== "relevance" && sort !== "recent") {
  throw new Error("Sort must be relevance or recent");
}
if (args.session && (query || args.span || args.sort)) {
  throw new Error("Session reads cannot be combined with keyword search, --span, or --sort");
}
if (
  !args.session &&
  (args.limit !== undefined || args.from !== undefined || args.to !== undefined)
) {
  throw new Error("--limit, --from, and --to require --session");
}
const limit = Number(args.limit ?? 5);
if (!Number.isInteger(limit) || limit < 1) throw new Error("Limit must be a positive integer");
const from = args.from === undefined ? undefined : new Date(args.from).toISOString();
const to = args.to === undefined ? undefined : new Date(args.to).toISOString();
if (from && to && from >= to) throw new Error("--from must be earlier than --to");

const detail = args.detail ?? (args.span || args.session ? "conversation" : "preview");
if (!["preview", "conversation", "raw"].includes(detail)) {
  throw new Error("Detail must be preview, conversation, or raw");
}
if (args.span && detail === "preview") {
  throw new Error("Use conversation or raw detail when reading a span");
}

const interactions = new InteractionsDb(interactionsDbPath);
const results = args.span
  ? [
      {
        span: interactions.getResponseSpanById(Number(args.span)),
        matchedIds: [],
        excerpts: [],
      },
    ]
  : args.session
    ? interactions.getSessionSpans(args.session, limit, from, to).map((span) => ({
        span,
        matchedIds: [],
        excerpts: span.messages
          .filter((message) => message.contentType !== "commentary")
          .map((message) => ({
            role: message.role === "agent" ? "assistant" : message.role,
            content:
              message.content.length > 240
                ? `${message.content.slice(0, 240)} ...`
                : message.content,
          })),
      }))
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

const selection = args.session ? { sessionId: args.session, limit, from, to } : {};
const output = JSON.stringify({ query, detail, ...selection, memories: recalled }, null, 2);
const outputCharacters = output.length + 1;

await logger({
  type: "memory.recalled",
  operation: args.span ? "expand" : args.session ? "session" : "search",
  query,
  detail,
  sort,
  sessionId,
  targetSessionId: args.session,
  ...(args.session ? { limit, from, to } : {}),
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
