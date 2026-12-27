import { runRecallCommand } from "external-memory/cli";
import { parseArgs } from "node:util";
import { codexSource, openInteractionRecall } from "./db";
import { logger } from "./utils";

const argv = process.argv.slice(2);
const { values: args } = parseArgs({
  args: argv,
  allowPositionals: true,
  strict: false,
  options: {
    span: { type: "string" },
    session: { type: "string" },
    sort: { type: "string" },
    "include-active": { type: "boolean", default: false },
  },
});
const sessionId = args["include-active"] ? undefined : process.env.CODEX_THREAD_ID;
if (!args.span && !args.session && !args["include-active"] && !sessionId) {
  throw new Error("Search requires CODEX_THREAD_ID; use --include-active outside Codex");
}

const { result, matches } = runRecallCommand(
  openInteractionRecall(),
  args.session ? ["recall", "--source", "codex", ...argv] : ["recall", ...argv],
  sessionId ? codexSource(sessionId) : undefined,
);
const output = JSON.stringify(result, null, 2);
const outputCharacters = output.length + 1;
if ("memories" in result) {
  await logger({
    type: "memory.recalled",
    operation: args.span ? "expand" : args.session ? "session" : "search",
    query: result.query,
    detail: result.detail,
    sort: args.sort ?? "relevance",
    sessionId,
    targetSessionId: result.sessionId,
    limit: result.limit,
    from: result.from,
    to: result.to,
    includeActive: args["include-active"],
    memories: matches,
    outputCharacters,
    outputBytes: Buffer.byteLength(output + "\n"),
    estimatedOutputTokens: Math.ceil(outputCharacters / 4),
  });
}
console.log(output);
