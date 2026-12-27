import { knowledgeDbPath } from "./db";
import { knowledgeRecall } from "./knowledge/recall";
import { captureInteractions } from "./processors";
import type { Hook } from "./types";
import { logger } from "./utils";

const chunks: Buffer[] = [];

for await (const chunk of process.stdin) {
  chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
}

const input = Buffer.concat(chunks).toString("utf8");
const event = JSON.parse(input) as Hook.Event;
if (event.hook_event_name === "UserPromptSubmit") {
  await knowledgeRecall(event, knowledgeDbPath);
}
if (event.hook_event_name === "Stop") {
  try {
    await logger(event);
    await captureInteractions(event);
  } catch (error) {
    await logger(error).catch(console.error);
    console.log(
      JSON.stringify({
        systemMessage: "Codex LTM couldn't finish saving this exchange. Check debug.jsonl.",
      }),
    );
  }
}
