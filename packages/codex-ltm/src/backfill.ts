import fs from "fs";
import readline from "node:readline/promises";
import { type Backfill } from "./types";

const path =
  "/Users/dan/.codex/sessions/2026/06/18/rollout-2026-06-18T18-29-56-019edd7f-bd86-7793-bd7d-e1b72084032d.jsonl";

const lines = readline.createInterface({
  input: fs.createReadStream(path),
  crlfDelay: Infinity,
});

let userCount = 0,
  agentCount = 0;
const interactions: Record<string, { user?: any; agent?: any }> = {};
for await (const line of lines) {
  const parsed = JSON.parse(line) as Backfill.Line;
  if (parsed.type === "event_msg" && parsed.payload.item) {
    const turnId = parsed.payload.turn_id;
    if (!interactions[turnId]) interactions[turnId] = {};
    switch (parsed.payload.item.type) {
      case "UserMessage":
        interactions[turnId].user = parsed;
        userCount++;
        break;
      case "AgentMessage":
        if (parsed.payload.item.phase === "final_answer") {
          interactions[turnId].agent = parsed;
          agentCount++;
        }
        break;
    }
  }
}

console.log("user:", userCount);
console.log("agent:", agentCount);
