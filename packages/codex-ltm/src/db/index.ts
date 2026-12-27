import { InteractionRecall } from "external-memory";
import { fileURLToPath } from "node:url";

const interactionsDbPath = fileURLToPath(new URL("../../interactions.db", import.meta.url));
export const knowledgeDbPath = fileURLToPath(new URL("../../knowledge.db", import.meta.url));

export function openInteractionRecall() {
  const ir = new InteractionRecall(interactionsDbPath);
  ir.migrate();
  return ir;
}

export function codexSource(sessionId: string) {
  return { kind: "codex", sessionId };
}
