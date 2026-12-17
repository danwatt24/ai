import { fileURLToPath } from "node:url";

export { InteractionsDb } from "./interactionsDb";
export type { Cursor, InsertInteraction, Interaction } from "./schema";

export const interactionsDbPath = fileURLToPath(new URL("../../interactions.db", import.meta.url));
export const knowledgeDbPath = fileURLToPath(new URL("../../knowledge.db", import.meta.url));
