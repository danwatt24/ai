import { parseArgs } from "node:util";
import { InteractionsDb, interactionsDbPath } from "./db";

const { values: args } = parseArgs({
  options: {
    workspace: { type: "string" },
  },
});

const db = new InteractionsDb(interactionsDbPath);
console.log(JSON.stringify({ sessions: db.getSessions(args.workspace) }, null, 2));
