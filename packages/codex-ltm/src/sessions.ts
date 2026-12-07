import { parseArgs } from "node:util";
import { RelationalDb } from "./db";

const { values: args } = parseArgs({
  options: {
    workspace: { type: "string" },
  },
});

const db = new RelationalDb();
console.log(
  JSON.stringify({ sessions: db.getSessions(args.workspace) }, null, 2),
);
