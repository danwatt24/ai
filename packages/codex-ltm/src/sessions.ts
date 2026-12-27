import { runRecallCommand } from "external-memory/cli";
import { openInteractionRecall } from "./db";

const { result } = runRecallCommand(openInteractionRecall(), [
  "sessions",
  ...process.argv.slice(2),
]);
console.log(JSON.stringify(result, null, 2));
