import { runCommand } from "knowledge-graph/cli";
import { knowledgeDbPath } from "./db";
import { openKnowledgeGraph } from "./knowledge/openKnowledgeGraph";

const { graph, backup } = await openKnowledgeGraph(knowledgeDbPath);
const { result, changed } = runCommand(graph, process.argv.slice(2));
if (changed) await backup();

console.log(JSON.stringify(result, null, 2));
