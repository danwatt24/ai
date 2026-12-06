import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { RelationalDb } from "./db";

const { positionals: [command], values: args } = parseArgs({
  allowPositionals: true,
  options: {
    entity: { type: "string" },
    topic: { type: "string" },
    name: { type: "string" },
    content: { type: "string" },
    conclusion: { type: "string" },
    span: { type: "string", multiple: true },
  },
});

function required(name: "entity" | "topic" | "name" | "content" | "conclusion") {
  const value = args[name];
  if (!value) throw new Error(`Missing --${name}`);
  return value;
}

const dbPath = fileURLToPath(new URL("../interactions.db", import.meta.url));
const db = new RelationalDb(dbPath);
let result;

switch (command) {
  case "entities":
    result = db.getEntities();
    break;
  case "create-entity":
    result = db.createEntity(required("name"));
    break;
  case "topics":
    result = db.getTopics(Number(required("entity")));
    break;
  case "create-topic":
    result = db.createTopic(Number(required("entity")), required("name"));
    break;
  case "topic":
    result = db.getTopic(Number(required("topic")));
    if (!result) throw new Error(`Unknown topic ID: ${args.topic}`);
    break;
  case "revisions":
    result = db.getRevisions(Number(required("topic")));
    break;
  case "revise":
    result = db.addRevision({
      topicId: Number(required("topic")),
      content: required("content"),
      conclusion: required("conclusion"),
      sourceSpanIds: args.span?.map(Number),
    });
    break;
  default:
    throw new Error(
      "Choose entities, create-entity, topics, create-topic, topic, revisions, or revise",
    );
}

console.log(JSON.stringify(result, null, 2));
