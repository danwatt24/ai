import { parseArgs } from "node:util";
import { knowledgeDbPath } from "../db";
import { openKnowledgeGraph } from "./openKnowledgeGraph";

const {
  positionals: [command],
  values: args,
} = parseArgs({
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

const { graph: db, backup } = await openKnowledgeGraph(knowledgeDbPath);
let result;

switch (command) {
  case "entities":
    result = db.getEntities();
    break;
  case "create-entity":
    result = db.createEntity(required("name"));
    await backup();
    break;
  case "topics":
    result = db.getTopics(Number(required("entity")));
    break;
  case "create-topic":
    result = db.createTopic(Number(required("entity")), required("name"));
    await backup();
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
      sources: args.span?.map((spanId) => ({
        kind: "conversation",
        locator: { spanId: Number(spanId) },
      })),
    });
    await backup();
    break;
  default:
    throw new Error(
      "Choose entities, create-entity, topics, create-topic, topic, revisions, or revise",
    );
}

console.log(JSON.stringify(result, null, 2));
