import {
  type AnySQLiteColumn,
  index,
  integer,
  primaryKey,
  sqliteTable,
  text,
  unique,
} from "drizzle-orm/sqlite-core";

export const interactions = sqliteTable(
  "interactions",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    source: text("source", { enum: ["codex"] }).notNull(),
    ordinal: integer("ordinal").notNull(),
    sessionId: text("session_id").notNull(),
    turnId: text("turn_id").notNull(),
    model: text("model").notNull(),
    role: text("role", { enum: ["user", "agent", "unknown"] }).notNull(),
    content: text("content").notNull(),
    contentType: text("content_type", {
      enum: ["user", "commentary", "final_answer"],
    }).notNull(),
    contentHash: text("content_hash").notNull(),
    recallable: integer("recallable", { mode: "boolean" })
      .notNull()
      .default(false),
    createdAt: text("created_at").notNull(),
  },
  (table) => [
    unique("unique_interactions__source__session__ordinal").on(
      table.source,
      table.sessionId,
      table.ordinal,
    ),
    index("index_interactions__lookup").on(
      table.source,
      table.sessionId,
      table.role,
      table.contentHash,
      table.ordinal,
    ),
  ],
);

export type InsertInteraction = typeof interactions.$inferInsert;
export type Interaction = typeof interactions.$inferSelect;

export const cursors = sqliteTable(
  "cursors",
  {
    source: text("source", { enum: ["codex"] }).notNull(),
    sessionId: text("session_id").notNull(),
    transcriptPath: text("transcript_path").notNull(),
    cwd: text("cwd"),
    byteOffset: integer("byte_offset").notNull(),
    updatedAt: text("updated_at").notNull(),
  },
  (table) => [
    primaryKey({ columns: [table.source, table.sessionId] }),
    unique("unique__cursors__source__transcript_path").on(
      table.source,
      table.transcriptPath,
    ),
  ],
);

export type InsertCursor = typeof cursors.$inferInsert;
export type Cursor = typeof cursors.$inferSelect;

export const entities = sqliteTable("entities", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  name: text("name").notNull(),
  createdAt: text("created_at").notNull(),
  updatedAt: text("updated_at").notNull(),
});

export type InsertEntity = typeof entities.$inferInsert;
export type Entity = typeof entities.$inferSelect;

export const topics = sqliteTable("topics", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  entityId: integer("entity_id")
    .notNull()
    .references(() => entities.id),
  name: text("name").notNull(),
  conclusion: text("conclusion"),
  createdAt: text("created_at").notNull(),
  updatedAt: text("updated_at").notNull(),
});

export type InsertTopic = typeof topics.$inferInsert;
export type Topic = typeof topics.$inferSelect;

export const revisions = sqliteTable("revisions", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  topicId: integer("topic_id")
    .notNull()
    .references(() => topics.id),
  content: text("content").notNull(),
  previousRevisionId: integer("previous_revision_id").references(
    (): AnySQLiteColumn => revisions.id,
  ),
  createdAt: text("created_at").notNull(),
});

export type InsertRevision = typeof revisions.$inferInsert;
export type Revision = typeof revisions.$inferSelect;

export const revisionSources = sqliteTable(
  "revision_sources",
  {
    revisionId: integer("revision_id")
      .notNull()
      .references(() => revisions.id),
    spanId: integer("span_id")
      .notNull()
      .references(() => interactions.id),
  },
  (table) => [primaryKey({ columns: [table.revisionId, table.spanId] })],
);

export const schema = {
  interactions, cursors, entities, topics, revisions, revisionSources,
};
