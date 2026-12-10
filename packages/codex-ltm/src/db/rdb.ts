import Database from "better-sqlite3";
import { and, asc, desc, eq, getTableColumns, gt, gte, lt, lte, ne, or, sql } from "drizzle-orm";
import { drizzle, type BetterSQLite3Database } from "drizzle-orm/better-sqlite3";
import { fileURLToPath } from "node:url";
import {
  schema,
  type Cursor,
  type InsertCursor,
  type InsertInteraction,
  type Interaction,
} from "./schema";

const { interactions, cursors, entities, topics, revisions, revisionSources } = schema;

const _dbPath = fileURLToPath(new URL("../../interactions.db", import.meta.url));

export class RelationalDb {
  private _db: BetterSQLite3Database<typeof schema>;

  constructor(dbPath = _dbPath) {
    const sqlite = new Database(dbPath);
    sqlite.pragma("foreign_keys = ON");
    this._db = drizzle(sqlite, { schema });

    const searchIndex = sqlite
      .prepare("select name from sqlite_master where name = 'interactions_fts'")
      .get();
    if (!searchIndex) {
      sqlite.exec(`
        create virtual table interactions_fts using fts5(content);

        insert into interactions_fts (rowid, content)
        select id, content from interactions
        where content_type in ('user', 'final_answer');

        create trigger interactions_fts_insert after insert on interactions
        when new.content_type in ('user', 'final_answer')
        begin
          insert into interactions_fts (rowid, content)
          values (new.id, new.content);
        end;
      `);
    }
  }

  createEntity(name: string) {
    const now = new Date().toISOString();
    return this._db
      .insert(entities)
      .values({ name, createdAt: now, updatedAt: now })
      .returning()
      .get();
  }

  getEntities() {
    return this._db.select().from(entities).orderBy(asc(entities.id)).all();
  }

  createTopic(entityId: number, name: string) {
    const now = new Date().toISOString();
    return this._db
      .insert(topics)
      .values({ entityId, name, createdAt: now, updatedAt: now })
      .returning()
      .get();
  }

  getTopics(entityId: number) {
    return this._db
      .select()
      .from(topics)
      .where(eq(topics.entityId, entityId))
      .orderBy(asc(topics.id))
      .all();
  }

  getTopic(id: number) {
    return this._db.select().from(topics).where(eq(topics.id, id)).get();
  }

  addRevision(update: {
    topicId: number;
    content: string;
    conclusion: string;
    sourceSpanIds?: number[];
  }) {
    return this._db.transaction((tx) => {
      const previous = tx
        .select({ id: revisions.id })
        .from(revisions)
        .where(eq(revisions.topicId, update.topicId))
        .orderBy(desc(revisions.id))
        .get();
      const now = new Date().toISOString();
      const revision = tx
        .insert(revisions)
        .values({
          topicId: update.topicId,
          content: update.content,
          previousRevisionId: previous?.id,
          createdAt: now,
        })
        .returning()
        .get();

      if (update.sourceSpanIds?.length) {
        tx.insert(revisionSources)
          .values(
            update.sourceSpanIds.map((spanId) => ({
              revisionId: revision.id,
              spanId,
            })),
          )
          .run();
      }

      tx.update(topics)
        .set({ conclusion: update.conclusion, updatedAt: now })
        .where(eq(topics.id, update.topicId))
        .run();
      return revision;
    });
  }

  getRevisions(topicId: number) {
    const history = this._db
      .select()
      .from(revisions)
      .where(eq(revisions.topicId, topicId))
      .orderBy(asc(revisions.id))
      .all();
    const sources = this._db
      .select({
        revisionId: revisionSources.revisionId,
        spanId: revisionSources.spanId,
      })
      .from(revisionSources)
      .innerJoin(revisions, eq(revisionSources.revisionId, revisions.id))
      .where(eq(revisions.topicId, topicId))
      .orderBy(asc(revisionSources.spanId))
      .all();

    return history.map((revision) => ({
      ...revision,
      sourceSpanIds: sources
        .filter((source) => source.revisionId === revision.id)
        .map((source) => source.spanId),
    }));
  }

  search(query: string, sessionId?: string, limit = 5, sort: "relevance" | "recent" = "relevance") {
    return this._db
      .select({
        ...getTableColumns(interactions),
        excerpt: sql<string>`snippet(interactions_fts, 0, '[', ']', ' ... ', 32)`,
      })
      .from(interactions)
      .innerJoin(sql`interactions_fts`, eq(interactions.id, sql`interactions_fts.rowid`))
      .where(
        and(
          sql`interactions_fts match ${query}`,
          sessionId === undefined
            ? undefined
            : or(ne(interactions.sessionId, sessionId), eq(interactions.recallable, true)),
        ),
      )
      .orderBy(
        ...(sort === "recent"
          ? [desc(interactions.createdAt), desc(interactions.id)]
          : [sql`interactions_fts.rank`]),
      )
      .limit(limit)
      .all();
  }

  getCursor(source: Cursor["source"], sessionId: Cursor["sessionId"]) {
    return this._db
      .select()
      .from(cursors)
      .where(and(eq(cursors.source, source), eq(cursors.sessionId, sessionId)))
      .get();
  }

  getSessions(workspace?: string) {
    const lastActivity = sql<string>`coalesce(max(${interactions.createdAt}), ${cursors.updatedAt})`;
    return this._db
      .select({
        source: cursors.source,
        sessionId: cursors.sessionId,
        cwd: cursors.cwd,
        lastActivity,
      })
      .from(cursors)
      .leftJoin(
        interactions,
        and(eq(interactions.source, cursors.source), eq(interactions.sessionId, cursors.sessionId)),
      )
      .where(workspace ? sql`instr(${cursors.cwd}, ${workspace}) > 0` : undefined)
      .groupBy(cursors.source, cursors.sessionId, cursors.cwd, cursors.updatedAt)
      .orderBy(desc(lastActivity), asc(cursors.sessionId))
      .all();
  }

  getResponseSpan(match: Interaction) {
    const session = and(
      eq(interactions.source, match.source),
      eq(interactions.sessionId, match.sessionId),
    );
    const previous = this._db
      .select({ ordinal: interactions.ordinal })
      .from(interactions)
      .where(
        and(
          session,
          eq(interactions.contentType, "final_answer"),
          lt(interactions.ordinal, match.ordinal),
        ),
      )
      .orderBy(desc(interactions.ordinal))
      .get();
    const next = this._db
      .select({ id: interactions.id, ordinal: interactions.ordinal })
      .from(interactions)
      .where(
        and(
          session,
          eq(interactions.contentType, "final_answer"),
          gte(interactions.ordinal, match.ordinal),
        ),
      )
      .orderBy(asc(interactions.ordinal))
      .get();

    const messages = this._db
      .select()
      .from(interactions)
      .where(
        and(
          session,
          gt(interactions.ordinal, previous?.ordinal ?? -1),
          next ? lte(interactions.ordinal, next.ordinal) : undefined,
        ),
      )
      .orderBy(asc(interactions.ordinal))
      .all();

    return {
      id: messages[messages.length - 1].id,
      source: match.source,
      sessionId: match.sessionId,
      complete: next !== undefined,
      messages,
    };
  }

  getResponseSpanById(id: number) {
    const match = this._db.select().from(interactions).where(eq(interactions.id, id)).get();
    if (!match) throw new Error(`Unknown span ID: ${id}`);
    return this.getResponseSpan(match);
  }

  getSessionSpans(sessionId: string, limit = 5, from?: string, to?: string) {
    const anchors = this._db.all<{ id: number }>(sql`
      with numbered as (
        select source, ordinal, created_at,
          coalesce(sum(case when content_type = 'final_answer' then 1 else 0 end)
            over (partition by source order by ordinal
              rows between unbounded preceding and 1 preceding), 0) as span_number
        from interactions
        where session_id = ${sessionId}
      ), spans as (
        select source, max(ordinal) as end_ordinal,
          min(julianday(created_at)) as start_time,
          max(julianday(created_at)) as end_time
        from numbered
        group by source, span_number
      )
      select i.id from spans
      join interactions i on i.source = spans.source
        and i.session_id = ${sessionId} and i.ordinal = spans.end_ordinal
      where ${from ? sql`spans.end_time >= julianday(${from})` : sql`1`}
        and ${to ? sql`spans.start_time < julianday(${to})` : sql`1`}
      order by i.ordinal desc
      limit ${limit}
    `);

    return anchors.reverse().map(({ id }) => this.getResponseSpanById(id));
  }

  upsertCursor(cursor: InsertCursor) {
    const values: InsertCursor = {
      ...cursor,
      updatedAt: new Date().toISOString(),
    };
    this._db
      .insert(cursors)
      .values(values)
      .onConflictDoUpdate({
        target: [cursors.source, cursors.sessionId],
        set: {
          transcriptPath: values.transcriptPath,
          cwd: values.cwd,
          byteOffset: values.byteOffset,
          updatedAt: values.updatedAt,
        },
      })
      .run();
  }

  insert(event: InsertInteraction) {
    this._db
      .insert(interactions)
      .values(event)
      .onConflictDoNothing({
        target: [interactions.source, interactions.sessionId, interactions.ordinal],
      })
      .run();
  }

  markRecallableBefore(source: Interaction["source"], sessionId: string, ordinal: number) {
    this._db
      .update(interactions)
      .set({ recallable: true })
      .where(
        and(
          eq(interactions.source, source),
          eq(interactions.sessionId, sessionId),
          lt(interactions.ordinal, ordinal),
        ),
      )
      .run();
  }

  excludeNewestMatching(
    message: Pick<Interaction, "source" | "sessionId" | "role" | "contentHash" | "content"> & {
      beforeOrdinal: number;
    },
  ) {
    const match = this._db
      .select({ id: interactions.id })
      .from(interactions)
      .where(
        and(
          eq(interactions.source, message.source),
          eq(interactions.sessionId, message.sessionId),
          eq(interactions.role, message.role),
          eq(interactions.contentHash, message.contentHash),
          eq(interactions.content, message.content),
          eq(interactions.recallable, true),
          lt(interactions.ordinal, message.beforeOrdinal),
        ),
      )
      .orderBy(desc(interactions.ordinal))
      .limit(1);

    this._db
      .update(interactions)
      .set({ recallable: false })
      .where(eq(interactions.id, match))
      .run();
  }
}
