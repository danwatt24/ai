import Database from "better-sqlite3";
import {
  and, asc, desc, eq, getTableColumns, gt, gte, lt, lte, ne, or, sql,
} from "drizzle-orm";
import {
  drizzle,
  type BetterSQLite3Database,
} from "drizzle-orm/better-sqlite3";
import {
  schema,
  type Cursor,
  type Interaction,
  type InsertCursor,
  type InsertInteraction,
} from "./schema";

const { interactions, cursors } = schema;

export class RelationalDb {
  private _db: BetterSQLite3Database<typeof schema>;

  constructor(dbPath: string) {
    const sqlite = new Database(dbPath);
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

  search(
    query: string,
    sessionId?: string,
    limit = 5,
    sort: "relevance" | "recent" = "relevance",
  ) {
    return this._db
      .select({
        ...getTableColumns(interactions),
        excerpt: sql<string>`snippet(interactions_fts, 0, '[', ']', ' ... ', 32)`,
      })
      .from(interactions)
      .innerJoin(
        sql`interactions_fts`,
        eq(interactions.id, sql`interactions_fts.rowid`),
      )
      .where(
        and(
          sql`interactions_fts match ${query}`,
          sessionId === undefined
            ? undefined
            : or(
                ne(interactions.sessionId, sessionId),
                eq(interactions.recallable, true),
              ),
        ),
      )
      .orderBy(...(sort === "recent"
        ? [desc(interactions.createdAt), desc(interactions.id)]
        : [sql`interactions_fts.rank`]))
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
    const match = this._db
      .select()
      .from(interactions)
      .where(eq(interactions.id, id))
      .get();
    if (!match) throw new Error(`Unknown span ID: ${id}`);
    return this.getResponseSpan(match);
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
        target: [
          interactions.source,
          interactions.sessionId,
          interactions.ordinal,
        ],
      })
      .run();
  }

  markRecallableBefore(
    source: Interaction["source"],
    sessionId: string,
    ordinal: number,
  ) {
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
    message: Pick<
      Interaction,
      "source" | "sessionId" | "role" | "contentHash" | "content"
    > & { beforeOrdinal: number },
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
