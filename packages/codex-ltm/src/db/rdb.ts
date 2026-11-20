import Database from "better-sqlite3";
import { and, desc, eq, lt } from "drizzle-orm";
import {
  drizzle,
  type BetterSQLite3Database,
} from "drizzle-orm/better-sqlite3";
import {
  schema,
  type Cursor,
  type Interaction,
  type NewCursor,
  type NewInteraction,
} from "./schema";

const { interactions, cursors } = schema;

export class RelationalDb {
  private _db: BetterSQLite3Database<typeof schema>;

  constructor(dbPath: string) {
    const sqlite = new Database(dbPath);
    this._db = drizzle(sqlite, { schema });
  }

  getCursor(source: Cursor["source"], sessionId: Cursor["sessionId"]) {
    return this._db
      .select()
      .from(cursors)
      .where(and(eq(cursors.source, source), eq(cursors.sessionId, sessionId)))
      .get();
  }

  upsertCursor(cursor: NewCursor) {
    const values: NewCursor = {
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

  insert(event: NewInteraction) {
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
