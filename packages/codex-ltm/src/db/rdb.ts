import Database from "better-sqlite3";
import { and, eq } from "drizzle-orm";
import {
  drizzle,
  type BetterSQLite3Database,
} from "drizzle-orm/better-sqlite3";
import {
  schema,
  type Cursor,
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
}
