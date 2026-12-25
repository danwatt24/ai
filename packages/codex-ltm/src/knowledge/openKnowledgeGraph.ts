import { KnowledgeGraph } from "external-memory";
import { randomUUID } from "node:crypto";
import { mkdir, readdir, rm } from "node:fs/promises";
import { dirname, join } from "node:path";

export async function openKnowledgeGraph(path: string) {
  const graph = new KnowledgeGraph(path);
  const directory = join(dirname(path), "backups");

  async function backup() {
    await mkdir(directory, { recursive: true });
    await graph.backup(join(directory, `knowledge-${Date.now()}-${randomUUID()}.db`));

    const snapshots = (await readdir(directory))
      .filter((name) => /^knowledge-\d{13}-[\da-f-]{36}\.db$/.test(name))
      .sort();
    for (const name of snapshots.slice(0, -10)) {
      await rm(join(directory, name), { force: true });
    }
  }

  if (graph.migrate()) await backup();
  return { graph, backup };
}
