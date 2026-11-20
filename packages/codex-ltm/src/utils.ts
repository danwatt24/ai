import { hash } from "node:crypto";
import { createReadStream } from "node:fs";
import { appendFile } from "node:fs/promises";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

export function hashContent(content: string) {
  return hash("sha256", content);
}

export async function readJsonlFromOffset<T>(
  filePath: string,
  startOffset: number,
  cb: (line: T) => void,
) {
  const stream = createReadStream(filePath, {
    start: startOffset,
    encoding: "utf8",
  });

  const lines = readline.createInterface({
    input: stream,
    crlfDelay: Infinity,
  });

  for await (const line of lines) {
    if (line.trim()) {
      cb(JSON.parse(line) as T);
    }
  }

  return startOffset + stream.bytesRead;
}

const logPath = fileURLToPath(new URL("../debug.jsonl", import.meta.url));
export async function logger(log: unknown) {
  if (log instanceof Error) {
    log = {
      name: log.name,
      message: log.message,
      stack: log.stack,
    };
  }
  const entry = JSON.stringify({
    timestamp: new Date().toISOString(),
    event: log,
  });
  await appendFile(logPath, `${entry}\n`, "utf8");
}
