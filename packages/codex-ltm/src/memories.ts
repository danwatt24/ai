import type { RelationalDb } from "./db";

export function searchMemories(
  interactions: RelationalDb,
  query: string,
  sessionId?: string,
  limit = 5,
  sort: "relevance" | "recent" = "relevance",
) {
  const memories = new Map<
    number,
    {
      span: ReturnType<RelationalDb["getResponseSpan"]>;
      matchedIds: number[];
      excerpts: { role: string; content: string }[];
    }
  >();

  for (const match of interactions.search(query, sessionId, limit, sort)) {
    const span = interactions.getResponseSpan(match);
    let memory = memories.get(span.id);
    if (!memory) {
      memory = { span, matchedIds: [], excerpts: [] };
      memories.set(span.id, memory);
    }
    memory.matchedIds.push(match.id);
    memory.excerpts.push({
      role: match.role === "agent" ? "assistant" : match.role,
      content: match.excerpt,
    });
  }

  return [...memories.values()];
}

export function previewMemory({
  span,
  excerpts,
}: Pick<ReturnType<typeof searchMemories>[number], "span" | "excerpts">) {
  return {
    spanId: span.id,
    startDate: span.messages[0].createdAt,
    endDate: span.messages[span.messages.length - 1].createdAt,
    complete: span.complete,
    excerpts,
  };
}
