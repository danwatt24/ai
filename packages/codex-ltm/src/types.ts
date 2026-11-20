export namespace Backfill {
  type UserMessage = {
    type: "UserMessage";
    content: { type: "text"; text: string }[];
  };

  type AgentMessage = {
    type: "AgentMessage";
    content: { type: "Text"; text: string }[];
    phase: "commentary" | "final_answer";
  };

  type BaseLine = { timestamp: string; ordinal: number };

  export type EventMessageLine = BaseLine & {
    type: "event_msg";
    payload: {
      type: string;
      turn_id: string;
      item?: UserMessage | AgentMessage;
    };
  };

  export type CompactedLine = BaseLine & {
    type: "compacted";
    payload: {
      replacement_history: {
        type: "message";
        role: string;
        content: { type: string; text: string }[];
      }[];
      retained_context?: {
        user_messages: { text: string }[];
        assistant_messages: {
          text: string;
          phase?: AgentMessage["phase"];
        }[];
      };
    };
  };

  export type Line = EventMessageLine | CompactedLine;
}

export namespace Hook {
  type StopEvent = {
    hook_event_name: "Stop";
    stop_hook_active: boolean;
    last_assistant_message: string;
  };

  type PromptEvent = {
    hook_event_name: "UserPromptSubmit";
    prompt: string;
  };

  export type Event = {
    session_id: string;
    turn_id: string;
    transcript_path: string;
    cwd: string;
    hook_event_name: string;
    model: string;
  } & (StopEvent | PromptEvent);
}
