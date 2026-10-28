export namespace Backfill {
  type UserMessage = {
    type: "UserMessage";
    content: {
      type: "text";
      text: string;
    }[];
  };

  type AgentMessage = {
    type: "AgentMessage";
    content: {
      type: "Text";
      text: string;
    }[];
    phase: "commentary" | "final_answer";
  };

  export type Line = {
    timestamp: string;
    ordinal: number;
    type: "event_msg";
    payload: {
      type: string;
      turn_id: string;
      item?: UserMessage | AgentMessage;
    };
  };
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
