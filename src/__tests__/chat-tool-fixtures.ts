import type OpenAI from "openai";

type Chunk = OpenAI.ChatCompletionChunk;
export type Delta = Chunk["choices"][number]["delta"];
export function chunk(delta: Delta, finish_reason: "tool_calls" | "length" | null = null): Chunk {
  return {
    id: "chatcmpl-test",
    created: 1,
    model: "test",
    object: "chat.completion.chunk",
    choices: [{ index: 0, delta, finish_reason, logprobs: null }],
  };
}

export function start(index: number) {
  return {
    index,
    id: `call_${index}`,
    type: "function" as const,
    function: { name: "lookup", arguments: '{"key":"' },
  };
}

export function end(index: number) {
  return { index, function: { arguments: `${index}"}` } };
}

const usage = { prompt_tokens: 9, completion_tokens: 7, total_tokens: 16 };
export const tail = { ...chunk({}), choices: [], usage };

export function interleavedCalls(batched: boolean) {
  const groups = [
    [start(0), start(1), start(2)],
    [end(2), end(0), end(1)],
  ];
  return [
    chunk({ content: "Checking" }),
    ...(batched ? groups : groups.flat().map(x => [x])).map(tool_calls => chunk({ tool_calls })),
    chunk({}, "tool_calls"),
    tail,
  ];
}
