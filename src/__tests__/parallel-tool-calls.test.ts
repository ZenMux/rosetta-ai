import type OpenAI from "openai";
import { MessagesToChatCompletionConverter, ResponsesToChatCompletionConverter } from "../index";

type Chunk = OpenAI.ChatCompletionChunk;
type Delta = Chunk["choices"][number]["delta"];
function chunk(delta: Delta, finish_reason: "tool_calls" | null = null): Chunk {
  return {
    id: "chatcmpl-test",
    created: 1,
    model: "test",
    object: "chat.completion.chunk",
    choices: [{ index: 0, delta, finish_reason, logprobs: null }],
  };
}

function start(index: number) {
  return {
    index,
    id: `call_${index}`,
    type: "function" as const,
    function: { name: "lookup", arguments: '{"key":"' },
  };
}
function end(index: number) {
  return { index, function: { arguments: `${index}"}` } };
}

const usage = { prompt_tokens: 9, completion_tokens: 7, total_tokens: 16 };
const tail = { ...chunk({}), choices: [], usage };

describe.each([true, false])("interleaved Chat tool deltas (batched=%s)", batched => {
  function input() {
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

  it("only writes to an open Anthropic block and preserves argument fragments", () => {
    const c = new MessagesToChatCompletionConverter();
    c.convertRequest({ model: "test", messages: [], max_tokens: 100, stream: true });
    const events = input().flatMap(x => c.convertStreamChunk(x));
    let open: number | null = null;
    const args = new Map<number, string>();
    for (const e of events) {
      if (e.type === "content_block_start") {
        expect(open).toBeNull();
        open = e.index;
        if (e.content_block.type === "tool_use") {
          expect(e.content_block.id).toBe(`call_${e.index - 1}`);
          args.set(e.index, "");
        }
      } else if (e.type === "content_block_delta") {
        expect(e.index).toBe(open);
        if (e.delta.type === "input_json_delta") {
          args.set(e.index, args.get(e.index) + e.delta.partial_json);
        }
      } else if (e.type === "content_block_stop") {
        expect(e.index).toBe(open);
        open = null;
      }
    }
    expect(open).toBeNull();
    expect([...args.values()]).toEqual(['{"key":"0"}', '{"key":"1"}', '{"key":"2"}']);
    expect(events.at(-2)).toMatchObject({ type: "message_delta", usage: { output_tokens: 7 } });
    expect(events.at(-1)?.type).toBe("message_stop");
  });

  it("keeps Responses IDs, output indices, arguments and final output consistent", () => {
    const c = new ResponsesToChatCompletionConverter();
    const events = input().flatMap(x => c.convertStreamChunk(x));
    const added = events.filter(e => e.type === "response.output_item.added");
    const done = events.filter(e => e.type === "response.output_item.done");
    expect(added.map(e => e.output_index)).toEqual([0, 1, 2, 3]);
    expect(done.map(e => e.output_index)).toEqual([0, 1, 2, 3]);
    expect(new Set(added.map(e => e.item.id)).size).toBe(4);
    for (let i = 1; i <= 3; i++) {
      const id = added[i].item.id;
      const parts = events
        .filter(e => e.type === "response.function_call_arguments.delta")
        .filter(e => e.item_id === id);
      expect(parts.every(e => e.output_index === i)).toBe(true);
      const args = `{"key":"${i - 1}"}`;
      expect(parts.map(e => e.delta).join("")).toBe(args);
      expect(done[i].item).toMatchObject({ id, call_id: `call_${i - 1}`, arguments: args });
    }
    expect(events.at(-1)).toMatchObject({
      type: "response.completed",
      response: { output: done.map(e => e.item), usage: { total_tokens: 16 } },
    });
  });
});

it("streams both Responses calls immediately and handles a finish carrying data", () => {
  const c = new ResponsesToChatCompletionConverter();
  const first = c.convertStreamChunk(chunk({ tool_calls: [start(0), start(1)] }));
  expect(
    first.filter(e => e.type === "response.function_call_arguments.delta").map(e => e.output_index)
  ).toEqual([0, 1]);
  const last = c.convertStreamChunk(chunk({ tool_calls: [end(1), end(0)] }, "tool_calls"));
  expect(
    last.filter(e => e.type === "response.function_call_arguments.done").map(e => e.arguments)
  ).toEqual(['{"key":"0"}', '{"key":"1"}']);
  expect(c.finalizeStream().at(-1)?.type).toBe("response.completed");
  expect(c.finalizeStream()).toEqual([]);
});

it("routes interleaved function and custom inputs by sparse Chat indices", () => {
  const c = new ResponsesToChatCompletionConverter();
  const events = [
    chunk({
      tool_calls: [
        start(9),
        { index: 2, id: "other", type: "custom", custom: { name: "shell", input: "pwd" } },
      ],
    } as unknown as Delta),
    chunk({ content: "text" }),
    chunk({ tool_calls: [{ index: 2, custom: { input: "\n" } }, end(9)] } as unknown as Delta),
    chunk({}, "tool_calls"),
    tail,
  ].flatMap(x => c.convertStreamChunk(x));
  expect(events.map(e => e.sequence_number)).toEqual(events.map((_, i) => i));
  expect(
    events.filter(e => e.type === "response.custom_tool_call_input.delta").map(e => e.delta)
  ).toEqual(["pwd", "\n"]);
  expect(events.at(-1)).toMatchObject({
    type: "response.completed",
    response: {
      output: [
        { type: "function_call", call_id: "call_9", arguments: '{"key":"9"}' },
        { type: "custom_tool_call", call_id: "other", input: "pwd\n" },
        { type: "message", content: [{ text: "text" }] },
      ],
    },
  });
});

it("streams the first Messages tool and coalesces the remaining raw fragments at a block transition", () => {
  const c = new MessagesToChatCompletionConverter();
  const first = c.convertStreamChunk(chunk({ tool_calls: [start(4), start(8)] }));
  expect(first.at(-1)).toMatchObject({
    type: "content_block_delta",
    index: 0,
    delta: { partial_json: '{"key":"' },
  });
  c.convertStreamChunk(chunk({ tool_calls: [end(4), end(8)] }));
  const next = c.convertStreamChunk(chunk({ content: "next" }));
  expect(next).toMatchObject([
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { id: "call_8" } },
    { type: "content_block_delta", index: 1, delta: { partial_json: '{"key":"8"}' } },
    { type: "content_block_stop", index: 1 },
    { type: "content_block_start", index: 2 },
    { type: "content_block_delta", index: 2, delta: { text: "next" } },
  ]);
});

it("does not parse, repair or drop truncated Messages arguments on length", () => {
  const c = new MessagesToChatCompletionConverter();
  const final = chunk({ tool_calls: [start(0), start(1)] });
  final.choices[0].finish_reason = "length";
  const events = c.convertStreamChunk(final);
  expect(events).toContainEqual({
    type: "content_block_delta",
    index: 1,
    delta: { type: "input_json_delta", partial_json: '{"key":"' },
  });
  expect(events.at(-2)).toMatchObject({
    type: "message_delta",
    delta: { stop_reason: "max_tokens" },
  });
  expect(events.at(-1)?.type).toBe("message_stop");
});
