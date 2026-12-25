import { MessagesToChatCompletionConverter } from "../chat-completions";
import {
  chunk,
  type Delta,
  end,
  interleavedCalls,
  start,
  tail,
} from "../../__tests__/chat-tool-fixtures";

describe.each([true, false])("interleaved Chat tool deltas (batched=%s)", batched => {
  it("only writes to an open Anthropic block and preserves argument fragments", () => {
    const c = new MessagesToChatCompletionConverter();
    c.convertRequest({ model: "test", messages: [], max_tokens: 100, stream: true });
    const events = interleavedCalls(batched).flatMap(x => c.convertStreamChunk(x));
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
});

it("streams the first tool and coalesces the remaining raw fragments before trailing text", () => {
  const c = new MessagesToChatCompletionConverter();
  const first = c.convertStreamChunk(chunk({ tool_calls: [start(4), start(8)] }));
  expect(first.at(-1)).toMatchObject({
    type: "content_block_delta",
    index: 0,
    delta: { partial_json: '{"key":"' },
  });
  c.convertStreamChunk(chunk({ tool_calls: [end(4), end(8)] }));
  const next = c.convertStreamChunk(chunk({ content: "next" }, "tool_calls"));
  expect(next).toMatchObject([
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { id: "call_8" } },
    { type: "content_block_delta", index: 1, delta: { partial_json: '{"key":"8"}' } },
    { type: "content_block_stop", index: 1 },
    { type: "content_block_start", index: 2 },
    { type: "content_block_delta", index: 2, delta: { text: "next" } },
    { type: "content_block_stop", index: 2 },
    { type: "message_delta" },
    { type: "message_stop" },
  ]);
});

it("does not parse, repair or drop truncated Messages arguments on length", () => {
  const c = new MessagesToChatCompletionConverter();
  const events = c.convertStreamChunk(chunk({ tool_calls: [start(0), start(1)] }, "length"));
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

it("resumes both calls across text and thinking, retaining first-seen block order", () => {
  const c = new MessagesToChatCompletionConverter();
  c.convertStreamChunk(chunk({ tool_calls: [start(3)] }));
  expect(c.convertStreamChunk(chunk({ content: "Check" }))).toEqual([]);
  c.convertStreamChunk(chunk({ content: "ing", tool_calls: [start(7)] }));
  c.convertStreamChunk(chunk({ reasoning_content: "why" } as Delta));
  const events = c.convertStreamChunk(chunk({ tool_calls: [end(7), end(3)] }, "tool_calls"));
  expect(events).toMatchObject([
    { type: "content_block_delta", index: 0, delta: { partial_json: '3"}' } },
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { type: "text" } },
    { type: "content_block_delta", index: 1, delta: { text: "Checking" } },
    { type: "content_block_stop", index: 1 },
    { type: "content_block_start", index: 2, content_block: { id: "call_7" } },
    { type: "content_block_delta", index: 2, delta: { partial_json: '{"key":"7"}' } },
    { type: "content_block_stop", index: 2 },
    { type: "content_block_start", index: 3, content_block: { type: "thinking" } },
    { type: "content_block_delta", index: 3, delta: { thinking: "why" } },
    { type: "content_block_stop", index: 3 },
    { type: "message_delta" },
    { type: "message_stop" },
  ]);
});

it("flushes a tool and deferred citations exactly once on a usage-only tail", () => {
  const c = new MessagesToChatCompletionConverter();
  c.convertStreamChunk(chunk({ tool_calls: [start(0)] }));
  c.convertStreamChunk(
    chunk({
      annotations: [
        {
          type: "url_citation",
          url_citation: {
            title: "Example",
            url: "https://example.com",
            start_index: 0,
            end_index: 1,
          },
        },
      ],
    } as Delta)
  );
  expect(c.convertStreamChunk(chunk({ tool_calls: [end(0)] }))).toMatchObject([
    { type: "content_block_delta", index: 0, delta: { partial_json: '0"}' } },
  ]);
  expect(c.convertStreamChunk(tail)).toMatchObject([
    { type: "content_block_stop", index: 0 },
    {
      type: "content_block_start",
      index: 1,
      content_block: { type: "web_search_tool_result", content: [{ title: "Example" }] },
    },
    { type: "content_block_stop", index: 1 },
    { type: "message_delta", usage: { output_tokens: 7 } },
    { type: "message_stop" },
  ]);
  expect(c.convertStreamChunk(tail)).toEqual([]);
});
