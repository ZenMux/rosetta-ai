import { ResponsesToChatCompletionConverter } from "../chat-completions";
import {
  chunk,
  type Delta,
  end,
  interleavedCalls,
  start,
  tail,
} from "../../__tests__/chat-tool-fixtures";

describe.each([true, false])("interleaved Chat tool deltas (batched=%s)", batched => {
  it("keeps Responses IDs, output indices, arguments and final output consistent", () => {
    const c = new ResponsesToChatCompletionConverter();
    const events = interleavedCalls(batched).flatMap(x => c.convertStreamChunk(x));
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

it("keeps IDs unique and stable when reasoning and messages resume around tools", () => {
  const c = new ResponsesToChatCompletionConverter();
  const citation = {
    type: "url_citation",
    url_citation: {
      title: "Example",
      url: "https://example.com",
      start_index: 0,
      end_index: 1,
    },
  };
  const events = [
    chunk({ reasoning_content: "first" } as Delta),
    chunk({ content: "before", annotations: [citation] } as Delta),
    chunk({ tool_calls: [start(0)] }),
    chunk({ content: "after", annotations: [citation] } as Delta),
    chunk({ reasoning_content: "second" } as Delta),
    chunk({ refusal: "refused" }),
    chunk({ tool_calls: [end(0)] }, "tool_calls"),
    tail,
  ].flatMap(x => c.convertStreamChunk(x));
  const ids = events.filter(e => e.type === "response.output_item.added").map(e => e.item.id);
  expect(ids.slice(0, 3)).toEqual(["rs_chatcmpl-test", "msg_chatcmpl-test", "fc_chatcmpl-test"]);
  expect(new Set(ids).size).toBe(6);
  expect(
    events
      .filter(e => e.type === "response.output_text.annotation.added")
      .map(e => e.annotation_index)
  ).toEqual([0, 0]);
  for (const event of events) {
    if ("item_id" in event && "output_index" in event) {
      expect(event.item_id).toBe(ids[event.output_index]);
    }
    if (event.type === "response.output_item.done") {
      expect(event.item.id).toBe(ids[event.output_index]);
    }
  }
  expect(events.at(-1)).toMatchObject({
    type: "response.completed",
    response: { output: ids.map(id => ({ id })) },
  });
});
