import assert from "node:assert/strict";
import test from "node:test";
import { encodeTextStack } from "../src/models/flux2/components/qwen3-text-encoder-gpu.ts";

test("Qwen3 reuses only the most recent tokens and mask on the same graph", () => {
  const calls = [];
  function session() {
    return {
      seq: 3,
      graph: {
        outputs: { stack: {} },
        run({ ids, keyLimit }) { calls.push([...ids, ...keyLimit]); },
      },
    };
  }
  const encoder = session();
  const encode = (id, count = 2) => encodeTextStack(encoder, Uint32Array.of(1, id, 0), count);
  assert.equal(encode(2), encoder.graph.outputs.stack);
  assert.equal(encode(2), encoder.graph.outputs.stack);
  encode(3);
  encode(2);
  encode(2, 1);
  const next = session();
  assert.equal(encodeTextStack(next, Uint32Array.of(1, 2, 0), 1), next.graph.outputs.stack);
  assert.deepEqual(calls, [
    [1, 2, 0, 2], [1, 3, 0, 2], [1, 2, 0, 2], [1, 2, 0, 1], [1, 2, 0, 1],
  ]);
});
