import assert from "node:assert/strict";
import test from "node:test";
import { DreamLitePipeline, DreamLiteMobilePipeline, FlowMatchEulerDiscreteScheduler, SUPPORTED_MODELS } from "../src/index.ts";
import { SessionPool } from "../src/utils/session-cache.ts";

// Exercise the real prompt formatting, graph keys, scheduler and denoising loop
// with equal-length text states and a constant prediction per branch.
function fixture(Pipeline) {
  const texts = [], predictions = [];
  const pool = new SessionPool(model => model.dispose(), 2);
  const denoisers = {
    getOrBuild: (key, _, options) => pool.getOrBuild(key, () => ({
      encode([value]) { this.value = value; },
      forward() { predictions.push(this.value); return Float32Array.of(this.value); },
      dispose() {},
    }), options),
  };
  class TestPipeline extends Pipeline {
    streamedTextEncoder() {
      return { run: () => texts.map((_, i) => Float32Array.of(i ? 2 : 4)) };
    }
    component(name) {
      assert.ok(["unet", "vae"].includes(name));
      return { run: fn => fn({ denoisers }) };
    }
    embeddings = async inputs => inputs;
  }
  const pipe = new TestPipeline({
    tokenizer: { encode(text) { texts.push(text); return { ids: new Array(35).fill(0) }; } },
    unet: { config: { encoder_hid_dim: 1, in_channels: 1, out_channels: 1 } },
    text_encoder: { source: {}, config: { text_config: { hidden_size: 1 } } },
    vae: { config: { z_dim: 1, scale_factor_spatial: 8 } },
    scheduler: new FlowMatchEulerDiscreteScheduler(),
  }, {});
  return { pipe, texts, predictions };
}

const options = { prompt: "sun", width: 8, height: 8, generator: { randn: n => new Float32Array(n) }, output_type: "latent" };

test("base keeps distinct prompt states and applies guidance before the scheduler", async () => {
  assert.equal(SUPPORTED_MODELS["carlofkl/DreamLite-base"].pipeline, "DreamLitePipeline");
  const { pipe, texts, predictions } = fixture(DreamLitePipeline);
  const { images } = await pipe({ ...options, negative_prompt: "clouds" });
  assert.match(texts[0], /user\n\[Generate\]: sun</);
  assert.match(texts[1], /user\nclouds</);
  assert.deepEqual(predictions, Array.from({ length: 30 }, () => [4, 2]).flat());
  assert.ok(Math.abs(images[0] + 9) < 1e-5); // 0 - (2 + 3.5 * (4 - 2))
});

test("base with unit guidance skips the negative pass", async () => {
  const { pipe, texts, predictions } = fixture(DreamLitePipeline);
  await pipe({ ...options, guidance_scale: 1, num_inference_steps: 1 });
  assert.equal(texts.length, 1);
  assert.deepEqual(predictions, [4]);
});

test("mobile remains distilled and uses four steps", async () => {
  const { pipe, texts, predictions } = fixture(DreamLiteMobilePipeline);
  await pipe({ ...options, guidance_scale: 7 });
  assert.equal(texts.length, 1);
  assert.deepEqual(predictions, [4, 4, 4, 4]);
});
