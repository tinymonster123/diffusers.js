import assert from "node:assert/strict";
import test from "node:test";
import { profileStep, summarize } from "../benchmarks/profile.js";

test("kernel shares include dispatches below timestamp resolution", () => {
  assert.deepEqual(summarize([
    { kernel: "copy", ms: 0 }, { kernel: "linear", ms: 2 },
    { kernel: "attention", ms: 1 }, { kernel: "linear", ms: 1 },
  ]), {
    totalMs: 4,
    kernels: [
      { kernel: "linear", calls: 2, ms: 3, percent: 75 },
      { kernel: "attention", calls: 1, ms: 1, percent: 25 },
      { kernel: "copy", calls: 1, ms: 0, percent: 0 },
    ],
  });
  assert.throws(() => summarize([{ kernel: "copy", ms: 0 }]), /No usable/);
});

test("an unsupported timestamp query restores the WebGPU methods", async t => {
  class Encoder { beginComputePass() {} }
  class Device {
    features = new Set();
    createCommandEncoder() { return new Encoder(); }
  }
  globalThis.GPUDevice = Device;
  globalThis.GPUCommandEncoder = Encoder;
  t.after(() => {
    delete globalThis.GPUDevice;
    delete globalThis.GPUCommandEncoder;
  });
  const { createCommandEncoder } = Device.prototype;
  const { beginComputePass } = Encoder.prototype;
  const device = new Device();
  await assert.rejects(profileStep(async ({ progress_callback }) => {
    device.createCommandEncoder();
    progress_callback("transformer", undefined, undefined, { message: "step 1/1 submitted" });
    device.createCommandEncoder();
  }, {}), /timestamp-query/);
  assert.equal(Device.prototype.createCommandEncoder, createCommandEncoder);
  assert.equal(Encoder.prototype.beginComputePass, beginComputePass);
});
