import assert from "node:assert/strict";
import test from "node:test";
import { flux2TransformerPolicy } from "../src/models/flux2/flux2-runtime-policy.ts";
import { ternaryMatMul } from "../src/models/flux2/kernels/ternary.ts";

const apple = { vendor: "apple", architecture: "metal-3" };
const weights = { bits: 2, groupSize: 128, quantSolver: "ternary" };

test("Bonsai uses the tiled kernel only with the tested adapter and packed layout", () => {
  const policy = (adapterInfo, quant = weights, features = ["shader-f16"], computeDtype) =>
    flux2TransformerPolicy({ device: { adapterInfo, features: new Set(features) }, computeDtype }, quant);
  assert.equal(policy(apple).useTiledTernary, true);
  assert.equal(policy(undefined).useTiledTernary, false);
  assert.equal(policy({ ...apple, architecture: "metal-2" }).useTiledTernary, false);
  assert.equal(policy(apple, { ...weights, groupSize: 64 }).useTiledTernary, false);
  assert.equal(policy(apple, { ...weights, bits: 1 }).useTiledTernary, false);
  assert.equal(policy(apple, { ...weights, quantSolver: "affine" }).useTiledTernary, false);
  assert.equal(policy(apple, weights, []).useTiledTernary, false);
  assert.equal(policy(apple, weights, undefined, "float32").useTiledTernary, false);
  const matrix = policy(apple, weights, ["shader-f16", "chromium-experimental-subgroup-matrix"]);
  assert.equal(matrix.useSubgroupMatrix, true);
  assert.equal(matrix.useTiledTernary, false);
});

test("the bundled ternary kernel loads without a network request", async t => {
  t.mock.method(globalThis, "fetch", () => assert.fail("unexpected network request"));
  assert.equal(typeof await ternaryMatMul(), "function");
});
