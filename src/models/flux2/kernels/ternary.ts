import { getKernel } from "@huggingface/kernels";

// Only for centered 2-bit weights with interleaved (scale, bias) per 128 columns.
// A lane computes 16 rows of two output channels. Transpose a 4x4 block while
// staging activations so the vector lanes track independent rows. Use the
// same groups of four half products and accumulate their sums in float32.
const shader = `
{{ env.wgsl.resourceDeclarations }}
const K = {{ inFeatures }}u;
const N = {{ outFeatures }}u;
var<workgroup> tile: array<vec4h, 512>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let row = wg.y * 16u;
  let col = wg.x * 64u + lane;
  {% for i in range(4) %}
  var left{{ i }} = vec4f();
  var right{{ i }} = vec4f();
  {% endfor %}
  for (var g = 0u; g < K / 128u; g++) {
    for (var t = lane; t < 128u; t += 32u) {
      let src = (params.aRowOffset + row + t / 32u * 4u) * (K / 4u) + g * 32u + t % 32u;
      let a0 = a[src];
      let a1 = a[src + K / 4u];
      let a2 = a[src + K / 2u];
      let a3 = a[src + 3u * (K / 4u)];
      {% for i in range(4) %}
      tile[t * 4u + {{ i }}u] = vec4h(a0[{{ i }}], a1[{{ i }}], a2[{{ i }}], a3[{{ i }}]);
      {% endfor %}
    }
    workgroupBarrier();
    {% for i in range(4) %}
    var l{{ i }} = vec4f();
    var r{{ i }} = vec4f();
    {% endfor %}
    for (var word = 0u; word < 8u; word++) {
      let b0 = bits[col * (K / 16u) + g * 8u + word];
      let b1 = bits[(col + 32u) * (K / 16u) + g * 8u + word];
      {% for v in range(4) %}
      {
        let shifts = vec4u({{ v * 8 }}u) + vec4u(0, 2, 4, 6);
        let q = vec4h((vec4u(b0) >> shifts) & vec4u(3)) - vec4h(1);
        let p = vec4h((vec4u(b1) >> shifts) & vec4u(3)) - vec4h(1);
        {% for i in range(4) %}
        {
          let idx = {{ i * 128 + v * 4 }}u + word * 16u;
          let x = tile[idx];
          let y = tile[idx + 1u];
          let z = tile[idx + 2u];
          let w = tile[idx + 3u];
          l{{ i }} += vec4f(q.x*x + q.y*y + q.z*z + q.w*w);
          r{{ i }} += vec4f(p.x*x + p.y*y + p.z*z + p.w*w);
        }
        {% endfor %}
      }
      {% endfor %}
    }
    let s0 = f32(scales[col * (K / 128u) + g].x);
    let s1 = f32(scales[(col + 32u) * (K / 128u) + g].x);
    {% for i in range(4) %}
    left{{ i }} += s0 * l{{ i }};
    right{{ i }} += s1 * r{{ i }};
    {% endfor %}
    workgroupBarrier();
  }
  {% for i in range(4) %}
  {% for j in range(4) %}
  out[(row + {{ i * 4 + j }}u) * N + col] = f16(left{{ i }}[{{ j }}]);
  out[(row + {{ i * 4 + j }}u) * N + col + 32u] = f16(right{{ i }}[{{ j }}]);
  {% endfor %}
  {% endfor %}
}`;

const manifest = {
  domain: "com.diffusers", name: "TernaryMatMul", sinceVersion: 1,
  inputs: {
    aT: { onnx: "A", dtype: "float16", rank: 2 },
    bitsT: { onnx: "Bits", dtype: "uint32" },
    scalesT: { onnx: "Scales", dtype: "float16" },
  },
  outputs: { outT: { onnx: "Y", dtype: "float16", rank: 2 } },
  args: { M: { kind: "u32" }, inFeatures: { kind: "u32" }, outFeatures: { kind: "u32" }, aRowOffset: { kind: "u32" } },
  derive: { inFeatures: "args.inFeatures", outFeatures: "args.outFeatures" },
  variants: [{
    id: "tiled",
    passes: [{
      id: "main", name: "Bonsai.TernaryMatMul", shader: "ternary.wgsl.jinja",
      bindings: [
        { arg: "aT", name: "a", elementType: "vec4<f16>" },
        { arg: "bitsT", name: "bits", elementType: "u32" },
        { arg: "scalesT", name: "scales", elementType: "vec2<f16>" },
        { arg: "outT", name: "out", elementType: "f16" },
        { name: "params", struct: [{ name: "aRowOffset", type: "u32" }] },
      ],
      dispatch: { x: "args.outFeatures / 64", y: "args.M / 16" },
    }],
  }],
};

// The runtime accepts kernels via a fetch callback. All files are part of this
// bundle and no URL is ever passed to the network.
export async function ternaryMatMul() {
  const name = "com.diffusers.TernaryMatMul";
  const files = new Map([
    ["manifest.json", JSON.stringify(manifest)],
    ["ternary.wgsl.jinja", shader],
  ]);
  const hashes: Record<string, string> = {};
  for (const [path, source] of files) {
    const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(source));
    hashes[path] = btoa(String.fromCharCode(...new Uint8Array(hash)));
  }
  files.set("metadata.json", JSON.stringify({
    name, version: 1, backend: { type: "webgpu" }, webgpu: { manifestSpec: "2.2" },
    digest: { algorithm: "sha256", files: hashes },
  }));
  return getKernel("https://diffusers.invalid/ternary/", {
    version: 1, expectedOpId: name, trustRemoteCode: true,
    fetch: async url => {
      const file = files.get(String(url).split("/").at(-1)!);
      if (!file) throw new Error("Unknown bundled kernel file");
      return new Response(file);
    },
  });
}
