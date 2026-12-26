# Diffusers.js: local image, video and music generation in your browser

Run diffusion models locally with WebGPU. Diffusers.js brings the
[Hugging Face Diffusers](https://huggingface.co/docs/diffusers/) API to JavaScript,
with custom WebGPU kernels from [`@huggingface/kernels`](https://www.npmjs.com/package/@huggingface/kernels).
Building an app with a coding agent? Point it at [AGENTS.md](AGENTS.md).

## Installation

```sh
npm install --save-exact @huggingface/diffusers@preview
```

## Quickstart

Load a checkpoint from the Hugging Face Hub with `from_pretrained`, then call the
pipeline with a prompt. This example generates a 512 × 512 image with FLUX.2 Klein.

```js
import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

const model = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
const pipe = await DiffusionPipeline.from_pretrained(model);

const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  height: 512,
  width: 512,
  generator: new Generator().manual_seed(0),
});

await images[0].save("lighthouse.png");
```

Reuse the pipeline for more prompts. Await each call before starting the next one.
When you're done, call `await pipe.dispose()` to release GPU memory.

## Pipelines

A **pipeline** connects the **models** that encode your inputs, denoise a sample and
decode the result. A **scheduler** controls how the sample changes at each step.
You can use the checkpoint defaults or swap compatible components.

| Task | Pipeline | Supported checkpoints |
| --- | --- | --- |
| Text to image | [Flux2KleinPipeline](src/pipelines/flux2/flux2-klein-pipeline.ts) | [Bonsai FLUX.2 Klein](src/pipelines/flux2/checkpoints.ts) |
| Text to image | [DreamLitePipeline](src/pipelines/dreamlite/dreamlite-mobile-pipeline.ts) | [DreamLite Base](src/pipelines/dreamlite/checkpoints.ts) |
| Text to image | [DreamLiteMobilePipeline](src/pipelines/dreamlite/dreamlite-mobile-pipeline.ts) | [DreamLite Mobile](src/pipelines/dreamlite/checkpoints.ts) |
| Text to image | [Ideogram46Pipeline](src/pipelines/ideogram4_6/pipeline_ideogram4_6.ts) | [Ideogram 4.6](src/pipelines/ideogram4_6/checkpoints.ts) |
| Image generation and editing | [QwenImage21Pipeline](src/pipelines/qwenimage21/qwen-image21-pipeline.ts) | [Qwen-Image 2.1 and Turbo](src/pipelines/qwenimage21/checkpoints.ts) |
| Text to video | [WanPipeline](src/pipelines/wan/wan-pipeline.ts) | [Wan 2.1](src/pipelines/wan/checkpoints.ts) |
| Text to music | [AceStepPipeline](src/pipelines/ace_step/ace-step-pipeline.ts) | [ACE-Step 1.5](src/pipelines/ace_step/checkpoints.ts) |
| Text to image | [Flux3DistilledModularPipeline](src/modular_pipelines/flux3/modular_pipeline.ts) | [FLUX.3 Klein](src/modular_pipelines/flux3/checkpoints.ts) |
| Image upscaling | [KandinskyImageSRModularPipeline](src/modular_pipelines/kandinsky_imagesr/modular_pipeline.ts) | [Kandinsky ImageSR](src/modular_pipelines/kandinsky_imagesr/checkpoints.ts) |

Use [`DiffusionPipeline`](src/pipelines/pipeline_utils.ts) to select a standard pipeline by
checkpoint. If you only need one family, import its class directly so your bundler
can drop the others. Both standard and [modular](src/modular_pipelines/modular_pipeline.ts)
pipelines load all required weights before `from_pretrained` resolves. A failed
weight read rejects that promise. You can call the pipeline immediately.
Use `checkAvailability` for a lightweight support check.

Weights stream to WebGPU by default. For a smaller initial GPU footprint,
pass `{ device_map: "cpu" }` to `from_pretrained`. The browser downloads missing
weights and verifies them in IndexedDB. Inference still runs on WebGPU.
Components upload on first use and stay resident unless
you call `pipe.enable_model_cpu_offload()` to release each after its stage.
See [Memory and speed](AGENTS.md#memory-and-speed) for examples.

See [`SUPPORTED_MODELS`](src/loaders/registry.ts) for the full registry,
including adapters and autoencoders, and the [API reference](index.d.ts)
for options and return types.

### DreamLite text to image

Use `DiffusionPipeline` with [DreamLite Base](https://huggingface.co/carlofkl/DreamLite-base)
for negative prompts. It defaults to 30 steps and `guidance_scale: 3.5`. A scale of
1 skips the negative branch. [DreamLite Mobile](https://huggingface.co/carlofkl/DreamLite-mobile)
is guidance-distilled and defaults to 4 steps. Both checkpoints are for
non-commercial use and currently support text input only in this library.

## Running in the browser

Serve your app over HTTPS or localhost in a browser with WebGPU enabled. The first
run can download several gigabytes of weights. Before loading a model, you can
check whether the device supports it.

```js
const support = await DiffusionPipeline.checkAvailability(model);
if (!support.ok) throw new Error(support.reason);
```

The pipeline loads its kernels from the Hugging Face Hub at
[pinned revisions](src/kernels/revisions.ts).

## Development

Use Node.js 22.14 or later. In the standalone Diffusers.js repository, run

```sh
npm install
npm run build
```

`npm run build` type-checks the source and bundles it into `dist/index.js`.

Run `npm test` for the CPU regression tests and public API type checks. These checks do not download weights.

### Benchmarking Bonsai

Run `npm run benchmark` and open [the benchmark](http://127.0.0.1:8000/) in a
WebGPU browser. Choose a weight placement and click **Run benchmark**. The page
builds from local sources and uses one pipeline for four seeded calls.
Compare load plus the first call and the median of the three repeats separately.
For placement comparisons, warm the browser cache first and keep the tab visible.
Record your commit, browser, GPU and cache conditions with the results.
Each component's loaded event separates bytes reported by cache reads and
other reads. These counts cover distinct byte ranges reported by the loader,
including weight headers. Retries do not increase the count. The final pixel
comparison runs outside the timed calls and reports how many bytes differ
from the first image.

The raw JSON includes wall times in milliseconds from the start of
`from_pretrained`, after the availability check. Progress callbacks can overlap
across stages. Use the one-based `denoise` events for completed steps.
GPU peaks are cumulative high-water marks for allocations tracked by the runtime.
Where supported, `longTasks` lists main-thread long tasks starting during the run.

With a resident Qwen3 encoder, consecutive calls with identical token IDs and
valid length reuse the previous graph output. Change the prompt between calls
to include text encoding, or keep it fixed to measure repeated generation.

Use **Profile denoising** on a device with `timestamp-query` for a separate
diagnostic run. After one warmup, it times the GPU dispatches in a single
Bonsai step and lists each kernel's share of their sum. The JSON includes
each dispatch grid and duration. Short kernels can round to zero. The profiler
temporarily splits compute passes on the benchmark page, so keep other WebGPU
workloads off the page and use **Run benchmark** for end-to-end comparisons.

### Adding a pipeline

1. Define the model configuration, weight shapes and graph together, as in the
   [Ideogram transformer](src/models/transformers/transformer_ideogram4_6.ts).
2. Assemble the components in a [pipeline](src/pipelines/ideogram4_6/pipeline_ideogram4_6.ts)
   and list supported checkpoints in [`checkpoints.ts`](src/pipelines/ideogram4_6/checkpoints.ts).
   Ideogram reuses the [Qwen3-VL text encoder](src/models/text_encoders/qwen3_vl.ts)
   and [FLUX.2 autoencoder](src/models/autoencoders/autoencoder_kl_flux2.ts).
   Its [modular pipeline](src/modular_pipelines/ideogram4_6/modular_pipeline.ts)
   delegates generation to the same pipeline.
3. Add the checkpoints to the [registry](src/loaders/registry.ts), register the class
   in the [pipeline factories](src/pipelines/registry.ts) and export it from the [entry point](src/index.ts).
4. Document the [public API](index.d.ts) and compare a seeded
   run against the Python pipeline.

## License

Diffusers.js is licensed under [Apache 2.0](LICENSE). The GGUF decoders and IQ
tables derived from llama.cpp use the [MIT license](src/utils/gguf/LICENSE.ggml).
Each model and adapter has its own license.
