import { DiffusionPipeline, DreamLitePipeline, type RawImage } from "../index.js";

const base = await DiffusionPipeline.from_pretrained("carlofkl/DreamLite-base");
const { images: latents } = await base({
  prompt: "A boat",
  negative_prompt: "haze",
  output_type: "latent",
  callback_on_step_end(pipe) {
    pipe satisfies DreamLitePipeline;
  },
});
latents satisfies Float32Array;
const { images } = await base({ prompt: "A boat" });
images satisfies RawImage[];
await base.dispose();

const mobile = await DiffusionPipeline.from_pretrained("carlofkl/DreamLite-mobile");
// @ts-expect-error Only the base checkpoint has a negative branch.
await mobile({ prompt: "A boat", negative_prompt: "haze" });
await mobile.dispose();
