/** DreamLite base and mobile text-to-image. */
import type { Tokenizer } from "@huggingface/tokenizers";
import { checkDenoisingOptions, denoise, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { loadComponents, resolvePipeline, readPipelineSnapshot } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { FlowMatchEulerDiscreteScheduler, setImageTimesteps } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { encodeQwen3VLTextStreamed, loadQwen3VLEmbeddings, loadQwen3VLLayers, Qwen3VLForConditionalGeneration } from "../../models/text_encoders/qwen3_vl.ts";
import { AutoencoderTiny, AutoencoderTinyCoder, tinyDecoderWeights } from "../../models/autoencoders/autoencoder-tiny.ts";
import { SessionPool } from "../../utils/session-cache.ts";
import {
  createDreamLiteDenoiser,
  denoiserKey,
  loadDreamLiteUNet,
  type DreamLiteDenoiser,
  type DreamLiteDenoiserShape,
} from "../../models/dreamlite/dreamlite-unet.ts";
import { DreamLiteUNetModel } from "../../models/dreamlite/dreamlite-components.ts";

/** Diffusers' text-to-image prompt template, and the tokens of it before the prompt, which the
 *  text states leave out. */
const promptText = (prompt: string) => "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
  + "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
  + `<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
const PROMPT_TEMPLATE_START = 34;
/** The default output size, in latent pixels. */
const DEFAULT_SAMPLE_SIZE = 128;
/** Text-encoder layers per group when offloading, as Qwen-Image streams them. */
const TEXT_LAYERS_PER_GROUP = 1;

interface DreamLiteInputs<Pipe> extends DenoisingOptions<Pipe> {
  prompt: string;
  /** Default 1024 each; a size that is not a multiple of 8 is rounded down to one. */
  height?: number;
  width?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  image_guidance_scale?: number;
  /** The schedule before its shift; default `linspace(1, 1 / num_inference_steps, num_inference_steps)`. */
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` draws Diffusers' noise for `torch.Generator().manual_seed(0)`. */
  generator?: Generator;
  /** `"pil"` (default) returns images; `"latent"` the final latents `[4, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  /** Default 200: the prompt tokens kept after the template's, the rest truncated. */
  max_sequence_length?: number;
}

export interface DreamLiteMobilePipelineCallOptions extends DreamLiteInputs<DreamLiteMobilePipeline> {}

export interface DreamLitePipelineCallOptions extends DreamLiteInputs<DreamLitePipeline> {
  negative_prompt?: string;
}

/** Diffusers' `DreamLitePipelineOutput`. */
export interface DreamLitePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export type DreamLiteMobileComponents = Pick<DreamLiteMobilePipeline, "unet" | "text_encoder" | "vae" | "scheduler">;
type Components = DreamLiteMobileComponents & { tokenizer: Tokenizer };
type LoadOptions = StreamedLoadOptions & Partial<DreamLiteMobileComponents>;
type Options = DreamLitePipelineCallOptions | DreamLiteMobilePipelineCallOptions;

interface DreamLiteBase {
  (options: Options & { output_type: "latent" }): Promise<DreamLitePipelineOutput<Float32Array>>;
  (options: Options & { output_type?: "pil" }): Promise<DreamLitePipelineOutput>;
}

abstract class DreamLiteBase extends StreamedPipeline<[Options], Promise<DreamLitePipelineOutput<RawImage[] | Float32Array>>, "text_encoder" | "unet" | "vae"> {
  readonly unet: DreamLiteUNetModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  readonly tokenizer: Tokenizer;
  #vae: AutoencoderTiny;
  scheduler: FlowMatchEulerDiscreteScheduler;
  readonly #text = this.streamedTextEncoder();
  readonly #unet = this.component("unet", async (context, reads) => ({
    weights: await loadDreamLiteUNet(context, { ...this.unet.source, reads }),
    denoisers: new SessionPool<string, DreamLiteDenoiser>(model => model.dispose(), this.#guided ? 2 : 1),
  }), ({ denoisers }) => denoisers.close());
  readonly #vaeCoder = this.component("vae", (context, reads) => AutoencoderTinyCoder.load(context, this.vae, reads, true),
    coder => coder.dispose());

  get #guided(): boolean { return this instanceof DreamLitePipeline; }
  protected constructor(components: Components, load: StreamedLoadOptions) {
    super(load);
    if (components.text_encoder.source.gguf_file !== undefined) throw new Error("DreamLite streams its text encoder from a snapshot; a gguf_file text encoder is not supported");
    const u = components.unet.config;
    if (u.encoder_hid_dim !== components.text_encoder.config.text_config.hidden_size || u.in_channels !== components.vae.config.z_dim
      || u.out_channels !== components.vae.config.z_dim) {
      throw new Error("DreamLite component configurations do not match");
    }
    this.unet = components.unet;
    this.text_encoder = components.text_encoder;
    this.tokenizer = components.tokenizer;
    this.#vae = components.vae;
    this.scheduler = components.scheduler;
  }

  protected static async load<T extends DreamLiteBase>(path: string, pipeline: "DreamLitePipeline" | "DreamLiteMobilePipeline",
    options: LoadOptions, create: (components: Components) => T): Promise<T> {
    const { root, componentOptions, readTokenizer, readSchedulerConfig } = await readPipelineSnapshot(
      resolvePipeline(path, pipeline, options));
    const components = await loadComponents({
      unet: options.unet ?? DreamLiteUNetModel.from_pretrained(root, componentOptions),
      text_encoder: options.text_encoder ?? Qwen3VLForConditionalGeneration.from_pretrained(root, componentOptions),
      vae: options.vae ?? AutoencoderTiny.from_pretrained(root, { ...componentOptions, subfolder: "vae" }),
      tokenizer: readTokenizer(),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    const pipe = create(components);
    return pipe.attach(async () => {
      const { source, config: { text_config } } = pipe.text_encoder;
      await pipe.#text.preload(
        reads => loadQwen3VLEmbeddings({ ...source, reads }, text_config),
        (context, layers, reads) => loadQwen3VLLayers(context, { ...source, reads }, text_config, layers, text_config.num_hidden_layers));
      await pipe.#unet.preload(pipe.unet.source);
      await pipe.#vaeCoder.preload({ ...pipe.vae.source, select: tinyDecoderWeights });
    });
  }

  /** The tiny autoencoder. Assigning another frees the current one's weights. */
  get vae(): AutoencoderTiny { return this.#vae; }
  set vae(vae: AutoencoderTiny) {
    if (vae.config.z_dim !== this.unet.config.out_channels) {
      throw new Error(`vae must have ${this.unet.config.out_channels} latent channels`);
    }
    if (vae === this.#vae) return;
    void this.#vaeCoder.release();
    this.#vae = vae;
  }

  /** The VAE's spatial factor, as Diffusers derives it. */
  get vae_scale_factor(): number { return this.#vae.config.scale_factor_spatial; }

  /** Stream the text encoder once for both branches. Keep each sequence unpadded. */
  async #encodePrompts(prompts: string[], maxSequenceLength: number): Promise<Float32Array[]> {
    const inputs = await Promise.all(prompts.map(async prompt => {
      const { ids } = await this.tokenizer.encode(promptText(prompt));
      if (ids.length <= PROMPT_TEMPLATE_START) throw new Error("The prompt left no tokens after the template's");
      return Uint32Array.from(ids.slice(0, maxSequenceLength + PROMPT_TEMPLATE_START));
    }));
    const embeddings = await this.embeddings!(inputs, this.loadSignal);
    const c = this.text_encoder.config.text_config;
    return this.#text.run((context, layers, reads) => encodeQwen3VLTextStreamed(context, { ...this.text_encoder.source, reads }, c,
      inputs.map((inputIds, i) => ({ inputIds, dropIndex: PROMPT_TEMPLATE_START, embeddings: embeddings[i]! })),
      layers ? c.num_hidden_layers : TEXT_LAYERS_PER_GROUP, undefined, layers));
  }

  async _call(options: Options): Promise<DreamLitePipelineOutput<RawImage[] | Float32Array>> {
    const { prompt, num_inference_steps: steps = this.#guided ? 30 : 4, sigmas, output_type = "pil", max_sequence_length = 200 } = options;
    const guidance = this.#guided ? options.guidance_scale ?? 3.5 : 1;
    checkDenoisingOptions(options);
    if (!Number.isFinite(guidance)) throw new Error("guidance_scale must be finite");
    if ((options as { image?: unknown }).image != null) throw new Error("image is not supported yet: this release generates from text only");
    if (!Number.isInteger(max_sequence_length) || max_sequence_length <= 0) throw new Error("max_sequence_length must be a positive integer");
    if (sigmas !== undefined && (sigmas.length === 0 || sigmas.some((s) => !Number.isFinite(s)))) throw new Error("sigmas must be a non-empty list of numbers");
    // As in Diffusers, a missing (or zero) size is the default, and the latents are the size floored to the VAE's factor.
    const scale = this.vae_scale_factor, height = options.height || DEFAULT_SAMPLE_SIZE * scale, width = options.width || DEFAULT_SAMPLE_SIZE * scale;
    const latentH = Math.floor(height / scale), latentW = Math.floor(width / scale), channels = this.#vae.config.z_dim;
    if (!Number.isInteger(height) || !Number.isInteger(width) || latentH < 1 || latentW < 1) {
      throw new Error(`height and width must be integers of at least ${scale}`);
    }
    const schedule = this.scheduler;
    setImageTimesteps(schedule, Math.floor(latentH * latentW / 4), steps, sigmas);
    const count = channels * latentH * latentW;
    const noise = resolveGenerator(options.generator).randn(count);

    this.stage(options, "text_encoder");
    const prompts = [`[Generate]: ${prompt}`];
    if (guidance !== 1) prompts.push("negative_prompt" in options ? options.negative_prompt ?? "" : "");
    const states = await this.#encodePrompts(prompts, max_sequence_length);

    this.stage(options, "unet");
    const latents = await this.#unet.run(async ({ weights, denoisers }, context) => {
      // The UNet sees the latents beside the edit image's, zeros for text-to-image, and predicts both halves.
      const models: DreamLiteDenoiser[] = [];
      for (const [branch, promptEmbeds] of states.entries()) {
        const shape: DreamLiteDenoiserShape = { height: latentH, width: 2 * latentW, outputWidth: latentW,
          tokens: promptEmbeds.length / this.unet.config.encoder_hid_dim, timeIds: [width, height] };
        // Each graph keeps its own cross-attention keys and values, even for equal lengths.
        const key = `${branch}:${denoiserKey(shape)}`;
        const model = await denoisers.getOrBuild(key, () => createDreamLiteDenoiser(context, this.unet, weights, shape), { evictBeforeBuild: true });
        await model.encode(promptEmbeds);
        models.push(model);
      }
      const input = new Float32Array(2 * count);
      return denoise(this, options, schedule, noise, async (latents, timestep) => {
        for (let row = 0; row < channels * latentH; ++row) input.set(latents.subarray(row * latentW, (row + 1) * latentW), 2 * row * latentW);
        const predicted = await models[0]!.forward(input, timestep);
        if (models[1]) {
          options.signal?.throwIfAborted();
          const negative = await models[1].forward(input, timestep);
          for (let i = 0; i < count; ++i) predicted[i] = negative[i]! + Math.fround(guidance * Math.fround(predicted[i]! - negative[i]!));
        }
        return predicted;
      });
    });
    if (output_type === "latent") return { images: latents };

    this.stage(options, "vae");
    const { scaling_factor, shift_factor } = this.vae.config;
    const rgb = await this.#vaeCoder.run(coder =>
      coder.decodeRgb8(latents.map(x => x / scaling_factor + shift_factor), latentH, latentW));
    return { images: [new RawImage(rgb, latentW * scale, latentH * scale, 3)] };
  }
}

/**
 * Diffusers' `DreamLiteMobilePipeline`, for text-to-image:
 *
 *   const pipe = await DreamLiteMobilePipeline.from_pretrained("carlofkl/DreamLite-mobile");
 *   const { images } = await pipe({ prompt: "a corgi astronaut", num_inference_steps: 8, generator: new Generator().manual_seed(0) });
 *   await images[0].save("corgi.png");
 *
 * The text encoder's states are its last layer's output before the final norm, as with
 * transformers 4.57.3, which the checkpoint pins. Weights load in `from_pretrained` and stay resident; see `enable_model_cpu_offload`.
 */
export class DreamLiteMobilePipeline extends DreamLiteBase {

  static checkAvailability(path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(path, "DreamLiteMobilePipeline", options));
  }

  static from_pretrained(path: string, options: LoadOptions = {}): Promise<DreamLiteMobilePipeline> {
    return DreamLiteMobilePipeline.load(path, "DreamLiteMobilePipeline", options, components => new DreamLiteMobilePipeline(components, options));
  }
}

/** DreamLite-base text-to-image with classifier-free guidance. */
export class DreamLitePipeline extends DreamLiteBase {

  static checkAvailability(path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(resolvePipeline(path, "DreamLitePipeline", options));
  }

  static from_pretrained(path: string, options: LoadOptions = {}): Promise<DreamLitePipeline> {
    return DreamLitePipeline.load(path, "DreamLitePipeline", options, components => new DreamLitePipeline(components, options));
  }
}
