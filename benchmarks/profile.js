// Diagnostic only. Splitting a pass changes scheduling, so never use this run
// for end-to-end timings. The pinned compute runtime binds a single group at 0.
export async function profileStep(pipe, options) {
  const commands = [];
  const pages = [];
  const capacity = 1024;
  let active = false;
  let owner;
  const create = GPUDevice.prototype.createCommandEncoder;
  const begin = GPUCommandEncoder.prototype.beginComputePass;
  const encoders = new WeakSet();

  function record(encoder, descriptor) {
    if (descriptor?.timestampWrites) throw new Error("Cannot nest GPU timestamp measurements");
    let pipeline, group, offsets, immediates;
    return {
      setPipeline(value) { pipeline = value; },
      setBindGroup(index, value, ...args) {
        if (index !== 0) throw new Error("Expected one bind group at index 0");
        group = value;
        offsets = args;
      },
      setImmediates(...args) { immediates = args; },
      dispatchWorkgroups(...grid) {
        const slot = commands.length % capacity;
        if (!slot) pages.push(owner.createQuerySet({ type: "timestamp", count: 2 * capacity }));
        const pass = begin.call(encoder, {
          ...descriptor,
          timestampWrites: {
            querySet: pages.at(-1), beginningOfPassWriteIndex: slot * 2, endOfPassWriteIndex: slot * 2 + 1,
          },
        });
        pass.setPipeline(pipeline);
        if (group) pass.setBindGroup(0, group, ...offsets);
        if (immediates) pass.setImmediates(...immediates);
        pass.dispatchWorkgroups(...grid);
        pass.end();
        commands.push({ kernel: pipeline.label, grid });
      },
      end() {},
    };
  }

  try {
    GPUDevice.prototype.createCommandEncoder = function (...args) {
      const encoder = create.apply(this, args);
      if (active) {
        owner ??= this;
        if (owner !== this) throw new Error("Run the profiler without other GPU workloads");
        if (!owner.features.has("timestamp-query")) throw new Error("This device lacks timestamp-query");
        encoders.add(encoder);
      }
      return encoder;
    };
    GPUCommandEncoder.prototype.beginComputePass = function (descriptor) {
      return active && encoders.has(this) ? record(this, descriptor) : begin.call(this, descriptor);
    };
    try {
      await pipe({
        ...options,
        progress_callback(stage, step, total, detail) {
          if (stage === "transformer" && detail?.message?.startsWith("step 1/")) active = true;
        },
        callback_on_step_end() { active = false; },
      });
    } finally {
      GPUCommandEncoder.prototype.beginComputePass = begin;
      GPUDevice.prototype.createCommandEncoder = create;
    }
    if (!commands.length) throw new Error("No denoising dispatches captured");
    const size = commands.length * 16;
    const resolve = owner.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    let read;
    try {
      read = owner.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = owner.createCommandEncoder();
      pages.forEach((page, i) => {
        const offset = i * capacity;
        encoder.resolveQuerySet(page, 0, 2 * Math.min(capacity, commands.length - offset), resolve, offset * 16);
      });
      encoder.copyBufferToBuffer(resolve, 0, read, 0, size);
      owner.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const times = new BigUint64Array(read.getMappedRange());
      return commands.map((entry, i) => {
        const start = times[2 * i], end = times[2 * i + 1];
        if (end < start) throw new Error("Invalid GPU timestamp interval");
        return { ...entry, ms: Number(end - start) / 1e6 };
      });
    } finally {
      read?.destroy();
      resolve.destroy();
    }
  } finally {
    for (const page of pages) page.destroy();
  }
}

export function summarize(commands) {
  const kernels = new Map();
  let totalMs = 0;
  for (const { kernel, ms } of commands) {
    const row = kernels.get(kernel) ?? { kernel, calls: 0, ms: 0 };
    row.calls++;
    row.ms += ms;
    totalMs += ms;
    kernels.set(kernel, row);
  }
  if (!totalMs) throw new Error("No usable GPU timestamps");
  return {
    totalMs,
    kernels: [...kernels.values()].sort((a, b) => b.ms - a.ms)
      .map(row => ({ ...row, percent: 100 * row.ms / totalMs })),
  };
}
