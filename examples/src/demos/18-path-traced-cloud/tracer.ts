/**
 * Demo 18's GPU side: the pipelines, the accumulation buffer and the per-frame recording. Everything that touches
 * `@pmndrs/vdb` on the GPU is here:
 *
 *   1. one generated WGSL module for the kernel (`vdbModuleWgsl`, profile `majorant` with its tracking helpers);
 *   2. the pool's entry in the kernel's own bind group layout (`vdbModuleEntries`);
 *   3. per frame: `pool.update(encoder)`, then the bind group (rebuilt when `pool.version` moved), then the pass.
 *
 * The environment map (EX1f-d) is two textures beside it: the radiance and its sampling table (environment.ts).
 */
import { vdbModuleEntries, vdbModuleWgsl, type VDBGridPool, type VDBSlotModuleOptions } from "@pmndrs/vdb";
import { ENVIRONMENT_WGSL } from "./environment-wgsl.js";
import { environmentTable, type EnvironmentTable, type EquirectMap } from "./environment.js";
import { DISPLAY_BYTES, FRAME_BYTES, MODES, PIXEL_FLOATS, PRESENT_WGSL, TOTALS_BYTES, TOTAL_BUCKETS, TRACE_WGSL, VIEWS, WALK_BRICKS_WGSL, WALK_NODE_MAX_WGSL, type Mode, type View } from "./shader.js";

export type Vec3 = [number, number, number];

/**
 * The module the kernel is compiled with. Several grids share it by id, so it lists every grid type the page may
 * add; `vdbCheckModule(pool, MODULE_OPTIONS)` after each `add` checks that.
 * - `profile: 'majorant'`: the density sampler plus the majorant walk (segments of a ray, each with an upper bound
 *   of the density on it).
 * - `majorant: 'brick'`: the walk steps through the grid's brick bounds.
 * - `outside: 'zero'`: the density is 0 outside the grid's box (build the bricks with the same option).
 * - `reader: 'lean'`: the compact voxel reader, a fifth of the WGSL of the default one, same values.
 * - `helpers`: the walk from a world-space ray (`vdbMajorantInitWorld`), the walk on the grid's one global bound
 *   whatever bricks it has (`vdbMajorantInitGlobal`: how the page compares the two without rebuilding anything),
 *   and the two trackers (`vdbDeltaTrack`, `vdbRatioTrack`).
 * - `random: 'rand'`: the trackers draw their random numbers from the kernel's own `fn rand() -> f32`.
 */
export const MODULE_OPTIONS: VDBSlotModuleOptions = {
  slot: { group: 0, firstBinding: 0 },
  types: ["float", "fp8"],
  profile: "majorant",
  majorant: "brick",
  outside: "zero",
  reader: "lean",
  helpers: ["majorantWorld", "majorantGlobal", "deltaTrack", "ratioTrack"],
  random: "rand",
};

/**
 * EX1f-d: the third kind of bounds, NanoVDB's own node statistics (`majorant: 'nodeMax'`). It walks the tree, so it
 * needs the vendored reader and the march layer: a second module and pipeline beside the lean one, compiled the first
 * time the page asks for it. It has no one-segment mode (`majorantGlobal`).
 */
export const NODE_MAX_OPTIONS: VDBSlotModuleOptions = {
  ...MODULE_OPTIONS,
  majorant: "nodeMax",
  reader: "vendored",
  helpers: ["majorantWorld", "deltaTrack", "ratioTrack"],
};

export type BoundsKind = "bricks" | "global" | "nodeMax";

/** One sample's inputs (the `Frame` uniform of shader.ts). */
export interface TraceInput {
  /** The grid's id in the pool. */
  grid: number;
  camera: { eye: Vec3; right: Vec3; up: Vec3; forward: Vec3; tanHalfFov: number };
  /** Extinction per world unit at grid value 1, per colour channel (three equal numbers: a grey medium). */
  sigma: Vec3;
  /** The phase function: Henyey-Greenstein lobes with anisotropy `g` and `gBack`, the second with weight `back` (0: one lobe). */
  phase: { g: number; gBack: number; back: number };
  /** The walk's bounds: the grid's bricks, its one global bound, or its tree's node maxima (`prepare` it first). */
  bounds: BoundsKind;
  /** Single-scattering albedo, 0..1. */
  albedo: number;
  toSun: Vec3;
  /** The sun's irradiance (rgb). */
  sun: Vec3;
  sky: { zenith: Vec3; horizon: Vec3; ground: Vec3 };
  /**
   * Light from the environment map (`setEnvironment`) instead of the procedural `sky`, times `intensity`: sampled at
   * every scattering event and weighted against the phase sample (multiple importance sampling).
   */
  environment?: { intensity: number } | undefined;
  /** Most scattering events per path. */
  maxScatters: number;
  /** A path (default), or one of the checks of `?test=1` (shader.ts, `trace`). */
  mode?: Mode;
  /** A random point in each pixel (default) or its centre. */
  jitter?: boolean;
  seed?: number;
}

/** Means per path (one camera sample with all its bounces and shadow rays) over one frame. */
export interface PathCounters {
  /** Segments of the majorant walks (the trackers' `steps`). */
  steps: number;
  /** Density lookups (the trackers' `lookups`): tentative collisions of delta and ratio tracking. */
  lookups: number;
  /** Real collisions (scattering events). */
  scatters: number;
  /** Share of paths cut by the bounce or lookup limit. */
  truncated: number;
}

export class PathTracer {
  width = 0;
  height = 0;
  /** Samples accumulated per pixel since the last `reset()`. */
  samples = 0;

  readonly #device: GPUDevice;
  readonly #pool: VDBGridPool;
  readonly #traceLayout: GPUBindGroupLayout;
  readonly #presentLayout: GPUBindGroupLayout;
  readonly #tracePipeline: GPUComputePipeline;
  #nodeMaxPipeline: Promise<GPUComputePipeline> | null = null;
  #nodeMaxReady: GPUComputePipeline | null = null;
  readonly #patch: (wgsl: string) => string;
  readonly #presentPipeline: GPURenderPipeline;
  readonly #frame: GPUBuffer;
  readonly #display: GPUBuffer;
  readonly #totals: GPUBuffer;
  readonly #totalsRead: GPUBuffer;
  #totalsState: "idle" | "copied" | "mapping" = "idle";
  #accumulation: GPUBuffer | null = null;
  #traceGroup: GPUBindGroup | null = null;
  #presentGroup: GPUBindGroup | null = null;
  #boundVersion = -1;
  #envMap: GPUTexture;
  #envCdf: GPUTexture;
  #envTable: EnvironmentTable | null = null;

  private constructor(device: GPUDevice, pool: VDBGridPool, layouts: [GPUBindGroupLayout, GPUBindGroupLayout], trace: GPUComputePipeline, present: GPURenderPipeline, patch: (wgsl: string) => string) {
    this.#device = device;
    this.#patch = patch;
    this.#pool = pool;
    [this.#traceLayout, this.#presentLayout] = layouts;
    this.#tracePipeline = trace;
    this.#presentPipeline = present;
    this.#frame = device.createBuffer({ label: "demo-18 frame", size: FRAME_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#display = device.createBuffer({ label: "demo-18 display", size: DISPLAY_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#totals = device.createBuffer({ label: "demo-18 counters", size: TOTALS_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.#totalsRead = device.createBuffer({ label: "demo-18 counters (read)", size: TOTALS_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // no map yet: 1 x 1 stand-ins (never read: the kernel's map bit is off)
    [this.#envMap, this.#envCdf] = this.#environmentTextures(1, 1, 2, 6);
  }

  #environmentTextures(w: number, h: number, tw: number, th: number): [GPUTexture, GPUTexture] {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    return [
      this.#device.createTexture({ label: "demo-18 environment", size: [w, h], format: "rgba32float", usage }),
      this.#device.createTexture({ label: "demo-18 environment table", size: [tw, th], format: "r32float", usage }),
    ];
  }

  /**
   * Sets the environment map (linear radiance, row 0 at the zenith) and builds its sampling table; `null` drops it.
   * Returns the table (the checks repeat the kernel's samples on the CPU with it).
   */
  setEnvironment(map: EquirectMap | null): EnvironmentTable | null {
    this.#envMap.destroy();
    this.#envCdf.destroy();
    this.#traceGroup = null;
    if (!map) {
      [this.#envMap, this.#envCdf] = this.#environmentTextures(1, 1, 2, 6);
      this.#envTable = null;
      return null;
    }
    const table = environmentTable(map);
    [this.#envMap, this.#envCdf] = this.#environmentTextures(map.width, map.height, table.tableWidth, table.tableHeight);
    this.#device.queue.writeTexture({ texture: this.#envMap }, new Float32Array(map.data), { bytesPerRow: map.width * 16 }, [map.width, map.height]);
    this.#device.queue.writeTexture({ texture: this.#envCdf }, new Float32Array(table.data), { bytesPerRow: table.tableWidth * 4 }, [table.tableWidth, table.tableHeight]);
    this.#envTable = table;
    return table;
  }

  /**
   * Compiles the two pipelines. `patch` edits the kernel's WGSL first (the `?mutate=` fail-before runs of the e2e).
   *
   * @param format The format of the texture `present` draws into.
   */
  static async create(device: GPUDevice, pool: VDBGridPool, format: GPUTextureFormat, patch: (wgsl: string) => string = (w) => w): Promise<PathTracer> {
    const traceLayout = device.createBindGroupLayout({
      label: "demo-18 trace",
      entries: [
        ...vdbModuleEntries(MODULE_OPTIONS.slot), // the pool: one read-only storage buffer at binding 0
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
      ],
    });
    const presentLayout = device.createBindGroupLayout({
      label: "demo-18 present",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ],
    });
    // A skipped binding or a WGSL error would only show as a frame of zeros: catch it here.
    device.pushErrorScope("validation");
    const traceModule = device.createShaderModule({ label: "demo-18 trace", code: patch(vdbModuleWgsl(MODULE_OPTIONS) + WALK_BRICKS_WGSL + TRACE_WGSL + ENVIRONMENT_WGSL) });
    const presentModule = device.createShaderModule({ label: "demo-18 present", code: PRESENT_WGSL });
    const trace = await device.createComputePipelineAsync({
      label: "demo-18 trace",
      layout: device.createPipelineLayout({ bindGroupLayouts: [traceLayout] }),
      compute: { module: traceModule, entryPoint: "trace" },
    });
    const present = await device.createRenderPipelineAsync({
      label: "demo-18 present",
      layout: device.createPipelineLayout({ bindGroupLayouts: [presentLayout] }),
      vertex: { module: presentModule, entryPoint: "vs" },
      fragment: { module: presentModule, entryPoint: "fs", targets: [{ format }] },
    });
    const error = await device.popErrorScope();
    if (error) throw new Error(`demo 18 pipelines: ${error.message}`);
    return new PathTracer(device, pool, [traceLayout, presentLayout], trace, present, patch);
  }

  /** Compiles what `bounds` needs (the node-maxima pipeline, once) before a `trace` with it. */
  async prepare(bounds: BoundsKind): Promise<void> {
    if (bounds !== "nodeMax" || this.#nodeMaxReady) return;
    this.#nodeMaxPipeline ??= (async () => {
      this.#device.pushErrorScope("validation");
      const module = this.#device.createShaderModule({ label: "demo-18 trace (node maxima)", code: this.#patch(vdbModuleWgsl(NODE_MAX_OPTIONS) + WALK_NODE_MAX_WGSL + TRACE_WGSL + ENVIRONMENT_WGSL) });
      const pipeline = await this.#device.createComputePipelineAsync({
        label: "demo-18 trace (node maxima)",
        layout: this.#device.createPipelineLayout({ bindGroupLayouts: [this.#traceLayout] }), // the same bindings
        compute: { module, entryPoint: "trace" },
      });
      const error = await this.#device.popErrorScope();
      if (error) throw new Error(`demo 18 node-maxima pipeline: ${error.message}`);
      return pipeline;
    })();
    this.#nodeMaxReady = await this.#nodeMaxPipeline;
  }

  /** Sets the image size (a new accumulation buffer when it changed) and restarts the accumulation. */
  resize(width: number, height: number): void {
    if (width !== this.width || height !== this.height) {
      this.#accumulation?.destroy();
      this.#accumulation = this.#device.createBuffer({
        label: "demo-18 accumulation",
        size: width * height * PIXEL_FLOATS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      this.width = width;
      this.height = height;
      this.#traceGroup = null;
      this.#presentGroup = null;
    }
    this.reset();
  }

  /** Restarts the accumulation: the next sample replaces the image. */
  reset(): void {
    this.samples = 0;
  }

  /**
   * Records one more sample per pixel. Call it after `pool.update(encoder)` on the same encoder: a growth replaces
   * the pool's buffer, and the bind group must point at the current one.
   */
  trace(encoder: GPUCommandEncoder, input: TraceInput): void {
    const data = new ArrayBuffer(FRAME_BYTES);
    const f = new Float32Array(data);
    const u = new Uint32Array(data);
    const c = input.camera;
    f.set([...c.eye, c.tanHalfFov], 0);
    f.set([...c.right, this.width / this.height], 4);
    f.set([...c.up, input.albedo], 8);
    f.set(c.forward, 12);
    f.set(input.toSun, 16);
    f.set(input.sun, 20);
    f.set(input.sky.zenith, 24);
    f.set(input.sky.horizon, 28);
    f.set(input.sky.ground, 32);
    f.set(input.sigma, 36);
    f.set([input.phase.g, input.phase.gBack, input.phase.back], 40);
    u.set([this.width, this.height, this.samples, input.seed ?? 1], 44);
    u.set([input.grid, input.maxScatters, MODES.indexOf(input.mode ?? "path"), (input.jitter === false ? 0 : 1) | (input.bounds === "global" ? 2 : 0) | (input.environment && this.#envTable ? 4 : 0)], 48);
    f.set([input.environment?.intensity ?? 1, this.#envTable && this.#envTable.total > 0 ? 1 : 0], 52);
    this.#device.queue.writeBuffer(this.#frame, 0, data);

    // The bind group points at pool.buffer, so it is stale whenever the pool's version moved.
    if (!this.#traceGroup || this.#boundVersion !== this.#pool.version) {
      this.#traceGroup = this.#device.createBindGroup({
        label: `demo-18 trace (pool v${this.#pool.version})`,
        layout: this.#traceLayout,
        entries: [
          this.#pool.bindGroupEntry(MODULE_OPTIONS.slot),
          { binding: 1, resource: { buffer: this.#frame } },
          { binding: 2, resource: { buffer: this.#accumulation! } },
          { binding: 3, resource: { buffer: this.#totals } },
          { binding: 4, resource: this.#envMap.createView() },
          { binding: 5, resource: this.#envCdf.createView() },
        ],
      });
      this.#boundVersion = this.#pool.version;
    }

    encoder.clearBuffer(this.#totals);
    const pass = encoder.beginComputePass({ label: "demo-18 trace" });
    if (input.bounds === "nodeMax" && !this.#nodeMaxReady) throw new Error("PathTracer.trace: call prepare('nodeMax') first");
    pass.setPipeline(input.bounds === "nodeMax" ? this.#nodeMaxReady! : this.#tracePipeline);
    pass.setBindGroup(0, this.#traceGroup);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8));
    pass.end();
    if (this.#totalsState === "idle") {
      encoder.copyBufferToBuffer(this.#totals, 0, this.#totalsRead, 0, TOTALS_BYTES);
      this.#totalsState = "copied";
    }
    this.samples++;
  }

  /** Records the pass that draws the accumulation (tone mapped, or a counter as a heat map) into `target`. */
  present(encoder: GPUCommandEncoder, target: GPUTextureView, options: { view: View; exposure: number; heatMax: number }): void {
    const data = new ArrayBuffer(DISPLAY_BYTES);
    new Uint32Array(data).set([this.width, this.height, VIEWS.indexOf(options.view), 0], 0);
    new Float32Array(data).set([this.samples, options.exposure, options.heatMax, 0], 4);
    this.#device.queue.writeBuffer(this.#display, 0, data);
    this.#presentGroup ??= this.#device.createBindGroup({
      label: "demo-18 present",
      layout: this.#presentLayout,
      entries: [
        { binding: 0, resource: { buffer: this.#display } },
        { binding: 1, resource: { buffer: this.#accumulation! } },
      ],
    });
    const pass = encoder.beginRenderPass({ label: "demo-18 present", colorAttachments: [{ view: target, loadOp: "clear", clearValue: [0, 0, 0, 1], storeOp: "store" }] });
    pass.setPipeline(this.#presentPipeline);
    pass.setBindGroup(0, this.#presentGroup);
    pass.draw(3);
    pass.end();
  }

  /**
   * The counters of the last traced frame as means per path, once its encoder is submitted. `null` while an earlier
   * read is still in flight (the frame loop does not wait for it).
   */
  async counters(): Promise<PathCounters | null> {
    if (this.#totalsState !== "copied") return null;
    this.#totalsState = "mapping";
    await this.#totalsRead.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(this.#totalsRead.getMappedRange().slice(0));
    this.#totalsRead.unmap();
    this.#totalsState = "idle";
    const sum = [0, 0, 0, 0];
    for (let b = 0; b < TOTAL_BUCKETS; b++) for (let k = 0; k < 4; k++) sum[k]! += words[b * 4 + k]!;
    const paths = this.width * this.height;
    return { steps: sum[0]! / paths, lookups: sum[1]! / paths, scatters: sum[2]! / paths, truncated: sum[3]! / paths };
  }

  /** Reads the accumulation back: `PIXEL_FLOATS` per pixel, rows top first (sums over `samples`). For the checks. */
  async readAccumulation(): Promise<Float32Array> {
    const size = this.width * this.height * PIXEL_FLOATS * 4;
    const staging = this.#device.createBuffer({ label: "demo-18 accumulation (read)", size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.#device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.#accumulation!, 0, staging, 0, size);
    this.#device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return out;
  }

  dispose(): void {
    this.#accumulation?.destroy();
    this.#frame.destroy();
    this.#display.destroy();
    this.#totals.destroy();
    this.#totalsRead.destroy();
    this.#envMap.destroy();
    this.#envCdf.destroy();
  }
}
