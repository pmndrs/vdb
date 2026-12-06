/**
 * K3.2f harness: the core sparse source's brick cache (`brickCache: 'f32' | 'f16'`, internal) on raw WebGPU, against
 * the tree sampler (the same source without the cache) and the CPU twins (`tools/frame/brick-cache.ts`).
 *
 * Grids (one pool): the committed CC0 cloud (`cloud_04_variant_0000.wvdb` as a NanoVDB FLOAT grid), a synthetic blob at
 * a negative, unaligned origin, and its Fp8 and FpN quantizations (other decodes). Per LOD strategy ('none',
 * 'coarse-pyramid' pyramidMax 16, 'node-average') and format, a cached source and a tree source over the same volumes
 * run the same fixed-seed density samples (lod 0 mostly; blends and pyramid levels too; points on block faces, where
 * the taps use the brick's apron). The cached source is warmed (probe, update, settle) until its last observation has
 * no miss, then:
 *
 * - **f32**: every sample bit-identical to the tree source's (the gate), and enough of them read a resident brick;
 * - **f16**: every sample within `vdbBrickHalfBound` of the tree's (8-bit hardware filter weights allowed), and the
 *   lod-0 samples within the weight term of the twin (f16 brick, exact weights);
 * - **atlas**: every resident brick read back equals its twin (`vdbBrickFillCpu`, and `vdbBrickToHalf` for f16): f32
 *   within 1 f32 ulp (Fp decodes), f16 bit for bit except a small share at 1 f16 ulp (Fp decodes; never 2);
 * - **eviction**: a cache of 48 bricks fed two disjoint halves of the cloud in turn (bricks evicted and refilled with
 *   other blocks), still bit-identical (f32) after each;
 * - **image change**: `pool.replace` of the blob, still identical: the old image's bricks are dropped;
 * - **kernels** (K3.2f-e, `?phase=kernels`): per `brickKernels` variant, a "gather" probe (the source's WGSL for the
 *   gather) reads one sample set and a "grid" probe (the WGSL for the grid density pass) another in one window. With
 *   `brickMarkStats` each kernel's marks must equal the twin's pages of its samples (`vdbBrickPageCpu`), the resident
 *   pages the policy's (the union under 'all', the gather's otherwise); without it the one section holds the marking
 *   kernels' pages. Values: f32 bit-identical to the tree for both probes; f16 within the bound, and the grid probe's
 *   samples on pages it may not read from a brick ('gather-only': all; 'gather-marks': pages not resident) equal
 *   the tree bit for bit.
 * - **admission** (K3.2f-e1, `?phase=admission`): an atlas sized to every volume's lod-0 working set but the largest's.
 *   The largest volume must be denied (its header reads "no pages", it marks nothing: the marked count is the others'
 *   pages), the others admitted and warm; its samples bit-identical to the tree in f32 AND f16 (they read the tree), the
 *   others' f32 bit-identical, f16 within the bound. Run on past its wait: it probes, is denied again, and every window
 *   in between (probe windows included) stays exact.
 *
 * K3.2f-d (`?constant=1`): the f32 cached sources run with `brickConstant` (constant pages give their brick back and
 * read their page word); the gates are the same, and the atlas check also compares every constant page word with the
 * twin's (`vdbBrickConstantWord` of `vdbBrickFillCpu`).
 *
 * Query: `?n=` samples (default 2048); `?mode=f32|f16|both` (default both); `?phase=kernels|admission` (that phase
 * alone; the default runs the others); `?mutate=` a WGSL patch (`wgsl-brick-*`, each must fail the probe). Results:
 * `window.__VDB_K3_BRICK__` (e2e/k3-brick.spec.ts).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import {
  vdbSparseBrickCache,
  vdbSparseBrickCacheInfo,
  vdbSparseSource,
  type VDBSparseBrickCounters,
  type VDBSparseSource,
  type VDBSparseSourceInternalOptions,
  type VDBSparseSourceWgslInternalOptions,
} from "../../../packages/vdb/src/core/internal.js";
import {
  readWvdb,
  vdbBrickConstantWord,
  vdbBrickFillCpu,
  vdbBrickFromHalf,
  vdbBrickHalfBound,
  vdbBrickOrigin,
  vdbBrickPageCpu,
  vdbBrickSampleCpu,
  vdbBrickTaps,
  vdbBrickToHalf,
  vdbBuildFromDense,
  vdbQuantize,
  wvdbDenseToNvdb,
  wvdbDenseVolume,
  type VDBBrickPageLayout,
} from "../../../packages/vdb/src/tools/internal.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";
import cloudWvdbUrl from "../../../packages/vdb/test/tools/fixtures/wvdb/cloud_04_variant_0000.wvdb?url";

type Vec3 = [number, number, number];
type Mode = "f32" | "f16";
type Lod = "none" | "coarse-pyramid" | "node-average";

interface Case {
  name: string;
  mode: Mode;
  lod: Lod;
  samples: number;
  /** Samples whose level-0 read hit a resident brick (computed from the page table the probe ran with). */
  hits: number;
  /** f32: samples whose bits differ from the tree source's. */
  mismatches: number;
  /** f16: samples over the bound vs the tree source; the largest |diff| / bound. */
  over: number;
  maxRatio: number;
  /** f16, lod-0 hits: samples over the weight term vs the twin (f16 brick, exact weights); the largest |diff| / that term. */
  twinOver: number;
  twinMaxRatio: number;
  /** Atlas readback vs the fill twin: bricks checked, texels that differ (f32: by more than 1 ulp; f16: at 1 ulp, and more). */
  atlas: { bricks: number; texels: number; off1: number; offMore: number };
  warmRounds: number;
  counters: VDBSparseBrickCounters;
  firstBad?: unknown;
}

/** K3.2f-e: one `brickKernels` variant with a gather probe (set A) and a grid probe (set B) in each window. */
interface KernelCase {
  mode: Mode;
  kernels: "all" | "gather-marks" | "gather-only";
  stats: boolean;
  /** The twin's pages: A's, B's, their union. */
  want: { gather: number; grid: number; union: number; policy: number };
  /** The source's counters after warming. */
  counters: VDBSparseBrickCounters;
  /** f32: samples whose bits differ from the tree (each probe); f16: samples over the bound. */
  gatherBad: number;
  gridBad: number;
  /** Grid samples on pages it does not read from a brick: those not bit-identical to the tree (must be 0). */
  gridTreeBad: number;
  gridTreeSamples: number;
  /** Grid samples that read a brick (page resident, the variant lets it read). */
  gridHits: number;
  warmRounds: number;
  pass: boolean;
  why: string[];
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  cases: Case[];
  eviction?: { mode: Mode; rounds: { half: number; mismatches: number; over: number; hits: number; counters: VDBSparseBrickCounters }[] }[];
  imageChange?: { mode: Mode; mismatches: number; over: number; hits: number; dropped: number }[];
  kernels?: KernelCase[];
  admission?: AdmissionCase[];
  warnings: string[];
  uncaptured: string[];
}

/** K3.2f-e1: one format of the admission phase. */
interface AdmissionCase {
  mode: Mode;
  /** The twin's lod-0 pages per volume slot, the atlas capacity given, the slot expected to be denied. */
  pages: Record<number, number>;
  capacity: number;
  denied: number;
  /** Windows run, and per window: samples whose value is bad (f32 bits; f16 the bound), the denied volume's samples off the tree's bits. */
  windows: number;
  bad: number;
  deniedOffTree: number;
  deniedSamples: number;
  /** Samples of admitted volumes that read a brick in the last window. */
  hits: number;
  counters: VDBSparseBrickCounters;
  pass: boolean;
  why: string[];
}

declare global {
  interface Window {
    __VDB_K3_BRICK__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const N = Math.max(256, Number(params.get("n") ?? 2048));
const MUTATE = params.get("mutate");
const MODES: Mode[] = params.get("mode") === "f32" ? ["f32"] : params.get("mode") === "f16" ? ["f16"] : ["f32", "f16"];
const PHASE = params.get("phase");
const CONSTANT = params.get("constant") === "1";
const SLOT = { group: 1, firstBinding: 2 };
const STAGE_COMPUTE = 0x4;
/** The hardware filter's per-axis weight error: 8-bit fractions (Apple), plus f32 rounding of the normalized coordinate. */
const WEIGHT_ERROR = 2 ** -9 + 2 ** -12;

/** GPU-side breaks the probe must catch (patched into every module the device compiles). */
const PATCHES: VDBWgslPatches = {
  "wgsl-brick-apron": ["+ (b & vec3i(7));", "+ (b & vec3i(3));"],
  "wgsl-brick-slot": ["return vdbSrcBrickSample(e - 1u, p);", "return vdbSrcBrickSample(e, p);"],
  // K3.2f-d (`?constant=1`): the sampler's decode of a constant page word, and the fill's constant test.
  "wgsl-brick-constant-decode": ["return bitcast<f32>(e << 1u);", "return bitcast<f32>(e);"],
  "wgsl-brick-constant-test": ["if bitcast<u32>(value) != first {", "if bitcast<u32>(value) == 0x7fc00001u {"],
  "wgsl-brick-page": ["(c.y + c.z * h.z) * h.y", "(c.y + c.z * h.y) * h.z"],
  "wgsl-brick-mark": ["atomicOr(&vdbSrcBrickMarks[page >> 5u], bit);", "atomicOr(&vdbSrcBrickMarks[page >> 5u], 0u);"],
  "wgsl-brick-fill-f32": ["vdbReadValue(&acc, origin + vec3i(l))", "vdbReadValue(&acc, origin + vec3i(l.yxz))"],
  "wgsl-brick-fill-f16": ["vec3u(2u * w, row % 9u, row / 9u)", "vec3u(2u * w, row / 9u, row % 9u)"],
  "wgsl-brick-half": ["return h | ((r + 0x00000fffu + ((r >> 13u) & 1u)) >> 13u);", "return h | (r >> 13u);"],
  "wgsl-brick-centre": ["(p - vec3f(b)) + vec3f(0.5);", "(p - vec3f(b)) + vec3f(0.25);"],
  // K3.2f-e1: the sampler ignores a closed header (a denied volume then reads and marks another volume's pages)
  "wgsl-brick-header": ["if h.x != 0xffffffffu && all(c < h.yzw) {", "if all(c < h.yzw) {"],
  // K3.2f-e: the grid kernel marks the gather's section (brickMarkStats)
  "wgsl-brick-section": ["let word = 1u * (arrayLength(&vdbSrcBrickMarks) / 3u)", "let word = 0u * (arrayLength(&vdbSrcBrickMarks) / 3u)"],
};

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, cases: [], warnings: [], uncaptured: [] };
window.__VDB_K3_BRICK__ = result;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const f = Math.fround;

function grid(dims: Vec3, origin: Vec3, fn: (x: number, y: number, z: number) => number): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++) for (let y = 0; y < dims[1]; y++) for (let z = 0; z < dims[2]; z++) values[(x * dims[1] + y) * dims[2] + z] = fn(x, y, z);
  return vdbBuildFromDense(values, dims, { origin, voxelSize: 0.25 });
}

const PROBE_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> probeIn: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> probeOut: array<f32>;

@compute @workgroup_size(64)
fn csDensity(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&probeIn) / 2u {
        return;
    }
    let a = probeIn[2u * i];
    probeOut[i] = vdbSrcDensity(bitcast<u32>(probeIn[2u * i + 1u].x), a.xyz, a.w);
}
`;

interface Probe {
  pipeline: GPUComputePipeline;
  group0: GPUBindGroupLayout;
  group1: GPUBindGroupLayout;
}

async function makeProbe(device: GPUDevice, source: VDBSparseSource, brickKernel?: "gather" | "grid"): Promise<Probe> {
  const wgslOptions: VDBSparseSourceWgslInternalOptions = { slot: SLOT, profile: "march", ...(brickKernel ? { brickKernel } : {}) };
  const code = `${source.moduleWgsl(SLOT)}\n${source.wgsl(wgslOptions)}\n${PROBE_WGSL}`;
  device.pushErrorScope("validation");
  const group0 = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1 = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = device.createShaderModule({ code, label: "k3-brick probe" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group0, group1] }), compute: { module, entryPoint: "csDensity" } });
  const err = await device.popErrorScope();
  if (err) throw new Error(`probe pipeline: ${err.message}`);
  return { pipeline, group0, group1 };
}

interface Sample {
  v: number;
  uvw: Vec3;
  lod: number;
}

/** Fixed-seed samples: lod 0 mostly; some on block faces (base ≡ 7 mod 8: the apron), some outside (clamped). */
function inputs(seed: number, source: VDBSparseSource, n: number, half?: number): Sample[] {
  const r = rng(seed);
  const vols = source.volumes;
  const out: Sample[] = [];
  while (out.length < n) {
    const vol = vols[Math.floor(r() * vols.length)]!;
    const size = vol.texels;
    const min = vol.indexBox.min;
    const uvw = [0, 1, 2].map((a) => {
      const k = r();
      if (k < 0.1) return f(-0.05 + 1.1 * r());
      if (k < 0.3) {
        // a base voxel on a block's +face: p = min + uvw size - 0.5 = 8c + 7 + frac
        const blocks = Math.max(1, Math.floor((min[a]! + size[a]!) / 8) - Math.ceil(min[a]! / 8));
        const c = Math.ceil(min[a]! / 8) + Math.floor(r() * blocks);
        return f((8 * c + 7 + r() - min[a]! + 0.5) / size[a]!);
      }
      return f(r());
    }) as Vec3;
    if (half !== undefined && (uvw[0] < 0.5) !== (half === 0)) continue;
    const pick = r();
    const lodMax = Math.max(1, vol.lodLevels);
    const lod = f(pick < 0.7 ? 0 : pick < 0.85 ? r() * Math.min(3, lodMax) : r() * (lodMax + 1));
    out.push({ v: vol.v, uvw, lod });
  }
  return out;
}

async function runProbe(device: GPUDevice, source: VDBSparseSource, probe: Probe, samples: Sample[]): Promise<{ out: Float32Array; table: Uint32Array | null }> {
  const r = await runProbes(device, source, [[probe, samples]]);
  return { out: r.outs[0]!, table: r.table };
}

/** One update, then each probe over its samples in the same encoder (one marks window), then the readbacks. */
async function runProbes(device: GPUDevice, source: VDBSparseSource, runs: [Probe, Sample[]][]): Promise<{ outs: Float32Array[]; table: Uint32Array | null }> {
  const encoder = device.createCommandEncoder();
  source.pool.update(encoder);
  source.update(encoder);
  // The page table the kernels read: the mirror after this update.
  const table = vdbSparseBrickCache(source)?.table.slice() ?? null;
  const reads: GPUBuffer[] = [];
  const temp: GPUBuffer[] = [];
  for (const [probe, samples] of runs) {
    const n = samples.length;
    const input = new Float32Array(n * 8);
    const inputU = new Uint32Array(input.buffer);
    samples.forEach((s, i) => {
      input.set([...s.uvw, s.lod], i * 8);
      inputU[i * 8 + 4] = s.v;
    });
    const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(inBuf, 0, input);
    const outBuf = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const group0 = device.createBindGroup({ layout: probe.group0, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] });
    const group1 = device.createBindGroup({ layout: probe.group1, entries: source.bindEntries(SLOT) });
    const pass = encoder.beginComputePass();
    pass.setPipeline(probe.pipeline);
    pass.setBindGroup(0, group0);
    pass.setBindGroup(1, group1);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, n * 4);
    reads.push(readBuf);
    temp.push(inBuf, outBuf);
  }
  device.queue.submit([encoder.finish()]);
  const outs: Float32Array[] = [];
  for (const readBuf of reads) {
    await readBuf.mapAsync(GPUMapMode.READ);
    outs.push(new Float32Array(readBuf.getMappedRange().slice(0)));
    readBuf.destroy();
  }
  for (const b of temp) b.destroy();
  await source.settled();
  return { outs, table };
}

/**
 * Runs the probe on the cached source until an applied observation leaves no miss (every page these samples read is
 * resident), or `max` rounds (a cache too small for them: the eviction phase). An observation in flight may predate
 * these samples or mix them with the previous ones (mapped, then applied: 2 rounds); theirs follows (copy, map, apply).
 */
async function warm(device: GPUDevice, source: VDBSparseSource, probe: Probe, samples: Sample[], max = 12): Promise<number> {
  let rounds = 0;
  let observed = vdbSparseBrickCacheInfo(source)!.observations;
  while (rounds < max) {
    await runProbe(device, source, probe, samples);
    rounds++;
    const c = vdbSparseBrickCacheInfo(source)!;
    if (rounds >= 4 && c.observations > observed && c.misses === 0) break;
    observed = c.observations;
  }
  return rounds;
}

interface VolumeCpu {
  image: Uint32Array;
  box: { min: Vec3; max: Vec3 };
  L0: number;
  levels: number;
}

/** Level-0 position and weight of a sample (the source's vdbSrcDensity), or null when it reads no level 0. */
function level0(vol: VolumeCpu, lod: Lod, s: Sample): { p: Vec3; weight: number } | null {
  const size = vol.box.max.map((x, a) => x - vol.box.min[a]! + 1);
  const p = [0, 1, 2].map((a) => {
    const q = f(f(vol.box.min[a]! + f(s.uvw[a]! * size[a]!)) - 0.5);
    return Math.min(Math.max(q, vol.box.min[a]!), vol.box.max[a]!);
  }) as Vec3;
  const l = Math.min(Math.max(s.lod, 0), vol.levels);
  if (lod === "none") return { p, weight: 1 };
  if (lod === "node-average") return l < 3 ? { p, weight: 1 } : null;
  if (l >= vol.L0) return null;
  return { p, weight: 1 - l / vol.L0 };
}

const bits = new Float32Array(1);
const bitsU = new Uint32Array(bits.buffer);
const f32Bits = (x: number) => {
  bits[0] = x;
  return bitsU[0]!;
};

async function readAtlas(device: GPUDevice, texture: GPUTexture, mode: Mode): Promise<{ data: ArrayBuffer; rowBytes: number }> {
  const texelBytes = mode === "f32" ? 4 : 2;
  const rowBytes = Math.ceil((texture.width * texelBytes) / 256) * 256;
  const size = rowBytes * texture.height * texture.depthOrArrayLayers;
  const buf = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: rowBytes, rowsPerImage: texture.height }, [texture.width, texture.height, texture.depthOrArrayLayers]);
  device.queue.submit([encoder.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const data = buf.getMappedRange().slice(0);
  buf.destroy();
  return { data, rowBytes };
}

/** Compares a cached run with the tree run; for f16 also the lod-0 hits with the twin. */
function compare(name: string, mode: Mode, lod: Lod, source: VDBSparseSource, cpu: Map<number, VolumeCpu>, samples: Sample[], cached: Float32Array, tree: Float32Array, table: Uint32Array): Omit<Case, "atlas" | "warmRounds" | "counters"> {
  const cache = vdbSparseBrickCache(source)!;
  const H = cache.headerWords;
  const res = { name, mode, lod, samples: samples.length, hits: 0, mismatches: 0, over: 0, maxRatio: 0, twinOver: 0, twinMaxRatio: 0, firstBad: undefined as unknown };
  const bricks = new Map<string, Float32Array>();
  samples.forEach((s, i) => {
    const vol = cpu.get(s.v)!;
    const r = cache.region(s.v);
    const l0 = level0(vol, lod, s);
    let hit = false;
    let brick: Float32Array | null = null;
    if (l0 && r && r.base >= 0) {
      const page = vdbBrickPageCpu(r.layout, l0.p);
      if (page >= 0 && table[H + r.base + page]! !== 0) {
        hit = true;
        const key = `${s.v}:${page}`;
        brick = bricks.get(key) ?? null;
        if (!brick) bricks.set(key, (brick = vdbBrickFillCpu(vol.image, vdbBrickOrigin(r.layout, page))));
      }
    }
    if (hit) res.hits++;
    const a = cached[i]!;
    const b = tree[i]!;
    if (mode === "f32") {
      if (f32Bits(a) !== f32Bits(b)) {
        res.mismatches++;
        res.firstBad ??= { i, s, cached: a, tree: b, hit };
      }
      return;
    }
    // f16: |cached − tree| within the level-0 weight × the f16 bound (hardware weights), + f32 noise of the blend.
    const taps = brick && l0 ? vdbBrickTaps(brick, l0.p.map(Math.floor)) : [b];
    const bound = (hit && l0 ? l0.weight * vdbBrickHalfBound(taps, WEIGHT_ERROR) : 0) + 2 ** -20 * (1 + Math.abs(b));
    const d = Math.abs(a - b);
    res.maxRatio = Math.max(res.maxRatio, d / bound);
    if (!(d <= bound)) {
      res.over++;
      res.firstBad ??= { i, s, cached: a, tree: b, bound, hit, taps };
    }
    if (hit && l0 && s.lod === 0 && brick) {
      const twin = vdbBrickSampleCpu(vdbBrickFromHalf(vdbBrickToHalf(brick)), l0.p);
      let lo = Infinity;
      let hi = -Infinity;
      for (const t of taps) {
        lo = Math.min(lo, t);
        hi = Math.max(hi, t);
      }
      const term = 3 * WEIGHT_ERROR * (hi - lo) + 2 ** -20 * (1 + Math.abs(twin));
      const dt = Math.abs(a - twin);
      res.twinMaxRatio = Math.max(res.twinMaxRatio, dt / term);
      if (!(dt <= term)) res.twinOver++;
    }
  });
  return res;
}

/** Every resident brick of the atlas against the fill twin. */
async function checkAtlas(device: GPUDevice, source: VDBSparseSource, cpu: Map<number, VolumeCpu>, mode: Mode): Promise<Case["atlas"]> {
  const cache = vdbSparseBrickCache(source)!;
  const { data, rowBytes } = await readAtlas(device, cache.atlas, mode);
  const H = cache.headerWords;
  const table = cache.table;
  const n = cache.atlas.width / 9;
  const out = { bricks: 0, texels: 0, off1: 0, offMore: 0, constant: 0 };
  const f32 = new Float32Array(data);
  const u16 = new Uint16Array(data);
  for (const vol of source.volumes) {
    const r = cache.region(vol.v);
    if (!r || r.base < 0) continue;
    const img = cpu.get(vol.v)!.image;
    for (let page = 0; page < r.layout.count; page++) {
      const e = table[H + r.base + page]!;
      if (e === 0) continue;
      if (e >= 0x80000000) {
        // K3.2f-d: a constant page: its word must be the twin's for the brick it stands for.
        out.constant++;
        if (vdbBrickConstantWord(vdbBrickFillCpu(img, vdbBrickOrigin(r.layout, page))) !== e) out.offMore++;
        continue;
      }
      const slot = e - 1;
      const o = [slot % n, Math.floor(slot / n) % n, Math.floor(slot / (n * n))].map((c) => c * 9);
      const want = vdbBrickFillCpu(img, vdbBrickOrigin(r.layout, page));
      const wantHalf = vdbBrickToHalf(want);
      out.bricks++;
      for (let z = 0; z < 9; z++)
        for (let y = 0; y < 9; y++)
          for (let x = 0; x < 9; x++) {
            const k = x + (y + z * 9) * 9;
            const row = ((o[2]! + z) * cache.atlas.height + o[1]! + y) * rowBytes;
            out.texels++;
            if (mode === "f32") {
              const got = f32[(row + (o[0]! + x) * 4) / 4]!;
              const d = Math.abs(f32Bits(got) - f32Bits(want[k]!));
              if (d === 1) out.off1++;
              else if (d > 1) out.offMore++;
            } else {
              const got = u16[(row + (o[0]! + x) * 2) / 2]!;
              const d = Math.abs(got - wantHalf[k]!);
              if (d === 1) out.off1++;
              else if (d > 1) out.offMore++;
            }
          }
    }
  }
  return out;
}

/** The twin's global pages of the level-0 reads of `samples` (lod 0 in this phase: every sample reads level 0). */
function twinPages(source: VDBSparseSource, cpu: Map<number, VolumeCpu>, samples: Sample[]): Set<number> {
  const cache = vdbSparseBrickCache(source)!;
  const out = new Set<number>();
  for (const s of samples) {
    const r = cache.region(s.v)!;
    const l0 = level0(cpu.get(s.v)!, "none", s)!;
    const page = vdbBrickPageCpu(r.layout, l0.p);
    if (page >= 0 && r.base >= 0) out.add(r.base + page);
  }
  return out;
}

/** The page of one sample (global), or -1. */
function samplePage(source: VDBSparseSource, cpu: Map<number, VolumeCpu>, s: Sample): number {
  const r = vdbSparseBrickCache(source)!.region(s.v)!;
  const page = vdbBrickPageCpu(r.layout, level0(cpu.get(s.v)!, "none", s)!.p);
  return page >= 0 && r.base >= 0 ? r.base + page : -1;
}

/**
 * K3.2f-e: per `brickKernels` variant (with and without `brickMarkStats`), a gather probe reads set A (half the volumes'
 * x range) and a grid probe set B (anywhere) in each window; marks, residency and values against the twin and the tree.
 */
async function kernelsPhase(
  device: GPUDevice,
  make: (lod: Lod, brickCache: "off" | Mode, extra?: Partial<VDBSparseSourceInternalOptions>) => VDBSparseSource,
  cpuOf: (s: VDBSparseSource) => Map<number, VolumeCpu>,
): Promise<void> {
  result.kernels = [];
  const tree = make("none", "off");
  const treeProbe = await makeProbe(device, tree);
  for (const mode of MODES) {
    for (const kernels of ["all", "gather-marks", "gather-only"] as const) {
      for (const stats of [true, false]) {
        const cached = make("none", mode, { brickKernels: kernels, brickMarkStats: stats });
        const gatherProbe = await makeProbe(device, cached, "gather");
        const gridProbe = await makeProbe(device, cached, "grid");
        const lod0 = (list: Sample[]) => list.map((x) => ({ ...x, lod: 0 }));
        const A = lod0(inputs(4100 + kernels.length, cached, Math.min(N, 1024), 0));
        const B = lod0(inputs(4200 + kernels.length, cached, Math.min(N, 1024)));
        const cpu = cpuOf(cached);
        // The first window lays the pages out (the regions exist from the first update on).
        let last: { outs: Float32Array[]; table: Uint32Array | null } | null = await runProbes(device, cached, [
          [gatherProbe, A],
          [gridProbe, B],
        ]);
        const pa = twinPages(cached, cpu, A);
        const pb = twinPages(cached, cpu, B);
        const union = new Set([...pa, ...pb]);
        // The pages that take bricks: the union under 'all'; else the gather's (A).
        const policy = kernels === "all" ? union : pa;
        let rounds = 1;
        let observed = vdbSparseBrickCacheInfo(cached)!.observations;
        while (rounds < 20) {
          last = await runProbes(device, cached, [
            [gatherProbe, A],
            [gridProbe, B],
          ]);
          rounds++;
          const c = vdbSparseBrickCacheInfo(cached)!;
          // Warm: an applied observation found every page of the policy resident (the counters describe it).
          if (rounds >= 4 && c.observations > observed && c.misses === 0 && c.resident >= policy.size) break;
          observed = c.observations;
        }
        // One more window on a warm cache: the values compared and the table they read.
        last = await runProbes(device, cached, [
          [gatherProbe, A],
          [gridProbe, B],
        ]);
        const ta = await runProbe(device, tree, treeProbe, A);
        const tb = await runProbe(device, tree, treeProbe, B);
        const counters = vdbSparseBrickCacheInfo(cached)!;
        const why: string[] = [];
        const kc: KernelCase = {
          mode,
          kernels,
          stats,
          want: { gather: pa.size, grid: pb.size, union: union.size, policy: policy.size },
          counters,
          gatherBad: 0,
          gridBad: 0,
          gridTreeBad: 0,
          gridTreeSamples: 0,
          gridHits: 0,
          warmRounds: rounds,
          pass: false,
          why,
        };
        const table = last.table!;
        const H = vdbSparseBrickCache(cached)!.headerWords;
        const valueBad = (s: Sample, a: number, b: number, hit: boolean) => {
          if (mode === "f32" || !hit) return f32Bits(a) !== f32Bits(b);
          const vol = cpu.get(s.v)!;
          const r = vdbSparseBrickCache(cached)!.region(s.v)!;
          const l0 = level0(vol, "none", s)!;
          const brick = vdbBrickFillCpu(vol.image, vdbBrickOrigin(r.layout, vdbBrickPageCpu(r.layout, l0.p)));
          const bound = vdbBrickHalfBound(vdbBrickTaps(brick, l0.p.map(Math.floor)), WEIGHT_ERROR) + 2 ** -20 * (1 + Math.abs(b));
          return !(Math.abs(a - b) <= bound);
        };
        A.forEach((s, i) => {
          const page = samplePage(cached, cpu, s);
          if (valueBad(s, last!.outs[0]![i]!, ta.out[i]!, page >= 0 && table[H + page]! !== 0)) kc.gatherBad++;
        });
        const gridReads = kernels !== "gather-only";
        B.forEach((s, i) => {
          const page = samplePage(cached, cpu, s);
          const hit = gridReads && page >= 0 && table[H + page]! !== 0;
          if (hit) kc.gridHits++;
          else {
            kc.gridTreeSamples++;
            if (f32Bits(last!.outs[1]![i]!) !== f32Bits(tb.out[i]!)) kc.gridTreeBad++;
          }
          if (valueBad(s, last!.outs[1]![i]!, tb.out[i]!, hit)) kc.gridBad++;
        });
        // Marks and residency against the twin.
        const km = counters.kernelMarks;
        if (stats) {
          if (!km) why.push("no kernelMarks with brickMarkStats");
          else {
            if (km.gather.marked !== pa.size) why.push(`gather marked ${km.gather.marked}, twin ${pa.size}`);
            if (km.grid.marked !== pb.size) why.push(`grid marked ${km.grid.marked}, twin ${pb.size}`);
            if (km.emission.marked !== 0) why.push(`emission marked ${km.emission.marked}`);
            if (km.union !== union.size) why.push(`union ${km.union}, twin ${union.size}`);
            if (km.gather.misses !== 0) why.push(`gather misses ${km.gather.misses} on a warm cache`);
            const gridMisses = kernels === "all" ? 0 : [...pb].filter((p) => !pa.has(p)).length;
            if (km.grid.misses !== gridMisses) why.push(`grid misses ${km.grid.misses}, want ${gridMisses}`);
          }
        } else if (km) why.push("kernelMarks without brickMarkStats");
        // Without stats the one section holds the marking kernels' pages: the union under 'all', A otherwise.
        if (counters.marked !== policy.size) why.push(`marked ${counters.marked}, want ${policy.size}`);
        if (counters.resident !== policy.size) why.push(`resident ${counters.resident}, want ${policy.size}`);
        if (kc.gatherBad) why.push(`gather values bad ${kc.gatherBad}`);
        if (kc.gridBad) why.push(`grid values bad ${kc.gridBad}`);
        if (kc.gridTreeBad) why.push(`grid tree-path values not bit-identical ${kc.gridTreeBad}`);
        if (kernels === "gather-only" && kc.gridHits !== 0) why.push("gather-only grid hits");
        if (kernels !== "gather-only" && kc.gridHits === 0) why.push("grid never read a brick");
        kc.pass = why.length === 0;
        result.kernels.push(kc);
        log(`kernels ${mode} ${kernels}${stats ? " stats" : ""}: ${JSON.stringify({ ...kc, counters: { marked: counters.marked, resident: counters.resident, kernelMarks: counters.kernelMarks } })}`, kc.pass ? "ok" : "fail");
        cached.dispose();
      }
    }
  }
  tree.dispose();
}

/**
 * K3.2f-e1: per-volume admission on the GPU. Lod-0 samples on every volume; the atlas holds every volume's pages but the
 * largest's, so the largest is denied (smallest first). Each window: cached vs tree, per sample.
 */
async function admissionPhase(
  device: GPUDevice,
  make: (lod: Lod, brickCache: "off" | Mode, extra?: Partial<VDBSparseSourceInternalOptions>) => VDBSparseSource,
  cpuOf: (s: VDBSparseSource) => Map<number, VolumeCpu>,
): Promise<void> {
  result.admission = [];
  const tree = make("none", "off");
  const treeProbe = await makeProbe(device, tree);
  for (const mode of MODES) {
    // Lay the pages out first (a source with the default atlas), to size the small one from the twin's pages.
    const sizer = make("none", mode);
    const samples = inputs(5100, sizer, Math.min(N, 1024)).map((x) => ({ ...x, lod: 0 }));
    await runProbes(device, sizer, []);
    const cpuS = cpuOf(sizer);
    const perVolume = new Map<number, number>();
    for (const vol of sizer.volumes) perVolume.set(vol.v, twinPages(sizer, cpuS, samples.filter((x) => x.v === vol.v)).size);
    sizer.dispose();
    const sorted = [...perVolume].sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const denied = sorted.at(-1)![0];
    const capacity = sorted.slice(0, -1).reduce((n, [, c]) => n + c, 0);
    const cached = make("none", mode, { brickCapacity: capacity, brickBudget: 1024 });
    const probe = await makeProbe(device, cached);
    const cpu = cpuOf(cached);
    const t = await runProbe(device, tree, treeProbe, samples);
    const why: string[] = [];
    const ac: AdmissionCase = { mode, pages: Object.fromEntries(perVolume), capacity, denied, windows: 0, bad: 0, deniedOffTree: 0, deniedSamples: 0, hits: 0, counters: vdbSparseBrickCacheInfo(cached)!, pass: false, why };
    const cache = vdbSparseBrickCache(cached)!;
    let deniedSeen = false;
    let stray = 0;
    // Enough windows for the denial, a warm cache for the others, the 16-update wait, the probe and its denial.
    for (let w = 0; w < 40; w++) {
      const a = await runProbe(device, cached, probe, samples);
      ac.windows++;
      const H = cache.headerWords;
      const table = a.table!;
      const closed = table[4 * denied] === 0xffffffff;
      if (closed) deniedSeen = true;
      let hits = 0;
      samples.forEach((s, i) => {
        const got = a.out[i]!;
        const want = t.out[i]!;
        const r = cache.region(s.v)!;
        const page = vdbBrickPageCpu(r.layout, level0(cpu.get(s.v)!, "none", s)!.p);
        const open = table[4 * s.v] !== 0xffffffff;
        const hit = open && page >= 0 && table[H + r.base + page]! !== 0;
        if (hit && s.v !== denied) hits++;
        if (s.v === denied && closed) {
          ac.deniedSamples++;
          if (f32Bits(got) !== f32Bits(want)) ac.deniedOffTree++;
        }
        let bad = false;
        if (mode === "f32" || !hit) bad = f32Bits(got) !== f32Bits(want);
        else {
          const brick = vdbBrickFillCpu(cpu.get(s.v)!.image, vdbBrickOrigin(r.layout, page));
          const l0 = level0(cpu.get(s.v)!, "none", s)!;
          const bound = vdbBrickHalfBound(vdbBrickTaps(brick, l0.p.map(Math.floor)), WEIGHT_ERROR) + 2 ** -20 * (1 + Math.abs(want));
          bad = !(Math.abs(got - want) <= bound);
        }
        if (bad) ac.bad++;
      });
      ac.hits = hits;
      stray = Math.max(stray, vdbSparseBrickCacheInfo(cached)!.admission.strayMarks);
    }
    const c = vdbSparseBrickCacheInfo(cached)!;
    ac.counters = c;
    const st = cache.admission(denied)!;
    const othersPages = capacity;
    if (!deniedSeen) why.push("the largest volume's header never closed");
    if (c.admission.denials < 2) why.push(`denials ${c.admission.denials}, want >= 2 (the first, then the probe's)`);
    if (c.admission.probes < 1) why.push(`probes ${c.admission.probes}, want >= 1`);
    if (st.pages !== perVolume.get(denied)) why.push(`denied volume judged on ${st.pages} pages, twin ${perVolume.get(denied)}`);
    for (const [v] of sorted.slice(0, -1)) if (!cache.admission(v)!.admitted) why.push(`volume ${v} denied`);
    // While closed the denied volume marks nothing: the window's marks are the others' pages (the probe's window aside).
    if (!st.admitted && c.marked !== othersPages) why.push(`marked ${c.marked} with the volume denied, want ${othersPages}`);
    if (c.resident !== othersPages) why.push(`resident ${c.resident}, want ${othersPages}`);
    if (stray) why.push(`a closed volume marked ${stray} pages`);
    if (ac.bad) why.push(`values bad ${ac.bad}`);
    if (ac.deniedOffTree) why.push(`denied volume off the tree's bits ${ac.deniedOffTree}`);
    if (ac.deniedSamples === 0) why.push("no sample of the denied volume ran closed");
    if (ac.hits === 0) why.push("admitted volumes never read a brick");
    ac.pass = why.length === 0;
    result.admission.push(ac);
    log(`admission ${mode}: ${JSON.stringify({ ...ac, counters: { marked: c.marked, resident: c.resident, misses: c.misses, admission: c.admission } })}`, ac.pass ? "ok" : "fail");
    cached.dispose();
  }
  tree.dispose();
}

async function main(): Promise<void> {
  root.textContent = "";
  const warn = console.warn.bind(console);
  console.warn = (...a: unknown[]) => {
    result.warnings.push(a.map(String).join(" "));
    warn(...a);
  };
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const check = installWgslPatch(device, PATCHES, MUTATE ?? "");

  const cloud = wvdbDenseToNvdb(wvdbDenseVolume(readWvdb(new Uint8Array(await (await fetch(cloudWvdbUrl)).arrayBuffer())), { mipmaps: false }));
  const blob = (x: number, y: number, z: number) => {
    const a = Math.hypot(x - 12, y - 14, z - 10) / 9;
    const b = Math.hypot(x - 29, y - 22, z - 18) / 7;
    const v = Math.max(0, 1 - a) * 1.4 + Math.max(0, 1 - b) * (0.8 + 0.2 * Math.sin(x * 0.7 + z * 0.3));
    return v > 0.02 ? v : 0;
  };
  const S1 = grid([40, 36, 28], [-13, 5, 70], blob);
  const pool = await VDBGridPool.create(device, { label: "k3-brick" });
  const images = new Map<number, Uint32Array>();
  const add = (image: Uint32Array) => {
    const id = pool.add(image);
    images.set(id, image);
    return id;
  };
  const ids = { cloud: add(cloud.image), s1: add(S1), fp8: add(vdbQuantize(S1, "fp8")), fpn: add(vdbQuantize(S1, "fpn")) };
  pool.flush();
  await pool.settled();

  const make = (lod: Lod, brickCache: "off" | Mode, extra: Partial<VDBSparseSourceInternalOptions> = {}) => {
    const o: VDBSparseSourceInternalOptions = { lod, pyramidMax: 16, types: ["float", "fp8", "fpn"], maxVolumes: 8, brickCache, label: `k3-brick ${lod} ${brickCache}`, ...(CONSTANT && brickCache === "f32" ? { brickConstant: true } : {}), ...extra };
    const s = vdbSparseSource(pool, o);
    s.volume({ density: ids.cloud }, { indexBox: cloud.textureIndexBox, image: cloud.image });
    s.volume({ density: ids.s1 }, { image: S1 });
    s.volume({ density: ids.fp8 }, { image: images.get(ids.fp8)! });
    s.volume({ density: ids.fpn }, { image: images.get(ids.fpn)! });
    return s;
  };
  const cpuOf = (s: VDBSparseSource) =>
    new Map(
      s.volumes.map((vol) => [
        vol.v,
        { image: images.get(vol.ids.density)!, box: { min: [...vol.indexBox.min] as Vec3, max: [...vol.indexBox.max] as Vec3 }, L0: vol.pyramid?.layout.level ?? 0, levels: vol.lodLevels },
      ]),
    );

  if (PHASE === "kernels") {
    await kernelsPhase(device, make, cpuOf);
    check();
    pool.dispose();
    return;
  }
  if (PHASE === "admission") {
    await admissionPhase(device, make, cpuOf);
    check();
    pool.dispose();
    return;
  }

  for (const mode of MODES) {
    for (const lod of ["none", "coarse-pyramid", "node-average"] as const) {
      const tree = make(lod, "off");
      const cached = make(lod, mode);
      const treeProbe = await makeProbe(device, tree);
      const cachedProbe = await makeProbe(device, cached);
      const samples = inputs(lod.length * 31 + (mode === "f32" ? 1 : 2), cached, N);
      const rounds = await warm(device, cached, cachedProbe, samples);
      const a = await runProbe(device, cached, cachedProbe, samples);
      const b = await runProbe(device, tree, treeProbe, samples);
      const cpu = cpuOf(cached);
      const c = compare(`${mode} ${lod}`, mode, lod, cached, cpu, samples, a.out, b.out, a.table!);
      const atlas = await checkAtlas(device, cached, cpu, mode);
      const r: Case = { ...c, atlas, warmRounds: rounds, counters: vdbSparseBrickCacheInfo(cached)! };
      result.cases.push(r);
      log(`${r.name}: ${JSON.stringify(r)}`, r.mismatches + r.over + atlas.offMore === 0 && r.hits > 0 ? "ok" : "fail");
      tree.dispose();
      cached.dispose();
    }
  }

  // Eviction: 48 bricks, two disjoint halves of the volumes fed in turn (K3.2f-e1: without admission, which would
  // deny the volumes whose half does not fit and leave nothing to evict).
  result.eviction = [];
  for (const mode of MODES) {
    const tree = make("none", "off");
    const cached = make("none", mode, { brickCapacity: 48, brickBudget: 64, brickAdmission: false });
    const treeProbe = await makeProbe(device, tree);
    const cachedProbe = await makeProbe(device, cached);
    const rounds: NonNullable<Result["eviction"]>[number]["rounds"] = [];
    for (const half of [0, 1, 0]) {
      const samples = inputs(900 + half, cached, Math.min(N, 1024), half);
      await warm(device, cached, cachedProbe, samples, 10);
      const a = await runProbe(device, cached, cachedProbe, samples);
      const b = await runProbe(device, tree, treeProbe, samples);
      const c = compare(`eviction ${mode}`, mode, "none", cached, cpuOf(cached), samples, a.out, b.out, a.table!);
      rounds.push({ half, mismatches: c.mismatches, over: c.over, hits: c.hits, counters: vdbSparseBrickCacheInfo(cached)! });
    }
    result.eviction.push({ mode, rounds });
    log(`eviction ${mode}: ${JSON.stringify(rounds.map((r) => ({ ...r, counters: { evictions: r.counters.evictions, resident: r.counters.resident, capacity: r.counters.capacity } })))}`);
    tree.dispose();
    cached.dispose();
  }

  // Image change: replace the blob (density × 0.5); the cache must drop its bricks.
  result.imageChange = [];
  for (const mode of MODES) {
    const tree = make("none", "off");
    const cached = make("none", mode);
    const treeProbe = await makeProbe(device, tree);
    const cachedProbe = await makeProbe(device, cached);
    const samples = inputs(1234, cached, Math.min(N, 1024));
    await warm(device, cached, cachedProbe, samples);
    const half = grid([40, 36, 28], [-13, 5, 70], (x, y, z) => 0.5 * blob(x, y, z));
    pool.replace(ids.s1, half);
    images.set(ids.s1, half);
    const a = await runProbe(device, cached, cachedProbe, samples);
    const b = await runProbe(device, tree, treeProbe, samples);
    await warm(device, cached, cachedProbe, samples);
    const a2 = await runProbe(device, cached, cachedProbe, samples);
    const c1 = compare(`image change ${mode}`, mode, "none", cached, cpuOf(cached), samples, a.out, b.out, a.table!);
    const c2 = compare(`image change ${mode} (warm)`, mode, "none", cached, cpuOf(cached), samples, a2.out, b.out, a2.table!);
    result.imageChange.push({ mode, mismatches: c1.mismatches + c2.mismatches, over: c1.over + c2.over, hits: c2.hits, dropped: vdbSparseBrickCacheInfo(cached)!.dropped });
    pool.replace(ids.s1, S1);
    images.set(ids.s1, S1);
    tree.dispose();
    cached.dispose();
  }
  log(`image change: ${JSON.stringify(result.imageChange)}`);
  check();
  pool.dispose();
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
