/**
 * EX1f-b GPU parity of the `majorant` profile's opt-in helpers against their public CPU twins in `@pmndrs/vdb/tools`.
 * Results go to `window.__P1_TRACK__` for `e2e/p1-track.spec.ts`.
 *
 * - `vdbMajorantInitWorld` (world-space rays on grids with instance transforms) vs `vdbMajorantWalk` with
 *   `worldToIndex`, and `vdbMajorantInitGlobal` (the one-segment walk on grids that have brick bounds) vs
 *   `vdbMajorantWalk` with `mode: 'global'`: as the P1.3 walk rows of p1-parity.ts (boundaries to
 *   |Δt| ≤ 1e-5 · max(1, |t|), bounds equal, compared as step functions).
 * - `vdbDeltaTrack` and `vdbRatioTrack` (grey, spectral, with the roulette, with a lookup cap; from index, world and
 *   global inits) vs `vdbDeltaTrack` / `vdbRatioTrack` of the tools. The kernel's random function and the twin's are
 *   the same PCG, seeded per query, so the two draw the same numbers in the same order: a track must agree in every
 *   discrete outcome (hit, truncated, segments walked, lookups, and the generator's final state, which counts the
 *   draws), and then in `t`, the density and the transmittance to float tolerance. A GPU computes `log` and the
 *   trilinear sample a few ulps from the f64 twin, which can flip one accept test in very many; such a track then
 *   diverges, so the rows report the share of tracks that agree and the spec gates it (≥ 99 %).
 *
 * Modules: brick bounds on the lean reader, brick bounds with minima on the vendored reader, the global walk with
 * `outside: 'background'`, and `nodeMax`. Grids: Float with CPU bricks, Fp8 with bricks built on the GPU, FpN with an
 * instance transform and CPU bricks, Float with an instance transform and no bricks.
 */
import { VDBGridPool, vdbCheckModule, vdbModuleEntries, vdbModuleWgsl } from "@pmndrs/vdb";
import type { VDBGridTypeName, VDBModuleHelper, VDBSlotModuleOptions } from "@pmndrs/vdb";
import { NvdbFile, vdbBrickMajorant, vdbDeltaTrack, vdbMajorantWalk, vdbRatioTrack, vdbValueRange } from "@pmndrs/vdb/tools";
import type { VDBBrickMajorant, VDBMajorantSegment, VDBMajorantWalkOptions, VDBVec3 } from "@pmndrs/vdb/tools";
import { indexBBox } from "../../../packages/vdb/src/tools/internal.js";
import { rng } from "./p1-smoke.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";

const SLOT = { group: 1, firstBinding: 0 } as const;
const MAXSEG = 128;
const WALK_OUT = 1 + MAXSEG * 3;
const TRACK_OUT = 8;
const QUERY_FLOATS = 16;
/** Ray parameter agreement: |Δt| ≤ T_REL · max(1, |t|). */
const T_REL = 1e-5;
/**
 * World-space rays: the shader takes them to index space with an f32 affine whose sum order (and fusing) is the
 * GPU's; at index coordinates of ~100 the two origins sit a few 1e-5 apart, and so do the walk's boundaries.
 */
const T_REL_WORLD = 1e-4;
/**
 * The density at a collision: f32 lerps on the GPU vs the twin's f64 lerps of the same taps (2e-6), at positions an
 * ulp apart (index rays, ~8e-6 voxel at coordinate 100) or a few 1e-5 apart (world rays), in fields whose gradient
 * is below 1 per voxel.
 */
const SAMPLE_TOL = 1e-5;
const SAMPLE_TOL_WORLD = 5e-5;
/** A transmittance: a product of up to a few hundred factors, each a few 1e-7 off. */
const VALUE_TOL = 2e-4;

/** Fail-before mutations (`?mutate=wgsl-*`): each patches the generated WGSL so one helper computes something else. */
const WGSL_PATCHES: VDBWgslPatches = {
  // delta tracking accepts a collision when it should reject it
  "wgsl-track-accept": ["p1Rand() * m < v * sigma {", "p1Rand() * m > v * sigma {"],
  // both trackers step half as far between tentative collisions
  "wgsl-track-distance": ["t -= log(1.0 - p1Rand()) / m;", "t -= log(1.0 - p1Rand()) / (m * 2.0);"],
  // ratio tracking weights every channel with the first channel's extinction
  "wgsl-track-weight": ["r.value *= vec3f(1.0) - sigma * (v / m);", "r.value *= vec3f(1.0) - sigma.x * (v / m);"],
  // the roulette's survivors are not rescaled
  "wgsl-track-roulette": ["r.value = select(r.value * (cutoff / w), vec3f(cutoff), r.value >= vec3f(w));", "r.value = select(r.value, vec3f(cutoff), r.value >= vec3f(w));"],
  // the lookup cap is one late
  "wgsl-track-cap": ["if r.lookups >= maxLookups {", "if r.lookups > maxLookups {"],
  // the world init transforms the direction as a point
  "wgsl-world-dir": ["vdbWorldToIndexDir(g, d), tMin, tMax);", "vdbWorldToIndex(g, d), tMin, tMax);"],
  // the kernel's global init walks the bricks (a patch of the harness kernel: the comparator sees bricks vs global)
  "wgsl-global-init": ["= vdbMajorantInitGlobal(", "= vdbMajorantInit("],
};
const MUTATE = new URLSearchParams(location.search).get("mutate") ?? "";
/** P1.16: `?cache=lower|lowerLeaf` gives the lean module that accessor cache (the trackers reuse one accessor per query). */
const CACHE = (["lower", "lowerLeaf"] as const).find((c) => c === new URLSearchParams(location.search).get("cache")) ?? "leaf";

interface Row {
  total: number;
  failed: number;
  maxDelta: number;
}
interface P1Track {
  done: boolean;
  error?: string;
  adapter?: string;
  isSwiftShader?: boolean;
  missing?: string[];
  modules: { id: string; bytes: number; compileErrors: string[] }[];
  rows: Record<string, Row>;
  failures: string[];
  info: Record<string, unknown>;
  validationError?: string;
  totalMs: number;
}
declare global {
  interface Window {
    __P1_TRACK__?: P1Track;
  }
}

const root = document.getElementById("demo-root")!;
function log(text: string, cls?: "ok" | "fail"): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.appendChild(p);
}
const fr = Math.fround;

class Collector {
  readonly rows: Record<string, Row> = {};
  readonly failures: string[] = [];
  add(cat: string, ok: boolean, delta: number, detail: () => string): void {
    const r = (this.rows[cat] ??= { total: 0, failed: 0, maxDelta: 0 });
    r.total++;
    if (Number.isFinite(delta)) r.maxDelta = Math.max(r.maxDelta, delta);
    if (!ok) {
      r.failed++;
      if (this.failures.length < 60) this.failures.push(`${cat}: ${detail()}`);
    }
  }
}

// ---------------------------------------------------------------------------
// The random function the kernel hands to the helpers (module option `random: 'p1Rand'`), and its twin.

const RANDOM_WGSL = `
var<private> p1State: u32;
fn p1Rand() -> f32 {
    p1State = p1State * 747796405u + 2891336453u;
    let w = ((p1State >> ((p1State >> 28u) + 4u)) ^ p1State) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) * (1.0 / 16777216.0);
}`;

function pcg(seed: number): { random: () => number; state: () => number } {
  let s = seed >>> 0;
  return {
    random: () => {
      s = (Math.imul(s, 747796405) + 2891336453) >>> 0;
      const w = Math.imul((s >>> ((s >>> 28) + 4)) ^ s, 277803737) >>> 0;
      return (((w >>> 22) ^ w) >>> 8) / 16777216;
    },
    state: () => s,
  };
}

// ---------------------------------------------------------------------------
// Modules and the kernel around them.

const ALL: VDBGridTypeName[] = ["float", "fp8", "fpn"];
const HELPERS: VDBModuleHelper[] = ["majorantWorld", "majorantGlobal", "deltaTrack", "ratioTrack"];
interface ModuleSpec {
  id: string;
  options: VDBSlotModuleOptions;
}
const MODULES: ModuleSpec[] = [
  { id: "brick/zero/lean", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "brick", outside: "zero", reader: "lean", ...(CACHE === "leaf" ? {} : { cache: CACHE }), helpers: HELPERS, random: "p1Rand" } },
  { id: "brick+minima/zero", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "brick", minima: true, outside: "zero", helpers: HELPERS, random: "p1Rand" } },
  { id: "global/background", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "global", helpers: HELPERS, random: "p1Rand" } },
  { id: "nodeMax/zero", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "nodeMax", outside: "zero", helpers: ["majorantWorld", "deltaTrack", "ratioTrack"], random: "p1Rand" } },
];

/** How a query starts its walk. */
const INIT = { index: 0, world: 1, global: 2 } as const;
type Init = keyof typeof INIT;

/**
 * Queries are four vec4f: (origin, grid id), (direction, tMax), (sigma rgb, cutoff), (init, seed, maxLookups, tracker).
 * `walkMain` writes the segments of the walk; `trackMain` runs delta (tracker 0) or ratio (1) tracking on it.
 */
function kernel(spec: ModuleSpec): string {
  const global = [...(spec.options.helpers ?? [])].includes("majorantGlobal");
  const start = `fn startWalk(g: u32, o: vec3f, d: vec3f, tMax: f32, how: u32) -> VdbMajorantIter {
    if how == 1u {
        return vdbMajorantInitWorld(g, o, d, 0.0, tMax);
    }${
      global
        ? `
    if how == 2u {
        var it = vdbMajorantInitGlobal(g, o, d, 0.0, tMax);
        return it;
    }`
        : ""
    }
    return vdbMajorantInit(g, o, d, 0.0, tMax);
}`;
  return `${vdbModuleWgsl(spec.options)}
@group(0) @binding(0) var<storage, read_write> outv: array<f32>;
@group(0) @binding(1) var<storage, read> inq: array<vec4f>;
${RANDOM_WGSL}
${start}

@compute @workgroup_size(16)
fn walkMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if 4u * i + 3u >= arrayLength(&inq) {
        return;
    }
    let q0 = inq[4u * i];
    let q1 = inq[4u * i + 1u];
    var it = startWalk(u32(q0.w), q0.xyz, q1.xyz, q1.w, u32(inq[4u * i + 3u].x));
    let base = i * ${WALK_OUT}u;
    var n = 0u;
    loop {
        let s = vdbMajorantNext(&it);
        if s.y <= s.x {
            break;
        }
        if n >= ${MAXSEG}u {
            n = n + 1u;
            break;
        }
        let q = base + 1u + n * 3u;
        outv[q] = s.x;
        outv[q + 1u] = s.y;
        outv[q + 2u] = s.z;
        n = n + 1u;
    }
    outv[base] = f32(n);
}

@compute @workgroup_size(16)
fn trackMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if 4u * i + 3u >= arrayLength(&inq) {
        return;
    }
    let q0 = inq[4u * i];
    let q1 = inq[4u * i + 1u];
    let q2 = inq[4u * i + 2u];
    let q3 = inq[4u * i + 3u];
    let g = u32(q0.w);
    p1State = u32(q3.y);
    var acc = vdbAccessorInit(g);
    var it = startWalk(g, q0.xyz, q1.xyz, q1.w, u32(q3.x));
    let base = i * ${TRACK_OUT}u;
    if q3.w == 0.0 {
        let c = vdbDeltaTrack(&it, &acc, q2.x, u32(q3.z));
        outv[base] = c.t;
        outv[base + 1u] = c.density;
        outv[base + 2u] = f32(c.hit);
        outv[base + 3u] = f32(c.truncated);
        outv[base + 4u] = f32(c.steps);
        outv[base + 5u] = f32(c.lookups);
    } else {
        let r = vdbRatioTrack(&it, &acc, q2.xyz, q2.w, u32(q3.z));
        outv[base] = r.value.x;
        outv[base + 1u] = r.value.y;
        outv[base + 2u] = r.value.z;
        outv[base + 3u] = f32(r.truncated);
        outv[base + 4u] = f32(r.steps);
        outv[base + 5u] = f32(r.lookups);
    }
    outv[base + 6u] = f32(p1State & 0xffffu);
    outv[base + 7u] = f32(p1State >> 16u);
}
`;
}

interface Gpu {
  device: GPUDevice;
  layout0: GPUBindGroupLayout;
  pipelineLayout: GPUPipelineLayout;
  poolGroup: GPUBindGroup;
}

async function dispatch(gpu: Gpu, pipeline: GPUComputePipeline, input: Float32Array, outFloats: number, invocations: number): Promise<Float32Array> {
  const { device } = gpu;
  const inBuf = device.createBuffer({ size: Math.max(16, input.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input.buffer as ArrayBuffer, input.byteOffset, input.byteLength);
  const size = Math.max(16, outFloats * 4);
  const outBuf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(
    0,
    device.createBindGroup({
      layout: gpu.layout0,
      entries: [
        { binding: 0, resource: { buffer: outBuf } },
        { binding: 1, resource: { buffer: inBuf, size: input.byteLength } },
      ],
    }),
  );
  pass.setBindGroup(1, gpu.poolGroup);
  pass.dispatchWorkgroups(Math.ceil(invocations / 16));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, size);
  device.queue.submit([enc.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const res = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.unmap();
  inBuf.destroy();
  outBuf.destroy();
  readBuf.destroy();
  return res;
}

// ---------------------------------------------------------------------------
// Grids and queries.

interface Grid {
  id: number;
  name: string;
  image: Uint32Array;
  majorant: VDBBrickMajorant | null;
  worldToIndex: Float64Array;
  indexToWorld: Float64Array;
  valueMax: number;
  transformed: boolean;
}

/** Column-major 4x4: uniform scale `s`, rotation `deg` about `axis`, translation `t`. */
function trs(s: number, deg: number, axis: VDBVec3, t: VDBVec3): number[] {
  const len = Math.hypot(...axis);
  const [x, y, z] = axis.map((v) => v / len) as VDBVec3;
  const th = (deg * Math.PI) / 180;
  const cs = Math.cos(th);
  const sn = Math.sin(th);
  const k = 1 - cs;
  const r = [
    [cs + x * x * k, x * y * k - z * sn, x * z * k + y * sn],
    [y * x * k + z * sn, cs + y * y * k, y * z * k - x * sn],
    [z * x * k - y * sn, z * y * k + x * sn, cs + z * z * k],
  ];
  const m = new Array<number>(16).fill(0);
  for (let col = 0; col < 3; col++) for (let row = 0; row < 3; row++) m[col * 4 + row] = s * r[row]![col]!;
  m[12] = t[0];
  m[13] = t[1];
  m[14] = t[2];
  m[15] = 1;
  return m;
}

interface Ray {
  o: VDBVec3;
  d: VDBVec3;
}

/** Index-space rays through the support box from outside (some axis-parallel), unnormalized, f32 values. */
function indexRays(image: Uint32Array, count: number, seed: number): Ray[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const ext = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) + 4;
  const out: Ray[] = [];
  for (let s = 0; s < count; s++) {
    const target = [0, 1, 2].map((a) => min[a]! + r() * (max[a]! - min[a]!)) as VDBVec3;
    let d: VDBVec3 = [r() - 0.5, r() - 0.5, r() - 0.5];
    if (s % 16 === 3) d = [0, 0, 0].map((_, a) => (a === s % 3 ? (r() < 0.5 ? -1 : 1) : 0)) as VDBVec3;
    const len = Math.hypot(...d) || 1;
    d = d.map((v) => (v / len) * (0.5 + r())) as VDBVec3;
    const back = s % 7 === 0 ? 0 : ext / Math.hypot(...d);
    out.push({ o: target.map((v, a) => fr(v - d[a]! * back)) as VDBVec3, d: d.map(fr) as VDBVec3 });
  }
  return out;
}

/** The world-space image of an index ray through a 3x4 row-major affine (f64), rounded to f32. */
function toWorld(ray: Ray, m: Float64Array): Ray {
  const at = (p: VDBVec3, w: number) => [0, 1, 2].map((k) => fr(m[4 * k]! * p[0] + m[4 * k + 1]! * p[1] + m[4 * k + 2]! * p[2] + m[4 * k + 3]! * w)) as VDBVec3;
  return { o: at(ray.o, 1), d: at(ray.d, 0) };
}

interface Query {
  grid: Grid | null;
  id: number;
  ray: Ray;
  init: Init;
  tracker: "walk" | "delta" | "ratio";
  sigma: VDBVec3;
  cutoff: number;
  seed: number;
  maxLookups: number;
  tag: string;
}

/** Step-function comparison of two walks (as p1-parity.ts). */
function compareWalk(c: Collector, cat: string, gpu: VDBMajorantSegment[], cpu: VDBMajorantSegment[], overflow: boolean, label: string, rel: number): void {
  if (overflow) {
    c.add(cat, false, Infinity, () => `${label}: more than ${MAXSEG} segments`);
    return;
  }
  const tol = (t: number) => rel * Math.max(1, Math.abs(t));
  if (gpu.length === 0 || cpu.length === 0) {
    const ok = gpu.length === cpu.length || (gpu.length === 0 && cpu.every((s) => s.t1 - s.t0 <= tol(s.t1))) || (cpu.length === 0 && gpu.every((s) => s.t1 - s.t0 <= tol(s.t1)));
    c.add(cat, ok, 0, () => `${label}: ${gpu.length} GPU vs ${cpu.length} CPU segments`);
    return;
  }
  const bounds = (s: VDBMajorantSegment[]) => [s[0]!.t0, ...s.map((x) => x.t1)];
  const bg = bounds(gpu);
  const bc = bounds(cpu);
  let worst = 0;
  const nearest = (t: number, list: number[]) => list.reduce((m, u) => Math.min(m, Math.abs(u - t)), Infinity);
  for (const t of bg) worst = Math.max(worst, nearest(t, bc) / Math.max(1, Math.abs(t)));
  for (const t of bc) worst = Math.max(worst, nearest(t, bg) / Math.max(1, Math.abs(t)));
  let ok = worst <= rel;
  let detail = `${label}: boundary off by ${worst.toExponential(2)} (relative)`;
  const at = (s: VDBMajorantSegment[], t: number) => s.find((x) => t >= x.t0 && t < x.t1);
  for (const t of [...gpu, ...cpu].filter((s) => s.t1 - s.t0 > 2 * tol(s.t1)).map((s) => (s.t0 + s.t1) / 2)) {
    if (nearest(t, bc) <= tol(t) || nearest(t, bg) <= tol(t)) continue;
    const a = at(gpu, t);
    const b = at(cpu, t);
    if (!a || !b || a.max !== b.max) {
      ok = false;
      detail = `${label}: at t=${t}: GPU ${a ? a.max : "none"} vs CPU ${b ? b.max : "none"}`;
      break;
    }
  }
  c.add(cat, ok, worst, () => detail);
}

async function run(): Promise<P1Track> {
  const t00 = performance.now();
  const c = new Collector();
  const result: P1Track = { done: false, modules: [], rows: c.rows, failures: c.failures, info: {}, totalMs: 0 };
  if (!navigator.gpu) return { ...result, done: true, error: "WebGPU unavailable (navigator.gpu undefined)." };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { ...result, done: true, error: "No WebGPU adapter." };
  const ai = (adapter as unknown as { info?: Record<string, string> }).info ?? {};
  result.adapter = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(" / ") || "unknown";
  result.isSwiftShader = /swiftshader/i.test(result.adapter);
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  const uncaptured: string[] = [];
  device.addEventListener("uncapturederror", (e) => uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkWgslPatch = installWgslPatch(device, WGSL_PATCHES, MUTATE);
  result.info.mutate = MUTATE || null;
  result.info.cache = CACHE;

  const names = ["sphere_fog_float", "box_fog_fp8", "torus_fog_fpn"];
  const files = await Promise.all(names.map((n) => fetch(`/fixtures/primitives/${n}.nvdb`)));
  const missing = names.filter((_, k) => !files[k]!.ok).map((n) => `${n}.nvdb`);
  if (missing.length > 0) return { ...result, done: true, missing };
  const [sphere, box, torus] = await Promise.all(files.map(async (f) => NvdbFile.fromArrayBuffer(await f.arrayBuffer()).gridImage(0)));

  device.pushErrorScope("validation");
  const pool = await VDBGridPool.create(device, { label: "p1 track" });
  const grids: Grid[] = [];
  const add = (name: string, image: Uint32Array, majorant: VDBBrickMajorant | null, transform: number[] | null, built = false): Grid => {
    const id = pool.add(image, { label: name, ...(majorant && !built ? { majorant } : {}), ...(transform ? { transform } : {}) });
    if (built) pool.buildMajorant(id, { outside: "zero" });
    const g: Grid = { id, name, image, majorant, worldToIndex: new Float64Array(12), indexToWorld: new Float64Array(12), valueMax: 0, transformed: transform !== null };
    grids.push(g);
    return g;
  };
  add("sphere_fog_float", sphere!, vdbBrickMajorant(sphere!, { minima: true, outside: "zero" }), null);
  // Bricks built on the GPU (pool.buildMajorant): the twin walks the CPU builder's, which are bit-equal on SwiftShader.
  add("box_fog_fp8 (GPU bricks)", box!, vdbBrickMajorant(box!, { outside: "zero" }), null, true);
  add("torus_fog_fpn (instance)", torus!, vdbBrickMajorant(torus!, { minima: true, outside: "zero" }), trs(0.75, 30, [1, 2, 2], [40, -25, 17]));
  const bare = add("sphere_fog_float (instance, no bricks)", sphere!, null, trs(1.5, -70, [0, 1, 0.3], [-120, 8, 64]));
  pool.setValueMax(bare.id, vdbValueRange(sphere!, { outside: "zero" }).max);
  const dead = pool.add(sphere!, { label: "dead" });
  pool.flush();
  pool.remove(dead);
  pool.flush();
  await pool.settled();
  for (const g of grids) {
    const info = pool.info(g.id);
    g.worldToIndex = info.worldToIndex;
    g.indexToWorld = info.indexToWorld;
    g.valueMax = info.valueMax;
  }
  result.info.pool = { version: pool.version, byteLength: pool.byteLength, grids: grids.map((g) => `${g.id} ${g.name}`), dead };

  const layout0 = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
    ],
  });
  const layout1 = device.createBindGroupLayout({ entries: vdbModuleEntries({ slot: SLOT, visibility: GPUShaderStage.COMPUTE }) });
  const gpu: Gpu = {
    device,
    layout0,
    pipelineLayout: device.createPipelineLayout({ bindGroupLayouts: [layout0, layout1] }),
    poolGroup: device.createBindGroup({ layout: layout1, entries: [pool.bindGroupEntry(SLOT)] }),
  };

  // The queries, shared by the modules (a module without the global init skips those).
  const queries: Query[] = [];
  let seed = 1000;
  for (const g of grids) {
    const R = indexRays(g.image, 40, 300 + g.id);
    // Optical depth of a few through the grid: the primitives hold values up to 1 over ~100 voxels.
    const s0 = 0.04;
    const wscale = Math.cbrt(Math.abs(g.worldToIndex[0]! * (g.worldToIndex[5]! * g.worldToIndex[10]! - g.worldToIndex[6]! * g.worldToIndex[9]!) - g.worldToIndex[1]! * (g.worldToIndex[4]! * g.worldToIndex[10]! - g.worldToIndex[6]! * g.worldToIndex[8]!) + g.worldToIndex[2]! * (g.worldToIndex[4]! * g.worldToIndex[9]! - g.worldToIndex[5]! * g.worldToIndex[8]!)));
    const inits: Init[] = g.transformed ? ["world", "index"] : ["index", "global"];
    for (const init of inits) {
      const rays = init === "world" ? R.map((ray) => toWorld(ray, g.indexToWorld)) : R;
      // sigma is per unit of t: a world ray's t is shorter by the transform's scale
      const s = init === "world" ? s0 * wscale : s0;
      rays.forEach((ray, k) => {
        const q = (tracker: Query["tracker"], sigma: VDBVec3, cutoff: number, maxLookups: number, tag: string) =>
          queries.push({ grid: g, id: g.id, ray, init, tracker, sigma, cutoff, seed: seed++, maxLookups, tag });
        q("walk", [0, 0, 0], 0, 0, "walk");
        q("delta", [s, 0, 0], 0, 1 << 20, "delta");
        q("ratio", [s, s, s], 0, 1 << 20, "ratio");
        q("ratio", [s, s * 0.5, s * 0.2], 0.25, 1 << 20, "ratio-spectral");
        if (k % 4 === 0) {
          q("delta", [s * 4, 0, 0], 0, 3, "delta-capped");
          q("ratio", [s * 4, s * 2, s], 0, 3, "ratio-capped");
        }
      });
    }
  }
  // A dead grid id: no walk, no collision, transmittance 1, no draws.
  for (const ray of indexRays(sphere!, 4, 99)) {
    for (const tracker of ["walk", "delta", "ratio"] as const) queries.push({ grid: null, id: dead, ray, init: "index", tracker, sigma: [0.04, 0.04, 0.04], cutoff: 0, seed: seed++, maxLookups: 1 << 20, tag: `${tracker}-dead` });
  }

  for (const spec of MODULES) {
    vdbCheckModule(pool, spec.options);
    const code = kernel(spec);
    const compileErrors: string[] = [];
    const sm = device.createShaderModule({ code, label: spec.id });
    for (const m of (await sm.getCompilationInfo()).messages) if (m.type === "error") compileErrors.push(`${m.lineNum}:${m.linePos} ${m.message}`);
    result.modules.push({ id: spec.id, bytes: code.length, compileErrors });
    if (compileErrors.length > 0) {
      log(`${spec.id}: ${compileErrors.length} compile errors: ${compileErrors[0]}`, "fail");
      continue;
    }
    const o = spec.options;
    const mode = o.majorant ?? "brick";
    const outside = o.outside ?? "background";
    const hasGlobal = [...(o.helpers ?? [])].includes("majorantGlobal");
    const mine = queries.filter((q) => hasGlobal || q.init !== "global");
    const pack = (list: Query[]): Float32Array => {
      const inp = new Float32Array(list.length * QUERY_FLOATS);
      list.forEach((q, k) => inp.set([...q.ray.o, q.id, ...q.ray.d, 1e30, ...q.sigma, q.cutoff, INIT[q.init], q.seed, q.maxLookups, q.tracker === "ratio" ? 1 : 0], k * QUERY_FLOATS));
      return inp;
    };
    /** The twin's walk options for a query: the module's, the grid's record, and how the kernel started the walk. */
    const walkOptions = (q: Query): VDBMajorantWalkOptions => ({
      mode: q.init === "global" ? "global" : mode,
      outside,
      tMax: 1e30,
      valueMax: q.grid!.valueMax,
      ...(q.init === "world" ? { worldToIndex: q.grid!.worldToIndex } : {}),
    });

    const walks = mine.filter((q) => q.tracker === "walk");
    {
      const out = await dispatch(gpu, await device.createComputePipelineAsync({ layout: gpu.pipelineLayout, compute: { module: sm, entryPoint: "walkMain" } }), pack(walks), walks.length * WALK_OUT, walks.length);
      walks.forEach((q, k) => {
        const base = k * WALK_OUT;
        const n = out[base]!;
        const segs: VDBMajorantSegment[] = [];
        for (let s = 0; s < Math.min(n, MAXSEG); s++) segs.push({ t0: out[base + 1 + s * 3]!, t1: out[base + 2 + s * 3]!, max: out[base + 3 + s * 3]!, min: 0, lookups: 0 });
        const cpu = q.grid ? vdbMajorantWalk(q.grid.image, q.grid.majorant, q.ray.o, q.ray.d, walkOptions(q)) : [];
        compareWalk(c, `walk-${q.init}`, segs, cpu, n > MAXSEG, `${spec.id} ${q.grid?.name ?? "dead"} ray ${q.ray.o}/${q.ray.d}`, q.init === "world" ? T_REL_WORLD : T_REL);
      });
    }

    const tracks = mine.filter((q) => q.tracker !== "walk");
    {
      const out = await dispatch(gpu, await device.createComputePipelineAsync({ layout: gpu.pipelineLayout, compute: { module: sm, entryPoint: "trackMain" } }), pack(tracks), tracks.length * TRACK_OUT, tracks.length);
      tracks.forEach((q, k) => {
        const b = k * TRACK_OUT;
        const g = { a: out[b]!, b: out[b + 1]!, c: out[b + 2]!, d: out[b + 3]!, steps: out[b + 4]!, lookups: out[b + 5]!, state: out[b + 6]! + out[b + 7]! * 65536 };
        const stream = pcg(q.seed);
        const label = `${spec.id} ${q.tag} ${q.init} ${q.grid?.name ?? "dead"} seed ${q.seed}`;
        const cat = `${q.tag}-${q.init}`;
        if (q.tracker === "delta") {
          const w = q.grid
            ? vdbDeltaTrack(q.grid.image, q.grid.majorant, q.ray.o, q.ray.d, { ...walkOptions(q), sigma: q.sigma[0], random: stream.random, maxLookups: q.maxLookups })
            : { t: 0, density: 0, hit: false, truncated: false, steps: 0, lookups: 0 };
          const same = (g.c === 1) === w.hit && (g.d === 1) === w.truncated && g.steps === w.steps && g.lookups === w.lookups && g.state === stream.state();
          c.add(cat, same, 0, () => `${label}: GPU hit ${g.c} trunc ${g.d} steps ${g.steps} lookups ${g.lookups} state ${g.state} vs ${JSON.stringify(w)} state ${stream.state()}`);
          if (!same) return;
          const dt = w.steps > 0 ? Math.abs(g.a - w.t) / Math.max(1, Math.abs(w.t)) : 0;
          const dv = Math.abs(g.b - w.density) / Math.max(1, Math.abs(w.density));
          const world = q.init === "world";
          c.add(`${cat}-values`, dt <= (world ? T_REL_WORLD : T_REL) && dv <= (world ? SAMPLE_TOL_WORLD : SAMPLE_TOL), Math.max(dt, dv), () => `${label}: t ${g.a} vs ${w.t}, density ${g.b} vs ${w.density}`);
        } else {
          const w = q.grid
            ? vdbRatioTrack(q.grid.image, q.grid.majorant, q.ray.o, q.ray.d, { ...walkOptions(q), sigma: q.sigma, cutoff: q.cutoff, random: stream.random, maxLookups: q.maxLookups })
            : { value: [1, 1, 1] as VDBVec3, truncated: false, steps: 0, lookups: 0 };
          // Where the density equals the bound, a collision leaves 1 - v / m = 0 on one side and 1e-7 on the other: one
          // estimate stops at zero and the other walks on with nothing. Both are the same answer.
          const dead = Math.max(g.a, g.b, g.c, ...w.value) <= VALUE_TOL;
          const same = dead || ((g.d === 1) === w.truncated && g.steps === w.steps && g.lookups === w.lookups && g.state === stream.state());
          c.add(cat, same, 0, () => `${label}: GPU trunc ${g.d} steps ${g.steps} lookups ${g.lookups} state ${g.state} vs ${JSON.stringify(w)} state ${stream.state()}`);
          if (!same) return;
          const dv = Math.max(Math.abs(g.a - w.value[0]), Math.abs(g.b - w.value[1]), Math.abs(g.c - w.value[2]));
          c.add(`${cat}-values`, dv <= VALUE_TOL, dv, () => `${label}: ${[g.a, g.b, g.c]} vs ${w.value}`);
        }
      });
    }
    log(`${spec.id}: ${walks.length} walks, ${tracks.length} tracks`);
  }
  checkWgslPatch();

  const scope = await device.popErrorScope();
  const validationError = [scope?.message, ...uncaptured].filter(Boolean).join("; ");
  pool.dispose();
  device.destroy();
  return { ...result, done: true, ...(validationError ? { validationError } : {}), totalMs: performance.now() - t00 };
}

root.textContent = "";
run()
  .catch((e: unknown): P1Track => ({
    done: true,
    error: e instanceof Error ? `${e.name}: ${e.message}\n${e.stack ?? ""}` : String(e),
    modules: [],
    rows: {},
    failures: [],
    info: {},
    totalMs: 0,
  }))
  .then((r) => {
    window.__P1_TRACK__ = r;
    if (r.error) log(`error: ${r.error}`, "fail");
    else if (r.missing) log(`fixtures missing: ${r.missing.join(", ")} (pnpm fixtures:bake)`, "fail");
    else {
      log(`done in ${Math.round(r.totalMs)} ms on ${r.adapter ?? "?"}`);
      for (const [cat, s] of Object.entries(r.rows)) log(`${cat}: ${s.total - s.failed}/${s.total} (max delta ${s.maxDelta.toExponential(2)})`, s.failed === 0 ? "ok" : "fail");
      for (const f of r.failures) log(f, "fail");
    }
  });
