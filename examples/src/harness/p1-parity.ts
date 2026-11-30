/**
 * P1 GPU parity (pmndrs/pathtracer integration, our side): generated modules + one VDBGridPool against the CPU
 * twins in `tools`. Results go to `window.__P1_PARITY__` for `e2e/p1-parity.spec.ts`.
 *
 * - P1.1 point-sample contract: `vdbSample` (`outside: 'zero'`) on a `vdbBuildFromDense` image of the
 *   pathtracer's `vdb-smoke` dense grid (rebuilt from fixtures/vdb-samples/smoke.vdb) at the 10k points of
 *   `packages/vdb/test/p1/contract.test.ts`, vs the CPU twin and vs its dense trilinear; vendored and lean readers.
 * - P1.3 / P1.4 majorant walks (`brick` with minima, `global`, `nodeMax`, `brick` on the lean reader, `brick` with
 *   `outside: 'background'`) vs `majorantWalk` (tools internal): the segment boundaries agree to
 *   |Δt| ≤ 1e-5 · max(1, |t|) and the bounds (and minima) are equal, compared as step functions so a near-tie
 *   at a cell corner (a sliver one side has and the other not) is not a failure; exact sequences are counted.
 * - EX1f-a the global bound: `vdbMajorantGlobal(g)` in every majorant module vs the record's `valueMax` as the pool
 *   reports it, on grids with the default bound, a bound set after the grid was resident
 *   (`pool.setValueMax(id, vdbValueRange(image, { outside: 'zero' }).max)`), one set and cleared again, and a dead id; the
 *   `global` walk rows use that bound too.
 * - P1.5 lean reader: `vdbReadValue` / `vdbIsActive` / `vdbSample` on Float, Fp8, FpN and Half grids (multi-type
 *   and single-type modules, both `outside` modes) vs `vdbReadValueF32Cpu`, `isActive`, `vdbSampleTrilinearCpu`.
 * - P1.16 lean accessor caches (`cache: 'lower'`, `'lowerLeaf'`), `vdbAccessorInitUnchecked`, the lean `vdbSampleFast`
 *   and `keep`: every lean row again per cache, runs of 8 reads through one accessor (leaf and lower-node cache hits,
 *   misses and returns) and samples against the load-counting twin `LeanReadCounter`, bit for bit on SwiftShader;
 *   the unchecked accessor and `vdbSampleFast` against the checked accessor's `vdbSample` on the same device, bit for bit.
 * - P1.6 several grids at one binding: three grids (Float, Fp8, FpN), two with instance transforms, sampled in
 *   world space by one kernel (`vdbWorldToIndex(g, p)` + `vdbSample`, grid id per query) vs their per-grid twins.
 */
import { VDBGridPool, vdbModuleEntries, vdbModuleWgsl } from "@pmndrs/vdb";
import type { VDBGridTypeName, VDBSlotModuleOptions } from "@pmndrs/vdb";
import {
  LeanReadCounter,
  NvdbFile,
  indexBBox,
  isActive,
  majorantWalk,
  parseVdb,
  vdbBrickMajorant,
  vdbBuildFromDense,
  vdbQuantize,
  vdbReadValueF32Cpu,
  vdbSampleTrilinearCpu,
  vdbValueRange,
} from "../../../packages/vdb/src/tools/internal.js";
import type { MajorantSegment, VDBBrickMajorant, VDBBrickMajorantOptions, Vec3 } from "../../../packages/vdb/src/tools/internal.js";
import { encodeMajorantRange, VDB_MAJORANT_HEADER_BYTES } from "../../../packages/vdb/src/core/internal.js";
import { majorantBuildWgsl } from "../../../packages/vdb/src/core/compute/majorant-build.js";
import { contractPoints, denseTrilinear, rng, smokeDense, toXMajor } from "./p1-smoke.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";

const SLOT = { group: 1, firstBinding: 0 } as const;
const MAXSEG = 128;
const WALK_OUT = 1 + MAXSEG * 4;
/** Ray parameter agreement (the P1.3 acceptance): |Δt| ≤ T_REL · max(1, |t|). */
const T_REL = 1e-5;
/** Read values: f32 decode of the same op order; 1 ulp for GPUs that fuse the Fp multiply-add. */
const VALUE_ULP = 1;
/** Trilinear: f32 lerps on the GPU vs f64 lerps of the same taps on the CPU; absolute, scaled by max(1, |ref|). */
const SAMPLE_TOL = 2e-6;
/** P1.1: the pathtracer's dense trilinear (f64 weighted sum) vs the GPU (f32 lerps); the acceptance's 1e-6. */
const CONTRACT_TOL = 1e-6;

/**
 * Fail-before mutations (`?mutate=wgsl-*`, ./wgsl-patch.ts): each patches the generated WGSL so one P1 entry computes
 * something else; e2e/p1-parity.spec.ts runs each and expects its rows to fail.
 */
const WGSL_PATCHES: VDBWgslPatches = {
  // P1.3 brick DDA: step the wrong axis on a y/x tie-break.
  "wgsl-brick-axis": ["if tn.y < tn[k] {", "if tn.y > tn[k] {"],
  // P1.3 minima: read the upper bounds as the lower ones.
  "wgsl-brick-minima": ["(*it).lo = bitcast<f32>(vdb_load((*it).mn + w));", "(*it).lo = bitcast<f32>(vdb_load((*it).base + w));"],
  // P1.3 global / P1.4: the support box one voxel short on the min side.
  "wgsl-support-pad": ["vec3f(vdbIndexMin(g)) - vec3f(1.0)", "vec3f(vdbIndexMin(g)) - vec3f(0.0)"],
  // P1.4: the cell's own node max instead of its 2x2x2 support.
  "wgsl-nodemax-support": ["for (var k = 1u; k < 8u; k++) {", "for (var k = 1u; k < 1u; k++) {"],
  // EX1f-a: vdbMajorantGlobal returns the background (record word 31) instead of the record's valueMax (35), in the
  // outside 'zero' modules. Only a grid whose bound is not its background sees it: the ones set with setValueMax.
  "wgsl-global-bound": ["return max(bitcast<f32>(vdb_rec(g, VDB_REC_VALUE_MAX)), 0.0);", "return max(bitcast<f32>(vdb_rec(g, VDB_REC_VALUE_MAX - 4u)), 0.0);"],
  // P1.5: x and y swapped in the leaf voxel index of vdbReadValue, and of the active-mask bit vdbIsActive reads.
  "wgsl-lean-leaf-index": ["((ijk.x & 7) << 6u) | ((ijk.y & 7) << 3u)", "((ijk.y & 7) << 6u) | ((ijk.x & 7) << 3u)"],
  "wgsl-lean-active-index": ["((u.x & 7u) << 6u) | ((u.y & 7u) << 3u)", "((u.y & 7u) << 6u) | ((u.x & 7u) << 3u)"],
  // P1.5: the root key's x field one bit off (negative coordinates miss their root tile).
  "wgsl-lean-root-key": ["((u.x >> 12u) << 10u)", "((u.x >> 12u) << 11u)"],
  // P1.16: the lower node's child index one bit off (every reader text has it; the lower-cache modes in vdb_ln_down).
  "wgsl-lean-lower-index": ["(((u.x & 127u) >> 3u) << 8u)", "(((u.x & 127u) >> 3u) << 9u)"],
  // P1.16: vdb_ln_lower returns the next upper-table entry's child.
  "wgsl-lean-lower-child": ["return vec4u(p + vdb_ln_w(b, e), 1u, 0u, 0u);", "return vec4u(p + vdb_ln_w(b, e + 8u), 1u, 0u, 0u);"],
  // P1.16: the lower-node cache keyed too coarsely (a read in the next lower node takes the cached one): 'lower', then 'lowerLeaf'.
  "wgsl-lean-lower-key": ["any((ijk & vec3i(-128)) != (*acc).lk)", "any((ijk & vec3i(-256)) != (*acc).lk)"],
  "wgsl-lean-lowerleaf-key": ["any((ijk & vec3i(-128)) != (*acc).qk)", "any((ijk & vec3i(-256)) != (*acc).qk)"],
  // P1.5 / P1.16: the leaf cache keyed too coarsely ('leaf' and 'lowerLeaf').
  "wgsl-lean-leaf-key": ["any((ijk & vec3i(-8)) != (*acc).lk)", "any((ijk & vec3i(-16)) != (*acc).lk)"],
  // P1.16 vdbAccessorInitUnchecked: the bbox max read from the min words; the type read from the flags word.
  "wgsl-lean-unchecked-bbox": ["a.hi = bitcast<vec3i>(vec3u(vdb_rec(g, VDB_REC_INDEX_BBOX_MAX), ", "a.hi = bitcast<vec3i>(vec3u(vdb_rec(g, VDB_REC_INDEX_BBOX_MIN), "],
  "wgsl-lean-unchecked-type": ["a.gridType = vdb_rec(g, VDB_REC_GRID_TYPE);", "a.gridType = vdb_rec(g, VDB_REC_GRID_TYPE + 1u);"],
  // P1.16 the lean vdbSampleFast: another point.
  "wgsl-lean-fast": ["return vdbSample(acc, xyz);", "return vdbSample(acc, xyz + vec3f(0.5));"],
  // P1.1: outside 'zero' starts one voxel late (the trilinear support's min-side shell reads 0).
  "wgsl-contract-zero": ["any(b < (*acc).lo - vec3i(1))", "any(b < (*acc).lo)"],
  // P1.6: every grid read through grid 0's world-to-index affine.
  "wgsl-multi-grid": ["vdb_affine(g, VDB_REC_WORLD_TO_INDEX", "vdb_affine(0u, VDB_REC_WORLD_TO_INDEX"],
  // P1.15 GPU brick builder: each cell one tap short per axis (its +side shell unread).
  "wgsl-build-taps": ["let side = prm.side;", "let side = prm.side - 1u;"],
  // P1.15: the upper bounds stored as the lower ones.
  "wgsl-build-minima": ["vdbMbZero(bitcast<u32>(min(l, h)))", "vdbMbZero(bitcast<u32>(h))"],
  // P1.15: outside 'zero' ignored (taps outside the bbox read the tree).
  "wgsl-build-zero": ["if !zero || all((p >= prm.lo) & (p <= prm.hi)) {", "if true {"],
  // P1.15 align 'pathtracer': its minimum-0 rule one voxel late at the high faces.
  "wgsl-build-pt-rule": ["any(t0 + vec3i(i32(prm.brick)) >= prm.res - vec3i(1))", "any(t0 + vec3i(i32(prm.brick)) >= prm.res)"],
};
const MUTATE = new URLSearchParams(location.search).get("mutate") ?? "";

const FIXTURES = ["box_fog", "sphere_fog", "torus_fog"].flatMap((p) => ["float", "fp8", "fpn"].map((t) => `${p}_${t}`));

interface Row {
  total: number;
  failed: number;
  maxDelta: number;
}
interface P1Parity {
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
    __P1_PARITY__?: P1Parity;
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
const ulp = (v: number) => {
  const a = Math.abs(fr(v));
  if (a === 0) return 2 ** -149;
  return 2 ** (Math.floor(Math.log2(a)) - 23);
};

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
// Modules and the kernel around them.

interface ModuleSpec {
  id: string;
  options: VDBSlotModuleOptions;
  walk: boolean;
}

const ALL: VDBGridTypeName[] = ["float", "fp8", "fpn"];
const P116_HELPERS = ["fastTrilinear", "accessorUnchecked"] as const;
const MODULES: ModuleSpec[] = [
  { id: "vendored/sample/zero", options: { slot: SLOT, types: ALL, profile: "sample", outside: "zero" }, walk: false },
  { id: "lean/sample/zero", options: { slot: SLOT, types: ALL, profile: "sample", outside: "zero", reader: "lean" }, walk: false },
  { id: "lean/sample/fpn+half", options: { slot: SLOT, types: ["fpn", "half"], profile: "sample", reader: "lean" }, walk: false },
  { id: "lean/sample/float", options: { slot: SLOT, types: ["float"], profile: "sample", reader: "lean" }, walk: false },
  { id: "majorant/brick+minima/zero", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "brick", minima: true, outside: "zero" }, walk: true },
  { id: "majorant/global/zero", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "global", outside: "zero" }, walk: true },
  { id: "majorant/nodeMax/zero", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "nodeMax", outside: "zero" }, walk: true },
  {
    id: "majorant/brick+minima/zero/lean",
    options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "brick", minima: true, outside: "zero", reader: "lean" },
    walk: true,
  },
  { id: "majorant/brick/background", options: { slot: SLOT, types: ALL, profile: "majorant", majorant: "brick" }, walk: true },
  // P1.16: the lean accessor's lower-node caches, the unchecked init, vdbSampleFast, and a module cut with keep.
  ...(["lower", "lowerLeaf"] as const).flatMap((cache): ModuleSpec[] => [
    { id: `lean/sample/zero/${cache}`, options: { slot: SLOT, types: ALL, profile: "sample", outside: "zero", reader: "lean", cache, helpers: P116_HELPERS }, walk: false },
    { id: `lean/sample/fpn+half/${cache}`, options: { slot: SLOT, types: ["fpn", "half"], profile: "sample", reader: "lean", cache, helpers: P116_HELPERS }, walk: false },
    { id: `lean/sample/float/${cache}`, options: { slot: SLOT, types: ["float"], profile: "sample", reader: "lean", cache, helpers: P116_HELPERS }, walk: false },
  ]),
  {
    id: "majorant/brick+minima/zero/lean/lowerLeaf+keep",
    options: {
      slot: SLOT,
      types: ["float"],
      profile: "majorant",
      majorant: "brick",
      minima: true,
      outside: "zero",
      reader: "lean",
      cache: "lowerLeaf",
      helpers: ["accessorUnchecked"],
      keep: ["vdbAccessorInitUnchecked", "vdbSample", "vdbMajorantInit", "vdbMajorantNext", "vdbMajorantMinimum"],
    },
    walk: true,
  },
];

/** Offsets of the 8 reads one accessor makes in `seqMain`: within a leaf, across leaves, across lower nodes (128) and back. */
const SEQ: Vec3[] = [[0, 0, 0], [1, 0, 0], [0, 9, 0], [0, 9, 1], [0, 0, 130], [0, 0, 131], [-140, 3, 0], [1, 0, 0]];

function kernel(spec: ModuleSpec): string {
  const minima = spec.options.minima === true;
  const kept = spec.options.keep !== undefined;
  const helpers = new Set(spec.options.helpers ?? []);
  const unchecked = helpers.has("accessorUnchecked");
  const init = unchecked ? "vdbAccessorInitUnchecked" : "vdbAccessorInit";
  // P1.16: 8 reads through one accessor; and one point through the checked accessor, the unchecked one and vdbSampleFast.
  const p116 = `
@compute @workgroup_size(64)
fn seqMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    var a = ${init}(u32(q.w));
    let ijk = vec3i(q.xyz);
    var off = array<vec3i, 8>(${SEQ.map((o) => `vec3i(${o.join(", ")})`).join(", ")});
    for (var k = 0u; k < 8u; k++) {
        outv[8u * i + k] = vdbReadValue(&a, ijk + off[k]);
    }
}
${
  unchecked && helpers.has("fastTrilinear")
    ? `
@compute @workgroup_size(64)
fn fastMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    var a = vdbAccessorInit(u32(q.w));
    var u = vdbAccessorInitUnchecked(u32(q.w));
    var w = vdbAccessorInitUnchecked(u32(q.w));
    outv[3u * i] = vdbSample(&a, q.xyz);
    outv[3u * i + 1u] = vdbSample(&u, q.xyz);
    outv[3u * i + 2u] = vdbSampleFast(&w, q.xyz);
}`
    : ""
}`;
  if (kept) {
    return `${vdbModuleWgsl(spec.options)}
@group(0) @binding(0) var<storage, read_write> outv: array<f32>;
@group(0) @binding(1) var<storage, read> inq: array<vec4f>;

@compute @workgroup_size(64)
fn sampleMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    var a = ${init}(u32(q.w));
    outv[i] = vdbSample(&a, q.xyz);
}

@compute @workgroup_size(16)
fn walkMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if 2u * i + 1u >= arrayLength(&inq) {
        return;
    }
    let r0 = inq[2u * i];
    let r1 = inq[2u * i + 1u];
    var it = vdbMajorantInit(u32(r0.w), r0.xyz, r1.xyz, 0.0, r1.w);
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
        let q = base + 1u + n * 4u;
        outv[q] = s.x;
        outv[q + 1u] = s.y;
        outv[q + 2u] = s.z;
        outv[q + 3u] = vdbMajorantMinimum(&it);
        n = n + 1u;
    }
    outv[base] = f32(n);
}
`;
  }
  const walk = spec.walk
    ? `
@compute @workgroup_size(16)
fn walkMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if 2u * i + 1u >= arrayLength(&inq) {
        return;
    }
    let r0 = inq[2u * i];
    let r1 = inq[2u * i + 1u];
    var it = vdbMajorantInit(u32(r0.w), r0.xyz, r1.xyz, 0.0, r1.w);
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
        let q = base + 1u + n * 4u;
        outv[q] = s.x;
        outv[q + 1u] = s.y;
        outv[q + 2u] = s.z;
        outv[q + 3u] = ${minima ? "vdbMajorantMinimum(&it)" : "0.0"};
        n = n + 1u;
    }
    outv[base] = f32(n);
}

@compute @workgroup_size(16)
fn globalMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    outv[i] = vdbMajorantGlobal(u32(inq[i].w));
}`
    : "";
  return `${vdbModuleWgsl(spec.options)}
@group(0) @binding(0) var<storage, read_write> outv: array<f32>;
@group(0) @binding(1) var<storage, read> inq: array<vec4f>;

@compute @workgroup_size(64)
fn readMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    var a = vdbAccessorInit(u32(q.w));
    let ijk = vec3i(q.xyz);
    outv[2u * i] = vdbReadValue(&a, ijk);
    outv[2u * i + 1u] = select(0.0, 1.0, vdbIsActive(&a, ijk));
}

@compute @workgroup_size(64)
fn sampleMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    var a = vdbAccessorInit(u32(q.w));
    outv[i] = vdbSample(&a, q.xyz);
}

@compute @workgroup_size(64)
fn worldMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    let g = u32(q.w);
    let p = vdbWorldToIndex(g, q.xyz);
    var a = vdbAccessorInit(g);
    outv[4u * i] = p.x;
    outv[4u * i + 1u] = p.y;
    outv[4u * i + 2u] = p.z;
    outv[4u * i + 3u] = vdbSample(&a, p);
}

// P1.18 (issue #74), a host megakernel's accessor: declared zero-valued with a flag, passed by pointer through two
// functions, filled at the first lookup and kept across two loops (the first one left early). Before the first lookup
// it is the null accessor: every read is 0 / false.
fn p1DeferRead(a: ptr<function, VdbAccessor>, on: ptr<function, bool>, g: u32, ijk: vec3i) -> f32 {
    if !(*on) {
        *a = vdbAccessorInit(g);
        *on = true;
    }
    return vdbReadValue(a, ijk);
}
fn p1DeferOuter(a: ptr<function, VdbAccessor>, on: ptr<function, bool>, g: u32, ijk: vec3i) -> f32 {
    return p1DeferRead(a, on, g, ijk);
}
@compute @workgroup_size(64)
fn deferMain(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&inq) {
        return;
    }
    let q = inq[i];
    let g = u32(q.w);
    let ijk = vec3i(q.xyz);
    var a: VdbAccessor;
    var on = false;
    outv[12u * i + 8u] = vdbReadValue(&a, ijk);
    outv[12u * i + 9u] = vdbSample(&a, q.xyz);
    outv[12u * i + 10u] = select(0.0, 1.0, vdbIsActive(&a, ijk));
    outv[12u * i + 11u] = select(0.0, 1.0, a.ok);
    var off = array<vec3i, 8>(${SEQ.map((o) => `vec3i(${o.join(", ")})`).join(", ")});
    var k = 0u;
    for (; k < 8u; k++) {
        if k == 3u + (i & 3u) {
            break;
        }
        outv[12u * i + k] = p1DeferOuter(&a, &on, g, ijk + off[k]);
    }
    for (; k < 8u; k++) {
        outv[12u * i + k] = p1DeferOuter(&a, &on, g, ijk + off[k]);
    }
}
${spec.options.reader === "lean" ? p116 : ""}${walk}`;
}

interface Gpu {
  device: GPUDevice;
  layout0: GPUBindGroupLayout;
  pipelineLayout: GPUPipelineLayout;
  poolGroup: GPUBindGroup;
}

async function dispatch(gpu: Gpu, pipeline: GPUComputePipeline, input: Float32Array, outFloats: number, invocations: number, workgroup: number): Promise<Float32Array> {
  const { device } = gpu;
  const inBuf = device.createBuffer({ size: Math.max(16, input.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input.buffer as ArrayBuffer, input.byteOffset, input.byteLength);
  const outBuf = device.createBuffer({ size: Math.max(16, outFloats * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: Math.max(16, outFloats * 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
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
  pass.dispatchWorkgroups(Math.ceil(invocations / workgroup));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, Math.max(16, outFloats * 4));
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
  type: VDBGridTypeName;
  majorant: VDBBrickMajorant | null;
  /** Instance transform (column-major object-to-world), if any. */
  transform: number[] | null;
}

/** Column-major 4x4: uniform scale `s`, rotation `deg` about `axis`, translation `t`. */
function trs(s: number, deg: number, axis: Vec3, t: Vec3): number[] {
  const len = Math.hypot(...axis);
  const [x, y, z] = axis.map((v) => v / len) as Vec3;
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
  o: Vec3;
  d: Vec3;
}

/** Index-space rays through the support box (from outside, some from inside, some axis-parallel), f32 values. */
function rays(image: Uint32Array, count: number, seed: number): Ray[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const ext = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) + 4;
  const out: Ray[] = [];
  for (let s = 0; s < count; s++) {
    const target = [0, 1, 2].map((a) => min[a]! - 1.5 + r() * (max[a]! - min[a]! + 3)) as Vec3;
    let d: Vec3 = [r() - 0.5, r() - 0.5, r() - 0.5];
    if (s % 10 === 7) d[Math.floor(r() * 3)] = 0;
    if (s % 16 === 3) d = [0, 0, 0].map((_, a) => (a === s % 3 ? (r() < 0.5 ? -1 : 1) : 0)) as Vec3;
    const len = Math.hypot(...d) || 1;
    d = d.map((v) => (v / len) * (0.5 + r())) as Vec3;
    const back = s % 5 === 0 ? 0 : ext / Math.hypot(...d);
    out.push({ o: target.map((v, a) => fr(v - d[a]! * back)) as Vec3, d: d.map(fr) as Vec3 });
  }
  return out;
}

/** Step-function comparison of two walks (see the header). */
function compareWalk(c: Collector, cat: string, gpu: MajorantSegment[], cpu: MajorantSegment[], minima: boolean, overflow: boolean, label: string, counters: { exact: number; rays: number; segs: number; maxRel: number }): void {
  counters.rays++;
  counters.segs += cpu.length;
  if (overflow) {
    c.add(cat, false, Infinity, () => `${label}: more than ${MAXSEG} segments`);
    return;
  }
  const tol = (t: number) => T_REL * Math.max(1, Math.abs(t));
  if (gpu.length === 0 || cpu.length === 0) {
    const ok = gpu.length === cpu.length || (gpu.length === 0 && cpu.every((s) => s.t1 - s.t0 <= tol(s.t1))) || (cpu.length === 0 && gpu.every((s) => s.t1 - s.t0 <= tol(s.t1)));
    c.add(cat, ok, 0, () => `${label}: ${gpu.length} GPU vs ${cpu.length} CPU segments`);
    if (ok && gpu.length === cpu.length) counters.exact++;
    return;
  }
  const bounds = (s: MajorantSegment[]) => [s[0]!.t0, ...s.map((x) => x.t1)];
  const bg = bounds(gpu);
  const bc = bounds(cpu);
  let worst = 0;
  const nearest = (t: number, list: number[]) => list.reduce((m, u) => Math.min(m, Math.abs(u - t)), Infinity);
  for (const t of bg) worst = Math.max(worst, nearest(t, bc) / Math.max(1, Math.abs(t)));
  for (const t of bc) worst = Math.max(worst, nearest(t, bg) / Math.max(1, Math.abs(t)));
  counters.maxRel = Math.max(counters.maxRel, worst);
  let ok = worst <= T_REL;
  let detail = `${label}: boundary off by ${worst.toExponential(2)} (relative)`;
  const at = (s: MajorantSegment[], t: number) => s.find((x) => t >= x.t0 && t < x.t1);
  for (const t of [...gpu, ...cpu].filter((s) => s.t1 - s.t0 > 2 * tol(s.t1)).map((s) => (s.t0 + s.t1) / 2)) {
    if (nearest(t, bc) <= tol(t) || nearest(t, bg) <= tol(t)) continue;
    const a = at(gpu, t);
    const b = at(cpu, t);
    if (!a || !b || a.max !== b.max || (minima && a.min !== b.min)) {
      ok = false;
      detail = `${label}: at t=${t}: GPU ${a ? `${a.max}/${a.min}` : "none"} vs CPU ${b ? `${b.max}/${b.min}` : "none"}`;
      break;
    }
  }
  c.add(cat, ok, worst, () => detail);
  if (ok && gpu.length === cpu.length && gpu.every((s, i) => s.max === cpu[i]!.max && Math.abs(s.t0 - cpu[i]!.t0) <= tol(s.t0))) counters.exact++;
}

// ---------------------------------------------------------------------------
// P1.15: the GPU brick-majorant builder.

interface BuildGrid {
  name: string;
  image: Uint32Array;
}

/** Fp4 / Fp8 / Fp16 / FpN fixtures: the GPU may fuse the decode's multiply-add (V214). */
const isFpGrid = (name: string): boolean => /_fp(4|8|16|n)$/.test(name);
/** Words of the range header (origin, flags, magic): never a float bound. */
const HEADER_WORDS = VDB_MAJORANT_HEADER_BYTES / 4;
/** Words of each build row within 1 ulp but not bit-equal (P1.15a: Fp grids on a GPU that fuses the decode). */
const ulpWords: Record<string, number> = {};

/**
 * Compares a pool's majorant range with `encodeMajorantRange(vdbBrickMajorant(image, options))`, one row entry per word:
 * bit-equal, except that a bound word may be `boundUlp` ulps off (same sign; the header stays exact). P1.15a: 0 on
 * SwiftShader, 1 for Fp grids on hardware, where the GPU fuses the Fp decode's multiply-add and the bound lands one ulp
 * from the CPU's (the sampler on that GPU reads the same values, so the bound still covers what it samples).
 */
function compareRange(c: Collector, row: string, label: string, words: Uint32Array, offset: number, image: Uint32Array, options: VDBBrickMajorantOptions, boundUlp = 0): void {
  const m = vdbBrickMajorant(image, options);
  const want = new Uint32Array(encodeMajorantRange({ origin: m.origin!, dims: m.dims, data: m.data, minima: m.minima }).buffer);
  const got = words.subarray(offset / 4, offset / 4 + want.length);
  let first = -1;
  for (let k = 0; k < want.length; k++) {
    const g = got[k]!;
    const w = want[k]!;
    // Same sign: adjacent f32 bit patterns are one ulp apart.
    const ulps = g === w ? 0 : k >= HEADER_WORDS && g >>> 31 === w >>> 31 ? Math.abs(g - w) : Infinity;
    const ok = ulps <= boundUlp;
    if (ok && ulps > 0) ulpWords[row] = (ulpWords[row] ?? 0) + 1;
    if (!ok && first < 0) first = k;
    c.add(row, ok, ulps === Infinity ? 1e9 : ulps, () => `${label} word ${k} of ${want.length}: ${g} vs ${w}`);
  }
  if (first >= 0) log(`${row} ${label}: first mismatch at word ${first}`, "fail");
}

/** Runs `stage`, one `update` and a copy of the whole pool buffer in one encoder; returns the buffer's words. */
async function updateAndRead(device: GPUDevice, pool: VDBGridPool): Promise<Uint32Array> {
  const enc = device.createCommandEncoder({ label: "p1 build" });
  pool.update(enc);
  const staging = device.createBuffer({ size: pool.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  enc.copyBufferToBuffer(pool.buffer, 0, staging, 0, pool.byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return words;
}

async function buildRows(device: GPUDevice, c: Collector, grids: BuildGrid[], pathtracer: (BuildGrid & { resolution: Vec3 })[], fpUlp: number): Promise<Record<string, unknown>> {
  const tol = (name: string): number => (isFpGrid(name) ? fpUlp : 0);
  const pool = await VDBGridPool.create(device, { initialBytes: 4096, maxGrids: 2, label: "p1 build" });
  const ids = grids.map((g) => pool.add(g.image, { label: g.name }));
  const ptIds = pathtracer.map((g) => pool.add(g.image, { label: `${g.name} (pathtracer)` }));
  const cases: { row: string; options: VDBBrickMajorantOptions }[] = [
    { row: "build-support+minima/zero", options: { minima: true, outside: "zero" } },
    { row: "build-support/background", options: {} },
    { row: "build-b4+minima/background", options: { brickLog2: 2, minima: true } },
    { row: "build-b16/zero", options: { brickLog2: 4, outside: "zero" } },
  ];
  let cells = 0;
  for (const { row, options } of cases) {
    ids.forEach((id) => pool.buildMajorant(id, options));
    const words = await updateAndRead(device, pool);
    grids.forEach((g, k) => {
      const info = pool.info(ids[k]!);
      cells += info.majorantDims!.reduce((a, b) => a * b, 1);
      compareRange(c, row, g.name, words, info.majorantOffset!, g.image, options, tol(g.name));
    });
  }
  pathtracer.forEach((g, k) => pool.buildMajorant(ptIds[k]!, { align: "pathtracer", resolution: g.resolution, minima: true }));
  {
    const words = await updateAndRead(device, pool);
    pathtracer.forEach((g, k) => compareRange(c, "build-pathtracer+minima", g.name, words, pool.info(ptIds[k]!).majorantOffset!, g.image, { align: "pathtracer", resolution: g.resolution, minima: true }, tol(g.name)));
  }
  // The build follows replace (a sequence): Float -> another Float -> Fp8 (a new pipeline), rebuilt by update alone.
  const options: VDBBrickMajorantOptions = { minima: true, outside: "zero" };
  const seq = [grids.find((g) => g.name === "sphere_fog_float")!, grids.find((g) => g.name === "torus_fog_float")!, grids.find((g) => g.name === "box_fog_fp8")!];
  const sid = pool.add(seq[0]!.image, { capacity: Math.max(...seq.map((g) => g.image.byteLength)), label: "sequence" });
  pool.buildMajorant(sid, options);
  for (let f = 0; f < seq.length; f++) {
    if (f > 0) pool.replace(sid, seq[f]!.image);
    const words = await updateAndRead(device, pool);
    compareRange(c, "build-replace", `frame ${f} (${seq[f]!.name})`, words, pool.info(sid).majorantOffset!, seq[f]!.image, options, tol(seq[f]!.name));
  }
  const out = { grids: grids.length + pathtracer.length, cells, poolBytes: pool.byteLength, poolVersion: pool.version, fpUlp, ulpWords: { ...ulpWords } };
  pool.dispose();
  return out;
}

async function run(): Promise<P1Parity> {
  const t00 = performance.now();
  const c = new Collector();
  const result: P1Parity = { done: false, modules: [], rows: c.rows, failures: c.failures, info: {}, totalMs: 0 };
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

  // Fixtures: the nine primitives and the smoke sample.
  const files = await Promise.all(FIXTURES.map((n) => fetch(`/fixtures/primitives/${n}.nvdb`)));
  const smokeRes = await fetch("/fixtures/vdb-samples/smoke.vdb");
  const missing = [...FIXTURES.filter((_, k) => !files[k]!.ok).map((n) => `${n}.nvdb`), ...(smokeRes.ok ? [] : ["vdb-samples/smoke.vdb"])];
  if (missing.length > 0) return { ...result, done: true, missing };
  const images = await Promise.all(files.map(async (f) => NvdbFile.fromArrayBuffer(await f.arrayBuffer()).gridImage(0)));
  const smoke = smokeDense(parseVdb(await smokeRes.arrayBuffer()));
  const smokeImage = vdbBuildFromDense(toXMajor(smoke.density, smoke.resolution), smoke.resolution);
  const sphereFloat = images[FIXTURES.indexOf("sphere_fog_float")]!;
  const halfImage = vdbQuantize(sphereFloat, "half");

  device.pushErrorScope("validation");
  const pool = await VDBGridPool.create(device, { initialBytes: 4096, maxGrids: 2, label: "p1 parity" });
  const grids: Grid[] = [];
  const add = (name: string, image: Uint32Array, type: VDBGridTypeName, majorant: VDBBrickMajorant | null, transform: number[] | null = null) => {
    const id = pool.add(image, { label: name, ...(majorant ? { majorant } : {}), ...(transform ? { transform } : {}) });
    grids.push({ id, name, image, type, majorant, transform });
    pool.flush();
    return id;
  };
  FIXTURES.forEach((name, k) => add(name, images[k]!, name.endsWith("float") ? "float" : name.endsWith("fp8") ? "fp8" : "fpn", vdbBrickMajorant(images[k]!, { minima: true, outside: "zero" })));
  const smokeId = add("vdb-smoke", smokeImage, "float", vdbBrickMajorant(smokeImage, { align: "pathtracer", resolution: smoke.resolution, minima: true }));
  const globalId = add("sphere_fog_float (no brick)", sphereFloat, "float", null);
  const halfId = add("sphere_fog_half", halfImage, "half", null);
  const dead = pool.add(sphereFloat, { label: "dead" });
  pool.flush();
  const t1 = trs(0.75, 30, [1, 2, 2], [40, -25, 17]);
  const t2 = trs(1.5, -70, [0, 1, 0.3], [-120, 8, 64]);
  const fp8Inst = add("sphere_fog_fp8 (instance)", images[FIXTURES.indexOf("sphere_fog_fp8")]!, "fp8", null, t1);
  const fpnInst = add("torus_fog_fpn (instance)", images[FIXTURES.indexOf("torus_fog_fpn")]!, "fpn", null, t2);
  pool.remove(dead);
  pool.flush();
  pool.flush();
  // EX1f-a: bounds set after the grids were resident (only their records are written again).
  pool.setValueMax(globalId, vdbValueRange(sphereFloat, { outside: "zero" }).max); // 1, where the default is the background 3
  pool.setValueMax(fpnInst, 7.25);
  pool.setValueMax(fp8Inst, 0.125);
  pool.flush();
  pool.setValueMax(fp8Inst, null); // back to the default
  pool.flush();
  result.info.valueMax = { global: pool.info(globalId).valueMax, default: pool.info(fp8Inst).valueMax, host: pool.info(fpnInst).valueMax };
  result.info.pool = { version: pool.version, gridCapacity: pool.gridCapacity, byteLength: pool.byteLength, grids: grids.length, smokeId, globalId, halfId, dead };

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

  // Query sets, shared by the modules.
  const contract = contractPoints(smoke.resolution);
  const readSets = new Map<number, Vec3[]>();
  const sampleSets = new Map<number, Vec3[]>();
  for (const g of grids) {
    const { min, max } = indexBBox(g.image);
    const r = rng(500 + g.id);
    const reads: Vec3[] = [];
    for (let k = 0; k < 400; k++) reads.push([0, 1, 2].map((a) => Math.floor(min[a]! - 4 + r() * (max[a]! - min[a]! + 9))) as Vec3);
    reads.push([9000, -9000, 9000], [-5000, 100, 7], [0, 0, 0]); // the background and root tiles
    readSets.set(g.id, reads);
    sampleSets.set(g.id, Array.from({ length: 300 }, () => [0, 1, 2].map((a) => fr(min[a]! - 2 + r() * (max[a]! - min[a]! + 4))) as Vec3));
  }
  const walkRays = new Map<number, Ray[]>(grids.map((g) => [g.id, rays(g.image, 48, 900 + g.id)]));
  walkRays.set(dead, rays(sphereFloat, 4, 77));
  const counters: Record<string, { exact: number; rays: number; segs: number; maxRel: number }> = {};

  for (const spec of MODULES) {
    const code = kernel(spec);
    const compileErrors: string[] = [];
    const sm = device.createShaderModule({ code, label: spec.id });
    for (const m of (await sm.getCompilationInfo()).messages) if (m.type === "error") compileErrors.push(`${m.lineNum}:${m.linePos} ${m.message}`);
    result.modules.push({ id: spec.id, bytes: code.length, compileErrors });
    if (compileErrors.length > 0) {
      log(`${spec.id}: ${compileErrors.length} compile errors: ${compileErrors[0]}`, "fail");
      continue;
    }
    const pipe = (entryPoint: string) => device.createComputePipelineAsync({ layout: gpu.pipelineLayout, compute: { module: sm, entryPoint } });
    const o = spec.options;
    const zero = o.outside === "zero";
    const compiled = new Set(o.types);
    const readable = grids.filter((g) => compiled.has(g.type));
    const lean = o.reader === "lean";
    const kept = o.keep !== undefined;
    const cacheMode = o.cache ?? "leaf";
    // Row prefix: the reader, and for the lean reader's P1.16 caches the cache.
    const rd = !lean ? "vendored" : cacheMode === "leaf" ? "lean" : `lean-${cacheMode}`;
    // Bit-exact against the f32 twins on SwiftShader; elsewhere a GPU may fuse the Fp decode (V214) or the lerps.
    const exact = result.isSwiftShader === true;
    const twins = new Map<number, LeanReadCounter>();
    const twin = (g: Grid): LeanReadCounter => {
      let t = twins.get(g.id);
      if (!t) twins.set(g.id, (t = new LeanReadCounter(g.image, { cache: cacheMode, outside: zero ? "zero" : "background", compiledTypes: compiled.size })));
      return t;
    };

    // Reads (every module: the vendored rows are the baseline the lean rows are held to).
    if (!kept) {
      const rows: { g: Grid; ijk: Vec3 }[] = [];
      for (const g of readable) for (const ijk of readSets.get(g.id)!) rows.push({ g, ijk });
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, ijk }, k) => inp.set([...ijk, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("readMain"), inp, rows.length * 2, rows.length, 64);
      const cat = `${rd}-read`;
      rows.forEach(({ g, ijk }, k) => {
        const want = vdbReadValueF32Cpu(g.image, ijk);
        const got = out[2 * k]!;
        const d = Math.abs(got - want);
        c.add(`${cat}-${g.type}`, d <= VALUE_ULP * ulp(want), d / ulp(want), () => `${spec.id} ${g.name} ${ijk}: ${got} vs ${want}`);
        const act = isActive(g.image, ijk);
        c.add(`${cat}-active`, (out[2 * k + 1] === 1) === act, 0, () => `${spec.id} ${g.name} ${ijk}: active ${out[2 * k + 1]} vs ${act}`);
      });
    }
    // Samples at random index points.
    {
      const rows: { g: Grid; p: Vec3 }[] = [];
      for (const g of readable) for (const p of sampleSets.get(g.id)!) rows.push({ g, p });
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, p }, k) => inp.set([...p, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("sampleMain"), inp, rows.length, rows.length, 64);
      rows.forEach(({ g, p }, k) => {
        const want = vdbSampleTrilinearCpu(g.image, p, { outside: zero ? "zero" : "background" });
        const d = Math.abs(out[k]! - want);
        c.add(`${rd}-sample`, d <= SAMPLE_TOL * Math.max(1, Math.abs(want)), d, () => `${spec.id} ${g.name} ${p}: ${out[k]} vs ${want}`);
        if (lean) {
          // P1.16: the f32 twin of the lean sampler (its mix order), bit for bit on SwiftShader.
          const t = twin(g);
          const w32 = t.sample(t.accessor(), p);
          const d32 = Math.abs(out[k]! - w32);
          c.add(`${rd}-sample-twin`, exact ? Object.is(out[k], w32) || d32 === 0 : d32 <= SAMPLE_TOL * Math.max(1, Math.abs(w32)), d32, () => `${spec.id} ${g.name} ${p}: ${out[k]} vs f32 twin ${w32}`);
        }
      });
    }
    // P1.16: 8 reads through one accessor (cache hits, misses and returns), against the twin with the same cache.
    if (lean && !kept) {
      const rows: { g: Grid; ijk: Vec3 }[] = [];
      for (const g of readable) for (const ijk of readSets.get(g.id)!.slice(0, 160)) rows.push({ g, ijk });
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, ijk }, k) => inp.set([...ijk, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("seqMain"), inp, rows.length * 8, rows.length, 64);
      rows.forEach(({ g, ijk }, k) => {
        const t = twin(g);
        const acc = t.accessor();
        SEQ.forEach((off, s) => {
          const at: Vec3 = [ijk[0] + off[0], ijk[1] + off[1], ijk[2] + off[2]];
          const want = t.readValue(acc, at);
          const plain = vdbReadValueF32Cpu(g.image, at);
          const got = out[8 * k + s]!;
          const d = Math.abs(got - want);
          c.add(`${rd}-seq`, want === plain && (exact ? d === 0 : d <= VALUE_ULP * ulp(want)), d / ulp(want), () => `${spec.id} ${g.name} ${ijk} + ${off} (read ${s}): ${got} vs twin ${want} (uncached ${plain})`);
        });
      });
    }
    // P1.18 (issue #74): the deferred accessor of a host megakernel reads what a fresh accessor reads (the twin with
    // this cache for the lean reader), and the zero-valued accessor before it reads 0 / false.
    if (!kept) {
      const rows: { g: Grid; ijk: Vec3 }[] = [];
      for (const g of readable) for (const ijk of readSets.get(g.id)!.slice(0, 160)) rows.push({ g, ijk });
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, ijk }, k) => inp.set([...ijk, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("deferMain"), inp, rows.length * 12, rows.length, 64);
      let nonzero = 0;
      rows.forEach(({ g, ijk }, k) => {
        SEQ.forEach((off, s) => {
          const at: Vec3 = [ijk[0] + off[0], ijk[1] + off[1], ijk[2] + off[2]];
          const want = vdbReadValueF32Cpu(g.image, at);
          const got = out[12 * k + s]!;
          if (got !== 0) nonzero++;
          const d = Math.abs(got - want);
          c.add(`${rd}-defer`, d <= VALUE_ULP * ulp(want), d / ulp(want), () => `${spec.id} ${g.name} ${ijk} + ${off} (read ${s}): ${got} vs ${want}`);
        });
        const nul = [...out.subarray(12 * k + 8, 12 * k + 12)];
        c.add(`${rd}-null`, nul.every((v) => Object.is(v, 0)), Math.max(...nul.map(Math.abs)), () => `${spec.id} ${g.name} ${ijk}: the null accessor read ${nul.slice(0, 2)}, active ${nul[2]}, ok ${nul[3]}`);
      });
      c.add(`${rd}-defer`, nonzero > rows.length / 2, 0, () => `${spec.id}: only ${nonzero} of ${rows.length * 8} deferred reads are nonzero`);
    }
    // P1.16: the unchecked accessor and vdbSampleFast against the checked accessor's vdbSample, same device, bit for bit.
    if (lean && !kept && (o.helpers ? [...o.helpers] : []).includes("accessorUnchecked")) {
      const rows: { g: Grid; p: Vec3 }[] = [];
      for (const g of readable) for (const p of sampleSets.get(g.id)!) rows.push({ g, p });
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, p }, k) => inp.set([...p, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("fastMain"), inp, rows.length * 3, rows.length, 64);
      let nonzero = 0;
      rows.forEach(({ g, p }, k) => {
        const a = out[3 * k]!;
        if (a !== 0) nonzero++;
        c.add(`${rd}-unchecked-sample`, Object.is(a, out[3 * k + 1]), Math.abs(a - out[3 * k + 1]!), () => `${spec.id} ${g.name} ${p}: checked ${a} vs unchecked ${out[3 * k + 1]}`);
        c.add(`${rd}-fast-sample`, Object.is(a, out[3 * k + 2]), Math.abs(a - out[3 * k + 2]!), () => `${spec.id} ${g.name} ${p}: vdbSample ${a} vs vdbSampleFast ${out[3 * k + 2]}`);
      });
      c.add(`${rd}-unchecked-sample`, nonzero > rows.length / 8, 0, () => `${spec.id}: only ${nonzero} of ${rows.length} samples are nonzero`);
    }
    // P1.1: the contract points on vdb-smoke.
    if (zero && compiled.has("float")) {
      const inp = new Float32Array(contract.length * 4);
      contract.forEach((p, k) => inp.set([...p, smokeId], k * 4));
      const out = await dispatch(gpu, await pipe("sampleMain"), inp, contract.length, contract.length, 64);
      const cat = `contract-${rd}`;
      let nonzero = 0;
      contract.forEach((p, k) => {
        const twin = vdbSampleTrilinearCpu(smokeImage, p, { outside: "zero" });
        const dense = denseTrilinear(smoke.density, smoke.resolution, p);
        if (dense > 0) nonzero++;
        c.add(`${cat}-twin`, Math.abs(out[k]! - twin) <= SAMPLE_TOL, Math.abs(out[k]! - twin), () => `${spec.id} ${p}: ${out[k]} vs twin ${twin}`);
        c.add(`${cat}-dense`, Math.abs(out[k]! - dense) <= CONTRACT_TOL, Math.abs(out[k]! - dense), () => `${spec.id} ${p}: ${out[k]} vs dense ${dense}`);
      });
      result.info[`${cat}-nonzero`] = nonzero;
    }
    // P1.6: three grids (Float, Fp8 + transform, FpN + transform) in one kernel, world space.
    if (compiled.has("float") && compiled.has("fp8") && compiled.has("fpn") && !spec.walk) {
      const three = [smokeId, fp8Inst, fpnInst].map((id) => grids.find((g) => g.id === id)!);
      const rows: { g: Grid; p: Vec3 }[] = [];
      const r = rng(4242);
      for (let k = 0; k < 600; k++) {
        const g = three[k % 3]!;
        const wb = pool.info(g.id).worldBBox;
        rows.push({ g, p: [0, 1, 2].map((a) => fr(wb.min[a]! - 3 + r() * (wb.max[a]! - wb.min[a]! + 6))) as Vec3 });
      }
      const inp = new Float32Array(rows.length * 4);
      rows.forEach(({ g, p }, k) => inp.set([...p, g.id], k * 4));
      const out = await dispatch(gpu, await pipe("worldMain"), inp, rows.length * 4, rows.length, 64);
      const cat = `multi-grid-${rd}`;
      const nonzero = new Map<number, number>();
      rows.forEach(({ g, p }, k) => {
        const m = pool.info(g.id).worldToIndex;
        const idx = [0, 1, 2].map((row) => m[row * 4]! * p[0] + m[row * 4 + 1]! * p[1] + m[row * 4 + 2]! * p[2] + m[row * 4 + 3]!);
        const scale = [0, 1, 2].map((row) => Math.abs(m[row * 4]! * p[0]) + Math.abs(m[row * 4 + 1]! * p[1]) + Math.abs(m[row * 4 + 2]! * p[2]) + Math.abs(m[row * 4 + 3]!));
        const gi = [out[4 * k]!, out[4 * k + 1]!, out[4 * k + 2]!] as Vec3;
        const dIdx = Math.max(...gi.map((v, a) => Math.abs(v - idx[a]!) / Math.max(1, scale[a]!)));
        c.add(`${cat}-index`, dIdx <= 4e-6, dIdx, () => `${g.name} ${p}: index ${gi} vs ${idx}`);
        const want = vdbSampleTrilinearCpu(g.image, gi, { outside: "zero" });
        const d = Math.abs(out[4 * k + 3]! - want);
        c.add(`${cat}-sample`, d <= SAMPLE_TOL * Math.max(1, Math.abs(want)), d, () => `${g.name} ${p}: ${out[4 * k + 3]} vs ${want}`);
        if (want !== 0) nonzero.set(g.id, (nonzero.get(g.id) ?? 0) + 1);
      });
      result.info[`${cat}-nonzero`] = three.map((g) => `${g.name}: ${nonzero.get(g.id) ?? 0}`);
      c.add(`${cat}-sees-all-three`, three.every((g) => (nonzero.get(g.id) ?? 0) > 20), 0, () => `nonzero samples per grid ${JSON.stringify(result.info[`${cat}-nonzero`])}`);
    }
    // P1.3 / P1.4: majorant walks.
    if (spec.walk) {
      const mode = o.majorant ?? "brick";
      const minima = o.minima === true;
      const rows: { g: Grid | null; ray: Ray; id: number }[] = [];
      for (const g of grids) if (compiled.has(g.type)) for (const ray of walkRays.get(g.id)!) rows.push({ g, ray, id: g.id });
      for (const ray of walkRays.get(dead)!) rows.push({ g: null, ray, id: dead });
      const inp = new Float32Array(rows.length * 8);
      rows.forEach(({ ray, id }, k) => inp.set([...ray.o, id, ...ray.d, 1e30], k * 8));
      const out = await dispatch(gpu, await pipe("walkMain"), inp, rows.length * WALK_OUT, rows.length, 16);
      const cat = `walk-${spec.id.replace(/^majorant\//, "")}`;
      const ctr = (counters[cat] ??= { exact: 0, rays: 0, segs: 0, maxRel: 0 });
      rows.forEach(({ g, ray, id }, k) => {
        const base = k * WALK_OUT;
        const n = out[base]!;
        const segs: MajorantSegment[] = [];
        for (let s = 0; s < Math.min(n, MAXSEG); s++) {
          const q = base + 1 + s * 4;
          segs.push({ t0: out[q]!, t1: out[q + 1]!, max: out[q + 2]!, min: out[q + 3]!, lookups: 0 });
        }
        const cpu = g
          ? majorantWalk(g.image, g.majorant, ray.o, ray.d, { mode, outside: zero ? "zero" : "background", minima, tMax: 1e30, valueMax: pool.info(g.id).valueMax })
          : [];
        compareWalk(c, cat, segs, cpu, minima, n > MAXSEG, `${spec.id} ${g?.name ?? "dead"} #${id} ray ${ray.o}/${ray.d}`, ctr);
      });
    }
    // EX1f-a: the scalar bound, every grid of the pool (whatever its type: the record is read, not the image) and a dead id.
    if (spec.walk && !kept) {
      const ids = [...grids.map((g) => g.id), dead];
      const inp = new Float32Array(ids.length * 4);
      ids.forEach((id, k) => inp.set([0, 0, 0, id], k * 4));
      const out = await dispatch(gpu, await pipe("globalMain"), inp, ids.length, ids.length, 16);
      ids.forEach((id, k) => {
        const record = id === dead ? 0 : fr(pool.info(id).valueMax);
        const want = id === dead ? 0 : zero ? Math.max(record, 0) : record;
        c.add("global-bound", Object.is(out[k], want), Math.abs(out[k]! - want), () => `${spec.id} grid ${id}: ${out[k]} vs ${want}`);
      });
    }
    log(`${spec.id}: done`);
  }
  result.info.walks = counters;

  // P1.15: GPU brick-majorant builds (pool.buildMajorant) vs the twin vdbBrickMajorant, bit for bit.
  for (const type of ["float", "fp8", "fpn", "half"] as VDBGridTypeName[]) {
    const code = majorantBuildWgsl(type);
    const compileErrors: string[] = [];
    const sm = device.createShaderModule({ code, label: `build/${type}` });
    for (const m of (await sm.getCompilationInfo()).messages) if (m.type === "error") compileErrors.push(`${m.lineNum}:${m.linePos} ${m.message}`);
    result.modules.push({ id: `build/${type}`, bytes: code.length, compileErrors });
    if (compileErrors.length > 0) log(`build/${type}: ${compileErrors[0]}`, "fail");
  }
  // Its minimum-0 rule matters where a cell is inside the bbox on every axis but ends at n - 1: cell (1, 1, 2) of 24 x 17 x 24.
  const ptRes: Vec3 = [24, 17, 24];
  // Background 0.25 (inactive voxels and space outside the bbox read it): outside zero differs from background there.
  const bgDense = new Float32Array(16 * 16 * 16).fill(0.25);
  bgDense[(3 * 16 + 4) * 16 + 5] = 1;
  bgDense[(12 * 16 + 11) * 16 + 10] = 2;
  const bgBlock = vdbBuildFromDense(bgDense, [16, 16, 16], { background: 0.25 });
  const ptBlock = vdbBuildFromDense(Float32Array.from({ length: ptRes[0] * ptRes[1] * ptRes[2] }, (() => { const r = rng(4711); return () => fr(0.05 + r()); })()), ptRes);
  result.info.build = await buildRows(device, c, [
    ...FIXTURES.map((name, k) => ({ name, image: images[k]! })),
    { name: "vdb-smoke", image: smokeImage },
    { name: "sphere_fog_half", image: halfImage },
    { name: "background 0.25 block", image: bgBlock },
  ], [
    { name: "vdb-smoke", image: smokeImage, resolution: smoke.resolution },
    { name: "pt-block (touches every face)", image: ptBlock, resolution: ptRes },
  ], result.isSwiftShader ? 0 : VALUE_ULP);
  checkWgslPatch();

  const scope = await device.popErrorScope();
  const validationError = [scope?.message, ...uncaptured].filter(Boolean).join("; ");
  pool.dispose();
  device.destroy();
  return { ...result, done: true, ...(validationError ? { validationError } : {}), totalMs: performance.now() - t00 };
}

root.textContent = "";
run()
  .catch((e: unknown): P1Parity => ({
    done: true,
    error: e instanceof Error ? `${e.name}: ${e.message}\n${e.stack ?? ""}` : String(e),
    modules: [],
    rows: {},
    failures: [],
    info: {},
    totalMs: 0,
  }))
  .then((r) => {
    window.__P1_PARITY__ = r;
    if (r.error) log(`error: ${r.error}`, "fail");
    else if (r.missing) log(`fixtures missing: ${r.missing.join(", ")} (pnpm fixtures:bake, pnpm fixtures:vdb-samples)`, "fail");
    else {
      log(`done in ${Math.round(r.totalMs)} ms on ${r.adapter ?? "?"}`);
      for (const [cat, s] of Object.entries(r.rows)) log(`${cat}: ${s.total - s.failed}/${s.total} (max delta ${s.maxDelta.toExponential(2)})`, s.failed === 0 ? "ok" : "fail");
      for (const f of r.failures) log(f, "fail");
    }
  });
