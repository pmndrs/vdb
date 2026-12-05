/**
 * K4.22a-c2 harness: the core sparse source's partial-grid rule (`partial: true`, no brick cache) on raw WebGPU
 * against its CPU twin `nvdbPartialSampleCpu` (tools internal). Stream-free: the full grids are whole in the pool and
 * only the volume's `arrived` moves (`vdbSparseSetFallback`), which is all the rule reads; the stand-in bytes the
 * stream reader writes past `arrived` are never read by it.
 *
 * Grids (`k4-partial-grids.ts`): a FLOAT full grid at voxel 0.5 and its FpN quantization (per-leaf sizes), each a
 * volume of one source, both with the same FLOAT preview at voxel 1 (values 2 + the field: a value says which grid
 * it came from). Steps: no fallback, then `arrived` at 0, at several leaf starts, mid-leaf, and past the last leaf.
 * Per step and volume, N index positions (half within half a voxel of a leaf face) through two entries:
 * `vdbSrcPartialLevel0(v, g, p)` (the rule at p) and `vdbSrcDensity(v, uvw, 0)` (the source's level-0 path).
 *
 * Query: `?n=` (default 1024), `?fast=0` (vdbSample), `?cache=0` (one accessor per sample), `?mutate=` one of
 * {@link PATCHES} (each must fail the probe). Results: `window.__VDB_K4_PARTIAL__` (e2e/k4-partial.spec.ts).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import { vdbSparseSetFallback, vdbSparseSource, type VDBSparseSource } from "../../../packages/vdb/src/core/internal.js";
import { indexBBox, nvdbPartialSampleDetailCpu, nvdbPartialTapsArrived, sampleTrilinearF32 } from "../../../packages/vdb/src/tools/internal.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";
import { leafList, leafStarts, partialField, partialGrids } from "./k4-partial-grids.js";

type Vec3 = [number, number, number];

interface Stat {
  count: number;
  over: number;
  fallback: number;
  maxAbs: number;
  firstBad?: unknown;
}

interface Step {
  name: string;
  volume: string;
  arrived: number | null;
  rule: Stat;
  density: Stat;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  steps: Step[];
  /** Shader modules and pipelines created after the first step (fallback values only: must be 0). */
  builds: number;
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K4_PARTIAL__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const N = Math.max(64, Number(params.get("n") ?? 1024));
const MUTATE = params.get("mutate");
const FAST = params.get("fast") !== "0";
const CACHE = params.get("cache") !== "0";
const SLOT = { group: 1, firstBinding: 0 };
const STAGE_COMPUTE = 0x4;
const f = Math.fround;

/** GPU-side breaks the probe must catch. */
const PATCHES: VDBWgslPatches = {
  // A tap in the leaf that starts exactly at `arrived` counts as in.
  "wgsl-compare": ["l >= fb.y", "l > fb.y"],
  // One tap (the +x+y+z corner) is not tested.
  "wgsl-tap": ["k < 8u; k++) {\n            let l = vdbLeafAddress", "k < 7u; k++) {\n            let l = vdbLeafAddress"],
  // The preview read at the full grid's index position (no world round trip).
  "wgsl-affine": ["vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p))", "p"],
  // The preview through the density grid's world-to-index (the wrong grid's affine).
  "wgsl-affine-grid": ["vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p))", "vdbWorldToIndex(g, vdbIndexToWorld(g, p))"],
  // The helper answers with the voxel's lower node instead of its leaf (a smaller address: missing leaves look in).
  "wgsl-helper-node": ["return select(0u, inner.leaf.address, dim == 1u);", "return select(0u, inner.lower.address, dim == 1u);"],
  // Tiles count as missing at arrived 0 (the address-0 test dropped): all-tile cells read the preview.
  "wgsl-tile-arrived": ["(l != 0u && l >= fb.y)", "(l >= fb.y)"],
  // The fallback is never taken.
  "wgsl-never": ["if fb.x != 0xffffffffu {", "if false {"],
};

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, steps: [], builds: 0, uncaptured: [] };
window.__VDB_K4_PARTIAL__ = result;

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

const PROBE_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> probeIn: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> probeOut: array<vec4f>;

@compute @workgroup_size(64)
fn csPartial(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&probeIn) / 3u {
        return;
    }
    let a = probeIn[3u * i];
    let b = probeIn[3u * i + 1u];
    let c = probeIn[3u * i + 2u];
    let v = bitcast<u32>(a.w);
    // A first sample elsewhere: the cached accessor (cacheAccessor) then holds another cell's leaves.
    let warm = vdbSrcPartialLevel0(v, vdbSrcVolumes[v].ids.x, c.xyz);
    let rule = vdbSrcPartialLevel0(v, vdbSrcVolumes[v].ids.x, a.xyz);
    let density = vdbSrcDensity(v, b.xyz, 0.0);
    probeOut[i] = vec4f(rule, density, warm, 0.0);
}
`;

interface Probe {
  pipeline: GPUComputePipeline;
  group0Layout: GPUBindGroupLayout;
  group1Layout: GPUBindGroupLayout;
}

async function makeProbe(device: GPUDevice, source: VDBSparseSource): Promise<Probe> {
  const code = `${source.moduleWgsl(SLOT)}\n${source.wgsl({ slot: SLOT, profile: "sample" })}\n${PROBE_WGSL}`;
  device.pushErrorScope("validation");
  const group0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1Layout = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = device.createShaderModule({ code, label: "k4-partial" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] }),
    compute: { module, entryPoint: "csPartial" },
  });
  const err = await device.popErrorScope();
  if (err) throw new Error(`probe pipeline: ${err.message}`);
  return { pipeline, group0Layout, group1Layout };
}

interface Sample {
  v: number;
  p: Vec3;
  uvw: Vec3;
  /** The warm-up position (default: another sample of the volume). */
  w?: Vec3;
}

/**
 * Cells whose 8 taps are all in tiles but where the preview is not 0 (next to the blob's edge): tiles count as in,
 * so these read the full grid (0) at every step; a rule that took a tile for a missing leaf would read the preview.
 * Each is warmed up inside the LAST leaf (missing but at the last step), so the cached accessor holds a missing leaf
 * when the cell's tile taps are looked up (the vendored accessor drops a cached leaf on a miss: no stale address).
 * 16 positions.
 */
function tileInputs(seed: number, v: number, image: Uint32Array, preview: Uint32Array): Sample[] {
  const { min, max } = indexBBox(image);
  const cells: Vec3[] = [];
  for (let x = min[0]! - 1; x <= max[0]!; x++) {
    for (let y = min[1]! - 1; y <= max[1]!; y++) {
      for (let z = min[2]! - 1; z <= max[2]!; z++) {
        const p: Vec3 = [x + 0.5, y + 0.5, z + 0.5];
        if (!nvdbPartialTapsArrived(image, 0, p)) continue; // a tap in a leaf
        const t = nvdbPartialSampleDetailCpu(image, 0, preview, p, { space: "index" });
        if (sampleTrilinearF32(preview, t.q) > 0.05) cells.push([x, y, z]);
      }
    }
  }
  const last = leafList(image).at(-1)!.origin.map((o) => f(o + 3.5)) as Vec3;
  const r = rng(seed);
  const out: Sample[] = [];
  for (let j = 0; j < 16 && cells.length > 0; j++) {
    const c = cells[Math.floor(r() * cells.length)]!;
    const p = c.map((o) => f(o + 0.1 + 0.8 * r())) as Vec3;
    const uvw = p.map((x, a) => f((x - min[a]! + 0.5) / (max[a]! - min[a]! + 1))) as Vec3;
    out.push({ v, p, uvw, w: last });
  }
  return out;
}

/** Index positions over the bbox (+1), half within half a voxel of a leaf face; uvw of the same point. */
function inputs(seed: number, v: number, image: Uint32Array, n: number): Sample[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const out: Sample[] = [];
  for (let i = 0; i < n; i++) {
    const p = [0, 1, 2].map((a) => {
      let x = min[a]! - 1 + r() * (max[a]! - min[a]! + 2);
      if (i % 2 === 0) x = Math.round(x / 8) * 8 - 0.5 + (r() - 0.5);
      return f(x);
    }) as Vec3;
    const uvw = p.map((x, a) => f((x - min[a]! + 0.5) / (max[a]! - min[a]! + 1))) as Vec3;
    out.push({ v, p, uvw });
  }
  return out;
}

/**
 * Cells whose +x+y+z tap is the first missing leaf: b = the leaf's origin - 1, so the other 7 taps sit in leaves
 * that come before it in NanoVDB's order (lexicographically smaller origins: in) or in tiles. Only the corner tap
 * decides these cells (16 positions).
 */
function cornerInputs(seed: number, v: number, image: Uint32Array, arrived: number | null): Sample[] {
  if (arrived === null) return [];
  const { min, max } = indexBBox(image);
  const leaf = leafList(image).find((l) => l.address >= arrived);
  if (!leaf) return [];
  const r = rng(seed);
  const out: Sample[] = [];
  for (let j = 0; j < 16; j++) {
    const p = leaf.origin.map((o) => f(o - 1 + 0.05 + 0.9 * r())) as Vec3;
    const uvw = p.map((x, a) => f((x - min[a]! + 0.5) / (max[a]! - min[a]! + 1))) as Vec3;
    out.push({ v, p, uvw });
  }
  return out;
}

/** Leaves whose origin corner is well inside the blob (the corner cells then read the preview at > 2). */
function interiorLeaves(image: Uint32Array, voxel: number): number[] {
  return leafList(image)
    .filter((l) => partialField(...(l.origin.map((o) => (o - 0.5) * voxel) as Vec3)) > 0.25)
    .map((l) => l.address);
}

/** The GPU's level-0 sample position from uvw (`vdbSrcSamplePos`, f32). */
function samplePos(image: Uint32Array, uvw: Vec3): Vec3 {
  const { min, max } = indexBBox(image);
  return [0, 1, 2].map((a) => {
    const lo = f(min[a]!);
    const size = f(max[a]! - min[a]! + 1);
    const x = f(f(lo + f(uvw[a]! * size)) - 0.5);
    return Math.min(Math.max(x, lo), f(lo + size - 1));
  }) as Vec3;
}

async function run(device: GPUDevice, source: VDBSparseSource, probe: Probe, samples: Sample[]): Promise<Float32Array> {
  const input = new Float32Array(samples.length * 12);
  const u = new Uint32Array(input.buffer);
  samples.forEach((s, i) => {
    // The warm-up position: another sample of the same volume.
    let w = samples[(i * 7 + 3) % samples.length]!;
    if (w.v !== s.v) w = s;
    input.set([...s.p, 0, ...s.uvw, 0, ...(s.w ?? w.p), 0], i * 12);
    u[i * 12 + 3] = s.v;
  });
  const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input);
  const outBytes = samples.length * 16;
  const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  source.pool.update(encoder);
  source.update(encoder);
  const pass = encoder.beginComputePass();
  pass.setPipeline(probe.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: probe.group0Layout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
  pass.setBindGroup(1, device.createBindGroup({ layout: probe.group1Layout, entries: source.bindEntries(SLOT) }));
  pass.dispatchWorkgroups(Math.ceil(samples.length / 64));
  pass.end();
  encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
  device.queue.submit([encoder.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  return out;
}

/**
 * Tolerance: the full grid's path is the module's f32 trilinear, the twin's `sampleTrilinearF32` (bit-identical on
 * SwiftShader, which evaluates mix as a + (b - a) t); the preview path adds two f32 affines whose dot order and
 * fusing the GPU picks (~1e-6 voxel on these coordinates, times the field's slope): 1e-4 (1 + |value|) covers both.
 * A wrong pick moves the value by at least 1 here (preview values are 2 + the field).
 */
const tolOf = (v: number) => 1e-4 * (1 + Math.abs(v));

function check(s: Stat, gpu: number, cpu: number, fallback: boolean, detail: () => object): void {
  s.count++;
  if (fallback) s.fallback++;
  const d = Math.abs(gpu - cpu);
  s.maxAbs = Math.max(s.maxAbs, Number.isFinite(d) ? d : Infinity);
  if (!(d <= tolOf(cpu))) {
    s.over++;
    s.firstBad ??= { gpu, cpu, fallback, ...detail() };
  }
}

async function main(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const info = (adapter as { info?: GPUAdapterInfo }).info;
  result.adapter = info ? `${info.vendor} ${info.architecture} ${info.description}`.trim() : "unknown";
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkPatch = installWgslPatch(device, PATCHES, MUTATE ?? "");

  const grids = partialGrids();
  const pool = await VDBGridPool.create(device, { initialBytes: 4 << 20 });
  const fullId = pool.add(grids.full);
  const fpnId = pool.add(grids.fullFpN);
  const previewId = pool.add(grids.preview);
  // `partial` is an internal option (VDBSparseSourceInternalOptions).
  const source = vdbSparseSource(pool, { lod: "none", types: ["float", "fpn"], skipEmpty: false, fastTrilinear: FAST, cacheAccessor: CACHE, partial: true } as Parameters<typeof vdbSparseSource>[1]);
  const vols = [
    { name: "float", image: grids.full, slot: source.volume({ density: fullId }, { image: grids.full }) },
    { name: "fpn", image: grids.fullFpN, slot: source.volume({ density: fpnId }, { image: grids.fullFpN }) },
  ];
  const probe = await makeProbe(device, source);

  // Count shader modules and pipelines from here on: moving arrived must build nothing.
  let builds = 0;
  const d = device as unknown as Record<string, (...a: unknown[]) => unknown>;
  const originals: Record<string, (...a: unknown[]) => unknown> = {};
  for (const name of ["createShaderModule", "createComputePipeline", "createComputePipelineAsync"]) {
    originals[name] = d[name]!;
    d[name] = (...a: unknown[]) => {
      builds++;
      return originals[name]!.apply(device, a);
    };
  }

  const base = vols.flatMap((vol, i) => [...inputs(17 + i, vol.slot.v, vol.image, N), ...tileInputs(31 + i, vol.slot.v, vol.image, grids.preview)]);
  // Steps 0-7: none, 0, leaf starts, mid-leaf, past the end; 8-11: the start of an interior leaf (its corner cells).
  for (let step = 0; step < 12; step++) {
    const arrivedOf = (image: Uint32Array): number | null => {
      const starts = leafStarts(image);
      const n = starts.length;
      if (step >= 8) {
        const inner = interiorLeaves(image, 0.5);
        return inner[Math.floor(((step - 8 + 0.5) / 4) * inner.length)]!;
      }
      return [null, 0, starts[1]!, starts[n >> 2]!, starts[n >> 1]!, starts[n >> 1]! + 100, starts[(3 * n) >> 2]!, image.byteLength][step]!;
    };
    const arrived = vols.map((vol) => arrivedOf(vol.image));
    vols.forEach((vol, i) => vdbSparseSetFallback(source, vol.slot.v, arrived[i] === null ? null : { grid: previewId, arrived: arrived[i]! }));
    const samples = [...base, ...vols.flatMap((vol, i) => cornerInputs(100 * step + i, vol.slot.v, vol.image, arrived[i]!))];
    const out = await run(device, source, probe, samples);
    vols.forEach((vol, i) => {
      const a = arrived[i]!;
      const st: Step = {
        name: a === null ? "no fallback" : `arrived ${a}${step === 5 ? " (mid-leaf)" : step >= 8 ? " (interior leaf)" : ""}`,
        volume: vol.name,
        arrived: a,
        rule: { count: 0, over: 0, fallback: 0, maxAbs: 0 },
        density: { count: 0, over: 0, fallback: 0, maxAbs: 0 },
      };
      samples.forEach((s, k) => {
        if (s.v !== vol.slot.v) return;
        // No fallback: the full grid everywhere (the twin with everything arrived).
        const arr = a ?? vol.image.byteLength;
        const twin = nvdbPartialSampleDetailCpu(vol.image, arr, grids.preview, s.p, { space: "index" });
        check(st.rule, out[4 * k]!, twin.value, twin.fallback, () => ({ k, p: s.p, q: twin.q }));
        const p2 = samplePos(vol.image, s.uvw);
        const twin2 = nvdbPartialSampleDetailCpu(vol.image, arr, grids.preview, p2, { space: "index" });
        check(st.density, out[4 * k + 1]!, twin2.value, twin2.fallback, () => ({ k, uvw: s.uvw, p: p2 }));
      });
      result.steps.push(st);
      const ok = st.rule.over + st.density.over === 0;
      log(`${vol.name} ${st.name}: rule ${st.rule.over}/${st.rule.count} over (fallback ${st.rule.fallback}), density ${st.density.over}/${st.density.count} over, max |Δ| ${Math.max(st.rule.maxAbs, st.density.maxAbs).toExponential(2)}`, ok ? "ok" : "fail");
    });
  }
  for (const [name, fn] of Object.entries(originals)) d[name] = fn;
  result.builds = builds;
  log(`builds after the first step: ${builds}`, builds === 0 ? "ok" : "fail");
  checkPatch();
  source.dispose();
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
