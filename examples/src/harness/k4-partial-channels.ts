/**
 * K4.22a-c8 harness: a partial source's other reads on raw WebGPU against their CPU twins (tools internal):
 * the stochastic pick `vdbSrcDensityStochastic` (`vdbSrcPartialVoxel0`, twin `nvdbPartialStochasticCpu`) and the mask /
 * albedo / emission reads (`vdbSrcChannelLevel0`, twin `nvdbPartialChannelCpu`). Stream-free, as k4-partial: the full
 * grids are whole in the pool and only the volumes' `arrived` moves.
 *
 * Grids (`k4-partial-grids.ts`): a FLOAT full grid, its FpN quantization, a FLOAT preview holding 2 + the field (a value
 * says which grid it came from), and a second copy of the FLOAT grid under another pool id (a complete channel grid).
 * Volume "float": density = the FLOAT grid, mask = the same id, albedo RGB = (same, other, same), emission = other.
 * Volume "fpn": density = the FpN grid, mask = other, albedo grey = the same id, emission = the same id. Channels on
 * the density's own id must follow the fallback; channels on the other id must read it whole (never the preview).
 * Steps: no fallback, `arrived` at 0, three leaf starts, mid-leaf, past the last leaf. Per step and volume N uvw points
 * (half within half a voxel of a leaf face) with a random xi each. A compile section builds the other LODs and the brick
 * cache variant (partial + stochastic + every channel) without dispatching.
 *
 * Query: `?n=` (default 1024), `?cache=0`, `?mutate=` one of {@link PATCHES} (each must fail the probe).
 * Results: `window.__VDB_K4_PARTIAL_CHANNELS__` (e2e/k4-partial-channels.spec.ts).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import { vdbSparseSetFallback, vdbSparseSource, type VDBSparseSource } from "../../../packages/vdb/src/core/internal.js";
import { indexBBox, nvdbPartialChannelCpu, nvdbPartialStochasticCpu } from "../../../packages/vdb/src/tools/internal.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";
import { leafStarts, partialGrids } from "./k4-partial-grids.js";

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
  stochastic: Stat;
  mask: Stat;
  albedo: Stat;
  emission: Stat;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  steps: Step[];
  /** Variants compiled without a dispatch (lod / brick cache), each with partial + stochastic + every channel. */
  compiled: string[];
  /** Shader modules and pipelines created after the first step (fallback values only: must be 0). */
  builds: number;
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K4_PARTIAL_CHANNELS__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const N = Math.max(64, Number(params.get("n") ?? 1024));
const MUTATE = params.get("mutate");
const CACHE = params.get("cache") !== "0";
const SLOT = { group: 1, firstBinding: 0 };
const STAGE_COMPUTE = 0x4;
const f = Math.fround;

/** GPU-side breaks the probe must catch. */
const PATCHES: VDBWgslPatches = {
  // A channel on the density's own grid never follows the fallback (reads the stand-ins).
  "wgsl-ch-never": ["    if id == vdbSrcVolumes[v].ids.x {\n        return vdbSrcPartialLevel0(v, id, p);", "    if false {\n        return vdbSrcPartialLevel0(v, id, p);"],
  // A channel on another grid takes the density's fallback too.
  "wgsl-ch-always": ["    return vdbSrcLevel0(id, p);\n}", "    return vdbSrcPartialLevel0(v, id, p);\n}"],
  // The stochastic pick never follows the fallback.
  "wgsl-st-never": [
    "fn vdbSrcPartialVoxel0(v: u32, g: u32, p: vec3f, ijk: vec3i) -> f32 {\n    let fb = vdbSrcVolumes[v].fallback;\n    if fb.x != 0xffffffffu {",
    "fn vdbSrcPartialVoxel0(v: u32, g: u32, p: vec3f, ijk: vec3i) -> f32 {\n    let fb = vdbSrcVolumes[v].fallback;\n    if false {",
  ],
  // The pick tests (and reads the preview at) the picked voxel's cell instead of the sample's.
  "wgsl-st-voxel": ["vdbSrcPartialVoxel0(v, g, p, ijk)", "vdbSrcPartialVoxel0(v, g, vec3f(ijk), ijk)"],
  // The pick reads the full grid's voxel where a tap is missing (the stand-in) instead of the preview.
  "wgsl-st-standin": [
    "            return vdbSampleFast(&f, vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p)));\n        }\n    }\n    return vdbSrcVoxel0(g, ijk);",
    "            return vdbSrcVoxel0(g, ijk);\n        }\n    }\n    return vdbSrcVoxel0(g, ijk);",
  ],
};

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, steps: [], compiled: [], builds: 0, uncaptured: [] };
window.__VDB_K4_PARTIAL_CHANNELS__ = result;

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
fn csChannels(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&probeIn) / 2u {
        return;
    }
    let a = probeIn[2u * i];
    let b = probeIn[2u * i + 1u];
    let v = bitcast<u32>(a.w);
    let st = vdbSrcDensityStochastic(v, a.xyz, 0.0, b.xyz);
    let albedo = vdbSrcAlbedo(v, a.xyz, 0.0);
    probeOut[2u * i] = vec4f(st, vdbSrcMask(v, a.xyz, 0.0), vdbSrcEmission(v, a.xyz, 0.0), 0.0);
    probeOut[2u * i + 1u] = vec4f(albedo, 0.0);
}
`;

interface Probe {
  pipeline: GPUComputePipeline;
  group0Layout: GPUBindGroupLayout;
  group1Layout: GPUBindGroupLayout;
}

async function compile(device: GPUDevice, source: VDBSparseSource, entry: string | null): Promise<GPUShaderModule> {
  const wgsl = source.wgsl({ slot: SLOT, profile: source.module.profile, stochastic: true } as Parameters<VDBSparseSource["wgsl"]>[0]);
  const code = `${source.moduleWgsl(SLOT)}\n${wgsl}\n${entry ?? ""}`;
  const module = device.createShaderModule({ code, label: "k4-partial-channels" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  return module;
}

async function makeProbe(device: GPUDevice, source: VDBSparseSource): Promise<Probe> {
  device.pushErrorScope("validation");
  const group0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1Layout = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = await compile(device, source, PROBE_WGSL);
  const pipeline = await device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] }),
    compute: { module, entryPoint: "csChannels" },
  });
  const err = await device.popErrorScope();
  if (err) throw new Error(`probe pipeline: ${err.message}`);
  return { pipeline, group0Layout, group1Layout };
}

interface Sample {
  v: number;
  uvw: Vec3;
  xi: Vec3;
}

/** uvw over the density box (+1 voxel), half within half a voxel of a leaf face; a random xi each. */
function inputs(seed: number, v: number, image: Uint32Array, n: number): Sample[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const out: Sample[] = [];
  for (let i = 0; i < n; i++) {
    const p = [0, 1, 2].map((a) => {
      let x = min[a]! - 1 + r() * (max[a]! - min[a]! + 2);
      if (i % 2 === 0) x = Math.round(x / 8) * 8 - 0.5 + (r() - 0.5);
      return x;
    });
    const uvw = p.map((x, a) => f((x - min[a]! + 0.5) / (max[a]! - min[a]! + 1))) as Vec3;
    out.push({ v, uvw, xi: [f(r()), f(r()), f(r())] });
  }
  return out;
}

/** The GPU's level-0 sample position from uvw over a grid's own index box (`vdbSrcSamplePos`, f32). */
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
  const input = new Float32Array(samples.length * 8);
  const u = new Uint32Array(input.buffer);
  samples.forEach((s, i) => {
    input.set([...s.uvw, 0, ...s.xi, 0], i * 8);
    u[i * 8 + 3] = s.v;
  });
  const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input);
  const outBytes = samples.length * 32;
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
 * Tolerance (k4-partial's): the full grid's reads are bit-identical on SwiftShader; a preview read adds two f32 affines
 * whose dot order and fusing the GPU picks. A wrong pick moves a value by at least 1 (preview values are 2 + the field;
 * albedo clamps at 1, so there a wrong pick shows wherever the full grid is below 1).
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

const stat = (): Stat => ({ count: 0, over: 0, fallback: 0, maxAbs: 0 });
const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);

async function main(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const info = (adapter as { info?: GPUAdapterInfo }).info;
  result.adapter = info ? `${info.vendor} ${info.architecture} ${info.description}`.trim() : "unknown";
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkPatch = installWgslPatch(device, PATCHES, MUTATE ?? "");

  const grids = partialGrids();
  const pool = await VDBGridPool.create(device, { initialBytes: 8 << 20 });
  const fullId = pool.add(grids.full);
  const fpnId = pool.add(grids.fullFpN);
  const previewId = pool.add(grids.preview);
  const otherId = pool.add(grids.full.slice()); // a complete channel grid under another id
  const other = grids.full;

  // Compile section: the other LODs and the brick cache variant, partial + stochastic + every channel (no dispatch).
  for (const variant of [{ lod: "coarse-pyramid" }, { lod: "node-average" }, { lod: "none", brickCache: "f32" }, { lod: "none", cacheAccessor: false, fastTrilinear: false }] as const) {
    const s = vdbSparseSource(pool, { types: ["float", "fpn"], skipEmpty: true, channels: { mask: true, albedo: true, emission: true }, partial: true, ...variant } as unknown as Parameters<typeof vdbSparseSource>[1]);
    await compile(device, s, null);
    result.compiled.push(JSON.stringify(variant));
    s.dispose();
  }

  // `partial` is an internal option (VDBSparseSourceInternalOptions).
  const source = vdbSparseSource(pool, { lod: "none", types: ["float", "fpn"], skipEmpty: false, fastTrilinear: true, cacheAccessor: CACHE, partial: true } as Parameters<typeof vdbSparseSource>[1]);
  const vols = [
    {
      name: "float",
      image: grids.full,
      // per channel: the grid image read whole, or null = the density's own id (follows the fallback)
      mask: null as Uint32Array | null,
      albedo: [null, other, null] as (Uint32Array | null)[],
      emission: other as Uint32Array | null,
      slot: source.volume({ density: fullId, mask: fullId, albedo: [fullId, otherId, fullId], emission: otherId }, { image: grids.full }),
    },
    {
      name: "fpn",
      image: grids.fullFpN,
      mask: other as Uint32Array | null,
      albedo: [null, null, null] as (Uint32Array | null)[],
      emission: null as Uint32Array | null,
      slot: source.volume({ density: fpnId, mask: otherId, albedo: fpnId, emission: fpnId }, { image: grids.fullFpN }),
    },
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

  const samples = vols.flatMap((vol, i) => inputs(17 + i, vol.slot.v, vol.image, N));
  for (let step = 0; step < 7; step++) {
    const arrivedOf = (image: Uint32Array): number | null => {
      const starts = leafStarts(image);
      const n = starts.length;
      return [null, 0, starts[n >> 2]!, starts[n >> 1]!, starts[n >> 1]! + 100, starts[(3 * n) >> 2]!, image.byteLength][step]!;
    };
    const arrived = vols.map((vol) => arrivedOf(vol.image));
    vols.forEach((vol, i) => vdbSparseSetFallback(source, vol.slot.v, arrived[i] === null ? null : { grid: previewId, arrived: arrived[i]! }));
    const out = await run(device, source, probe, samples);
    vols.forEach((vol, i) => {
      const a = arrived[i]!;
      const st: Step = {
        name: a === null ? "no fallback" : `arrived ${a}${step === 4 ? " (mid-leaf)" : ""}`,
        volume: vol.name,
        arrived: a,
        stochastic: stat(),
        mask: stat(),
        albedo: stat(),
        emission: stat(),
      };
      // No fallback: the full grid everywhere (the twins with everything arrived).
      const arr = a ?? vol.image.byteLength;
      const channel = (img: Uint32Array | null, uvw: Vec3) => nvdbPartialChannelCpu(vol.image, arr, grids.preview, img, samplePos(img ?? vol.image, uvw));
      samples.forEach((s, k) => {
        if (s.v !== vol.slot.v) return;
        const p = samplePos(vol.image, s.uvw);
        const t = nvdbPartialStochasticCpu(vol.image, arr, grids.preview, p, s.xi);
        check(st.stochastic, out[8 * k]!, t.value, t.fallback, () => ({ k, uvw: s.uvw, xi: s.xi, p, ijk: t.ijk }));
        const m = channel(vol.mask, s.uvw);
        check(st.mask, out[8 * k + 1]!, m.value, m.fallback, () => ({ k, uvw: s.uvw }));
        const e = channel(vol.emission, s.uvw);
        check(st.emission, out[8 * k + 2]!, e.value, e.fallback, () => ({ k, uvw: s.uvw }));
        // The albedo box is the first albedo grid's (the source's rule); every albedo grid here shares the index box.
        vol.albedo.forEach((img, c) => {
          const r = nvdbPartialChannelCpu(vol.image, arr, grids.preview, img, samplePos(vol.albedo[0] ?? vol.image, s.uvw));
          check(st.albedo, out[8 * k + 4 + c]!, clamp01(r.value), r.fallback, () => ({ k, c, uvw: s.uvw }));
        });
      });
      result.steps.push(st);
      const parts = (["stochastic", "mask", "albedo", "emission"] as const).map((n) => `${n} ${st[n].over}/${st[n].count} (fb ${st[n].fallback})`);
      const ok = parts.every((_, j) => st[(["stochastic", "mask", "albedo", "emission"] as const)[j]!].over === 0);
      log(`${vol.name} ${st.name}: ${parts.join(", ")}`, ok ? "ok" : "fail");
    });
  }
  for (const [name, fn] of Object.entries(originals)) d[name] = fn;
  result.builds = builds;
  log(`builds after the first step: ${builds}; compiled ${result.compiled.join(" ")}`, builds === 0 ? "ok" : "fail");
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
