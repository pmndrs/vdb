/**
 * K4.22a-c (#23, agent E), design step 5: the end-to-end stream probe. A real fixture (`sphere_fog_float.nvdb`, as
 * FLOAT or quantized to FpN / Fp8 / Half) is written as a coarse-first `.nvdb` (codec NONE, ZIP or BLOSC) and streamed
 * ONE CHUNK AT A TIME through the real path: `vdbStreamCoarseFirst`'s internal partial mode (K4.22a-c6: the reader's
 * `partialGrids` events, `pool.replaceRange`, the preview added again as the fallback grid) into two core sparse
 * sources with `partial: true` (one plain, one with `brickCache: 'f32'`), whose fallback the host sets from `onPartial`
 * (`vdbSparseSetFallback`, as demo 16 does through `./three`).
 *
 * At EVERY partial event (and the complete one) the GPU density is compared with the CPU twin:
 *
 * - the plain source (`vdbSrcPartialLevel0`) against `nvdbPartialSampleCpu` mode 'sample', fed the COMPLETE full grid
 *   (the GPU holds the partial image with stand-ins: equal only if no stand-in is ever read), within 1e-4 (1 + |v|);
 * - the cached source: the first probe after the event (bricks dropped) equals the plain source bit for bit on pages
 *   without a brick; after warming, resident pages equal the twin mode 'brick' (1e-5 (1 + |v|)), misses the plain source.
 *
 * The preview is the fixture resampled at 48 voxels PLUS 2 (`2 + F`; the full grid is in [0, 1]), so any sample >= 1.99
 * came from the preview: `previewSeen` counts the GPU samples that read the preview where the twin says a tap's leaf
 * is missing. Samples are concentrated on the leaves around `arrived` (8 leaves, their faces and the last arrived
 * leaves' far corners) plus uniform ones in the index box.
 *
 * Query: `?cases=float-none,fpn-zip,…` (default: float and fpn × none, zip, blosc, then fp8-none, half-none);
 * `?bloscBlock=` (BLOSC block size, default 16384; 0 = native's 2^18), `?chunk=` bytes (default file / 48); `?events=` partial steps per grid (default 12); `?mutate=fallback|range|arrived`
 * (host-side breaks the probe must catch: setFallback never called, each replaceRange one word short, `arrived` stuck
 * at the first event's). Results: `window.__VDB_K4_PARTIAL_STREAM__` (e2e/k4-partial-stream.spec.ts).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import {
  vdbSparseBrickCache,
  vdbSparseBrickCacheInfo,
  vdbSparseSetFallback,
  vdbSparseSource,
  type VDBSparseSource,
  type VDBSparseSourceInternalOptions,
  type VDBSparseSourceWgslInternalOptions,
} from "../../../packages/vdb/src/core/internal.js";
import { vdbStreamCoarseFirst } from "../../../packages/vdb/src/three/index.js";
import type { VDBCoarseFirstInternalOptions, VDBCoarseFirstPartialEvent } from "../../../packages/vdb/src/three/internal.js";
import {
  NvdbFile,
  leafAddress,
  nvdbFileAffinesF32,
  nvdbLodName,
  nvdbPartialSampleDetailCpu,
  vdbBrickPageCpu,
  vdbBrickPageLayout,
  vdbBuildFromDense,
  vdbQuantize,
  vdbReadValueF32Cpu,
  vdbResampleGrid,
  type WriteNvdbInternalOptions,
  vdbTreeNodes,
  writeNvdb,
} from "../../../packages/vdb/src/tools/internal.js";

type Vec3 = [number, number, number];
type Quant = "float" | "fpn" | "fp8" | "half";
type Codec = "none" | "zip" | "blosc";

interface EventRow {
  case: string;
  /** Event kind and what had arrived. */
  first: boolean;
  complete: boolean;
  arrived: number;
  leavesArrived: number;
  leafCount: number;
  bytesReceived: number;
  /** Samples, those whose taps the twin sends to the preview, and the GPU samples that read the preview there (>= 1.99). */
  n: number;
  fallback: number;
  /** Of those, the ones whose twin value is the preview's interior (>= 1.99: every preview tap inside its box). */
  previewExpect: number;
  previewSeen: number;
  /** Plain source vs twin 'sample': over the bound, max error / bound. */
  treeBad: number;
  maxErr: number;
  /** Cached source: cold misses (bad = not bit-identical to the plain source), warm hits vs twin 'brick', warm misses. */
  coldMisses: number;
  coldBad: number;
  hits: number;
  brickBad: number;
  missBad: number;
  warmRounds: number;
  dropped: number;
  firstBad?: unknown;
}

interface CaseRow {
  case: string;
  fileBytes: number;
  chunk: number;
  chunks: number;
  leafCount: number;
  /** Partial events the loader made (first + ranges + complete) and the ones probed (one per push). */
  events: number;
  probed: number;
  /** Events that arrived in the same push as another one (only the last is probed: the pool holds the last). */
  merged: number;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  cases: CaseRow[];
  events: EventRow[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K4_PARTIAL_STREAM__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const MUTATE = params.get("mutate");
const DEFAULT_CASES = ["float-none", "float-zip", "float-blosc", "fpn-none", "fpn-zip", "fpn-blosc", "fp8-none", "half-none"];
const CASES = (params.get("cases") ?? DEFAULT_CASES.join(",")).split(",").filter(Boolean);
const EVENTS = Math.max(2, Number(params.get("events") ?? 12));
const SLOT = { group: 1, firstBinding: 2 };
const STAGE_COMPUTE = 0x4;
const PREVIEW_OFFSET = 2;

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, cases: [], events: [], uncaptured: [] };
window.__VDB_K4_PARTIAL_STREAM__ = result;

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

/** The preview: the full grid resampled at 48 voxels, plus 2 everywhere in its box (recognisable: the full grid is <= 1). */
function makePreview(full: Uint32Array, name: string): Uint32Array {
  const r = vdbResampleGrid(full, { resolution: 48, filter: "trilinear" });
  const [nx, ny, nz] = r.dimensions;
  const voxel: Vec3 = [0, 1, 2].map((a) => (r.bbox[1][a]! - r.bbox[0][a]!) / r.dimensions[a]!) as Vec3;
  const values = new Float32Array(nx * ny * nz);
  for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) values[(x * ny + y) * nz + z] = vdbReadValueF32Cpu(r.image, [x, y, z]) + PREVIEW_OFFSET;
  return vdbBuildFromDense(values, [nx, ny, nz], {
    origin: [0, 0, 0],
    voxelSize: voxel[0] === voxel[1] && voxel[0] === voxel[2] ? voxel[0] : voxel,
    worldOrigin: [r.bbox[0][0] + voxel[0] / 2, r.bbox[0][1] + voxel[1] / 2, r.bbox[0][2] + voxel[2] / 2],
    gridName: nvdbLodName(name, 48),
  });
}

const PROBE_WGSL = (fn: string) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> probeIn: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> probeOut: array<f32>;

@compute @workgroup_size(64)
fn csLevel0(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&probeIn) / 2u {
        return;
    }
    let a = probeIn[2u * i];
    let b = bitcast<vec4u>(probeIn[2u * i + 1u]);
    probeOut[i] = ${fn}(b.x, b.y, a.xyz);
}
`;

interface Probe {
  pipeline: GPUComputePipeline;
  group0: GPUBindGroupLayout;
  group1: GPUBindGroupLayout;
}

async function makeProbe(device: GPUDevice, source: VDBSparseSource, fn: string): Promise<Probe> {
  const wgslOptions: VDBSparseSourceWgslInternalOptions = { slot: SLOT, profile: "march" };
  const code = `${source.moduleWgsl(SLOT)}\n${source.wgsl(wgslOptions)}\n${PROBE_WGSL(fn)}`;
  device.pushErrorScope("validation");
  const group0 = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1 = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = device.createShaderModule({ code, label: "k4-partial-stream probe" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group0, group1] }), compute: { module, entryPoint: "csLevel0" } });
  const err = await device.popErrorScope();
  if (err) throw new Error(`probe pipeline: ${err.message}`);
  return { pipeline, group0, group1 };
}

/** One update of the pool and both sources, each probe over the samples (one encoder), then the readbacks. */
async function runProbes(device: GPUDevice, pool: VDBGridPool, runs: [VDBSparseSource, Probe][], pts: Vec3[], gridId: number): Promise<{ outs: Float32Array[]; table: Uint32Array | null }> {
  const encoder = device.createCommandEncoder();
  pool.update(encoder);
  for (const [s] of runs) s.update(encoder);
  const cached = runs.map(([s]) => s).find((s) => vdbSparseBrickCache(s));
  const table = cached ? vdbSparseBrickCache(cached)!.table.slice() : null;
  const input = new Float32Array(pts.length * 8);
  const inputU = new Uint32Array(input.buffer);
  pts.forEach((p, i) => {
    input.set(p, i * 8);
    inputU[i * 8 + 4] = 0;
    inputU[i * 8 + 5] = gridId;
  });
  const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input);
  const reads: GPUBuffer[] = [];
  const temp: GPUBuffer[] = [inBuf];
  for (const [source, probe] of runs) {
    const outBuf = device.createBuffer({ size: pts.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: pts.length * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const pass = encoder.beginComputePass();
    pass.setPipeline(probe.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: probe.group0, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
    pass.setBindGroup(1, device.createBindGroup({ layout: probe.group1, entries: source.bindEntries(SLOT) }));
    pass.dispatchWorkgroups(Math.ceil(pts.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, pts.length * 4);
    reads.push(readBuf);
    temp.push(outBuf);
  }
  device.queue.submit([encoder.finish()]);
  const outs: Float32Array[] = [];
  for (const readBuf of reads) {
    await readBuf.mapAsync(GPUMapMode.READ);
    outs.push(new Float32Array(readBuf.getMappedRange().slice(0)));
    readBuf.destroy();
  }
  for (const b of temp) b.destroy();
  for (const [s] of runs) await s.settled();
  return { outs, table };
}

interface Leaf {
  origin: Vec3;
  address: number;
}

/** Sample positions (full grid index space): the 8 leaves around `arrived`, their far corners, and uniform ones. */
function samplesAt(leaves: Leaf[], arrived: number, box: { min: readonly number[]; max: readonly number[] }, seed: number): Vec3[] {
  const r = rng(seed);
  const out: Vec3[] = [];
  let k = leaves.findIndex((l) => l.address >= arrived);
  if (k < 0) k = leaves.length;
  for (let j = Math.max(0, k - 4); j < Math.min(leaves.length, k + 4); j++) {
    const o = leaves[j]!.origin;
    for (let s = 0; s < 48; s++) out.push([f(o[0] - 1 + 10 * r()), f(o[1] - 1 + 10 * r()), f(o[2] - 1 + 10 * r())]);
    // The leaf's last voxels (taps 6..7 on each axis: all in this leaf): a short range write leaves them stale.
    if (j < k) for (let s = 0; s < 16; s++) out.push([f(o[0] + 6.5 + 0.5 * r()), f(o[1] + 6.5 + 0.5 * r()), f(o[2] + 6.5 + 0.5 * r())]);
  }
  while (out.length < 1024) out.push([0, 1, 2].map((a) => f(box.min[a]! + r() * (box.max[a]! - box.min[a]!))) as Vec3);
  return out;
}

async function runCase(device: GPUDevice, name: string, base: Uint32Array, gridName: string): Promise<void> {
  const [quant, codec] = name.split("-") as [Quant, Codec];
  const full = quant === "float" ? base : vdbQuantize(base, quant);
  const preview = makePreview(full, gridName);
  // K4.22a-c9: BLOSC decodes per Blosc block; the fixture's leaves are < 3 blocks of the native 1 MiB, so the probe's
  // BLOSC files use 16 KiB blocks (the frame header carries the size; `?bloscBlock=0` writes native's 2^18).
  const bloscBlockSize = Number(params.get("bloscBlock") ?? 1 << 14) || undefined;
  const file = new Uint8Array(writeNvdb([preview, full], { codec, bloscBlockSize } as WriteNvdbInternalOptions));
  const parsed = NvdbFile.fromArrayBuffer(file.slice().buffer);
  const fullImage = parsed.gridImage(1);
  const previewImage = parsed.gridImage(0);
  const fullAffines = nvdbFileAffinesF32(fullImage);
  const previewAffines = nvdbFileAffinesF32(previewImage);
  const leaves: Leaf[] = [];
  for (const node of vdbTreeNodes(fullImage, { tiles: "none" })) if (node.kind === "leaf") leaves.push({ origin: node.origin, address: leafAddress(fullImage, node.origin) });
  leaves.sort((a, b) => a.address - b.address);
  const leafStart = leaves[0]!.address;
  const leafBytes = fullImage.byteLength - leafStart;
  const chunk = Math.max(1024, Number(params.get("chunk") ?? Math.ceil(file.length / 48)));
  const row: CaseRow = { case: name, fileBytes: file.length, chunk, chunks: Math.ceil(file.length / chunk), leafCount: leaves.length, events: 0, probed: 0, merged: 0 };
  result.cases.push(row);

  const pool = await VDBGridPool.create(device, { label: `k4-partial-stream ${name}` });
  if (MUTATE === "range") {
    const replaceRange = pool.replaceRange.bind(pool);
    pool.replaceRange = (id, image, off, len) => replaceRange(id, image, off, Math.max(0, len - 4));
  }
  const types = [...new Set([quant, "float"])];
  let sources: { tree: VDBSparseSource; cached: VDBSparseSource; pt: Probe; pc: Probe } | null = null;
  let firstArrived = -1;
  const queue: VDBCoarseFirstPartialEvent[] = [];

  const handle = async (e: VDBCoarseFirstPartialEvent): Promise<void> => {
    row.probed++;
    if (!sources) {
      // The first event: the id holds the partial full grid, the fallback the preview (the loader flushed both).
      const encoder = device.createCommandEncoder();
      pool.update(encoder);
      device.queue.submit([encoder.finish()]);
      await pool.settled();
      const opts = { lod: "none", types, partial: true } as VDBSparseSourceInternalOptions;
      const tree = vdbSparseSource(pool, opts);
      const cached = vdbSparseSource(pool, { ...opts, brickCache: "f32" } as VDBSparseSourceInternalOptions);
      for (const s of [tree, cached]) s.volume({ density: e.id }, { stats: { meanNonZero: 0.5, max: 1, activeVoxels: 1000 } });
      sources = { tree, cached, pt: await makeProbe(device, tree, "vdbSrcPartialLevel0"), pc: await makeProbe(device, cached, "vdbSrcBrickLevel0") };
    }
    const { tree, cached, pt, pc } = sources;
    if (firstArrived < 0 && e.fallback) firstArrived = e.fallback.arrived;
    const fallback = e.fallback && MUTATE === "arrived" ? { grid: e.fallback.grid, arrived: firstArrived } : e.fallback;
    if (MUTATE !== "fallback") for (const s of [tree, cached]) vdbSparseSetFallback(s, 0, fallback);
    const arrived = e.fallback ? e.fallback.arrived : fullImage.byteLength;
    const box = tree.volumes[0]!.indexBox;
    const layout = vdbBrickPageLayout(cached.volumes[0]!.indexBox);
    const H = vdbSparseBrickCache(cached)!.headerWords;
    const pts = samplesAt(leaves, arrived, box, 1000 + row.probed);
    const run = () => runProbes(device, pool, [[tree, pt], [cached, pc]], pts, e.id);
    const twin = pts.map((p) => nvdbPartialSampleDetailCpu(fullImage, arrived, previewImage, p, { space: "index", fullAffines, previewAffines }));
    const ev: EventRow = {
      case: name,
      first: e.first,
      complete: e.complete,
      arrived,
      leavesArrived: e.leavesArrived,
      leafCount: e.leafCount,
      bytesReceived: e.bytesReceived,
      n: pts.length,
      fallback: twin.filter((t) => t.fallback).length,
      previewExpect: twin.filter((t) => t.fallback && t.value >= PREVIEW_OFFSET - 0.01).length,
      previewSeen: 0,
      treeBad: 0,
      maxErr: 0,
      coldMisses: 0,
      coldBad: 0,
      hits: 0,
      brickBad: 0,
      missBad: 0,
      warmRounds: 0,
      dropped: 0,
    };
    const cold = await run();
    pts.forEach((p, i) => {
      const gpu = cold.outs[0]![i]!;
      const want = twin[i]!.value;
      const bound = 1e-4 * (1 + Math.abs(want));
      ev.maxErr = Math.max(ev.maxErr, Math.abs(gpu - want) / bound);
      if (!(Math.abs(gpu - want) <= bound)) {
        ev.treeBad++;
        ev.firstBad ??= { tree: true, p, gpu, want, fallback: twin[i]!.fallback };
      }
      if (twin[i]!.fallback && twin[i]!.value >= PREVIEW_OFFSET - 0.01 && gpu >= PREVIEW_OFFSET - 0.01) ev.previewSeen++;
      const page = vdbBrickPageCpu(layout, p);
      if (page >= 0 && cold.table![H + page] !== 0) return;
      ev.coldMisses++;
      if (!Object.is(cold.outs[1]![i], gpu)) {
        ev.coldBad++;
        ev.firstBad ??= { cold: true, p, cached: cold.outs[1]![i], tree: gpu };
      }
    });
    // Warm the cache until an applied observation has no miss (the marks land ~3 updates later).
    let observed = vdbSparseBrickCacheInfo(cached)!.observations;
    while (ev.warmRounds < 12) {
      await run();
      ev.warmRounds++;
      const c = vdbSparseBrickCacheInfo(cached)!;
      if (ev.warmRounds >= 4 && c.observations > observed && c.misses === 0) break;
      observed = c.observations;
    }
    const warm = await run();
    ev.dropped = vdbSparseBrickCacheInfo(cached)!.dropped;
    pts.forEach((p, i) => {
      const gpu = warm.outs[1]![i]!;
      const page = vdbBrickPageCpu(layout, p);
      if (page < 0 || warm.table![H + page] === 0) {
        if (!Object.is(gpu, warm.outs[0]![i])) {
          ev.missBad++;
          ev.firstBad ??= { warm: true, miss: true, p, cached: gpu, tree: warm.outs[0]![i] };
        }
        return;
      }
      ev.hits++;
      const want = nvdbPartialSampleDetailCpu(fullImage, arrived, previewImage, p, { space: "index", mode: "brick", fullAffines, previewAffines }).value;
      if (!(Math.abs(gpu - want) <= 1e-5 * (1 + Math.abs(want)))) {
        ev.brickBad++;
        ev.firstBad ??= { warm: true, brick: true, p, gpu, want };
      }
    });
    result.events.push(ev);
    const ok = ev.treeBad + ev.coldBad + ev.brickBad + ev.missBad === 0;
    log(
      `${name} ${e.complete ? "complete" : e.first ? "first" : "step"} leaves ${e.leavesArrived}/${e.leafCount} (arrived ${arrived}): fallback ${ev.fallback} (preview interior ${ev.previewExpect}, seen ${ev.previewSeen}), tree bad ${ev.treeBad} (max err/bound ${ev.maxErr.toFixed(3)}), cold misses ${ev.coldMisses} bad ${ev.coldBad}, hits ${ev.hits} bad ${ev.brickBad}, miss bad ${ev.missBad}, warm ${ev.warmRounds}`,
      ok ? "ok" : "fail",
    );
  };

  async function* chunks(): AsyncGenerator<Uint8Array> {
    for (let off = 0; off < file.length; off += chunk) {
      yield file.slice(off, off + chunk);
      if (queue.length > 1) row.merged += queue.length - 1;
      const last = queue.at(-1);
      queue.length = 0;
      if (last) await handle(last);
    }
  }
  const options: VDBCoarseFirstInternalOptions = {
    gridName,
    partial: true,
    partialStep: Math.ceil(leafBytes / EVENTS),
    onPartial: (e) => {
      row.events++;
      queue.push(e);
    },
  };
  await vdbStreamCoarseFirst(pool, chunks(), options);
  // The complete step comes in the last push the loader read (it stops reading there).
  if (queue.length > 1) row.merged += queue.length - 1;
  const last = queue.at(-1);
  queue.length = 0;
  if (last) await handle(last);
  const s = sources as { tree: VDBSparseSource; cached: VDBSparseSource } | null;
  s?.tree.dispose();
  s?.cached.dispose();
  pool.dispose();
}

async function main(): Promise<void> {
  root.textContent = "";
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const res = await fetch("/fixtures/primitives/sphere_fog_float.nvdb");
  if (!res.ok) throw new Error(`fetch sphere_fog_float.nvdb: ${res.status} (pnpm fixtures:bake)`);
  const nvdb = NvdbFile.fromArrayBuffer(await res.arrayBuffer());
  const base = nvdb.gridImage(0).slice();
  for (const name of CASES) await runCase(device, name, base, nvdb.grids[0]!.name);
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
