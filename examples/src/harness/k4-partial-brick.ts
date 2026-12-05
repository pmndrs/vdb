/**
 * K4.22a-c3 harness: partial NanoVDB grids through the core sparse source's brick cache (`brickCache: 'f32' | 'f16'`
 * with `partial: true`), on raw WebGPU, against the source without the cache (`vdbSrcPartialLevel0`, agent A's rule)
 * and the CPU twin `nvdbPartialSampleCpu` mode `'brick'` (`tools/cpu/partial.ts`).
 *
 * A synthetic blob (FLOAT, unaligned negative origin) is streamed in leaf order through `NvdbPartialFiller` (stand-in
 * leaves past `arrived`), with a preview of twice its voxel size as the fallback:
 *
 * - **stream**: at each `arrived` (no leaf, a quarter, half, three quarters of the leaf bytes, then complete with the
 *   fallback cleared) the image moves by `pool.replaceRange` and the fallback by `vdbSparseSetFallback`. The first
 *   probe after the event (the cache dropped the volume's bricks) must equal the uncached source bit for bit on every
 *   page without a brick (the miss path is the same rule); after warming (no miss left), samples on resident pages
 *   equal the brick twin (f32 within 1e-5; f16 within `vdbBrickHalfBound` + 1e-5), the others the uncached source.
 * - **refill**: the complete image from the start with `arrived` before the first leaf (every brick from the preview),
 *   warmed, then `arrived` past the last leaf WITHOUT an image change: the preview bricks must be refilled (the
 *   cache follows the fallback, not only `imageRevision`).
 *
 * Query: `?n=` samples (default 1536); `?mode=f32|f16|both`; `?phase=stream|refill` (default both); `?mutate=` a WGSL
 * patch (each must fail). Results: `window.__VDB_K4_PARTIAL_BRICK__` (e2e/k4-partial-brick.spec.ts).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import {
  vdbSparseBrickCache,
  vdbSparseBrickCacheInfo,
  vdbSparseSetFallback,
  vdbSparseSource,
  type VDBSparseBrickCounters,
  type VDBSparseSource,
  type VDBSparseSourceInternalOptions,
  type VDBSparseSourceWgslInternalOptions,
} from "../../../packages/vdb/src/core/internal.js";
import {
  NvdbPartialFiller,
  nvdbPartialBrickFillCpu,
  nvdbPartialSampleDetailCpu,
  vdbBrickHalfBound,
  vdbBrickPageCpu,
  vdbBrickPageLayout,
  vdbBrickSampleCpu,
  vdbBrickTaps,
  vdbBuildFromDense,
} from "../../../packages/vdb/src/tools/internal.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";

type Vec3 = [number, number, number];
type Mode = "f32" | "f16";

interface Stage {
  phase: "stream" | "refill";
  mode: Mode;
  /** The stage: `arrived` bytes (the image's length when complete), the share of leaves in, and whether a fallback is set. */
  arrived: number;
  leavesIn: number;
  fallback: boolean;
  /** Cold probe (right after the event): samples on pages without a brick, and those not bit-identical to the uncached source. */
  coldMisses: number;
  coldBad: number;
  /** Warm probe: samples on resident pages, those over the tolerance vs the brick twin, the rest not identical to uncached. */
  hits: number;
  brickBad: number;
  missBad: number;
  /** Resident samples whose brick the twin fills from the preview, and those where the brick and sample rules differ (the apron). */
  previewBricks: number;
  apronOnly: number;
  maxErr: number;
  warmRounds: number;
  counters: VDBSparseBrickCounters;
  firstBad?: unknown;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  stages: Stage[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K4_PARTIAL_BRICK__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const N = Math.max(256, Number(params.get("n") ?? 1536));
const MUTATE = params.get("mutate");
const MODES: Mode[] = params.get("mode") === "f32" ? ["f32"] : params.get("mode") === "f16" ? ["f16"] : ["f32", "f16"];
const PHASES = params.get("phase") ? [params.get("phase")!] : ["stream", "refill"];
const SLOT = { group: 1, firstBinding: 2 };
const STAGE_COMPUTE = 0x4;
const WEIGHT_ERROR = 2 ** -9 + 2 ** -12;
const TOL = 1e-5;

/** GPU-side breaks the probe must catch. */
const PATCHES: VDBWgslPatches = {
  // the fill tests only the block's own leaf (the apron's 7 neighbours ignored)
  "wgsl-partial-apron": ["for (var k = 0u; k < 8u; k++) {\n        let a = vdbLeafAddress", "for (var k = 0u; k < 1u; k++) {\n        let a = vdbLeafAddress"],
  // the miss path reads the tree without the partial rule
  "wgsl-partial-miss": ["    }\n    return vdbSrcPartialLevel0(v, g, p);\n}", "    }\n    return vdbSrcLevel0(g, p);\n}"],
  // a preview texel sampled half a voxel off its centre
  "wgsl-partial-texel": ["vdbIndexToWorld(g, vec3f(ijk))", "vdbIndexToWorld(g, vec3f(ijk) + vec3f(0.5))"],
};

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, stages: [], uncaptured: [] };
window.__VDB_K4_PARTIAL_BRICK__ = result;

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

// The full grid (index box [-13, 5, 70] + [40, 36, 28], voxel 0.25) and its preview (voxel 0.5, the same world box).
const ORIGIN: Vec3 = [-13, 5, 70];
const DIMS: Vec3 = [40, 36, 28];
const WORLD0: Vec3 = [ORIGIN[0] * 0.25, ORIGIN[1] * 0.25, ORIGIN[2] * 0.25];
function field(x: number, y: number, z: number): number {
  const a = Math.hypot(x - WORLD0[0] - 3, y - WORLD0[1] - 3.5, z - WORLD0[2] - 2.5) / 2.25;
  const b = Math.hypot(x - WORLD0[0] - 7.25, y - WORLD0[1] - 5.5, z - WORLD0[2] - 4.5) / 1.75;
  const v = Math.max(0, 1 - a) * 1.4 + Math.max(0, 1 - b) * (0.8 + 0.2 * Math.sin(x * 2.8 + z * 1.2));
  return v > 0.02 ? v : 0;
}
function dense(dims: Vec3, origin: Vec3, voxel: number, world: Vec3): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++)
    for (let y = 0; y < dims[1]; y++) for (let z = 0; z < dims[2]; z++) values[(x * dims[1] + y) * dims[2] + z] = field(world[0] + x * voxel, world[1] + y * voxel, world[2] + z * voxel);
  return vdbBuildFromDense(values, dims, { origin, voxelSize: voxel, worldOrigin: world });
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
  const module = device.createShaderModule({ code, label: "k4-partial-brick probe" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group0, group1] }), compute: { module, entryPoint: "csLevel0" } });
  const err = await device.popErrorScope();
  if (err) throw new Error(`probe pipeline: ${err.message}`);
  return { pipeline, group0, group1 };
}

/**
 * Index positions inside the volume's index box (inclusive voxel box `min..max`; the cache pages it): a third with the
 * base voxel on a block's +face (the apron's taps).
 */
function samples(n: number, seed: number, box: { min: readonly number[]; max: readonly number[] }): Vec3[] {
  const r = rng(seed);
  const out: Vec3[] = [];
  while (out.length < n) {
    const p = [0, 1, 2].map((a) => {
      const lo = box.min[a]!;
      const hi = box.max[a]!;
      if (r() < 0.3) {
        const c = Math.floor(lo / 8) + Math.floor(r() * (Math.floor(hi / 8) - Math.floor(lo / 8) + 1));
        const x = 8 * c + 7 + r();
        if (x >= lo && x < hi) return f(x);
      }
      return f(lo + r() * (hi - lo));
    }) as Vec3;
    out.push(p);
  }
  return out;
}

/** One update of the pool and both sources, then each probe over the samples (one encoder), then the readbacks. */
async function runProbes(device: GPUDevice, pool: VDBGridPool, sources: VDBSparseSource[], runs: [VDBSparseSource, Probe][], pts: Vec3[], gridId: number): Promise<{ outs: Float32Array[]; table: Uint32Array | null }> {
  const encoder = device.createCommandEncoder();
  pool.update(encoder);
  for (const s of sources) s.update(encoder);
  const cached = sources.find((s) => vdbSparseBrickCache(s));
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
  for (const s of sources) await s.settled();
  return { outs, table };
}

async function main(): Promise<void> {
  root.textContent = "";
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const check = installWgslPatch(device, PATCHES, MUTATE ?? "");

  const full = dense(DIMS, ORIGIN, 0.25, WORLD0);
  const fullBytes = new Uint8Array(full.buffer, full.byteOffset, full.byteLength);
  const previewImage = dense([21, 19, 15], [0, 0, 0], 0.5, [WORLD0[0] - 0.125, WORLD0[1] - 0.125, WORLD0[2] - 0.125]);
  const layoutProbe = NvdbPartialFiller.tryCreate(fullBytes.slice(), fullBytes.length, 1, "k4-partial-brick")!;
  const leafStart = layoutProbe.leafStart;
  const leafBytes = fullBytes.length - leafStart;
  let pts: Vec3[] | null = null;

  for (const phase of PHASES) {
    for (const mode of MODES) {
      const pool = await VDBGridPool.create(device, { label: `k4-partial-brick ${phase} ${mode}` });
      const previewId = pool.add(previewImage);
      const buf = new Uint8Array(fullBytes.length);
      const words = new Uint32Array(buf.buffer);
      let filler: NvdbPartialFiller | null = null;
      let filled: number;
      let arrived: number;
      if (phase === "stream") {
        filled = leafStart;
        buf.set(fullBytes.subarray(0, filled));
        filler = NvdbPartialFiller.tryCreate(buf, filled, 1, "k4-partial-brick")!;
        arrived = filler.fill(filled).arrived;
      } else {
        buf.set(fullBytes);
        filled = fullBytes.length;
        arrived = leafStart;
      }
      const gridId = pool.add(words);
      const base = { lod: "none", types: ["float"], partial: true } as VDBSparseSourceInternalOptions;
      const cached = vdbSparseSource(pool, { ...base, brickCache: mode } as VDBSparseSourceInternalOptions);
      const tree = vdbSparseSource(pool, base);
      for (const s of [cached, tree]) {
        s.volume({ density: gridId }, { stats: { meanNonZero: 0.5, max: 1.4, activeVoxels: 1000 } });
        vdbSparseSetFallback(s, 0, { grid: previewId, arrived });
      }
      const pc = await makeProbe(device, cached, "vdbSrcBrickLevel0");
      const pt = await makeProbe(device, tree, "vdbSrcPartialLevel0");
      const layout = vdbBrickPageLayout(cached.volumes[0]!.indexBox);
      pts ??= samples(N, 7, cached.volumes[0]!.indexBox);
      const P = pts;
      const H = vdbSparseBrickCache(cached)!.headerWords;
      const run = () => runProbes(device, pool, [cached, tree], [[cached, pc], [tree, pt]], P, gridId);

      const steps = phase === "stream" ? [0, 0.25, 0.5, 0.75, 1] : [0, 1];
      let prevArrived = arrived;
      for (let si = 0; si < steps.length; si++) {
        const share = steps[si]!;
        if (si > 0) {
          if (phase === "stream") {
            const next = share === 1 ? fullBytes.length : leafStart + Math.floor(share * leafBytes);
            filler!.restore();
            buf.set(fullBytes.subarray(filled, next), filled);
            filled = next;
            arrived = filler!.fill(filled).arrived;
            pool.replaceRange(gridId, words, prevArrived, buf.length - prevArrived);
          } else {
            arrived = fullBytes.length;
          }
          for (const s of [cached, tree]) vdbSparseSetFallback(s, 0, phase === "stream" && share === 1 ? null : { grid: previewId, arrived });
          prevArrived = arrived;
        }
        const twinFull = buf.slice();
        const twinArrived = share === 1 ? fullBytes.length : arrived;
        // Cold: the event's update dropped the volume's bricks; pages without one read the partial rule.
        const cold = await run();
        let coldMisses = 0;
        let coldBad = 0;
        let firstBad: unknown;
        P.forEach((p, i) => {
          const page = vdbBrickPageCpu(layout, p);
          if (page >= 0 && cold.table![H + page] !== 0) return;
          coldMisses++;
          if (!Object.is(cold.outs[0]![i], cold.outs[1]![i])) {
            coldBad++;
            firstBad ??= { cold: true, p, cached: cold.outs[0]![i], tree: cold.outs[1]![i] };
          }
        });
        // Warm until an applied observation has no miss.
        let rounds = 0;
        let observed = vdbSparseBrickCacheInfo(cached)!.observations;
        let warm = cold;
        while (rounds < 12) {
          warm = await run();
          rounds++;
          const c = vdbSparseBrickCacheInfo(cached)!;
          if (rounds >= 4 && c.observations > observed && c.misses === 0) break;
          observed = c.observations;
        }
        warm = await run();
        const bricks = new Map<string, { values: Float32Array; fallback: boolean }>();
        let hits = 0;
        let brickBad = 0;
        let missBad = 0;
        let previewBricks = 0;
        let apronOnly = 0;
        let maxErr = 0;
        P.forEach((p, i) => {
          const page = vdbBrickPageCpu(layout, p);
          const gpu = warm.outs[0]![i]!;
          if (page < 0 || warm.table![H + page] === 0) {
            if (!Object.is(gpu, warm.outs[1]![i])) {
              missBad++;
              firstBad ??= { warm: true, miss: true, p, cached: gpu, tree: warm.outs[1]![i] };
            }
            return;
          }
          hits++;
          const b: Vec3 = [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];
          const origin: Vec3 = [b[0] & ~7, b[1] & ~7, b[2] & ~7];
          const key = origin.join(",");
          let brick = bricks.get(key);
          if (!brick) bricks.set(key, (brick = nvdbPartialBrickFillCpu(twinFull, twinArrived, previewImage, origin)));
          const sample = nvdbPartialSampleDetailCpu(twinFull, twinArrived, previewImage, p, { space: "index" });
          if (brick.fallback) previewBricks++;
          if (brick.fallback !== sample.fallback) apronOnly++;
          // f16: the f32 brick's blend; the bound covers the half rounding and the filter weights.
          const want = vdbBrickSampleCpu(brick.values, p);
          const err = Math.abs(gpu - want);
          const bound = mode === "f32" ? TOL : vdbBrickHalfBound(vdbBrickTaps(brick.values, b), WEIGHT_ERROR) + TOL;
          maxErr = Math.max(maxErr, err / bound);
          if (!(err <= bound)) {
            brickBad++;
            firstBad ??= {
              warm: true,
              brick: true,
              p,
              gpu,
              want,
              bound,
              fallback: brick.fallback,
              // What the brick would give filled from the image as it is (stand-ins), and the sample rule's value.
              asFull: vdbBrickSampleCpu(nvdbPartialBrickFillCpu(twinFull, 0xffffffff, previewImage, origin).values, p),
              sampleRule: sample.value,
              tree: warm.outs[1]![i],
            };
          }
        });
        const stage: Stage = {
          phase: phase as Stage["phase"],
          mode,
          arrived: twinArrived,
          leavesIn: share,
          fallback: !(phase === "stream" && share === 1),
          coldMisses,
          coldBad,
          hits,
          brickBad,
          missBad,
          previewBricks,
          apronOnly,
          maxErr,
          warmRounds: rounds,
          counters: vdbSparseBrickCacheInfo(cached)!,
          ...(firstBad !== undefined ? { firstBad } : {}),
        };
        result.stages.push(stage);
        const ok = coldBad + brickBad + missBad === 0;
        log(
          `${phase} ${mode} leaves ${share * 100}% (arrived ${twinArrived}): cold misses ${coldMisses} (bad ${coldBad}), hits ${hits}/${P.length} (bad ${brickBad}, max err/bound ${maxErr.toFixed(3)}), misses bad ${missBad}, preview bricks ${previewBricks}, apron-only ${apronOnly}, warm ${rounds}`,
          ok ? "ok" : "fail",
        );
      }
      cached.dispose();
      tree.dispose();
      pool.dispose();
    }
  }
  check();
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
