/**
 * P1.15b: GPU brick-majorant build (`pool.buildMajorant`, recorded in `pool.update(encoder)`) vs the CPU
 * `vdbBrickMajorant`, per asset. Query: `?asset=wdas|bunny|sphere` (default wdas), `?rounds=2` (ABBA pairs),
 * `?gpuReps=30`, `?cpuSamples=5`, `?brickLog2=3`.
 *
 * The GPU arms are wall clock: `buildMajorant` (+ `replace` for the sequence arm) staged, `update(encoder)`, submit,
 * `queue.onSubmittedWorkDone()`. No timestamp-query: the pool's build pass takes no `timestampWrites` and empty bracket
 * passes are unreliable (issue #84). The "empty" arm is the same submit with nothing staged (the floor).
 * Rounds run A B B A (A = GPU arms, B = CPU) inside one page load. The first GPU build is checked word for word
 * against the CPU twin (1 ulp allowed on Fp grids off SwiftShader, P1.15a).
 */
import { VDBGridPool } from "@pmndrs/vdb";
import { NvdbFile, readWvdb, wvdbDenseToNvdb, wvdbDenseVolume } from "@pmndrs/vdb/tools";
import { encodeMajorantRange, VDB_MAJORANT_HEADER_BYTES } from "../../../packages/vdb/src/core/internal.js";
import { vdbBrickMajorant } from "../../../packages/vdb/src/tools/internal.js";

const q = new URLSearchParams(location.search);
const ASSET = q.get("asset") ?? "wdas";
const ROUNDS = Number(q.get("rounds") ?? 2);
const GPU_REPS = Number(q.get("gpuReps") ?? 30);
const CPU_SAMPLES = Number(q.get("cpuSamples") ?? 5);
const BATCH = 10;
const BRICK_LOG2 = Number(q.get("brickLog2") ?? 3);
const OPTIONS = { brickLog2: BRICK_LOG2, minima: true, outside: "zero" as const };

interface Stats { n: number; min: number; q1: number; median: number; q3: number; max: number }
const stats = (v: number[]): Stats => {
  const s = [...v].sort((a, b) => a - b);
  const at = (p: number): number => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))]!;
  return { n: s.length, min: s[0]!, q1: at(0.25), median: at(0.5), q3: at(0.75), max: s[s.length - 1]! };
};
const root = document.getElementById("demo-root")!;
const result: Record<string, unknown> = { done: false };
(window as unknown as { __P1B: unknown }).__P1B = result;

async function loadImage(): Promise<Uint32Array> {
  const bytes = async (u: string): Promise<ArrayBuffer> => {
    const r = await fetch(u);
    if (!r.ok) throw new Error(`${u}: ${r.status}`);
    return r.arrayBuffer();
  };
  if (ASSET === "wdas") return NvdbFile.fromArrayBuffer(await bytes("/fixtures/wdas/wdas_cloud_quarter_fp8.nvdb")).gridImage(0);
  if (ASSET === "sphere") return NvdbFile.fromArrayBuffer(await bytes("/fixtures/primitives/sphere_fog_float.nvdb")).gridImage(0);
  if (ASSET === "bunny") return wvdbDenseToNvdb(wvdbDenseVolume(readWvdb(new Uint8Array(await bytes("/fixtures/k3/bunny_cloud.wvdb"))), { mipmaps: false })).image;
  throw new Error(`unknown ?asset=${ASSET}`);
}

async function main(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(" ");
  const swiftshader = /swiftshader/i.test(String(result.adapter));
  result.isSwiftShader = swiftshader;
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  const errors: string[] = [];
  device.addEventListener("uncapturederror", (e) => errors.push((e as GPUUncapturedErrorEvent).error.message));
  const image = await loadImage();
  const pool = await VDBGridPool.create(device, { initialBytes: image.byteLength + (1 << 20), maxGrids: 2, label: "p1b" });
  const id = pool.add(image, { label: ASSET, capacity: image.byteLength });

  const submit = async (stage: () => void): Promise<number> => {
    const t0 = performance.now();
    stage();
    const enc = device.createCommandEncoder({ label: "p1b" });
    pool.update(enc);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  };
  const build = (): void => pool.buildMajorant(id, OPTIONS);
  const seqFrame = (): void => {
    pool.replace(id, image);
    // replace keeps the build: the next update rebuilds it.
  };

  // Correctness: the first GPU build equals the CPU twin.
  await submit(build);
  const info0 = pool.info(id);
  const cells = info0.majorantDims!.reduce((a: number, b: number) => a * b, 1);
  const staging = device.createBuffer({ size: pool.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(pool.buffer, 0, staging, 0, pool.byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  const m = vdbBrickMajorant(image, OPTIONS);
  const want = new Uint32Array(encodeMajorantRange({ origin: m.origin!, dims: m.dims, data: m.data, minima: m.minima }).buffer);
  const got = words.subarray(info0.majorantOffset! / 4, info0.majorantOffset! / 4 + want.length);
  const header = VDB_MAJORANT_HEADER_BYTES / 4;
  let exact = 0, ulp1 = 0, bad = 0;
  for (let k = 0; k < want.length; k++) {
    if (got[k] === want[k]) exact++;
    else if (k >= header && got[k]! >>> 31 === want[k]! >>> 31 && Math.abs(got[k]! - want[k]!) <= 1) ulp1++;
    else bad++;
  }
  result.check = { words: want.length, exact, withinOneUlp: ulp1, mismatched: bad };

  // Warm-up.
  for (let i = 0; i < 5; i++) { await submit(build); await submit(() => {}); await submit(seqFrame); }
  const cpuOnce = (): number => { const t = performance.now(); vdbBrickMajorant(image, OPTIONS); return performance.now() - t; };
  cpuOnce();

  const arms: Record<string, number[]> = { empty: [], build: [], replaceBuild: [], buildBatch: [], replaceBuildBatch: [], cpu: [] };
  const roundLog: Record<string, unknown>[] = [];
  const gpuArm = async (): Promise<void> => {
    for (let i = 0; i < GPU_REPS; i++) arms.empty!.push(await submit(() => {}));
    for (let i = 0; i < GPU_REPS; i++) arms.build!.push(await submit(build));
    for (let i = 0; i < GPU_REPS; i++) arms.replaceBuild!.push(await submit(seqFrame));
    // Timer resolution is 0.1 ms: K back-to-back builds (one submit each) with one wait, per build.
    for (let i = 0; i < Math.max(3, GPU_REPS / 5); i++) {
      for (const [name, stage] of [["buildBatch", build], ["replaceBuildBatch", seqFrame]] as const) {
        const t0 = performance.now();
        for (let k = 0; k < BATCH; k++) {
          stage();
          const e = device.createCommandEncoder({ label: "p1b" });
          pool.update(e);
          device.queue.submit([e.finish()]);
        }
        await device.queue.onSubmittedWorkDone();
        arms[name]!.push((performance.now() - t0) / BATCH);
      }
    }
  };
  const cpuArm = async (): Promise<void> => {
    for (let i = 0; i < CPU_SAMPLES; i++) {
      // one call per sample unless it is short: repeat to ~250 ms, report per call
      const first = cpuOnce();
      const reps = Math.max(1, Math.floor(250 / Math.max(first, 0.01)) - 1);
      const t = performance.now();
      for (let r = 0; r < reps; r++) vdbBrickMajorant(image, OPTIONS);
      arms.cpu!.push(reps > 0 ? (performance.now() - t) / reps : first);
      await new Promise((r) => setTimeout(r, 0));
    }
  };
  for (let r = 0; r < ROUNDS; r++) {
    for (const order of ["A", "B", "B", "A"] as const) {
      const t = performance.now();
      if (order === "A") await gpuArm(); else await cpuArm();
      roundLog.push({ round: r, order, ms: performance.now() - t });
    }
  }
  const s = Object.fromEntries(Object.entries(arms).map(([k, v]) => [k, stats(v)]));
  const floor = s.empty!.median;
  result.asset = ASSET;
  result.options = OPTIONS;
  result.imageBytes = image.byteLength;
  result.cells = cells;
  result.majorantBytes = null;
  result.arms = s;
  result.gpuBuildMs = s.build!.median - floor;
  result.gpuSequenceFrameMs = s.replaceBuild!.median - floor;
  result.gpuBatchBuildMs = s.buildBatch!.median;
  result.gpuBatchSequenceFrameMs = s.replaceBuildBatch!.median;
  result.cpuMs = s.cpu!.median;
  result.perCellNs = { gpu: ((s.build!.median - floor) * 1e6) / cells, gpuWall: (s.build!.median * 1e6) / cells, cpu: (s.cpu!.median * 1e6) / cells };
  result.ratioCpuOverGpu = s.cpu!.median / (s.build!.median - floor);
  result.ratioCpuOverGpuWall = s.cpu!.median / s.build!.median;
  result.uncaptured = errors;
  result.roundLog = roundLog;
  result.done = true;
  root.textContent = JSON.stringify(result, null, 1);
  pool.dispose();
}
main().catch((e) => {
  result.error = String(e?.stack ?? e);
  result.done = true;
  root.textContent = String(result.error);
});
