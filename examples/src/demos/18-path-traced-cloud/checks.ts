/**
 * Demo 18's `?test=1` checks (e2e/demo-18.spec.ts reads them from `__DEMO18__.info`). Correctness before looks: a
 * path tracer that is a little wrong still makes a pretty cloud.
 *
 * Per volume (`runTrackerChecks`: the fog sphere, and the smoke and the WDAS cloud when the page is asked to):
 *
 * 1. Twins. The kernel runs both trackers on one ray with a different random stream per pixel, and the page runs
 *    the tools' CPU twins (`vdbRatioTrack`, `vdbDeltaTrack`) on the same ray with the same streams. A pixel agrees
 *    when the steps, the lookups and the hit do, and then the transmittance and the collision distance must match
 *    to float tolerance: the kernel is checked draw for draw, not only on average.
 * 2. Beer-Lambert. Along camera rays, ratio tracking (a weight per colour channel) and delta tracking (does the ray
 *    find a collision?) must average to exp(-∫ σ) of the same ray, which the page integrates with the tools'
 *    sampler (`vdbSampleTrilinearCpu`). With brick bounds and with the global bound, in a medium with three
 *    different extinctions.
 *
 * Once (`runChecks`, on the page's volume):
 *
 * 3. White furnace. Albedo 1, no sun, a sky of radiance 1 everywhere: no energy is made or lost. A grey medium
 *    returns exactly 1 on every path that is not cut short; a coloured one returns 1 on average.
 * 4. Phase function. The sampled scattering cosine has the mean and the mean square of the lobes, and the density
 *    integrates to 1 over the sphere with that same mean cosine (a white furnace cannot see a sampling bug).
 * 5. Bricks vs global. The bound changes the cost, never the expected image: two renders with independent random
 *    numbers must agree within their noise, and the bricks must need fewer lookups.
 *
 * The estimates are noisy, so each comparison is a z-score against the estimate's own standard error: the page
 * reports the pooled score of the whole image (sum of errors over the root of the summed variances; a bias moves
 * it far past 4) and the share of pixels past 4 sigma (a few are expected by chance).
 */
import { vdbBrickMajorant, vdbDeltaTrack, vdbRatioTrack, vdbSampleTrilinearCpu, type VDBMajorantWalkOptions } from "@pmndrs/vdb/tools";
import type { VDBGridInfo } from "@pmndrs/vdb";
import { MAX_LOOKUPS, PIXEL_FLOATS, SHADOW_CUTOFF } from "./shader.js";
import type { PathCounters, PathTracer, TraceInput, Vec3 } from "./tracer.js";
import { bakeSky, sampleEnvironment, type EnvironmentTable, type EquirectMap } from "./environment.js";

function normalize(v: Vec3): Vec3 {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

export interface CheckHarness {
  tracer: PathTracer;
  volume: { image: Uint32Array; info: VDBGridInfo; center: Vec3; side: number; peak: number; bricks: number | null };
  /** The page's own scene (camera, sun, sky). */
  base: TraceInput;
  /** Samples per pixel of each render. */
  samples: number;
  /** Traces and submits one sample per pixel; resolves with that frame's counters. */
  sample(input: TraceInput): Promise<PathCounters>;
}

/** A comparison of noisy values with their expectation. */
export interface Agreement {
  /** Values compared. */
  count: number;
  /** Mean of |estimate - expected|. */
  meanAbsError: number;
  /** Sum of the errors over the root of the summed variances: about N(0, 1) when unbiased. */
  pooledZ: number;
  /** Share of values farther than 4 standard errors from the expectation. */
  outliers: number;
}

type Bounds = "bricks" | "global" | "nodeMax";
const BOUNDS: Bounds[] = ["bricks", "global", "nodeMax"];

export interface TrackerChecks {
  /** The GPU trackers against the tools' twins, pixel by pixel (one track each). */
  twin: Record<Bounds, { tracks: number; agree: number; hits: number; maxValueError: number; maxDistanceError: number }>;
  /** Per channel for ratio tracking; delta tracking runs on the densest channel. */
  beerLambert: Record<Bounds, { rays: number; ratio: Agreement[]; delta: Agreement; meanTransmittance: number }>;
}

export interface Checks {
  samples: number;
  size: [number, number];
  furnace: { mean: number; min: number; max: number; truncated: number };
  furnaceColoured: { mean: number; pooledZ: number; truncated: number };
  /** z-scores of: the sampled cosine, its square, the density's integral and its mean cosine. */
  phase: Record<"dual" | "hg", { z: number[]; means: number[]; expected: number[] }>;
  unbiased: Agreement & { meanBricks: number; meanGlobal: number };
  counters: Record<"bricks" | "global", PathCounters>;
}

interface Render {
  /** `PIXEL_FLOATS` per pixel: the sums over the samples. */
  pixels: Float32Array;
  counters: PathCounters;
}

async function render(h: CheckHarness, input: TraceInput, n = h.samples): Promise<Render> {
  h.tracer.reset();
  const total: PathCounters = { steps: 0, lookups: 0, scatters: 0, truncated: 0 };
  for (let i = 0; i < n; i++) {
    const c = await h.sample(input);
    for (const k of Object.keys(total) as (keyof PathCounters)[]) total[k] += c[k] / n;
  }
  return { pixels: await h.tracer.readAccumulation(), counters: total };
}

/** A medium thin enough that light gets through the middle of the volume: optical depth 5, 3 and 1.5 at its peak. */
function thinMedium(h: CheckHarness): Vec3 {
  const sigma = 5 / (h.volume.side * h.volume.peak);
  return [sigma, sigma * 0.6, sigma * 0.3];
}

export async function runTrackerChecks(h: CheckHarness): Promise<TrackerChecks> {
  const { tracer, volume } = h;
  const n = h.samples;
  const { width, height } = tracer;
  const eye = h.base.camera.eye;
  const out = { twin: {}, beerLambert: {} } as TrackerChecks;

  // The CPU's ∫ value along a grid of camera rays (through pixel centres), and a medium sized from them: optical
  // depth 1.5 on the mean ray that meets the volume, and 0.6 and 0.3 of that in the other two channels.
  const stride = Math.max(1, Math.round(Math.sqrt((width * height) / 96)));
  const rays: { index: number; depth: number }[] = [];
  for (let y = stride >> 1; y < height; y += stride) {
    for (let x = stride >> 1; x < width; x += stride) {
      rays.push({ index: y * width + x, depth: densityIntegral(volume.image, volume.info, eye, cameraRay(h.base, x, y, width, height)) });
    }
  }
  const crossing = rays.filter((r) => r.depth > 0);
  const base = 1.5 / (crossing.reduce((s, r) => s + r.depth, 0) / Math.max(1, crossing.length));
  const sigma: Vec3 = [base, base * 0.6, base * 0.3];
  const scene: TraceInput = { ...h.base, sigma, jitter: false };

  //* 1. Twins: one track per pixel on the GPU, the same track on the CPU.
  // The bricks the pool built on the GPU, built again here (bit-equal: pool.buildMajorant's contract).
  const bricks = vdbBrickMajorant(volume.image, { brickLog2: volume.bricks ?? 3, outside: "zero" });
  // Three rays from the camera: at the volume's centre, and at two points off it.
  const targets: Vec3[] = [volume.center, volume.center.map((v, k) => v + [0.17, 0.11, -0.13][k]! * volume.side) as Vec3, volume.center.map((v, k) => v + [-0.21, -0.07, 0.19][k]! * volume.side) as Vec3];
  const pixelsChecked = Math.min(width * height, 128);
  for (const bounds of BOUNDS) {
    const row = { tracks: 0, agree: 0, hits: 0, maxValueError: 0, maxDistanceError: 0 };
    for (const [r, target] of targets.entries()) {
      const toTarget = target.map((v, k) => v - eye[k]!);
      const forward = toTarget.map((v) => v / Math.hypot(...toTarget)) as Vec3; // a unit ray: t is a world distance
      const seed = 41 + r;
      const { pixels } = await render(h, { ...scene, camera: { ...scene.camera, forward }, mode: "ray", bounds, seed }, 1);
      // What the kernel's startWalk does: a world-space ray, on the bricks or (vdbMajorantInitGlobal) on the global bound.
      const walk: VDBMajorantWalkOptions = { outside: "zero", worldToIndex: volume.info.worldToIndex, tMax: 1e30, ...(bounds === "global" ? { mode: "global", valueMax: volume.info.valueMax } : bounds === "nodeMax" ? { mode: "nodeMax" } : {}) };
      for (let p = 0; p < pixelsChecked; p++) {
        const random = kernelRandom(p, 0, seed);
        const through = vdbRatioTrack(volume.image, bricks, eye, forward, { ...walk, sigma, cutoff: SHADOW_CUTOFF, random, maxLookups: MAX_LOOKUPS });
        const hit = vdbDeltaTrack(volume.image, bricks, eye, forward, { ...walk, sigma: Math.max(...sigma), random, maxLookups: MAX_LOOKUPS - through.lookups });
        const q = p * PIXEL_FLOATS;
        const gpuHit = pixels[q + 3]! >= 0;
        row.tracks++;
        if (pixels[q + 4] !== through.steps + hit.steps || pixels[q + 5] !== through.lookups + hit.lookups || gpuHit !== hit.hit) continue;
        row.agree++;
        row.hits += hit.hit ? 1 : 0;
        for (let c = 0; c < 3; c++) row.maxValueError = Math.max(row.maxValueError, Math.abs(pixels[q + c]! - through.value[c]!));
        if (hit.hit) row.maxDistanceError = Math.max(row.maxDistanceError, Math.abs(pixels[q + 3]! - hit.t) / Math.max(1, Math.abs(hit.t)));
      }
    }
    out.twin[bounds] = { ...row, agree: row.agree / row.tracks };
  }

  //* 2. Beer-Lambert on the camera rays.
  for (const [bounds, seed] of [["bricks", 11], ["global", 12], ["nodeMax", 13]] as const) {
    const { pixels } = await render(h, { ...scene, mode: "transmittance", bounds, seed });
    const ratio: [number, number, number][][] = [[], [], []];
    const delta: [number, number, number][] = [];
    // Delta tracking is a coin with P(heads) = T: the binomial variance, with half a count of slack because a rare
    // head may not show in a few samples, plus (1e-3)² for the CPU quadrature and f32. Ratio tracking's values lie
    // in [0, 1] with the same mean, so its variance is at most the coin's.
    const variance = (T: number) => (T * (1 - T) + 0.25 / n) / n + 1e-6;
    for (const ray of rays) {
      const p = ray.index * PIXEL_FLOATS;
      for (let c = 0; c < 3; c++) {
        const T = Math.exp(-sigma[c]! * ray.depth);
        ratio[c]!.push([pixels[p + c]! / n, T, variance(T)]);
      }
      const T = Math.exp(-sigma[0] * ray.depth);
      delta.push([pixels[p + 3]! / n, T, variance(T)]);
    }
    out.beerLambert[bounds] = {
      rays: rays.length,
      ratio: ratio.map(agreement),
      delta: agreement(delta),
      meanTransmittance: rays.reduce((s, r) => s + Math.exp(-sigma[0] * r.depth), 0) / rays.length,
    };
  }
  return out;
}

export async function runChecks(h: CheckHarness): Promise<Checks> {
  const { tracer } = h;
  const n = h.samples;
  const { width, height } = tracer;
  const pixelCount = width * height;
  const grey = thinMedium(h)[0];
  const scene: TraceInput = { ...h.base, sigma: [grey, grey, grey], bounds: "bricks" };

  //* 3. White furnace: radiance 1 from everywhere, nothing absorbed.
  const white: Vec3 = [1, 1, 1];
  const furnaceScene: TraceInput = { ...scene, albedo: 1, sun: [0, 0, 0], sky: { zenith: white, horizon: white, ground: white }, maxScatters: 1024 };
  const furnaceRender = await render(h, { ...furnaceScene, seed: 21 });
  const furnace = { mean: 0, min: Infinity, max: -Infinity, truncated: 0 };
  for (let p = 0; p < furnaceRender.pixels.length; p += PIXEL_FLOATS) {
    const v = (furnaceRender.pixels[p]! + furnaceRender.pixels[p + 1]! + furnaceRender.pixels[p + 2]!) / (3 * n);
    furnace.mean += v / pixelCount;
    furnace.min = Math.min(furnace.min, v);
    furnace.max = Math.max(furnace.max, v);
    furnace.truncated += furnaceRender.pixels[p + 7]! / (n * pixelCount);
  }
  // Coloured: the channels share collisions, so a path's weights vary, and only the mean is 1.
  const coloured = await render(h, { ...furnaceScene, sigma: [grey, grey * 0.6, grey * 0.3], seed: 22 });
  const colouredPairs: [number, number, number][] = [];
  const furnaceColoured = { mean: 0, pooledZ: 0, truncated: 0 };
  for (let p = 0; p < coloured.pixels.length; p += PIXEL_FLOATS) {
    const s = luminanceStats(coloured.pixels, p, n);
    colouredPairs.push([s.mean, 1, s.variance + 1e-10]);
    furnaceColoured.mean += s.mean / pixelCount;
    furnaceColoured.truncated += coloured.pixels[p + 7]! / (n * pixelCount);
  }
  furnaceColoured.pooledZ = agreement(colouredPairs).pooledZ;

  //* 4. The phase function, both shapes.
  const phase = {} as Checks["phase"];
  for (const [name, lobes] of [["dual", { g: 0.8, gBack: -0.3, back: 0.2 }], ["hg", { g: 0.6, gBack: 0, back: 0 }]] as const) {
    const { pixels } = await render(h, { ...scene, phase: lobes, mode: "phase", seed: 51 }, Math.min(n, 8));
    const samples = Math.min(n, 8);
    const moment = (g: number) => (1 + 2 * g * g) / 3; // the mean of cos² under one Henyey-Greenstein lobe
    const meanCos = (1 - lobes.back) * lobes.g + lobes.back * lobes.gBack;
    const expected = [meanCos, (1 - lobes.back) * moment(lobes.g) + lobes.back * moment(lobes.gBack), 1, meanCos];
    const means = [0, 0, 0, 0];
    const squares = [0, 0, 0, 0];
    for (let p = 0; p < pixels.length; p += PIXEL_FLOATS) {
      for (let k = 0; k < 4; k++) {
        const v = pixels[p + k]! / samples;
        means[k]! += v / pixelCount;
        squares[k]! += (v * v) / pixelCount;
      }
    }
    // The pixels are independent estimates: the error of their mean comes from their spread.
    const z = means.map((m, k) => (m - expected[k]!) / Math.sqrt(Math.max(1e-12, squares[k]! - m * m) / (pixelCount - 1)));
    phase[name] = { z, means, expected };
  }

  //* 5. Bricks vs global on the lit scene (a coloured medium): the same image within noise, fewer lookups with bricks.
  const lit: TraceInput = { ...scene, sigma: [grey, grey * 0.6, grey * 0.3], albedo: 0.98 };
  const bricks = await render(h, { ...lit, bounds: "bricks", seed: 31 });
  const global = await render(h, { ...lit, bounds: "global", seed: 32 });
  const pairs: [number, number, number][] = [];
  let meanBricks = 0;
  let meanGlobal = 0;
  for (let p = 0; p < bricks.pixels.length; p += PIXEL_FLOATS) {
    const a = luminanceStats(bricks.pixels, p, n);
    const b = luminanceStats(global.pixels, p, n);
    pairs.push([a.mean, b.mean, a.variance + b.variance + 1e-8]);
    meanBricks += a.mean / pixelCount;
    meanGlobal += b.mean / pixelCount;
  }

  return {
    samples: n,
    size: [width, height],
    furnace,
    furnaceColoured,
    phase,
    unbiased: { ...agreement(pairs), meanBricks, meanGlobal },
    counters: { bricks: bricks.counters, global: global.counters },
  };
}

export interface EnvironmentChecks {
  /** The kernel's map samples against environment.ts's, draw for draw: same texel, radiance, density, direction. */
  twin: { samples: number; agree: number; maxDirError: number; maxPdfError: number };
  /** The same twin on the page's own `.hdr` map (a hosted sky or `?env=`), null when the page bakes its sky. */
  twinMap: { samples: number; agree: number; maxDirError: number; maxPdfError: number; width: number; height: number; sunShare: number } | null;
  /** White furnace under a constant map: light samples and escapes weighted by MIS must still add up to 1. */
  furnace: { mean: number; pooledZ: number; truncated: number };
}

/**
 * EX1f-d: the environment map. `setMap` hands the kernel a map and returns its table (`PathTracer.setEnvironment`);
 * the page's own map is set again afterwards by the caller.
 */
export async function runEnvironmentChecks(h: CheckHarness, setMap: (map: EquirectMap) => EnvironmentTable, pageMap: EquirectMap | null = null): Promise<EnvironmentChecks> {
  const [width, height] = [h.tracer.width, h.tracer.height];
  /** The kernel's light samples (mode 'environment') against environment.ts's, draw for draw. */
  const sampleTwin = async (map: EquirectMap, seed: number) => {
    const table = setMap(map);
    const sampled = await render(h, { ...h.base, mode: "environment", jitter: false, seed, environment: { intensity: 1 } }, 1);
    const twin = { samples: 0, agree: 0, maxDirError: 0, maxPdfError: 0 };
    // the share of draws whose texel is at least 100x the map's mean radiance (a sun, if there is one)
    let mean = 0;
    for (let k = 0; k < map.width * map.height; k++) mean += map.data[k * 4]! / (map.width * map.height);
    let sun = 0;
    for (let p = 0; p < width * height; p++) {
      const rand = kernelRandom(p, 0, seed);
      const cpu = sampleEnvironment(map, table, [rand(), rand(), rand(), rand()]);
      const o = p * PIXEL_FLOATS;
      const dirError = Math.hypot(sampled.pixels[o]! - cpu.dir[0], sampled.pixels[o + 1]! - cpu.dir[1], sampled.pixels[o + 2]! - cpu.dir[2]);
      const pdfError = Math.abs(sampled.pixels[o + 3]! - cpu.pdf) / Math.max(cpu.pdf, 1e-30);
      const radiance = [0, 1, 2].every((c) => sampled.pixels[o + 4 + c] === Math.fround(cpu.radiance[c]!));
      twin.samples++;
      twin.maxDirError = Math.max(twin.maxDirError, dirError);
      twin.maxPdfError = Math.max(twin.maxPdfError, pdfError);
      if (dirError < 1e-4 && pdfError < 1e-5 && radiance) twin.agree++;
      if (cpu.radiance[0] > 100 * mean) sun++;
    }
    return { ...twin, sunShare: sun / twin.samples };
  };
  //* 1. The sampling twin, on a map with a sun (and on the page's own `.hdr`, when it has one).
  const toSun = normalize([0.4, 0.6, -0.5]);
  const map = bakeSky({ width: 96, height: 48, zenith: [0.07, 0.17, 0.5], horizon: [0.38, 0.52, 0.78], ground: [0.1, 0.095, 0.085], toSun, sun: [10, 9.2, 8], sunRadius: 0.04 });
  const baked = await sampleTwin(map, 31);
  const twin = { samples: baked.samples, agree: baked.agree, maxDirError: baked.maxDirError, maxPdfError: baked.maxPdfError };
  const twinMap = pageMap ? { ...(await sampleTwin(pageMap, 37)), width: pageMap.width, height: pageMap.height } : null;
  //* 2. White furnace under a constant map (K6.R2: this is the test that sees a wrong MIS weight).
  const white = { width: 16, height: 8, data: new Float32Array(16 * 8 * 4).fill(1) };
  setMap(white);
  const grey = 4 / (h.volume.side * h.volume.peak);
  const n = h.samples;
  const furnaceRender = await render(h, { ...h.base, sigma: [grey, grey, grey], albedo: 1, sun: [0, 0, 0], maxScatters: 1024, environment: { intensity: 1 }, seed: 33 });
  const pairs: [number, number, number][] = [];
  let mean = 0;
  let truncated = 0;
  for (let p = 0; p < furnaceRender.pixels.length; p += PIXEL_FLOATS) {
    const s = luminanceStats(furnaceRender.pixels, p, n);
    pairs.push([s.mean, 1, s.variance]);
    mean += s.mean / (width * height);
    truncated += furnaceRender.pixels[p + 7]! / (n * width * height);
  }
  return { twin, twinMap, furnace: { mean, pooledZ: agreement(pairs).pooledZ, truncated } };
}

/** The kernel's random stream for (pixel, sample, seed): shader.ts `seedRandom` and `rand`, in 32-bit integers. */
function kernelRandom(pixel: number, sampleIndex: number, seed: number): () => number {
  const mix = (state: number) => Math.imul((state >>> ((state >>> 28) + 4)) ^ state, 277803737) >>> 0;
  const advance = (v: number) => (Math.imul(v, 747796405) + 2891336453) >>> 0;
  const pcg = (v: number) => {
    const w = mix(advance(v));
    return ((w >>> 22) ^ w) >>> 0;
  };
  let state = pcg((pixel + pcg((sampleIndex + pcg(seed)) >>> 0)) >>> 0);
  return () => {
    state = advance(state);
    const w = mix(state);
    return (((w >>> 22) ^ w) >>> 8) / 16777216;
  };
}

/** The mean luminance of a pixel and the variance of that mean, from its sums. */
function luminanceStats(pixels: Float32Array, p: number, n: number): { mean: number; variance: number } {
  const mean = (0.2126 * pixels[p]! + 0.7152 * pixels[p + 1]! + 0.0722 * pixels[p + 2]!) / n;
  return { mean, variance: Math.max(0, pixels[p + 3]! / n - mean * mean) / Math.max(1, n - 1) };
}

/** `values`: (estimate, expected, variance of the estimate). */
function agreement(values: [number, number, number][]): Agreement {
  let abs = 0;
  let sum = 0;
  let variance = 0;
  let outliers = 0;
  for (const [estimate, expected, v] of values) {
    const e = estimate - expected;
    abs += Math.abs(e);
    sum += e;
    variance += v;
    if (Math.abs(e) > 4 * Math.sqrt(v)) outliers++;
  }
  return { count: values.length, meanAbsError: abs / values.length, pooledZ: sum / Math.sqrt(variance), outliers: outliers / values.length };
}

/** The kernel's camera ray through the centre of pixel (x, y) (shader.ts, `trace`). */
function cameraRay(input: TraceInput, x: number, y: number, width: number, height: number): Vec3 {
  const { right, up, forward, tanHalfFov } = input.camera;
  const nx = (((x + 0.5) / width) * 2 - 1) * tanHalfFov * (width / height);
  const ny = (((y + 0.5) / height) * 2 - 1) * tanHalfFov;
  const d = [0, 1, 2].map((k) => forward[k]! + right[k]! * nx - up[k]! * ny);
  const length = Math.hypot(d[0]!, d[1]!, d[2]!);
  return [d[0]! / length, d[1]! / length, d[2]! / length];
}

/**
 * ∫ value along the world ray (o, d) on the CPU: the midpoint rule at a fifth of a voxel over the part of the ray
 * inside the sampler's support box (the index box grown by one voxel; the field is 0 outside it, `outside: 'zero'`).
 */
function densityIntegral(image: Uint32Array, info: VDBGridInfo, o: Vec3, d: Vec3): number {
  const m = info.worldToIndex; // 3 x 4, row-major
  const oi = [0, 1, 2].map((k) => m[4 * k]! * o[0] + m[4 * k + 1]! * o[1] + m[4 * k + 2]! * o[2] + m[4 * k + 3]!);
  const di = [0, 1, 2].map((k) => m[4 * k]! * d[0] + m[4 * k + 1]! * d[1] + m[4 * k + 2]! * d[2]);
  let t0 = 0;
  let t1 = Infinity;
  for (let k = 0; k < 3; k++) {
    const lo = info.indexBBox.min[k]! - 1;
    const hi = info.indexBBox.max[k]! + 1;
    if (Math.abs(di[k]!) < 1e-12) {
      if (oi[k]! < lo || oi[k]! > hi) return 0;
      continue;
    }
    const a = (lo - oi[k]!) / di[k]!;
    const b = (hi - oi[k]!) / di[k]!;
    t0 = Math.max(t0, Math.min(a, b));
    t1 = Math.min(t1, Math.max(a, b));
  }
  if (!(t1 > t0)) return 0;
  const steps = Math.ceil(((t1 - t0) * Math.hypot(di[0]!, di[1]!, di[2]!)) / 0.2);
  const dt = (t1 - t0) / steps;
  let sum = 0;
  for (let i = 0; i < steps; i++) {
    const t = t0 + (i + 0.5) * dt;
    sum += vdbSampleTrilinearCpu(image, [oi[0]! + di[0]! * t, oi[1]! + di[1]! * t, oi[2]! + di[2]! * t], { outside: "zero" });
  }
  return sum * dt; // t is a world distance: the direction was not renormalized in index space
}
