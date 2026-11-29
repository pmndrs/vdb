/**
 * Demo 18's `?test=1` checks (e2e/demo-18.spec.ts reads them from `__DEMO18__.info.checks`). Correctness before
 * looks: a path tracer that is a little wrong still makes a pretty cloud.
 *
 * 1. Beer-Lambert. Along camera rays, the kernel's two trackers estimate the transmittance: ratio tracking (a
 *    weight) and delta tracking (1 when the ray finds no collision). Both must average to exp(-∫ σ) of the same
 *    ray, which the page integrates on the CPU with the tools' sampler (`vdbSampleTrilinearCpu`, the twin of the
 *    kernel's `vdbSample`). Run with brick bounds and with the global bound.
 * 2. White furnace. Albedo 1, no sun, a sky of radiance 1 everywhere: no energy is made or lost, so every path
 *    that is not cut short returns exactly 1.
 * 3. Bricks vs global. The bound changes the cost, never the expected image: two renders with independent random
 *    numbers must agree within their noise, and the bricks must need fewer lookups.
 *
 * The estimates are noisy, so each comparison is a z-score against the estimate's own standard error: the page
 * reports the pooled score of the whole image (sum of errors over the root of the summed variances; a bias moves
 * it far past 4) and the share of pixels past 4 sigma (a few are expected by chance).
 */
import { vdbSampleTrilinearCpu } from "@pmndrs/vdb/tools";
import type { VDBGridInfo } from "@pmndrs/vdb";
import { PIXEL_FLOATS } from "./shader.js";
import type { PathCounters, PathTracer, TraceInput, Vec3 } from "./tracer.js";

export interface CheckHarness {
  tracer: PathTracer;
  volume: { image: Uint32Array; info: VDBGridInfo; side: number; peak: number };
  /** The page's own scene (camera, sun, sky). */
  base: TraceInput;
  /** Samples per pixel of each render. */
  samples: number;
  setBounds(bounds: "bricks" | "global"): void;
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

export interface Checks {
  samples: number;
  size: [number, number];
  beerLambert: Record<"bricks" | "global", { rays: number; ratio: Agreement; delta: Agreement; meanTransmittance: number }>;
  furnace: { mean: number; min: number; max: number; truncated: number };
  unbiased: Agreement & { meanBricks: number; meanGlobal: number };
  counters: Record<"bricks" | "global", PathCounters>;
}

interface Render {
  /** `PIXEL_FLOATS` per pixel: the sums over `samples`. */
  pixels: Float32Array;
  counters: PathCounters;
}

export async function runChecks(h: CheckHarness): Promise<Checks> {
  const { tracer, samples } = h;
  const n = samples;

  async function render(input: TraceInput): Promise<Render> {
    tracer.reset();
    const total: PathCounters = { steps: 0, lookups: 0, scatters: 0, truncated: 0 };
    for (let i = 0; i < n; i++) {
      const c = await h.sample(input);
      for (const k of Object.keys(total) as (keyof PathCounters)[]) total[k] += c[k] / n;
    }
    return { pixels: await tracer.readAccumulation(), counters: total };
  }

  // A medium thin enough that light gets through the middle of the volume (optical depth 5 at its peak).
  const sigma = 5 / (h.volume.side * h.volume.peak);
  const scene: TraceInput = { ...h.base, sigma };

  //* 1. Beer-Lambert: the CPU's transmittance of a grid of camera rays (through pixel centres).
  const { width, height } = tracer;
  const stride = Math.max(1, Math.round(Math.sqrt((width * height) / 96)));
  const rays: { index: number; expected: number }[] = [];
  for (let y = stride >> 1; y < height; y += stride) {
    for (let x = stride >> 1; x < width; x += stride) {
      const d = cameraRay(scene, x, y, width, height);
      rays.push({ index: y * width + x, expected: Math.exp(-opticalDepth(h.volume.image, h.volume.info, scene.camera.eye, d, sigma)) });
    }
  }
  const beerLambert = {} as Checks["beerLambert"];
  for (const [bounds, seed] of [["bricks", 11], ["global", 12]] as const) {
    h.setBounds(bounds);
    const { pixels } = await render({ ...scene, mode: "transmittance", jitter: false, seed });
    const ratio: [number, number, number][] = [];
    const delta: [number, number, number][] = [];
    for (const ray of rays) {
      const p = ray.index * PIXEL_FLOATS;
      // Delta tracking is a coin with P(heads) = T: the binomial variance, with half a count of slack because a
      // rare head may not show in a few samples, plus (1e-3)² for the CPU quadrature and f32. Ratio tracking's
      // values lie in [0, 1] with the same mean, so its variance is at most the coin's (and equals it where the
      // bound is tight, as inside a uniform fog: every tentative collision there is a real one).
      const variance = (ray.expected * (1 - ray.expected) + 0.25 / n) / n + 1e-6;
      ratio.push([pixels[p]! / n, ray.expected, variance]);
      delta.push([pixels[p + 1]! / n, ray.expected, variance]);
    }
    beerLambert[bounds] = { rays: rays.length, ratio: agreement(ratio), delta: agreement(delta), meanTransmittance: rays.reduce((s, r) => s + r.expected, 0) / rays.length };
  }

  //* 2. White furnace (bricks): radiance 1 from everywhere, nothing absorbed.
  h.setBounds("bricks");
  const white: Vec3 = [1, 1, 1];
  const furnaceRender = await render({ ...scene, albedo: 1, sun: [0, 0, 0], sky: { zenith: white, horizon: white, ground: white }, maxScatters: 1024, seed: 21 });
  const furnace = { mean: 0, min: Infinity, max: -Infinity, truncated: 0 };
  for (let p = 0; p < furnaceRender.pixels.length; p += PIXEL_FLOATS) {
    const v = (furnaceRender.pixels[p]! + furnaceRender.pixels[p + 1]! + furnaceRender.pixels[p + 2]!) / (3 * n);
    furnace.mean += v / (width * height);
    furnace.min = Math.min(furnace.min, v);
    furnace.max = Math.max(furnace.max, v);
    furnace.truncated += furnaceRender.pixels[p + 7]! / (n * width * height);
  }

  //* 3. Bricks vs global on the lit scene: the same image within noise, fewer lookups with bricks.
  const lit: TraceInput = { ...scene, albedo: 0.98 };
  const bricks = await render({ ...lit, seed: 31 });
  h.setBounds("global");
  const global = await render({ ...lit, seed: 32 });
  h.setBounds("bricks");
  const pairs: [number, number, number][] = [];
  let meanBricks = 0;
  let meanGlobal = 0;
  for (let p = 0; p < bricks.pixels.length; p += PIXEL_FLOATS) {
    const a = luminanceStats(bricks.pixels, p, n);
    const b = luminanceStats(global.pixels, p, n);
    pairs.push([a.mean, b.mean, a.variance + b.variance + 1e-8]);
    meanBricks += a.mean / (width * height);
    meanGlobal += b.mean / (width * height);
  }

  return {
    samples: n,
    size: [width, height],
    beerLambert,
    furnace,
    unbiased: { ...agreement(pairs), meanBricks, meanGlobal },
    counters: { bricks: bricks.counters, global: global.counters },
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
 * ∫ σ along the world ray (o, d) on the CPU: the midpoint rule at a fifth of a voxel over the part of the ray inside
 * the sampler's support box (the index box grown by one voxel; the field is 0 outside it, `outside: 'zero'`).
 */
function opticalDepth(image: Uint32Array, info: VDBGridInfo, o: Vec3, d: Vec3, sigma: number): number {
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
  return sum * dt * sigma; // t is a world distance: the direction was not renormalized in index space
}
