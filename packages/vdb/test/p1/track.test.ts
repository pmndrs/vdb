/**
 * EX1f-b: the public CPU twins of the tracking helpers (`vdbDeltaTrack`, `vdbRatioTrack`) and of the walk
 * (`vdbMajorantWalk`), without a GPU (the GPU parity is e2e/p1-track.spec.ts).
 *
 * - Exact cases: a homogeneous block, where every tentative collision is real, so the collision distance and the
 *   number of random draws are known in closed form.
 * - Beer-Lambert: along rays through a smooth blob, P(delta tracking finds no collision) and the mean of ratio
 *   tracking both equal exp(-sigma ∫ value dt) from a fine quadrature of the tools' sampler, with brick, global and
 *   nodeMax bounds, per channel for a spectral medium, and with the roulette on.
 * - Fail-before: halved brick bounds bias delta tracking far past the gate (ratio tracking stays unbiased under a
 *   too-small majorant wherever it is > 0: CLAUDE.md Traps), and a tracker that skipped the accept draw is caught by
 *   the exact case.
 *
 * Statistical gates are pooled z-scores over many rays (CLAUDE.md "Statistical gates on batch means").
 */
import { describe, expect, it } from "vitest";
import {
  vdbBrickMajorant,
  vdbBuildFromDense,
  vdbDeltaTrack,
  vdbMajorantWalk,
  vdbRatioTrack,
  vdbSampleTrilinearCpu,
  vdbValueRange,
  type VDBBrickMajorant,
  type VDBMajorantWalkOptions,
} from "../../src/tools/index.js";
import { indexBBox, majorantWalk, type Vec3 } from "../../src/tools/internal.js";

const f = Math.fround;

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

/** A smooth blob with a hole, 28 x 24 x 20 voxels at index (3, -2, 5): values in [0, ~1.6], zeros inactive. */
const N: Vec3 = [28, 24, 20];
const ORIGIN: Vec3 = [3, -2, 5];
function blob(): Uint32Array {
  const dense = new Float32Array(N[0] * N[1] * N[2]);
  for (let x = 0; x < N[0]; x++)
    for (let y = 0; y < N[1]; y++)
      for (let z = 0; z < N[2]; z++) {
        const u = (x - 13.5) / 12, v = (y - 11.5) / 10, w = (z - 9.5) / 8;
        const r2 = u * u + v * v + w * w;
        const hole = Math.hypot(x - 18, y - 14, z - 9) < 4 ? 0 : 1;
        dense[(x * N[1] + y) * N[2] + z] = r2 < 1 ? f(1.6 * (1 - r2) * hole * (0.6 + 0.4 * Math.sin(x * 0.9) * Math.cos(z * 0.7))) : 0;
      }
  return vdbBuildFromDense(dense, N, { origin: ORIGIN });
}

interface Ray {
  o: Vec3;
  d: Vec3;
}

/** Rays through the blob's box from outside, unnormalized directions. */
function rays(image: Uint32Array, count: number, seed: number): Ray[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const out: Ray[] = [];
  for (let s = 0; s < count; s++) {
    const target = [0, 1, 2].map((a) => min[a]! + 0.25 * (max[a]! - min[a]!) + r() * 0.5 * (max[a]! - min[a]!)) as Vec3;
    let d: Vec3 = [r() - 0.5, r() - 0.5, r() - 0.5];
    const len = Math.hypot(...d);
    d = d.map((v) => f((v / len) * (0.6 + r()))) as Vec3;
    out.push({ o: target.map((v, a) => f(v - d[a]! * (60 / Math.hypot(...d)))) as Vec3, d });
  }
  return out;
}

/** ∫ value dt along the ray over the support chord: midpoints at a tenth of a voxel. */
function depth(image: Uint32Array, ray: Ray): number {
  const chord = majorantWalk(image, null, ray.o, ray.d, { mode: "global", outside: "zero" })[0];
  if (!chord) return 0;
  const steps = Math.ceil(((chord.t1 - chord.t0) * Math.hypot(...ray.d)) / 0.1);
  const dt = (chord.t1 - chord.t0) / steps;
  let sum = 0;
  for (let i = 0; i < steps; i++) {
    const t = chord.t0 + (i + 0.5) * dt;
    sum += vdbSampleTrilinearCpu(image, [ray.o[0] + ray.d[0] * t, ray.o[1] + ray.d[1] * t, ray.o[2] + ray.d[2] * t], { outside: "zero" });
  }
  return sum * dt;
}

interface Pooled {
  z: number;
  meanAbs: number;
  lookups: number;
}

/** Pooled z of per-ray estimates against their expectations: (estimate, expected, variance of the estimate). */
function pooled(values: [number, number, number][], lookups: number): Pooled {
  let sum = 0, variance = 0, abs = 0;
  for (const [e, x, v] of values) {
    sum += e - x;
    variance += v;
    abs += Math.abs(e - x);
  }
  return { z: sum / Math.sqrt(variance), meanAbs: abs / values.length, lookups };
}

const image = blob();
const bricks = vdbBrickMajorant(image, { brickLog2: 2, outside: "zero" });
const RAYS = rays(image, 24, 7);
const DEPTHS = RAYS.map((ray) => depth(image, ray));
const SIGMA = 0.2;
const SAMPLES = 300;

type Walk = Pick<VDBMajorantWalkOptions, "mode" | "valueMax">;
const WALKS: [string, VDBBrickMajorant | null, Walk][] = [
  ["brick", bricks, {}],
  ["global", null, { mode: "global", valueMax: vdbValueRange(image, { outside: "zero" }).max }],
  ["nodeMax", null, { mode: "nodeMax" }],
];

function deltaRun(majorant: VDBBrickMajorant | null, walk: Walk, seed: number): Pooled {
  const random = rng(seed);
  let lookups = 0;
  const values: [number, number, number][] = RAYS.map((ray, k) => {
    const T = Math.exp(-SIGMA * DEPTHS[k]!);
    let free = 0;
    for (let s = 0; s < SAMPLES; s++) {
      const c = vdbDeltaTrack(image, majorant, ray.o, ray.d, { ...walk, outside: "zero", sigma: SIGMA, random });
      if (!c.hit) free++;
      lookups += c.lookups;
    }
    return [free / SAMPLES, T, (T * (1 - T) + 0.25 / SAMPLES) / SAMPLES + 1e-8];
  });
  return pooled(values, lookups);
}

function ratioRun(majorant: VDBBrickMajorant | null, walk: Walk, seed: number, sigma: number | Vec3 = SIGMA, cutoff = 0): Pooled[] {
  const random = rng(seed);
  const sg = typeof sigma === "number" ? [sigma, sigma, sigma] : sigma;
  let lookups = 0;
  const values: [number, number, number][][] = [[], [], []];
  RAYS.forEach((ray, k) => {
    const sum = [0, 0, 0], sq = [0, 0, 0];
    for (let s = 0; s < SAMPLES; s++) {
      const r = vdbRatioTrack(image, majorant, ray.o, ray.d, { ...walk, outside: "zero", sigma, cutoff, random });
      lookups += r.lookups;
      for (let c = 0; c < 3; c++) {
        sum[c]! += r.value[c]!;
        sq[c]! += r.value[c]! * r.value[c]!;
      }
    }
    for (let c = 0; c < 3; c++) {
      const mean = sum[c]! / SAMPLES;
      values[c]!.push([mean, Math.exp(-sg[c]! * DEPTHS[k]!), Math.max(0, sq[c]! / SAMPLES - mean * mean) / (SAMPLES - 1) + 1e-8]);
    }
  });
  return values.map((v) => pooled(v, lookups));
}

describe("EX1f-b trackers: exact cases", () => {
  // A homogeneous block of 1s, 16³ at the origin. Deep inside, every sample is 1 and the global bound is 1.
  const block = vdbBuildFromDense(new Float32Array(16 * 16 * 16).fill(1), [16, 16, 16]);
  const o: Vec3 = [-10, 7.5, 7.5];
  const d: Vec3 = [1, 0, 0];
  /** A scripted stream that fails when a tracker draws more numbers than listed. */
  const script = (values: number[]) => {
    let i = 0;
    const random = () => {
      if (i >= values.length) throw new Error(`draw ${i + 1} of ${values.length}`);
      return values[i++]!;
    };
    return { random, drawn: () => i };
  };

  it("delta: the first tentative collision is real where the density equals the bound; two draws", () => {
    const walk = vdbMajorantWalk(block, null, o, d, { mode: "global", outside: "zero" });
    expect(walk).toHaveLength(1);
    expect(walk[0]).toMatchObject({ t0: 9, t1: 26, max: 1 }); // the support box [-1, 16] along x
    const sigma = 0.5;
    const u = 0.9; // -log(1 - u) / sigma = 4.6 from t0 = 9: x = 3.6, inside the block's interior
    const s = script([u, 0.999]);
    const c = vdbDeltaTrack(block, null, o, d, { mode: "global", outside: "zero", sigma, random: s.random });
    expect(c).toEqual({ t: f(9 - f(f(Math.log(f(1 - f(u)))) / f(sigma))), density: 1, hit: true, truncated: false, steps: 1, lookups: 1 });
    expect(s.drawn()).toBe(2);
  });

  it("delta: a null collision in the support shell, then an escape", () => {
    // u = 0.2: t = 9 + 0.446 (x = -0.55, the shell: the trilinear sample is 0.446 there); the accept draw 0.9 > 0.446
    // rejects it. The next distance draw jumps past the walk's end: no hit, one lookup, three draws.
    const s = script([0.2, 0.9, 0.9999999]);
    const c = vdbDeltaTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: 0.5, random: s.random });
    expect(c).toEqual({ t: 26, density: 0, hit: false, truncated: false, steps: 1, lookups: 1 });
    expect(s.drawn()).toBe(3);
  });

  it("delta: maxLookups stops at a tentative collision; a missed ray walks nothing", () => {
    const s = script([0.9]);
    const c = vdbDeltaTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: 0.5, random: s.random, maxLookups: 0 });
    expect(c).toMatchObject({ hit: false, truncated: true, lookups: 0, steps: 1 });
    expect(c.t).toBeCloseTo(13.605, 3);
    const miss = vdbDeltaTrack(block, null, [-10, 40, 7.5], d, { mode: "global", outside: "zero", sigma: 0.5, random: script([]).random });
    expect(miss).toEqual({ t: 0, density: 0, hit: false, truncated: false, steps: 0, lookups: 0 });
  });

  it("ratio: a collision at full density zeroes the estimate; the roulette then draws once and stops", () => {
    const s = script([0.9, 0.5]);
    const r = vdbRatioTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: 0.5, random: s.random });
    expect(r).toEqual({ value: [0, 0, 0], truncated: false, steps: 1, lookups: 1 });
    expect(s.drawn()).toBe(2);
  });

  it("ratio: per-channel weights under the largest channel's majorant, and the roulette's rescale", () => {
    // One collision in the interior (v = 1, majorant 1 * 0.5), then the escape. Channels at 0.5, 0.25, 0.125 keep
    // 1 - sigma / 0.5 = 0, 0.5, 0.75 of the estimate.
    const a = vdbRatioTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: [0.5, 0.25, 0.125], random: script([0.9, 0.9999999]).random });
    expect(a).toEqual({ value: [0, 0.5, 0.75], truncated: false, steps: 1, lookups: 1 });
    // cutoff 0.9: the largest channel (0.75) is under it. Survival draw 0.5 * 0.9 < 0.75: rescaled by 0.9 / 0.75.
    const b = vdbRatioTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: [0.5, 0.25, 0.125], cutoff: 0.9, random: script([0.9, 0.5, 0.9999999]).random });
    const g = f(f(0.9) / 0.75);
    expect(b.value).toEqual([0, f(0.5 * g), f(0.9)]); // the largest channel is set to the cutoff exactly
    // Survival draw 0.9 * 0.9 >= 0.75: killed.
    const c = vdbRatioTrack(block, null, o, d, { mode: "global", outside: "zero", sigma: [0.5, 0.25, 0.125], cutoff: 0.9, random: script([0.9, 0.9]).random });
    expect(c.value).toEqual([0, 0, 0]);
  });

  it("worldToIndex: a world-space ray tracks as its index-space image (twin of vdbMajorantInitWorld)", () => {
    // index = 2 * world + (1, -3, 0.5): the world ray below is the index ray (o, d) above, with d doubled.
    const worldToIndex = [2, 0, 0, 1, 0, 2, 0, -3, 0, 0, 2, 0.5];
    const ow: Vec3 = [-5.5, 5.25, 3.5];
    const dw: Vec3 = [1, 0, 0];
    const world = vdbMajorantWalk(block, null, ow, dw, { mode: "global", outside: "zero", worldToIndex });
    const index = vdbMajorantWalk(block, null, o, [2, 0, 0], { mode: "global", outside: "zero" });
    expect(world).toEqual(index);
    expect(world[0]).toMatchObject({ t0: 4.5, t1: 13 }); // world parameters: half the index ones
    const args = { mode: "global", outside: "zero", sigma: 0.5 } as const;
    expect(vdbDeltaTrack(block, null, ow, dw, { ...args, worldToIndex, random: rng(3) })).toEqual(vdbDeltaTrack(block, null, o, [2, 0, 0], { ...args, random: rng(3) }));
    expect(vdbRatioTrack(block, null, ow, dw, { ...args, worldToIndex, random: rng(4) })).toEqual(vdbRatioTrack(block, null, o, [2, 0, 0], { ...args, random: rng(4) }));
    expect(() => vdbMajorantWalk(block, null, ow, dw, { worldToIndex: [1, 0, 0] })).toThrow(/12 numbers/);
  });

  it("mode 'global' ignores brick bounds (twin of vdbMajorantInitGlobal)", () => {
    const m = vdbBrickMajorant(block, { outside: "zero" });
    expect(vdbMajorantWalk(block, m, o, d, { outside: "zero" }).length).toBeGreaterThan(1);
    expect(vdbMajorantWalk(block, m, o, d, { mode: "global", outside: "zero" })).toEqual(vdbMajorantWalk(block, null, o, d, { mode: "global", outside: "zero" }));
  });
});

describe("EX1f-b trackers: Beer-Lambert on a smooth blob (24 rays x 300 samples)", () => {
  it("the rays cross a medium that is neither empty nor opaque", () => {
    const T = DEPTHS.map((x) => Math.exp(-SIGMA * x));
    expect(Math.min(...T)).toBeLessThan(0.3);
    expect(T.reduce((a, b) => a + b, 0) / T.length).toBeGreaterThan(0.15);
    expect(T.reduce((a, b) => a + b, 0) / T.length).toBeLessThan(0.85);
  });

  it.each(WALKS)("%s bounds: delta tracking's escape rate and ratio tracking's mean are the transmittance", (name, majorant, walk) => {
    const delta = deltaRun(majorant, walk, 101);
    const ratio = ratioRun(majorant, walk, 202)[0]!;
    expect(Math.abs(delta.z), `${name} delta z ${delta.z}`).toBeLessThan(4);
    expect(Math.abs(ratio.z), `${name} ratio z ${ratio.z}`).toBeLessThan(4);
    expect(delta.meanAbs).toBeLessThan(0.05);
    expect(ratio.meanAbs).toBeLessThan(0.05);
  });

  it("bricks need fewer lookups than the global bound for the same answer", () => {
    const b = ratioRun(bricks, {}, 303)[0]!;
    const g = ratioRun(null, WALKS[1]![2], 303)[0]!;
    expect(b.lookups).toBeLessThan(g.lookups * 0.8);
  });

  it("spectral: three extinctions under one majorant, each channel unbiased", () => {
    const sigma: Vec3 = [0.35, 0.2, 0.08];
    const runs = ratioRun(bricks, {}, 404, sigma);
    runs.forEach((r, c) => expect(Math.abs(r.z), `channel ${c} z ${r.z}`).toBeLessThan(4));
    // The channels share the tentative collisions of the largest: the lookups equal a grey run at 0.35.
    expect(runs[0]!.lookups).toBe(ratioRun(bricks, {}, 404, 0.35)[0]!.lookups);
  });

  it("the roulette keeps the mean and saves lookups", () => {
    const off = ratioRun(bricks, {}, 505, 1.2)[0]!;
    const on = ratioRun(bricks, {}, 505, 1.2, 0.25)[0]!;
    expect(Math.abs(on.z), `z ${on.z}`).toBeLessThan(4);
    expect(Math.abs(off.z), `z ${off.z}`).toBeLessThan(4);
    expect(on.lookups).toBeLessThan(off.lookups * 0.9);
  });

  it("fail-before: halved brick bounds bias delta tracking (too few tentative collisions)", () => {
    const half: VDBBrickMajorant = { ...bricks, data: bricks.data.map((v) => v * 0.5) };
    const delta = deltaRun(half, {}, 101);
    expect(delta.z).toBeGreaterThan(6);
  });

  it("the collision depth follows the medium: P(collision before t) = 1 - exp(-sigma ∫ value)", () => {
    const k = DEPTHS.indexOf(Math.max(...DEPTHS));
    const ray = RAYS[k]!;
    const chord = majorantWalk(image, null, ray.o, ray.d, { mode: "global", outside: "zero" })[0]!;
    const mid = (chord.t0 + chord.t1) / 2;
    const half = depth(image, { o: ray.o, d: ray.d }) - depth(image, { o: [0, 1, 2].map((a) => ray.o[a]! + ray.d[a]! * mid) as Vec3, d: ray.d });
    const want = 1 - Math.exp(-SIGMA * half);
    const random = rng(606);
    const n = 4000;
    let before = 0;
    for (let s = 0; s < n; s++) {
      const c = vdbDeltaTrack(image, bricks, ray.o, ray.d, { outside: "zero", sigma: SIGMA, random });
      if (c.hit && c.t < mid) before++;
    }
    expect(Math.abs(before / n - want)).toBeLessThan(4 * Math.sqrt((want * (1 - want)) / n) + 1e-3);
  });
});
