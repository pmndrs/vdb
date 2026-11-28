/**
 * K6.R2: importance sampling of the reference's equirect environment map (next-event estimation of the map, combined
 * with the phase-sampled escape by multiple importance sampling; `VDBReferenceSettings.environmentSampling`).
 *
 * The map is read nearest (`vdbRefEnvironmentRadiance`: texel x = ⌊u·W⌋, u = atan2(m.z, m.x)/2π + ½; row y = ⌊(1 − v)·H⌋,
 * v = asin(m.y)/π + ½, m = R·d), so it is piecewise constant over texels, and a texel is uniform in solid angle in
 * (azimuth, sin latitude): its solid angle is Ω = (2π / W)·(s_y − s_{y+1}) with s_y = sin(π(½ − y/H)) the sine of its
 * top edge's latitude. Sampling picks a row from the marginal and a column from the row's conditional distribution of
 * luminance × Ω (piecewise constant, so the texel's probability is P = P(y)·P(x | y)), then a direction uniform in the
 * texel's solid angle: azimuth uniform in the column, sin latitude uniform in the row. The density per steradian is
 * P / Ω, exactly (no sin θ approximation).
 *
 * Everything the sampler reads is in one r32float table the GPU kernel reads too (`core/reference/renderer.ts` uploads
 * `data`): rows 0 … H − 1 the conditional CDFs C_y[0 … W], row H the marginal M[0 … H], row H + 1 cos φ and row H + 2
 * sin φ of the column edges φ_x = 2π(x/W − ½) (x = 0 … W), row H + 3 the row edges s_y (y = 0 … H), row H + 4 each
 * row's texel solid angle Ω_y (from f64 edges: the f32 difference of two edges near a pole loses digits); width
 * max(W, H) + 1. Both sides read these f32 numbers, so the twin and the kernel pick the same texels. The kernel turns
 * the column edge by the in-texel angle with a polynomial (WGSL `sin`/`cos` are only accurate to 2^-11, a third of a
 * 4096-wide map's texel); the twin uses `Math.cos` / `Math.sin`.
 */

import type { VDBRefVec3, VDBReferenceEquirect } from "./scene.js";

/** The sampling table of an equirect map ({@link vdbReferenceEnvironmentSampler}). */
export interface VDBReferenceEnvironmentSampler {
  /** The map's size. */
  width: number;
  height: number;
  /** The table's size: max(W, H) + 1 by H + 5. */
  tableWidth: number;
  tableHeight: number;
  /** r32float rows (see the file comment), x fastest. */
  data: Float32Array;
  /** Σ luminance × Ω over the texels (0: nothing to sample; the map is then gathered by escapes only). */
  total: number;
}

const LUMA = [0.2126, 0.7152, 0.0722] as const;
const cache = new WeakMap<VDBReferenceEquirect, VDBReferenceEnvironmentSampler>();

/**
 * The sampling table of `map` (cached per map object). Weights: luminance (≥ 0) × the texel's solid angle; a row with
 * no light gets a uniform conditional (never picked: its marginal interval is empty).
 */
export function vdbReferenceEnvironmentSampler(map: VDBReferenceEquirect): VDBReferenceEnvironmentSampler {
  const hit = cache.get(map);
  if (hit) return hit;
  const W = map.width;
  const H = map.height;
  const tw = Math.max(W, H) + 1;
  const th = H + 5;
  const data = new Float32Array(tw * th);
  const rowEdge = (y: number) => (y === 0 ? 1 : y === H ? -1 : Math.sin(Math.PI * (0.5 - y / H)));
  const rowWeight = new Float64Array(H);
  const acc = new Float64Array(W + 1);
  for (let y = 0; y < H; y++) {
    const omega = ((2 * Math.PI) / W) * (rowEdge(y) - rowEdge(y + 1));
    data[(H + 4) * tw + y] = omega;
    acc[0] = 0;
    for (let x = 0; x < W; x++) {
      const k = (y * W + x) * 4;
      const l = Math.max(0, LUMA[0] * map.data[k]! + LUMA[1] * map.data[k + 1]! + LUMA[2] * map.data[k + 2]!);
      acc[x + 1] = acc[x]! + l;
    }
    const sum = acc[W]!;
    rowWeight[y] = sum * omega;
    for (let x = 0; x <= W; x++) data[y * tw + x] = sum > 0 ? acc[x]! / sum : x / W;
    data[y * tw + W] = 1;
  }
  let total = 0;
  for (let y = 0; y < H; y++) total += rowWeight[y]!;
  let m = 0;
  for (let y = 0; y <= H; y++) {
    data[H * tw + y] = total > 0 ? m / total : y / H;
    if (y < H) m += rowWeight[y]!;
  }
  data[H * tw + H] = 1;
  for (let x = 0; x <= W; x++) {
    const phi = 2 * Math.PI * (x / W - 0.5);
    data[(H + 1) * tw + x] = Math.cos(phi);
    data[(H + 2) * tw + x] = Math.sin(phi);
  }
  for (let y = 0; y <= H; y++) data[(H + 3) * tw + y] = rowEdge(y);
  const s: VDBReferenceEnvironmentSampler = { width: W, height: H, tableWidth: tw, tableHeight: th, data, total };
  cache.set(map, s);
  return s;
}

/** The interval j with t[j] ≤ xi < t[j + 1] of the increasing table t[0 … n] (binary search, as the phase table's). */
function search(data: Float32Array, base: number, n: number, xi: number): number {
  let lo = 0;
  let hi = n;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (data[base + mid]! <= xi) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * The density per steradian of texel (x, y): P(y)·P(x | y) / Ω. The mutation `env-pdf` uses every texel's mean solid
 * angle 4π / (W·H) instead of its own (a forgotten latitude Jacobian).
 */
export function vdbRefEnvTexelPdf(s: VDBReferenceEnvironmentSampler, x: number, y: number, mutate?: string): number {
  const { width: W, height: H, tableWidth: tw, data } = s;
  const py = data[H * tw + y + 1]! - data[H * tw + y]!;
  const px = data[y * tw + x + 1]! - data[y * tw + x]!;
  const omega = mutate === "env-pdf" ? (4 * Math.PI) / (W * H) : data[(H + 4) * tw + y]!;
  return omega > 0 ? (py * px) / omega : 0;
}

/** The texel (x, y) the radiance lookup reads in world direction `d` (`vdbRefEnvironmentRadiance`'s mapping). */
export function vdbRefEnvTexelOf(map: VDBReferenceEquirect, d: readonly number[]): [number, number] {
  const r = map.rotation;
  const m = r ? [r[0]! * d[0]! + r[1]! * d[1]! + r[2]! * d[2]!, r[3]! * d[0]! + r[4]! * d[1]! + r[5]! * d[2]!, r[6]! * d[0]! + r[7]! * d[1]! + r[8]! * d[2]!] : d;
  const u = Math.atan2(m[2]!, m[0]!) / (2 * Math.PI) + 0.5;
  const v = Math.asin(Math.min(Math.max(m[1]!, -1), 1)) / Math.PI + 0.5;
  const x = Math.min(Math.max(Math.floor(u * map.width), 0), map.width - 1);
  const y = Math.min(Math.max(Math.floor((1 - v) * map.height), 0), map.height - 1);
  return [x, y];
}

/** The density per steradian with which {@link vdbRefEnvSample} picks world direction `d` (0 when the sampler is empty). */
export function vdbRefEnvPdf(map: VDBReferenceEquirect, s: VDBReferenceEnvironmentSampler, d: readonly number[], mutate?: string): number {
  if (!(s.total > 0)) return 0;
  const [x, y] = vdbRefEnvTexelOf(map, d);
  return vdbRefEnvTexelPdf(s, x, y, mutate);
}

/**
 * Sample a world direction from the map with xi ∈ [0, 1)⁴ (row, column, azimuth in the texel, sin latitude in the
 * texel): the direction, the sampled texel's radiance (× `intensity`) and its density per steradian. The estimate
 * uses the SAMPLED texel's radiance and density (the kernel's direction can stray across a texel edge by rounding; the
 * texel is what was sampled).
 */
export function vdbRefEnvSample(map: VDBReferenceEquirect, s: VDBReferenceEnvironmentSampler, xi: readonly number[], mutate?: string): { dir: VDBRefVec3; radiance: VDBRefVec3; pdf: number; texel: [number, number] } {
  const { width: W, height: H, tableWidth: tw, data } = s;
  const y = search(data, H * tw, H, xi[0]!);
  const x = search(data, y * tw, W, xi[1]!);
  const a = ((2 * Math.PI) / W) * xi[2]!;
  const c0 = data[(H + 1) * tw + x]!;
  const s0 = data[(H + 2) * tw + x]!;
  const ca = Math.cos(a);
  const sa = Math.sin(a);
  const cphi = c0 * ca - s0 * sa;
  const sphi = s0 * ca + c0 * sa;
  const top = data[(H + 3) * tw + y]!;
  const bottom = data[(H + 3) * tw + y + 1]!;
  const my = bottom + (top - bottom) * xi[3]!;
  const r = Math.sqrt(Math.max(0, 1 - my * my));
  const m = [r * cphi, my, r * sphi];
  const R = map.rotation;
  // d = Rᵀ m (R is orthonormal: the lookup applies m = R d)
  const raw = R ? [R[0]! * m[0]! + R[3]! * m[1]! + R[6]! * m[2]!, R[1]! * m[0]! + R[4]! * m[1]! + R[7]! * m[2]!, R[2]! * m[0]! + R[5]! * m[1]! + R[8]! * m[2]!] : m;
  // unit length again (the f32 column edges are unit only to f32 rounding)
  const len = Math.hypot(raw[0]!, raw[1]!, raw[2]!);
  const dir: VDBRefVec3 = [raw[0]! / len, raw[1]! / len, raw[2]! / len];
  const k = (y * W + x) * 4;
  const scale = map.intensity ?? 1;
  return { dir, radiance: [map.data[k]! * scale, map.data[k + 1]! * scale, map.data[k + 2]! * scale], pdf: vdbRefEnvTexelPdf(s, x, y, mutate), texel: [x, y] };
}

/** The power heuristic's weight (β = 2) of a technique with density `p` against one with density `q`: p² / (p² + q²). */
export function vdbRefMisWeight(p: number, q: number): number {
  // as a ratio at most 1e15, so the GPU's f32 never overflows (a forward Mie peak, u → 0; a texel the map never picks)
  const r = q / Math.max(p, q * 1e-15, 1e-30);
  return 1 / (1 + r * r);
}
