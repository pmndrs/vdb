/**
 * K3.7: the CPU twins of the `'levelSet'` WGSL helper (`levelSetHit`,
 * `levelSetGradient`, `levelSetNormal`) and `vdbPointRenderData`.
 *
 * Oracles, independent of the twin's walk:
 * - `levelSetHitReference`: a fixed 1/8-voxel march over the whole support
 *   interval with no skipping and no sphere steps (f64), then 30 bisections;
 * - analytic narrow-band level sets built here (a sphere and a torus, values
 *   `clamp(sdf, -bg, bg)`, interior 8^3 cells as inactive `-bg` lower tiles,
 *   the outside as the `+bg` background, NanoVDB class LevelSet): hits on the
 *   sphere lie at radius R, normals are radial;
 * - the chain rule for the world normal under an anisotropic, rotated map:
 *   `normalize(W^T (q - c))` for the sphere, which a `W` (not transposed) gets
 *   wrong.
 * K6.6: the surface twins (`levelSetPixelUv`, `levelSetViewRay`, `levelSetSurface`, `levelSetNdcDepth`) against
 * three's camera maths (unproject, project) and the analytic sphere.
 * The GPU half runs in e2e/k3-levelset.spec.ts and e2e/k6-surface.spec.ts against these twins.
 */

import { existsSync, readFileSync } from "node:fs";
import { Matrix4, OrthographicCamera, PerspectiveCamera, Vector3, WebGPUCoordinateSystem } from "three";
import { describe, expect, it } from "vitest";
import {
  levelSetNdcDepth,
  levelSetPixelUv,
  levelSetSurface,
  levelSetViewRay,
  vdbBuildFromLeavesDetailed,
  buildFromVdb,
  VDB_FLOAT_LEAF_CODEC,
  levelSetGradient,
  levelSetHit,
  levelSetHitReference,
  levelSetNormal,
  parseVdb,
  vdbPointRenderData,
  vdbQuantize,
  vdbReadValueF32Cpu,
  type VdbPointDataGrid,
  type VdbPointList,
} from "../../src/tools/internal.js";

type V3 = [number, number, number];

/** A narrow-band level set of `sdf` (index units in, index units out; stored as world = index * voxelSize). */
function buildLevelSet(sdf: (p: V3) => number, lo: V3, hi: V3, voxelSize = 0.05, band = 3): Uint32Array {
  const bg = band * voxelSize;
  const leaves = [];
  const tiles = [];
  const a = lo.map((v) => Math.floor(v / 8) * 8) as V3;
  const b = hi.map((v) => Math.ceil(v / 8) * 8) as V3;
  for (let x = a[0]; x < b[0]; x += 8) {
    for (let y = a[1]; y < b[1]; y += 8) {
      for (let z = a[2]; z < b[2]; z += 8) {
        const values = new Float32Array(512);
        const valueMask = new Uint32Array(16);
        let active = 0;
        let inside = 0;
        for (let n = 0; n < 512; n++) {
          const d = sdf([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)]) * voxelSize;
          values[n] = Math.min(bg, Math.max(-bg, d));
          if (Math.abs(d) < bg) {
            valueMask[n >> 5]! |= 1 << (n & 31);
            active++;
          } else if (d < 0) inside++;
        }
        if (active > 0) leaves.push({ origin: [x, y, z] as V3, values, valueMask });
        else if (inside === 512) tiles.push({ origin: [x, y, z] as V3, dim: 8, value: -bg, active: false });
      }
    }
  }
  return vdbBuildFromLeavesDetailed(leaves, VDB_FLOAT_LEAF_CODEC, { voxelSize, background: bg, gridClass: "LevelSet", tiles }).image;
}

const C: V3 = [3.3, -2.6, 1.7];
const R = 21.5;
const sphereSdf = (p: V3) => Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R;
const SPHERE = buildLevelSet(sphereSdf, [-24, -30, -24], [30, 24, 30]);
const torusSdf = (p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - 16, p[1]) - 5.5;
const TORUS = buildLevelSet(torusSdf, [-28, -12, -28], [28, 12, 28]);
const VOXEL = 0.05;

/** Deterministic rays from a sphere of radius `far` around `centre` toward points near it. */
function rays(count: number, centre: V3, far: number, spread: number, seed = 7): { o: V3; d: V3 }[] {
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
  const out = [];
  for (let i = 0; i < count; i++) {
    const th = rnd() * Math.PI * 2;
    const ph = Math.acos(2 * rnd() - 1);
    const o: V3 = [centre[0] + far * Math.sin(ph) * Math.cos(th), centre[1] + far * Math.sin(ph) * Math.sin(th), centre[2] + far * Math.cos(ph)];
    const t = [0, 1, 2].map((k) => centre[k]! + (rnd() - 0.5) * spread);
    const d = t.map((v, k) => v - o[k]!);
    const l = Math.hypot(d[0]!, d[1]!, d[2]!);
    out.push({ o, d: d.map((v) => v / l) as V3 });
  }
  return out;
}

const angleDeg = (a: readonly number[], b: readonly number[]) => {
  const c = (a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!) / (Math.hypot(a[0]!, a[1]!, a[2]!) * Math.hypot(b[0]!, b[1]!, b[2]!));
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
};

describe("levelSetHit (twin of vdbLevelSetHit)", () => {
  for (const [name, image, centre] of [
    ["sphere", SPHERE, C],
    ["torus", TORUS, [0, 0, 0] as V3],
  ] as const) {
    it(`${name}: finds the brute-force oracle's first crossing on 1,500 rays`, () => {
      let hits = 0;
      let maxDt = 0;
      let skipped = 0;
      for (const { o, d } of rays(1500, centre, 60, 50)) {
        const twin = levelSetHit(image, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
        const ref = levelSetHitReference(image, o, d, [0, 1e30]);
        expect(twin.hit, JSON.stringify({ o, d, twin, ref })).toBe(ref.hit);
        skipped += twin.skipped;
        if (!twin.hit) continue;
        hits++;
        maxDt = Math.max(maxDt, Math.abs(twin.t - ref.t));
      }
      expect(hits).toBeGreaterThan(400);
      expect(maxDt).toBeLessThan(1e-3);
      // The HDDA skipped tile and background cells (the reason for the walk).
      expect(skipped).toBeGreaterThan(200);
    });
  }

  it("sphere: hits lie on radius R, normals are radial (analytic oracle)", () => {
    let maxR = 0;
    let maxA = 0;
    for (const { o, d } of rays(500, C, 60, 30, 11)) {
      const h = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
      if (!h.hit) continue;
      const p: V3 = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
      maxR = Math.max(maxR, Math.abs(Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R));
      const n = levelSetNormal(SPHERE, p, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
      maxA = Math.max(maxA, angleDeg(n, [p[0] - C[0], p[1] - C[1], p[2] - C[2]]));
    }
    expect(maxR).toBeLessThan(0.02);
    expect(maxA).toBeLessThan(0.5);
  });

  it("starts inside: the first sample is the hit; the sample cap misses; a ray past the box misses", () => {
    const inside = levelSetHit(SPHERE, C, [1, 0, 0], [0, 1e30], { sdfToIndex: 1 / VOXEL });
    expect(inside).toMatchObject({ hit: true, t: 0, samples: 1 });
    expect(levelSetHit(SPHERE, [3.3, -2.6, -80], [0, 0, 1], [0, 1e30], { sdfToIndex: 1 / VOXEL, maxSamples: 2 }).hit).toBe(false);
    expect(levelSetHit(SPHERE, [3.3, -2.6, -80], [0, 0, 1], [0, 1e30], { sdfToIndex: 1 / VOXEL }).hit).toBe(true);
    expect(levelSetHit(SPHERE, [100, 100, 100], [1, 0, 0], [0, 1e30])).toMatchObject({ hit: false, samples: 0 });
    // A t interval that ends before the surface misses.
    expect(levelSetHit(SPHERE, [3.3, -2.6, -80], [0, 0, 1], [0, 40], { sdfToIndex: 1 / VOXEL }).hit).toBe(false);
  });

  it("deep inside (all-inside tiles around the start): hits at the first sample, never skips inside tiles", () => {
    const big = buildLevelSet((p) => Math.hypot(p[0], p[1], p[2]) - 45, [-50, -50, -50], [50, 50, 50]);
    for (const d of [[1, 0, 0], [0.6, 0.8, 0], [-0.48, 0.6, 0.64]] as V3[]) {
      expect(levelSetHit(big, [1.5, -2.5, 0.5], d, [0, 1e30], { sdfToIndex: 1 / VOXEL })).toMatchObject({ hit: true, t: 0, samples: 1, skipped: 0 });
    }
  });

  it("the step scale only changes the cost: sdfToIndex 1 (a minimum-step march) finds the same crossings", () => {
    for (const { o, d } of rays(200, C, 60, 30, 3)) {
      const fast = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
      const slow = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1, maxSamples: 4096 });
      expect(slow.hit).toBe(fast.hit);
      if (fast.hit) {
        expect(Math.abs(slow.t - fast.t)).toBeLessThan(1e-3);
        expect(slow.samples).toBeGreaterThanOrEqual(fast.samples);
      }
    }
  });
});

describe("K3.7b: quantized level sets (Fp8, FpN) through the tracer twin", () => {
  // Fp8 leaves: per-leaf quantum (max - min) / 255 over a +-3-voxel band, so a value is off by <= 6 / 510 voxels;
  // FpN at a tolerance of 0.02 voxels. Tiles and the background stay f32, so the HDDA skip is unchanged.
  const FP8 = vdbQuantize(SPHERE, "fp8");
  const FPN = vdbQuantize(SPHERE, "fpn", 0.02 * VOXEL);
  const TORUS_FP8 = vdbQuantize(TORUS, "fp8");

  it("quantized images are smaller than the float one", () => {
    expect(FP8.byteLength).toBeLessThan(SPHERE.byteLength);
    expect(FPN.byteLength).toBeLessThan(SPHERE.byteLength);
  });

  for (const [name, image, centre] of [
    ["sphere fp8", FP8, C],
    ["sphere fpn", FPN, C],
    ["torus fp8", TORUS_FP8, [0, 0, 0] as V3],
  ] as const) {
    it(`${name}: the twin finds the brute-force oracle's crossing of the same quantized field`, () => {
      let hits = 0;
      let maxDt = 0;
      for (const { o, d } of rays(800, centre, 60, 50, 13)) {
        const twin = levelSetHit(image, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
        const ref = levelSetHitReference(image, o, d, [0, 1e30]);
        expect(twin.hit, JSON.stringify({ o, d, twin, ref })).toBe(ref.hit);
        if (!twin.hit) continue;
        hits++;
        maxDt = Math.max(maxDt, Math.abs(twin.t - ref.t));
      }
      expect(hits).toBeGreaterThan(200);
      expect(maxDt).toBeLessThan(1e-3);
    });
  }

  it("fp8 / fpn sphere: hits stay on radius R within the quantization error, normals radial, hits near the float ones", () => {
    for (const [image, bound] of [
      [FP8, 0.02 + 6 / 510],
      [FPN, 0.02 + 0.02],
    ] as const) {
      let maxR = 0;
      let maxA = 0;
      let maxVsFloat = 0;
      let flagsDiffer = 0;
      for (const { o, d } of rays(500, C, 60, 30, 11)) {
        const h = levelSetHit(image, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
        const f = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
        if (h.hit !== f.hit) flagsDiffer++;
        if (!h.hit) continue;
        const p: V3 = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
        maxR = Math.max(maxR, Math.abs(Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R));
        maxA = Math.max(maxA, angleDeg(levelSetNormal(image, p, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]), [p[0] - C[0], p[1] - C[1], p[2] - C[2]]));
        if (f.hit) maxVsFloat = Math.max(maxVsFloat, Math.abs(h.t - f.t));
      }
      // Grazing rays may flip: a crossing within the error of tangency.
      expect(flagsDiffer).toBeLessThanOrEqual(2);
      expect(maxR).toBeLessThan(bound);
      expect(maxA).toBeLessThan(2);
      expect(maxVsFloat).toBeLessThan(0.5);
    }
  });
});

describe("levelSetNormal (twin of vdbLevelSetNormal)", () => {
  it("is W^T times the index gradient: the sphere seen through a rotated, anisotropic map", () => {
    // world -> index: W = rotation * diag(1, 2, 0.5), plus a translation.
    const c = Math.cos(0.7);
    const s = Math.sin(0.7);
    const rot = [c, -s, 0, s, c, 0, 0, 0, 1];
    const diag = [1, 2, 0.5];
    const W = [0, 1, 2].map((r) => [0, 1, 2].map((k) => rot[r * 3 + k]! * diag[k]!));
    const worldToIndex = [...W[0]!, 4, ...W[1]!, -3, ...W[2]!, 2];
    let maxA = 0;
    let checked = 0;
    for (const { o, d } of rays(300, C, 60, 30, 5)) {
      const h = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
      if (!h.hit) continue;
      const q: V3 = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
      const n = levelSetNormal(SPHERE, q, worldToIndex);
      const g = [q[0] - C[0], q[1] - C[1], q[2] - C[2]];
      const expected = [0, 1, 2].map((k) => W[0]![k]! * g[0]! + W[1]![k]! * g[1]! + W[2]![k]! * g[2]!);
      maxA = Math.max(maxA, angleDeg(n, expected));
      checked++;
    }
    expect(checked).toBeGreaterThan(100);
    expect(maxA).toBeLessThan(0.5);
  });

  it("the gradient is in SDF units per voxel and the normal falls back to +y for a zero gradient", () => {
    const g = levelSetGradient(SPHERE, [C[0] + R, C[1], C[2]]);
    expect(g[0]).toBeCloseTo(VOXEL, 3);
    expect(Math.abs(g[1]) + Math.abs(g[2])).toBeLessThan(1e-3);
    // Far outside: every tap is the background, the gradient is 0.
    expect(levelSetNormal(SPHERE, [200, 200, 200], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])).toEqual([0, 1, 0]);
  });
});

describe("levelSetGradient with h <= 0: the trilinear cell's exact gradient (G13c-a, twin of vdbLevelSetGradient)", () => {
  /** Oracle: the partial derivatives of the trilinear interpolant of the cell's 8 taps, f64, from the textbook formula. */
  const cellGradient = (image: Uint32Array, p: readonly number[]): V3 => {
    const b = p.map(Math.floor) as V3;
    const [u, v, w] = [p[0]! - b[0], p[1]! - b[1], p[2]! - b[2]];
    const c = (i: number, j: number, k: number) => vdbReadValueF32Cpu(image, [b[0] + i, b[1] + j, b[2] + k]);
    let gx = 0;
    let gy = 0;
    let gz = 0;
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        for (let k = 0; k < 2; k++) {
          const wx = i ? u : 1 - u;
          const wy = j ? v : 1 - v;
          const wz = k ? w : 1 - w;
          const val = c(i, j, k);
          gx += (i ? 1 : -1) * wy * wz * val;
          gy += (j ? 1 : -1) * wx * wz * val;
          gz += (k ? 1 : -1) * wx * wy * val;
        }
      }
    }
    return [gx, gy, gz];
  };

  it("equals the oracle at 2,000 points in the torus's band (f32 rounding only)", () => {
    let s = 11;
    const rnd = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
    let worst = 0;
    let checked = 0;
    while (checked < 2000) {
      const p: V3 = [(rnd() - 0.5) * 50, (rnd() - 0.5) * 22, (rnd() - 0.5) * 50];
      if (Math.abs(torusSdf(p)) > 2) continue;
      const q = p.map((x) => Math.fround(x)) as V3;
      const g = levelSetGradient(TORUS, q, 0);
      const e = cellGradient(TORUS, q);
      worst = Math.max(worst, Math.hypot(g[0] - e[0], g[1] - e[1], g[2] - e[2]) / Math.max(Math.hypot(...e), 1e-6));
      checked++;
    }
    expect(worst).toBeLessThan(1e-5);
    // A negative step means the same.
    expect(levelSetGradient(TORUS, [16.3, 0.4, 2.2], -1)).toEqual(levelSetGradient(TORUS, [16.3, 0.4, 2.2], 0));
  });

  it("never faces away from the ray at the trace's hit (the surface the trace found), sphere and torus", () => {
    const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    for (const [image, centre] of [
      [SPHERE, C],
      [TORUS, [0, 0, 0] as V3],
    ] as const) {
      let hits = 0;
      let worstCell = -1;
      for (const { o, d } of rays(800, centre, 60, 40, 13)) {
        const h = levelSetHit(image, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
        if (!h.hit) continue;
        hits++;
        const q: V3 = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
        const n = levelSetNormal(image, q, I, 0);
        worstCell = Math.max(worstCell, n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
      }
      expect(hits).toBeGreaterThan(300);
      // The trilinear value falls through 0 along d at the crossing, so its gradient has d . n <= 0 (f32 slack).
      expect(worstCell).toBeLessThan(1e-3);
    }
  });

  it("is radial on the sphere to within the trilinear facets, and levelSetSurface takes normalStep 0", () => {
    let worst = 0;
    for (const { o, d } of rays(300, C, 60, 30, 5)) {
      const h = levelSetHit(SPHERE, o, d, [0, 1e30], { sdfToIndex: 1 / VOXEL });
      if (!h.hit) continue;
      const q: V3 = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
      worst = Math.max(worst, angleDeg(levelSetNormal(SPHERE, q, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], 0), [q[0] - C[0], q[1] - C[1], q[2] - C[2]]));
    }
    expect(worst).toBeLessThan(3);
    const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    const ray = { origin: [C[0] - 40, C[1] + 3.3, C[2] + 2.1] as V3, dir: [1, 0, 0] as V3, span: [0, 1e30] as [number, number] };
    const s = levelSetSurface(SPHERE, ray, I, new Matrix4().elements, { sdfToIndex: 1 / VOXEL, normalStep: 0 });
    expect(s.hit).toBe(true);
    expect(s.normal).toEqual(levelSetNormal(SPHERE, s.world, I, 0));
  });
});

const TEAPOT = new URL("../../../../fixtures/vdb-samples/utahteapot.vdb", import.meta.url);
const SPHERE_POINTS = new URL("../../../../fixtures/vdb-samples/sphere_points.vdb", import.meta.url);
const read = (u: URL) => {
  const b = readFileSync(u);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};

describe.skipIf(!existsSync(TEAPOT))("utahteapot.vdb (asset)", () => {
  it("the twin matches the brute-force oracle on 300 rays", () => {
    const grid = parseVdb(read(TEAPOT)).grids.find((g) => g.valueType === "float")!;
    const image = buildFromVdb(grid);
    let hits = 0;
    for (const { o, d } of rays(300, [-10, 0, 0], 900, 600)) {
      const twin = levelSetHit(image, o, d, [0, 1e30], { sdfToIndex: 1 / grid.transform.voxelSize[0] });
      const ref = levelSetHitReference(image, o, d, [0, 1e30]);
      expect(twin.hit).toBe(ref.hit);
      if (twin.hit) {
        hits++;
        expect(Math.abs(twin.t - ref.t)).toBeLessThan(2e-3);
      }
    }
    expect(hits).toBeGreaterThan(100);
  }, 60_000);
});

describe("vdbPointRenderData (his createPointData)", () => {
  /** A stand-in point grid: n points, Cd = (i, 2i, 3i) / n, 4 points per active voxel, voxel size 0.5. */
  function fakeGrid(n: number, withColor = true): VdbPointDataGrid {
    const positions = Float32Array.from({ length: n * 3 }, (_, k) => k);
    const list: VdbPointList = {
      count: n,
      positions,
      attributes: withColor ? { Cd: Float32Array.from({ length: n * 3 }, (_, k) => (Math.floor(k / 3) * ((k % 3) + 1)) / n) } : {},
      attributeShapes: withColor ? { Cd: { components: 3, stride: 1 } } : {},
      groups: {},
      skipped: [],
    };
    return {
      valueType: "ptdataidx32",
      pointCount: n,
      activeVoxelCount: BigInt(n / 4),
      transform: { type: "UniformScaleMap", matrix: [], voxelSize: [0.5, 0.5, 0.5] },
      points: () => list,
    } as unknown as VdbPointDataGrid;
  }

  it("keeps every point below maxPoints; spacing = voxelSize / cbrt(points per voxel)", () => {
    const d = vdbPointRenderData(fakeGrid(1000));
    expect(d).toMatchObject({ count: 1000, totalCount: 1000, stride: 1 });
    expect(d.positions).toEqual(fakeGrid(1000).points().positions);
    expect(d.colors![3 * 7 + 1]).toBeCloseTo((7 * 2) / 1000, 6);
    expect(d.spacing).toBeCloseTo(0.5 / Math.cbrt(4), 12);
  });

  it("above maxPoints keeps every stride-th point and widens the spacing by cbrt(stride)", () => {
    const d = vdbPointRenderData(fakeGrid(1000), { maxPoints: 300 });
    expect(d.stride).toBe(4);
    expect(d.count).toBe(250);
    expect([...d.positions.subarray(3, 6)]).toEqual([12, 13, 14]); // point 4
    expect(d.spacing).toBeCloseTo((0.5 / Math.cbrt(4)) * Math.cbrt(4), 12);
    expect(vdbPointRenderData(fakeGrid(1000, false)).colors).toBeNull();
    expect(() => vdbPointRenderData({ valueType: "float" } as never)).toThrow(/point data grid/);
  });

  it.skipIf(!existsSync(SPHERE_POINTS))("sphere_points.vdb: 9,802 points, the parser's positions", () => {
    const grid = parseVdb(read(SPHERE_POINTS)).grids.find((g) => g.valueType === "ptdataidx32") as VdbPointDataGrid;
    const d = vdbPointRenderData(grid);
    expect(d.count).toBe(9802);
    expect(d.positions).toEqual(grid.points().positions);
    expect(d.spacing).toBeGreaterThan(0);
  });
});

describe("K6.6 surface twins (levelSetViewRay, levelSetSurface)", () => {
  const W2I = [1 / VOXEL, 0, 0, 0, 0, 1 / VOXEL, 0, 0, 0, 0, 1 / VOXEL, 0];
  const centre = new Vector3(...C).multiplyScalar(VOXEL);
  const perspectiveCamera = () => {
    const camera = new PerspectiveCamera(50, 1.5, 0.01, 100);
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.position.copy(centre).add(new Vector3(1.6, 0.9, 2.4));
    camera.lookAt(centre);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();
    return camera;
  };
  const angle = (a: readonly number[], b: readonly number[]) => new Vector3(...a).angleTo(new Vector3(...b));

  it("the pixel uv is the pixel centre in the viewport, y down", () => {
    expect(levelSetPixelUv([0.5, 0.5], [0, 0, 4, 2])).toEqual([0.125, 0.25]);
    expect(levelSetPixelUv([10.5, 20.5], [10, 20, 4, 2])).toEqual([0.125, 0.25]);
  });

  it("perspective rays go from the camera through three's unprojected pixel; orthographic rays leave the camera plane along -z", () => {
    const camera = perspectiveCamera();
    for (const [u, v] of [[0.1, 0.2], [0.5, 0.5], [0.93, 0.71]] as const) {
      const ray = levelSetViewRay([u, v], camera.projectionMatrixInverse.elements, camera.matrixWorld.elements, false);
      const through = new Vector3(u * 2 - 1, 1 - v * 2, 0.5).unproject(camera);
      expect(ray.origin.map((x, k) => Math.abs(x - camera.position.getComponent(k)))).toEqual([0, 0, 0]);
      expect(angle(ray.dir, through.sub(camera.position).toArray())).toBeLessThan(1e-12);
      expect(Math.hypot(...ray.dir)).toBeCloseTo(1, 14);
      expect(ray.span).toEqual([0, 1e30]);
    }
    const ortho = new OrthographicCamera(-2, 2, 1.5, -1.5, 0.1, 50);
    ortho.coordinateSystem = WebGPUCoordinateSystem;
    ortho.position.set(1, 2, 3);
    ortho.lookAt(0, 0, 0);
    ortho.updateMatrixWorld(true);
    ortho.updateProjectionMatrix();
    const ray = levelSetViewRay([0.25, 0.75], ortho.projectionMatrixInverse.elements, ortho.matrixWorld.elements, true);
    const forward = new Vector3(0, 0, -1).transformDirection(ortho.matrixWorld);
    expect(angle(ray.dir, forward.toArray())).toBeLessThan(1e-12);
    expect(new Vector3(...ray.origin).sub(ortho.position).dot(forward)).toBeCloseTo(0, 12);
    const back = new Vector3(...ray.origin).project(ortho);
    expect(back.x).toBeCloseTo(-0.5, 12);
    expect(back.y).toBeCloseTo(-0.5, 12);
    expect(ray.span).toEqual([-1e5, 1e5]);
  });

  it("the surface of the sphere: hits on radius R, radial normals, three's projected depth, the twin's t", () => {
    const camera = perspectiveCamera();
    const viewProjection = new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    let hits = 0;
    let misses = 0;
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 24; x++) {
        const ray = levelSetViewRay(levelSetPixelUv([x + 0.5, y + 0.5], [0, 0, 24, 16]), camera.projectionMatrixInverse.elements, camera.matrixWorld.elements, false);
        const s = levelSetSurface(SPHERE, ray, W2I, viewProjection, { sdfToIndex: 1 / VOXEL });
        const h = levelSetHit(SPHERE, ray.origin.map((v) => v / VOXEL), ray.dir.map((v) => v / VOXEL), ray.span, { sdfToIndex: 1 / VOXEL });
        expect(s.hit).toBe(h.hit);
        if (!s.hit) {
          misses++;
          expect(s).toEqual({ hit: false, t: 0, world: [0, 0, 0], normal: [0, 0, 0], ndcDepth: 0, samples: h.samples });
          continue;
        }
        hits++;
        expect(s.t).toBe(h.t);
        const q = new Vector3(...s.world).divideScalar(VOXEL);
        expect(Math.abs(q.distanceTo(new Vector3(...C)) - R)).toBeLessThan(0.02);
        expect(angle(s.normal, q.clone().sub(new Vector3(...C)).toArray())).toBeLessThan((0.5 * Math.PI) / 180);
        expect(Math.abs(s.ndcDepth - new Vector3(...s.world).project(camera).z)).toBeLessThan(1e-12);
        expect(levelSetNdcDepth(s.world, viewProjection)).toBe(s.ndcDepth);
        expect(s.ndcDepth).toBeGreaterThan(0);
        expect(s.ndcDepth).toBeLessThan(1);
      }
    }
    expect(hits).toBeGreaterThan(40);
    expect(misses).toBeGreaterThan(40);
  });
});
