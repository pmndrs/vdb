/**
 * K3.2f: the brick cache's CPU side (`tools/frame/brick-cache.ts`): the page layout and lookup, the fill and sample
 * twins against the tree sampler, the r16f bound, and the allocator (`VDBBrickResidency`: free slots, least recently
 * marked out, never a page marked in the same observation, the fill budget, drops and remaps). The core source's
 * use of it is test/core/brick-cache.test.ts; the GPU probe e2e/k3-brick.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  VDBBrickResidency,
  VDB_BRICK_SIDE,
  vdbBrickFillCpu,
  vdbBrickFromHalf,
  vdbBrickHalfBound,
  vdbBrickOrigin,
  vdbBrickPageCpu,
  vdbBrickPageLayout,
  vdbBrickSampleCpu,
  vdbBrickTaps,
  vdbBrickToHalf,
  vdbBuildFromDense,
  vdbReadValueF32Cpu,
  vdbSampleTrilinearCpu,
} from "../../src/tools/internal.js";

type Vec3 = [number, number, number];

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

/** A grid with values that differ everywhere (and some exact zeros), at a negative origin. */
function grid(dims: Vec3, origin: Vec3): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++)
    for (let y = 0; y < dims[1]; y++)
      for (let z = 0; z < dims[2]; z++) {
        const v = Math.sin(0.37 * x + 0.11 * y * y) * Math.cos(0.23 * z + 0.05 * x * y);
        values[(x * dims[1] + y) * dims[2] + z] = v > -0.2 ? Math.abs(v) * 3.7 : 0;
      }
  return vdbBuildFromDense(values, dims, { origin });
}

describe("page layout and lookup (K3.2f)", () => {
  it("covers the blocks of the index box, leaf-aligned, also for negative coordinates", () => {
    const l = vdbBrickPageLayout({ min: [-5, 0, 3], max: [14, 19, 22] });
    expect(l.blockMin).toEqual([-1, 0, 0]);
    expect(l.dims).toEqual([3, 3, 3]);
    expect(l.count).toBe(27);
    // Every voxel of the box is in a page, and the page's brick holds it and its +1 neighbours.
    for (let x = -5; x <= 14; x++)
      for (let y = 0; y <= 19; y += 3)
        for (let z = 3; z <= 22; z += 5) {
          const page = vdbBrickPageCpu(l, [x + 0.25, y + 0.5, z + 0.75]);
          expect(page).toBeGreaterThanOrEqual(0);
          const o = vdbBrickOrigin(l, page);
          for (const [p, a] of [
            [x, 0],
            [y, 1],
            [z, 2],
          ] as const) {
            expect(p - o[a]).toBeGreaterThanOrEqual(0);
            expect(p + 1 - o[a]).toBeLessThan(VDB_BRICK_SIDE);
          }
        }
    expect(vdbBrickPageCpu(l, [-9, 0, 3])).toBe(-1);
    expect(vdbBrickPageCpu(l, [24, 0, 3])).toBe(-1);
    expect(() => vdbBrickPageLayout({ min: [0, 0, 0], max: [-1, 0, 0] })).toThrow(RangeError);
  });
});

describe("fill and sample twins (K3.2f)", () => {
  const image = grid([21, 17, 26], [-6, 3, -9]);
  const layout = vdbBrickPageLayout({ min: [-6, 3, -9], max: [14, 19, 16] });
  const bricks = new Map<number, Float32Array>();
  const brickAt = (p: readonly number[]) => {
    const page = vdbBrickPageCpu(layout, p);
    let b = bricks.get(page);
    if (!b) bricks.set(page, (b = vdbBrickFillCpu(image, vdbBrickOrigin(layout, page))));
    return b;
  };
  const halves = new Map<Float32Array, Float32Array>();
  const halfOf = (brick: Float32Array) => {
    let h = halves.get(brick);
    if (!h) halves.set(brick, (h = vdbBrickFromHalf(vdbBrickToHalf(brick))));
    return h;
  };

  it("a brick holds the tree's 9³ values; its sample is the tree's trilinear sample (f32 rounding)", () => {
    const r = rng(7);
    let worst = 0;
    for (let i = 0; i < 2000; i++) {
      // Some points on block faces (base voxel ≡ 7 mod 8: the apron) and on exact voxel centres.
      const p = [0, 1, 2].map((a) => {
        const lo = [-6, 3, -9][a]!;
        const hi = [14, 19, 16][a]!;
        const k = r();
        if (k < 0.2) return Math.floor((lo + (hi - lo) * r()) / 8) * 8 + 7 + r();
        if (k < 0.3) return Math.floor(lo + (hi - lo) * r());
        return lo + (hi - lo) * r();
      });
      const brick = brickAt(p);
      const tree = vdbSampleTrilinearCpu(image, p as Vec3);
      const d = Math.abs(vdbBrickSampleCpu(brick, p) - tree);
      worst = Math.max(worst, d / (1 + Math.abs(tree)));
    }
    expect(worst).toBeLessThan(1e-6);
    // The apron is the next block's first voxel.
    let nonZero = 0;
    for (const b of [
      [7, 15, 7],
      [-1, 7, -1],
      [7, 7, -9],
      [-1, 15, 7],
    ]) {
      const apron = vdbReadValueF32Cpu(image, [b[0]! + 1, b[1]! + 1, b[2]! + 1]);
      expect(vdbBrickTaps(brickAt(b.map((x) => x + 0.5)), b)[7]).toBe(apron);
      if (apron !== 0) nonZero++;
    }
    expect(nonZero).toBeGreaterThan(0);
  });

  it("an r16f brick sample stays within vdbBrickHalfBound of the tree's (exact weights), and the bound is not loose", () => {
    const r = rng(11);
    let worst = 0;
    let atHalf = 0;
    for (let i = 0; i < 3000; i++) {
      const p = [-6 + 20 * r(), 3 + 16 * r(), -9 + 25 * r()];
      const brick = brickAt(p);
      const half = halfOf(brick);
      const taps = vdbBrickTaps(brick, p.map(Math.floor));
      const tree = vdbBrickSampleCpu(brick, p);
      const d = Math.abs(vdbBrickSampleCpu(half, p) - tree);
      const bound = vdbBrickHalfBound(taps);
      expect(d, JSON.stringify({ p, taps })).toBeLessThanOrEqual(bound);
      worst = Math.max(worst, d / bound);
      if (d > 0.5 * bound) atHalf++;
    }
    // The value term dominates: some samples come within a factor 2 of it.
    expect(worst).toBeGreaterThan(0.5);
    expect(atHalf).toBeGreaterThan(0);
  });

  it("fail-before: a truncating f16 pack breaks the bound (round to nearest is what the bound assumes)", () => {
    const r = rng(12);
    let over = 0;
    for (let i = 0; i < 2000; i++) {
      const p = [-6 + 20 * r(), 3 + 16 * r(), -9 + 25 * r()];
      const brick = brickAt(p);
      // Truncate: drop the 13 low mantissa bits of the f32 value (toward zero), as three's toHalfFloat does.
      const trunc = new Float32Array(brick.length);
      const u = new Uint32Array(trunc.buffer);
      trunc.set(brick);
      for (let k = 0; k < u.length; k++) u[k] = u[k]! & 0xffffe000;
      const d = Math.abs(vdbBrickSampleCpu(trunc, p) - vdbBrickSampleCpu(brick, p));
      if (d > vdbBrickHalfBound(vdbBrickTaps(brick, p.map(Math.floor)))) over++;
    }
    expect(over).toBeGreaterThan(0);
  });

  it("the bound adds the weight term and refuses values past the largest half", () => {
    expect(vdbBrickHalfBound([0, 1, 0, 1, 0, 1, 0, 1], 2 ** -9)).toBeCloseTo(2 ** -11 + 2 ** -25 + 3 * 2 ** -9 + 2 ** -21, 12);
    expect(vdbBrickHalfBound([1e5, 0, 0, 0, 0, 0, 0, 0])).toBe(Infinity);
  });
});

describe("VDBBrickResidency (K3.2f)", () => {
  it("fills free slots lowest first and stamps resident pages", () => {
    const r = new VDBBrickResidency(4);
    const o = r.observe([10, 11, 12], 1);
    expect(o.allocated).toEqual([
      [10, 0],
      [11, 1],
      [12, 2],
    ]);
    expect(o.misses).toBe(3);
    expect(o.overflow).toBe(0);
    expect(r.resident).toBe(3);
    expect(r.observe([10, 11], 2)).toEqual({ allocated: [], evicted: [], misses: 0, overflow: 0 });
  });

  it("evicts the least recently marked page, ties by slot", () => {
    const r = new VDBBrickResidency(3);
    r.observe([1, 2, 3], 1);
    r.observe([2, 3], 2);
    const a = r.observe([4], 3);
    expect(a.evicted).toEqual([1]);
    expect(a.allocated).toEqual([[4, 0]]);
    const b = r.observe([5], 4); // 2 and 3 stamped 2, 4 stamped 3: page 2 (slot 1) goes
    expect(b.evicted).toEqual([2]);
    expect(b.allocated).toEqual([[5, 1]]);
    expect(r.slotOf(3)).toBe(2);
    expect(r.slotOf(1)).toBe(-1);
    expect(r.pageOf(1)).toBe(5);
  });

  it("never evicts a page marked in the same observation: those misses overflow", () => {
    const r = new VDBBrickResidency(2);
    const o = r.observe([1, 2, 3], 1);
    expect(o.allocated.length).toBe(2);
    expect(o.overflow).toBe(1);
    const p = r.observe([1, 2, 3], 2);
    expect(p.evicted).toEqual([]);
    expect(p.misses).toBe(1);
    expect(p.overflow).toBe(1);
  });

  it("allocates at most the budget per observation", () => {
    const r = new VDBBrickResidency(100);
    const o = r.observe(Array.from({ length: 10 }, (_, i) => i), 1, 4);
    expect(o.allocated.length).toBe(4);
    expect(o.overflow).toBe(6);
    expect(r.observe(Array.from({ length: 10 }, (_, i) => i), 2, 4).allocated.map(([p]) => p)).toEqual([4, 5, 6, 7]);
  });

  it("drops (freeing the slots for reuse), remaps, and grows without renumbering slots", () => {
    const r = new VDBBrickResidency(3);
    r.observe([1, 2, 3], 1);
    expect(r.drop((p) => p !== 2).sort()).toEqual([2]);
    expect(r.resident).toBe(2);
    expect(r.observe([9], 2).allocated).toEqual([[9, 1]]);
    r.remap((p) => p + 100);
    expect(r.slotOf(101)).toBe(0);
    expect(r.slotOf(109)).toBe(1);
    expect(r.pageOf(2)).toBe(103);
    r.grow(5);
    expect(r.capacity).toBe(5);
    expect(r.observe([200, 201], 3).allocated).toEqual([
      [200, 3],
      [201, 4],
    ]);
    expect(r.slotOf(101)).toBe(0);
  });
});
