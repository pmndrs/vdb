/**
 * K3.2f: the brick cache's CPU side (`tools/frame/brick-cache.ts`): the page layout and lookup, the fill and sample
 * twins against the tree sampler, the r16f bound, and the allocator (`VDBBrickResidency`: free slots, least recently
 * marked out, never a page marked in the same observation, the fill budget, drops and remaps), and K3.2f-e's kernel
 * policy (which kernels read and mark, the per-kernel mark sections and the pages that take bricks). The core
 * source's use of it is test/core/brick-cache.test.ts; the GPU probe e2e/k3-brick.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  VDBBrickResidency,
  VDB_BRICK_CONSTANT_FLAG,
  vdbBrickConstantValue,
  vdbBrickConstantWord,
  vdbBrickConstantWordOf,
  VDB_BRICK_ADMIT_RETRY,
  VDB_BRICK_ADMIT_RETRY_MAX,
  VDB_BRICK_KERNELS,
  vdbBrickAdmit,
  vdbBrickAdmitBackoff,
  VDB_BRICK_SIDE,
  vdbBrickKernelUse,
  vdbBrickMarkSections,
  vdbBrickMarkWordCpu,
  vdbBrickPolicyPages,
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

describe("kernel policy and mark sections (K3.2f-e)", () => {
  it("'all' reads and marks in every kernel; 'gather-marks' marks in the gather only; 'gather-only' leaves the others on the tree", () => {
    const table = (kernels: "all" | "gather-marks" | "gather-only", stats: boolean) =>
      VDB_BRICK_KERNELS.map((k) => {
        const u = vdbBrickKernelUse(kernels, k, stats);
        return `${k}:${u.read ? "r" : "-"}${u.mark ? "m" : "-"}${u.section}/${u.sections}`;
      });
    expect(table("all", false)).toEqual(["gather:rm0/1", "grid:rm0/1", "emission:rm0/1"]);
    expect(table("gather-marks", false)).toEqual(["gather:rm0/1", "grid:r-0/1", "emission:r-0/1"]);
    expect(table("gather-only", false)).toEqual(["gather:rm0/1", "grid:--0/1", "emission:--0/1"]);
    // With stats every kernel marks its own section; reads follow the policy.
    expect(table("all", true)).toEqual(["gather:rm0/3", "grid:rm1/3", "emission:rm2/3"]);
    expect(table("gather-marks", true)).toEqual(["gather:rm0/3", "grid:rm1/3", "emission:rm2/3"]);
    expect(table("gather-only", true)).toEqual(["gather:rm0/3", "grid:-m1/3", "emission:-m2/3"]);
    expect(() => vdbBrickKernelUse("all", "slice" as never)).toThrow(RangeError);
    expect(() => vdbBrickKernelUse("some" as never, "gather")).toThrow(RangeError);
  });

  it("splits a marks readback into its sections at the sampler's word address, dropping pages past the layout", () => {
    const pages = 70; // 3 words a section
    const words = 4; // the buffer pads a section to 16 bytes
    const bits = new Uint32Array(3 * words);
    const set = (page: number, section: number) => {
      const w = vdbBrickMarkWordCpu(page, section, words);
      bits[w] = bits[w]! | (1 << (page & 31));
    };
    const want = [
      [0, 31, 32, 69],
      [5, 32, 64],
      [69],
    ];
    want.forEach((list, s) => list.forEach((p) => set(p, s)));
    bits[1 * words + 3] = 1; // page 96 of section 1: past the layout (padding)
    expect(vdbBrickMarkSections(bits, 3, pages)).toEqual(want);
    expect(vdbBrickMarkSections(bits.subarray(0, words), 1, pages)).toEqual([want[0]]);
    expect(() => vdbBrickMarkSections(new Uint32Array(5), 3, pages)).toThrow(RangeError);
  });

  it("gives bricks to the union under 'all' (ascending) and to the gather's section otherwise", () => {
    const sections = [
      [1, 4, 9],
      [0, 4, 7],
      [2, 9],
    ];
    expect(vdbBrickPolicyPages("all", sections)).toEqual([0, 1, 2, 4, 7, 9]);
    expect(vdbBrickPolicyPages("gather-marks", sections)).toEqual([1, 4, 9]);
    expect(vdbBrickPolicyPages("gather-only", sections)).toEqual([1, 4, 9]);
    // One section (no stats): it holds whatever marked.
    expect(vdbBrickPolicyPages("all", [[3, 8]])).toEqual([3, 8]);
    expect(vdbBrickPolicyPages("gather-marks", [[3, 8]])).toEqual([3, 8]);
  });
});

describe("constant pages (K3.2f-d)", () => {
  const f32 = (bits: number) => new Float32Array(new Uint32Array([bits]).buffer)[0]!;
  const bitsOf = (v: number) => new Uint32Array(new Float32Array([v]).buffer)[0]!;

  it("the page word holds a constant brick's value exactly; mixed, odd-mantissa, -0 and non-finite bricks keep a brick", () => {
    for (const v of [0, 0.5, 1, 3, 0.25, -2, f32(0x00000002), f32(0x7f7ffffe)]) {
      const word = vdbBrickConstantWord(new Float32Array(729).fill(v));
      expect(word >>> 31, `${v}`).toBe(1);
      expect(bitsOf(vdbBrickConstantValue(word))).toBe(bitsOf(v));
    }
    expect(vdbBrickConstantWord(new Float32Array(729).fill(f32(0x3f800001)))).toBe(0); // odd low bit
    expect(vdbBrickConstantWord(new Float32Array(729).fill(-0))).toBe(0);
    expect(vdbBrickConstantWord(new Float32Array(729).fill(Infinity))).toBe(0);
    expect(vdbBrickConstantWord(new Float32Array(729).fill(NaN))).toBe(0);
    const mixed = new Float32Array(729).fill(0.5);
    mixed[728] = 0.5000001;
    expect(vdbBrickConstantWord(mixed)).toBe(0);
    // -0 among +0 is not one bit pattern.
    const zeros = new Float32Array(729);
    zeros[100] = -0;
    expect(vdbBrickConstantWord(zeros)).toBe(0);
    expect(VDB_BRICK_CONSTANT_FLAG).toBe(0x80000000);
    expect(vdbBrickConstantWordOf(bitsOf(0.5))).toBe((0x80000000 | (bitsOf(0.5) >>> 1)) >>> 0);
  });

  it("a constant page's value is the tree's trilinear sample everywhere in its block, background and tiles included", () => {
    // A grid with a constant region (0.5), an empty one (0) and varying voxels, inside a box with background around it.
    const dims: Vec3 = [40, 24, 24];
    const values = new Float32Array(dims[0] * dims[1] * dims[2]).map((_, i) => {
      const x = Math.floor(i / (dims[1] * dims[2]));
      return x < 16 ? 0.5 : x < 24 ? 0 : 0.1 + ((i * 7919) % 97) / 97;
    });
    const image = vdbBuildFromDense(values, dims, { origin: [0, 0, 0] });
    const layout = vdbBrickPageLayout({ min: [-8, 0, 0], max: [47, 23, 23] });
    const r = rng(11);
    const seen = new Set<number>();
    let varying = 0;
    for (let page = 0; page < layout.count; page++) {
      const origin = vdbBrickOrigin(layout, page);
      const word = vdbBrickConstantWord(vdbBrickFillCpu(image, origin));
      if (word === 0) {
        varying++;
        continue;
      }
      const c = vdbBrickConstantValue(word);
      seen.add(c);
      for (let k = 0; k < 20; k++) {
        const p = [origin[0] + 8 * r(), origin[1] + 8 * r(), origin[2] + 8 * r()] as Vec3;
        expect(vdbSampleTrilinearCpu(image, p)).toBe(c);
      }
    }
    expect([...seen].sort()).toEqual([0, 0.5]);
    expect(varying).toBeGreaterThan(0);
  });
});

describe("per-volume admission (K3.2f-e1)", () => {
  const vol = (v: number, pages: number, probing = false) => ({ v, pages, probing });

  it("admits the smallest working sets first while their sum fits; a volume past the capacity alone is denied", () => {
    expect([...vdbBrickAdmit([vol(0, 100)], 100)]).toEqual([0]);
    expect([...vdbBrickAdmit([vol(0, 101)], 100)]).toEqual([]);
    // 60 + 30 fit, 70 does not on top of them; order of arrival does not matter.
    expect([...vdbBrickAdmit([vol(0, 70), vol(1, 60), vol(2, 30)], 100)].sort()).toEqual([1, 2]);
    expect([...vdbBrickAdmit([vol(2, 30), vol(0, 70), vol(1, 60)], 100)].sort()).toEqual([1, 2]);
    // Ties by slot; an empty working set always fits.
    expect([...vdbBrickAdmit([vol(5, 60), vol(3, 60), vol(9, 0)], 100)].sort()).toEqual([3, 9]);
    // A smaller volume later in the order still gets in after a larger one was denied.
    expect([...vdbBrickAdmit([vol(0, 50), vol(1, 60), vol(2, 70)], 120)].sort()).toEqual([0, 1]);
  });

  it("a probing volume must fit in 7/8 of the capacity (hysteresis); an admitted one in all of it", () => {
    expect([...vdbBrickAdmit([vol(0, 90)], 100)]).toEqual([0]);
    expect([...vdbBrickAdmit([vol(0, 90, true)], 100)]).toEqual([]);
    expect([...vdbBrickAdmit([vol(0, 87, true)], 100)]).toEqual([0]);
    expect([...vdbBrickAdmit([vol(0, 88, true)], 100)]).toEqual([]);
    // A small probe takes its place before a larger admitted volume that then no longer fits (no flapping: the
    // larger one's own probe meets the hysteresis next time).
    expect([...vdbBrickAdmit([vol(0, 900), vol(1, 200, true)], 1000)]).toEqual([1]);
    expect([...vdbBrickAdmit([vol(0, 900, true), vol(1, 200)], 1000)]).toEqual([1]);
  });

  it("the wait after a denial starts at the retry and doubles up to the max", () => {
    const waits: number[] = [];
    let b = 0;
    for (let i = 0; i < 7; i++) waits.push((b = vdbBrickAdmitBackoff(b)));
    expect(waits).toEqual([16, 32, 64, 128, 256, 256, 256]);
    expect(VDB_BRICK_ADMIT_RETRY).toBe(16);
    expect(VDB_BRICK_ADMIT_RETRY_MAX).toBe(256);
  });
});
