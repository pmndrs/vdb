/**
 * K4.22a-c2: the CPU twin of the sparse source's partial-grid rule (`nvdbPartialSampleCpu`, mode 'sample') and of the
 * `vdbLeafAddress` helper (`leafAddress`), against an oracle that finds leaves by origin (`treeNodes`), not by the
 * twin's tree walk. Grids: `examples/src/harness/k4-partial-grids.ts` (full at voxel 0.5, preview at voxel 1 holding
 * 2 + the field, so a value says which grid it came from). The GPU parity is e2e/k4-partial.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  leafAddress,
  nvdbFileAffinesF32,
  nvdbPartialSampleCpu,
  nvdbPartialSampleDetailCpu,
  nvdbPartialTapsArrived,
  sampleTrilinearF32,
  indexBBox,
} from "../../src/tools/internal.js";
import { leafByOrigin, leafStarts, partialGrids } from "../../../../examples/src/harness/k4-partial-grids.js";

type Vec3 = [number, number, number];
const f = Math.fround;
const { full, fullFpN, preview } = partialGrids();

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

/** Index positions over the full grid's bbox (+1 voxel), half of them within 0.5 of a leaf face (cells that straddle leaves). */
function positions(image: Uint32Array, n: number, seed: number): Vec3[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const out: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    const p = [0, 1, 2].map((a) => {
      const lo = min[a]! - 1;
      const hi = max[a]! + 1;
      let x = lo + r() * (hi - lo);
      if (i % 2 === 0) x = Math.round(x / 8) * 8 - 0.5 + (r() - 0.5);
      return f(x);
    }) as Vec3;
    out.push(p);
  }
  return out;
}

/** The oracle's "every tap arrived" by leaf origin. */
function oracleArrived(byOrigin: Map<string, number>, arrived: number, p: Vec3): boolean {
  const b = p.map(Math.floor);
  for (let k = 0; k < 8; k++) {
    const t = [b[0]! + (k & 1), b[1]! + ((k >> 1) & 1), b[2]! + ((k >> 2) & 1)];
    const a = byOrigin.get(t.map((x) => x & ~7).join(","));
    if (a !== undefined && a >= arrived) return false;
  }
  return true;
}

describe("leafAddress (twin of vdbLeafAddress)", () => {
  it("is the address of the leaf holding the voxel, 0 in tiles and the background", () => {
    for (const image of [full, fullFpN]) {
      const byOrigin = leafByOrigin(image);
      expect(byOrigin.size).toBeGreaterThan(20);
      let tiles = 0;
      for (const p of positions(image, 2000, 7)) {
        const ijk = p.map(Math.floor) as Vec3;
        const want = byOrigin.get(ijk.map((x) => x & ~7).join(",")) ?? 0;
        expect(leafAddress(image, ijk)).toBe(want);
        if (want === 0) tiles++;
      }
      expect(tiles, "some voxels in tiles / the background").toBeGreaterThan(50);
    }
  });
});

describe("nvdbPartialSampleCpu (mode 'sample')", () => {
  const cases: [string, Uint32Array][] = [
    ["float", full],
    ["fpn", fullFpN],
  ];
  for (const [name, image] of cases) {
    it(`${name}: arrived 0 reads the preview wherever a tap is in a leaf, else the full grid`, () => {
      const byOrigin = leafByOrigin(image);
      let previewReads = 0;
      for (const p of positions(image, 1500, 11)) {
        const s = nvdbPartialSampleDetailCpu(image, 0, preview, p, { space: "index" });
        const inLeaf = !oracleArrived(byOrigin, 0, p);
        expect(s.fallback).toBe(inLeaf);
        expect(s.value).toBe(inLeaf ? sampleTrilinearF32(preview, s.q) : sampleTrilinearF32(image, p));
        if (inLeaf) previewReads++;
      }
      expect(previewReads).toBeGreaterThan(300);
    });

    it(`${name}: arrived past the last leaf reads the full grid everywhere`, () => {
      for (const p of positions(image, 1000, 12)) {
        expect(nvdbPartialSampleCpu(image, image.byteLength, preview, p, { space: "index" })).toBe(sampleTrilinearF32(image, p));
      }
    });

    it(`${name}: at each leaf boundary and mid-leaf, the oracle decides which grid (cells straddling arrived and missing leaves read the preview)`, () => {
      const starts = leafStarts(image);
      const byOrigin = leafByOrigin(image);
      const pts = positions(image, 800, 13);
      for (const k of [1, starts.length >> 2, starts.length >> 1, (3 * starts.length) >> 2, starts.length - 1]) {
        // At a leaf boundary (the reader's arrived) and inside leaf k (its first byte is in: it counts as arrived).
        for (const arrived of [starts[k]!, starts[k]! + 100]) {
          let fallback = 0;
          let straddle = 0;
          for (const p of pts) {
            const want = oracleArrived(byOrigin, arrived, p);
            expect(nvdbPartialTapsArrived(image, arrived, p)).toBe(want);
            const s = nvdbPartialSampleDetailCpu(image, arrived, preview, p, { space: "index" });
            expect(s.fallback).toBe(!want);
            expect(s.value).toBe(want ? sampleTrilinearF32(image, p) : sampleTrilinearF32(preview, s.q));
            if (!want) {
              fallback++;
              // A missing tap's cell may hold arrived leaves too: the whole sample is the preview's.
              const b = p.map(Math.floor);
              const addrs = [0, 1, 2, 3, 4, 5, 6, 7].map((t) => byOrigin.get([b[0]! + (t & 1), b[1]! + ((t >> 1) & 1), b[2]! + ((t >> 2) & 1)].map((x) => x & ~7).join(",")) ?? 0);
              if (addrs.some((a) => a !== 0 && a < arrived)) straddle++;
            }
          }
          if (k > 1 && k < starts.length - 1) expect(fallback, `k ${k}`).toBeGreaterThan(0);
          if (k > 1 && k < starts.length - 1) expect(straddle, `k ${k} straddling cells`).toBeGreaterThan(0);
        }
        // Mid-leaf is the next boundary's rule: leaf k is in, leaf k + 1 is not.
        if (k + 1 < starts.length) {
          for (const p of pts.slice(0, 200)) {
            expect(nvdbPartialSampleCpu(image, starts[k]! + 100, preview, p, { space: "index" })).toBe(nvdbPartialSampleCpu(image, starts[k + 1]!, preview, p, { space: "index" }));
          }
        }
      }
    });
  }

  it("takes the preview at the same WORLD position (a different voxel size and origin)", () => {
    const fa = nvdbFileAffinesF32(full);
    const pa = nvdbFileAffinesF32(preview);
    // full: world = 0.5 i; preview: world = j.
    expect([fa.indexToWorld[0], fa.indexToWorld[3], pa.worldToIndex[0], pa.worldToIndex[3]]).toEqual([0.5, 0, 1, 0]);
    const s = nvdbPartialSampleDetailCpu(full, 0, preview, [f(8.25), f(20.5), f(24.75)], { space: "index" });
    expect(s.q).toEqual([f(4.125), f(10.25), f(12.375)]);
    expect(s.fallback).toBe(true);
    expect(s.value).toBeGreaterThan(2); // a preview value inside the blob
    // World input: the same sample.
    const w = nvdbPartialSampleDetailCpu(full, 0, preview, [4.125, 10.25, 12.375]);
    expect(w.p).toEqual(s.p);
    expect(w.value).toBe(s.value);
    // A host transform: the preview's world is shifted by +1 in x (its affines given), so q.x moves by -1.
    const shifted = { worldToIndex: [1, 0, 0, -1, 0, 1, 0, 0, 0, 0, 1, 0], indexToWorld: [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0] };
    expect(nvdbPartialSampleDetailCpu(full, 0, preview, [f(8.25), f(20.5), f(24.75)], { space: "index", previewAffines: shifted }).q).toEqual([f(3.125), f(10.25), f(12.375)]);
  });

  it("rejects mode 'brick' (not built here) and a bad arrived", () => {
    expect(() => nvdbPartialSampleCpu(full, 0, preview, [0, 0, 0], { mode: "brick" })).toThrow(/not built/);
    expect(() => nvdbPartialSampleCpu(full, -1, preview, [0, 0, 0])).toThrow(/arrived/);
    expect(nvdbPartialSampleCpu(new Uint8Array(full.buffer), 0, new Uint8Array(preview.buffer), [4.125, 10.25, 12.375])).toBe(nvdbPartialSampleCpu(full, 0, preview, [4.125, 10.25, 12.375]));
  });
});
