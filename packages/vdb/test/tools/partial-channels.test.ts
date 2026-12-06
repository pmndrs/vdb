/**
 * K4.22a-c8: the CPU twins of a partial source's other reads: the stochastic pick (`nvdbPartialStochasticCpu`, the twin
 * of `vdbSrcPartialVoxel0`) and the mask / albedo / emission level-0 read (`nvdbPartialChannelCpu`, the twin of
 * `vdbSrcChannelLevel0`), against an oracle that finds leaves by origin (`treeNodes`) and reads the preview through
 * f64 affines, and against the non-partial twins. Grids: `examples/src/harness/k4-partial-grids.ts` (full at voxel 0.5,
 * preview at voxel 1 holding 2 + the field: a value says which grid it came from). GPU parity: e2e/k4-partial-channels.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  indexBBox,
  nvdbPartialChannelCpu,
  nvdbPartialSampleCpu,
  nvdbPartialStochasticCpu,
  sampleTrilinearF32,
  vdbReadValueF32Cpu,
  vdbSparseDensityStochasticCpu,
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

/** Index positions over the bbox (+1 voxel), half within 0.5 of a leaf face (cells that straddle leaves). */
function positions(image: Uint32Array, n: number, seed: number): Vec3[] {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const out: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    out.push(
      [0, 1, 2].map((a) => {
        let x = min[a]! - 1 + r() * (max[a]! - min[a]! + 2);
        if (i % 2 === 0) x = Math.round(x / 8) * 8 - 0.5 + (r() - 0.5);
        return f(x);
      }) as Vec3,
    );
  }
  return out;
}

/** Oracle: is a tap of the cell at p in a leaf at or past `arrived` (leaves found by origin, not by a tree walk)? */
function oracleMissing(byOrigin: Map<string, number>, arrived: number, p: Vec3): boolean {
  const b = p.map(Math.floor);
  for (let k = 0; k < 8; k++) {
    const t = [b[0]! + (k & 1), b[1]! + ((k >> 1) & 1), b[2]! + ((k >> 2) & 1)];
    const a = byOrigin.get(t.map((x) => x & ~7).join(","));
    if (a !== undefined && a >= arrived) return true;
  }
  return false;
}

/** Oracle: the preview's trilinear at the full grid's index position p (f64 affines: full voxel 0.5, origin 0; preview voxel 1). */
function oraclePreview(p: Vec3): number {
  // full index i -> world 0.5 i -> preview index 0.5 i.
  return sampleTrilinearF32(preview, [f(0.5 * p[0]), f(0.5 * p[1]), f(0.5 * p[2])]);
}

const steps = (image: Uint32Array) => {
  const s = leafStarts(image);
  return [0, s[1]!, s[s.length >> 2]!, s[s.length >> 1]! + 100, s[(3 * s.length) >> 2]!, image.byteLength];
};

describe("K4.22a-c8 stochastic pick of a partial grid (nvdbPartialStochasticCpu)", () => {
  for (const [name, image] of [
    ["FLOAT", full],
    ["FpN", fullFpN],
  ] as const) {
    it(`${name}: where a tap is missing the pick is the rule's preview value for every xi; elsewhere the picked full voxel`, () => {
      const byOrigin = leafByOrigin(image);
      let missingCells = 0;
      let fullCells = 0;
      for (const arrived of steps(image)) {
        for (const p of positions(image, 300, 7 + arrived)) {
          const missing = oracleMissing(byOrigin, arrived, p);
          const b = p.map(Math.floor);
          const frac = p.map((x, a) => x - b[a]!);
          const rule = nvdbPartialSampleCpu(image, arrived, preview, p, { space: "index" });
          let mean = 0;
          for (let k = 0; k < 8; k++) {
            // xi at the centre of each 2x2x2 stratum of the pick: weight frac (upper) or 1 - frac (lower) per axis
            const up = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            const xi = up.map((u, a) => (u ? frac[a]! * 0.5 : frac[a]! + (1 - frac[a]!) * 0.5)) as Vec3;
            const w = up.reduce((acc, u, a) => acc * (u ? frac[a]! : 1 - frac[a]!), 1);
            const s = nvdbPartialStochasticCpu(image, arrived, preview, p, xi);
            expect(s.fallback).toBe(missing);
            if (missing) {
              expect(s.value).toBe(rule);
              expect(Math.abs(s.value - oraclePreview(p))).toBeLessThan(1e-5);
            } else {
              const ijk = b.map((x, a) => x + (frac[a]! > 0 && xi[a]! < frac[a]! ? 1 : 0)) as Vec3;
              if (w > 0) expect(s.ijk).toEqual(ijk);
              expect(s.value).toBe(vdbReadValueF32Cpu(image, s.ijk));
            }
            mean += w * s.value;
          }
          // The pick's mean is the trilinear rule's value (in f64; the rule's lerps are f32).
          expect(Math.abs(mean - rule)).toBeLessThan(1e-5 * (1 + Math.abs(rule)));
          if (missing) missingCells++;
          else fullCells++;
        }
      }
      expect(missingCells).toBeGreaterThan(100);
      expect(fullCells).toBeGreaterThan(100);
    });
  }

  it("with every leaf in it is the non-partial twin (vdbSparseDensityStochasticCpu, lod 'none')", () => {
    const box = indexBBox(full);
    const vol = { lod: "none" as const, density: { image: full, box: { min: box.min as Vec3, max: box.max as Vec3 } } };
    const r = rng(99);
    for (let i = 0; i < 500; i++) {
      const uvw: Vec3 = [f(r()), f(r()), f(r())];
      const xi: Vec3 = [f(r()), f(r()), f(r())];
      const plain = vdbSparseDensityStochasticCpu(vol, uvw, 0, xi).value;
      // the GPU's sample position (vdbSrcSamplePos, f32)
      const p = [0, 1, 2].map((a) => {
        const size = box.max[a]! - box.min[a]! + 1;
        return Math.min(Math.max(f(f(box.min[a]! + f(uvw[a]! * size)) - 0.5), box.min[a]!), box.min[a]! + size - 1);
      }) as Vec3;
      expect(nvdbPartialStochasticCpu(full, full.byteLength, preview, p, xi).value).toBe(plain);
    }
  });

  it("checks arrived", () => {
    expect(() => nvdbPartialStochasticCpu(full, -1, preview, [0, 0, 0], [0, 0, 0])).toThrow(/arrived/);
  });
});

describe("K4.22a-c8 channel reads of a partial grid (nvdbPartialChannelCpu)", () => {
  it("a channel on the density's own grid follows the rule; a channel on another grid reads that grid whole", () => {
    const other = fullFpN; // another (complete) grid with the same index space
    let fallbacks = 0;
    for (const arrived of steps(full)) {
      for (const p of positions(full, 300, 3 + arrived)) {
        const shared = nvdbPartialChannelCpu(full, arrived, preview, null, p);
        expect(shared.value).toBe(nvdbPartialSampleCpu(full, arrived, preview, p, { space: "index" }));
        expect(shared.fallback).toBe(oracleMissing(leafByOrigin(full), arrived, p));
        if (shared.fallback) fallbacks++;
        const own = nvdbPartialChannelCpu(full, arrived, preview, other, p);
        expect(own.fallback).toBe(false);
        expect(own.value).toBe(sampleTrilinearF32(other, p));
        expect(own.value).toBeLessThan(1.5); // never the preview (2 + the field)
      }
    }
    expect(fallbacks).toBeGreaterThan(100);
  });
});
