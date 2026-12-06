/**
 * K4.22a-c7: the CPU twins of a partial grid's LODs: the coarse pyramid over the partial rule per voxel
 * (`nvdbPartialBoxPyramidCpu`) and the HDDA skip that never skips a cell that may read a missing leaf
 * (`nvdbPartialSkipEmptyCpu`). Oracles: an independent dense field (leaves found by origin, the preview's trilinear in
 * f64 affines) box-filtered in f64, and "every level-0 sample the skip passes over reads <= cutoff" checked with
 * `nvdbPartialSampleCpu` along the ray. Grids: `examples/src/harness/k4-partial-grids.ts` (preview = 2 + the field, so a
 * value says which grid it came from). GPU parity: e2e/k4-partial-lod.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  indexBBox,
  isActive,
  nvdbFileAffinesF32,
  nvdbPartialBoxPyramidCpu,
  nvdbPartialSampleCpu,
  nvdbPartialSkipEmptyCpu,
  sampleTrilinearF32,
  vdbBoxPyramid,
  vdbFrameSkipEmpty,
  vdbFrameNodeAverageSample,
  nvdbPartialNodeAverageCpu,
  nvdbPartialNodeLodCpu,
  vdbReadValueF32Cpu,
  vdbPyramidBaseLevel,
} from "../../src/tools/internal.js";
import { leafByOrigin, leafStarts, partialGrids } from "../../../../examples/src/harness/k4-partial-grids.js";

type Vec3 = [number, number, number];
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

/**
 * Oracle of the partial pyramid's base: the partial field per voxel (a voxel whose leaf, found by origin, starts at or
 * past `arrived` reads the preview's trilinear at its centre through f64 affines), box-filtered over each texel's cell
 * with f64 area weights; texels of an 8³ texel block with no active voxel (preview: not 0) read 0.
 */
function oracleBase(image: Uint32Array, arrived: number, withPreview: boolean, pyramidMax: number): { dims: Vec3; data: Float64Array } {
  const box = indexBBox(image);
  const T = [0, 1, 2].map((a) => box.max[a]! - box.min[a]! + 1) as Vec3;
  const L = vdbPyramidBaseLevel(T, pyramidMax);
  const dims = T.map((t) => Math.ceil(t / 2 ** L)) as Vec3;
  const leaves = leafByOrigin(image);
  const fa = nvdbFileAffinesF32(image);
  const pa = nvdbFileAffinesF32(preview);
  const aff = (m: ArrayLike<number>, p: number[]) => [0, 1, 2].map((r) => m[r * 4]! * p[0]! + m[r * 4 + 1]! * p[1]! + m[r * 4 + 2]! * p[2]! + m[r * 4 + 3]!);
  const voxel = (ijk: Vec3): [number, boolean] => {
    const key = ijk.map((v) => v & ~7).join(",");
    const leaf = leaves.get(key);
    if (withPreview && leaf !== undefined && leaf >= arrived) {
      const v = sampleTrilinearF32(preview, aff(pa.worldToIndex, aff(fa.indexToWorld, ijk)));
      return [v, v !== 0];
    }
    return [vdbReadValueF32Cpu(image, ijk), isActive(image, ijk)];
  };
  const data = new Float64Array(dims[0] * dims[1] * dims[2]);
  const blocks = dims.map((d) => Math.ceil(d / 8));
  const flags = new Uint8Array(blocks[0]! * blocks[1]! * blocks[2]!);
  const block = (j: number[]) => (j[0]! >> 3) + ((j[1]! >> 3) + (j[2]! >> 3) * blocks[1]!) * blocks[0]!;
  for (let jz = 0; jz < dims[2]; jz++) {
    for (let jy = 0; jy < dims[1]; jy++) {
      for (let jx = 0; jx < dims[0]; jx++) {
        const j = [jx, jy, jz];
        // texel j covers [j T / D, (j + 1) T / D] voxels of the box
        const lo = j.map((v, a) => (v * T[a]!) / dims[a]!);
        const hi = j.map((v, a) => ((v + 1) * T[a]!) / dims[a]!);
        let sum = 0;
        let touched = false;
        for (let z = Math.floor(lo[2]!); z < Math.ceil(hi[2]!); z++) {
          for (let y = Math.floor(lo[1]!); y < Math.ceil(hi[1]!); y++) {
            for (let x = Math.floor(lo[0]!); x < Math.ceil(hi[0]!); x++) {
              const w = [x, y, z].map((r, a) => (Math.min(hi[a]!, r + 1) - Math.max(lo[a]!, r)) / (T[a]! / dims[a]!));
              const [v, active] = voxel([box.min[0] + x, box.min[1] + y, box.min[2] + z]);
              sum += w[0]! * w[1]! * w[2]! * v;
              touched ||= active;
            }
          }
        }
        data[jx + (jy + jz * dims[1]) * dims[0]] = sum;
        if (touched) flags[block(j)] = 1;
      }
    }
  }
  for (let jz = 0; jz < dims[2]; jz++) for (let jy = 0; jy < dims[1]; jy++) for (let jx = 0; jx < dims[0]; jx++) if (!flags[block([jx, jy, jz])]) data[jx + (jy + jz * dims[1]) * dims[0]] = 0;
  return { dims, data };
}

describe("nvdbPartialBoxPyramidCpu (K4.22a-c7)", () => {
  for (const [name, image] of [["float", full], ["fpn", fullFpN]] as const) {
    const starts = leafStarts(image);
    const steps: [string, number, boolean][] = [
      ["no fallback", 0, false],
      ["arrived 0", 0, true],
      ["a quarter", starts[starts.length >> 2]!, true],
      ["mid-leaf", starts[starts.length >> 1]! + 100, true],
      ["past the end", image.byteLength, true],
    ];
    for (const pyramidMax of [16, 7]) {
      for (const [step, arrived, withPreview] of steps) {
        it(`${name}, pyramidMax ${pyramidMax}, ${step}: the box filter of the partial field per voxel`, () => {
          const twin = nvdbPartialBoxPyramidCpu(image, arrived, withPreview ? preview : null, { pyramidMax });
          const oracle = oracleBase(image, arrived, withPreview, pyramidMax);
          expect(twin.dimensions).toEqual(oracle.dims);
          let max = 0;
          for (let i = 0; i < oracle.data.length; i++) max = Math.max(max, Math.abs(twin.data[i]! - oracle.data[i]!) / (1 + Math.abs(oracle.data[i]!)));
          expect(max).toBeLessThan(1e-5);
          // The preview (>= 2 inside the blob) shows only where leaves are missing.
          const peak = Math.max(...twin.data);
          if (withPreview && arrived <= starts.at(-1)!) expect(peak).toBeGreaterThan(1.5);
          else expect(peak).toBeLessThan(1.4);
        });
      }
    }
  }

  it("without a fallback (or with every leaf in) equals the plain pyramid (vdbBoxPyramid, f64) to f32 rounding", () => {
    for (const image of [full, fullFpN]) {
      const plain = vdbBoxPyramid(image, { pyramidMax: 16 });
      for (const t of [nvdbPartialBoxPyramidCpu(image, 0, null, { pyramidMax: 16 }), nvdbPartialBoxPyramidCpu(image, image.byteLength, preview, { pyramidMax: 16 })]) {
        expect(t.level).toBe(plain.level);
        expect(t.dimensions).toEqual(plain.dimensions);
        for (let i = 0; i < plain.data.length; i++) expect(Math.abs(t.data[i]! - plain.data[i]!)).toBeLessThan(1e-5 * (1 + Math.abs(plain.data[i]!)));
        expect(t.atlas!.dimensions).toEqual(plain.atlas!.dimensions);
        for (let i = 0; i < plain.atlas!.data.length; i++) expect(Math.abs(t.atlas!.data[i]! - plain.atlas!.data[i]!)).toBeLessThan(1e-5 * (1 + Math.abs(plain.atlas!.data[i]!)));
      }
    }
  });
});

describe("nvdbPartialSkipEmptyCpu (K4.22a-c7)", () => {
  /** Random rays through the full grid's index box (+2 voxels), in index space. */
  function rays(n: number, seed: number): { o: Vec3; d: Vec3; t1: number }[] {
    const { min, max } = indexBBox(full);
    const r = rng(seed);
    const out: { o: Vec3; d: Vec3; t1: number }[] = [];
    for (let i = 0; i < n; i++) {
      const a = [0, 1, 2].map((k) => min[k]! - 2 + r() * (max[k]! - min[k]! + 4)) as Vec3;
      const b = [0, 1, 2].map((k) => min[k]! - 2 + r() * (max[k]! - min[k]! + 4)) as Vec3;
      const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]].map(Math.fround) as Vec3;
      out.push({ o: a.map(Math.fround) as Vec3, d, t1: 1 });
    }
    return out;
  }

  const starts = leafStarts(full);

  it("with every leaf in, equals vdbFrameSkipEmpty", () => {
    for (const { o, d, t1 } of rays(200, 3)) {
      for (const cutoff of [0, 0.3]) {
        for (const dilate of [false, true]) expect(nvdbPartialSkipEmptyCpu(full, full.byteLength, o, d, 0, t1, cutoff, dilate)).toEqual(vdbFrameSkipEmpty(full, o, d, 0, t1, cutoff, dilate));
      }
    }
  });

  it("every level-0 sample it skips reads <= cutoff through the partial rule (the plain skip does not)", () => {
    let plainViolations = 0;
    let skipped = 0;
    for (const arrived of [0, starts[starts.length >> 2]!, starts[starts.length >> 1]!]) {
      for (const { o, d, t1 } of rays(150, 11 + arrived)) {
        for (const cutoff of [0, 0.5, 1.5]) {
          let t = 0;
          for (let guard = 0; guard < 64 && t < t1; guard++) {
            const [ts, te] = nvdbPartialSkipEmptyCpu(full, arrived, o, d, t, t1, cutoff, false);
            const [pts] = vdbFrameSkipEmpty(full, o, d, t, t1, cutoff, false);
            // Samples in [t, ts) were skipped: each must read <= cutoff (the partial rule: the preview where a tap's leaf is missing).
            for (let k = 0; k < 24; k++) {
              const s = t + ((k + 0.5) / 24) * (ts - t);
              if (!(s < ts)) continue;
              skipped++;
              const p = [o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s] as Vec3;
              expect(nvdbPartialSampleCpu(full, arrived, preview, p, { space: "index" })).toBeLessThanOrEqual(cutoff + 1e-6);
            }
            for (let k = 0; k < 24; k++) {
              const s = t + ((k + 0.5) / 24) * (pts - t);
              if (!(s < pts)) continue;
              const p = [o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s] as Vec3;
              if (nvdbPartialSampleCpu(full, arrived, preview, p, { space: "index" }) > cutoff + 1e-6) plainViolations++;
            }
            if (ts >= t1) break;
            t = Math.max(te, t + 1e-6);
          }
        }
      }
    }
    expect(skipped).toBeGreaterThan(1000);
    // The node statistics of a full grid do not bound the preview (2 + the field) read where a leaf is missing.
    expect(plainViolations).toBeGreaterThan(0);
  });
});

describe("nvdbPartialNodeAverageCpu / nvdbPartialNodeLodCpu (K4.22a-c7)", () => {
  const box = indexBBox(full);
  const positions = (seed: number, n: number): Vec3[] => {
    const r = rng(seed);
    return Array.from({ length: n }, () => [0, 1, 2].map((a) => Math.fround(box.min[a]! + r() * (box.max[a]! - box.min[a]!))) as Vec3);
  };
  const starts = leafStarts(full);

  it("without a fallback (or with every leaf in) equals vdbFrameNodeAverageSample", () => {
    for (const p of positions(5, 300)) {
      for (const dim of [8, 128]) {
        const plain = vdbFrameNodeAverageSample(full, p, dim);
        expect(nvdbPartialNodeAverageCpu(full, 0, null, p, dim)).toBe(plain);
        expect(nvdbPartialNodeAverageCpu(full, full.byteLength, preview, p, dim)).toBe(plain);
      }
    }
  });

  it("a leaf tap at or past arrived reads the preview at the leaf's centre; lower-node taps never do", () => {
    const leaves = leafByOrigin(full);
    const fa = nvdbFileAffinesF32(full);
    const pa = nvdbFileAffinesF32(preview);
    const aff = (m: ArrayLike<number>, q: number[]) => [0, 1, 2].map((r) => m[r * 4]! * q[0]! + m[r * 4 + 1]! * q[1]! + m[r * 4 + 2]! * q[2]! + m[r * 4 + 3]!);
    const arrived = starts[starts.length >> 1]!;
    let previewTaps = 0;
    for (const p of positions(9, 300)) {
      expect(nvdbPartialNodeAverageCpu(full, 0, preview, p, 128)).toBe(vdbFrameNodeAverageSample(full, p, 128));
      // At a leaf's centre the leaf's own tap has weight 1.
      const origin = p.map((v) => Math.floor(v / 8) * 8) as Vec3;
      const centre = origin.map((v) => v + 3.5) as Vec3;
      const leaf = leaves.get(origin.join(","));
      const got = nvdbPartialNodeAverageCpu(full, arrived, preview, centre, 8);
      if (leaf !== undefined && leaf >= arrived) {
        expect(got).toBeCloseTo(sampleTrilinearF32(preview, aff(pa.worldToIndex, aff(fa.indexToWorld, centre))), 4);
        previewTaps++;
      } else {
        expect(got).toBe(vdbFrameNodeAverageSample(full, centre, 8));
      }
    }
    expect(previewTaps).toBeGreaterThan(10);
  });

  it("the LOD blend: level 0 through the partial rule below 3, leaf averages at 3, lower averages from 7", () => {
    const arrived = starts[starts.length >> 2]!;
    for (const p of positions(13, 100)) {
      expect(nvdbPartialNodeLodCpu(full, arrived, preview, p, 0)).toBe(nvdbPartialSampleCpu(full, arrived, preview, p, { space: "index" }));
      expect(nvdbPartialNodeLodCpu(full, arrived, preview, p, 3)).toBe(nvdbPartialNodeAverageCpu(full, arrived, preview, p, 8));
      expect(nvdbPartialNodeLodCpu(full, arrived, preview, p, 7)).toBe(nvdbPartialNodeAverageCpu(full, arrived, preview, p, 128));
      const a = nvdbPartialNodeAverageCpu(full, arrived, preview, p, 8);
      const b = nvdbPartialNodeAverageCpu(full, arrived, preview, p, 128);
      expect(nvdbPartialNodeLodCpu(full, arrived, preview, p, 5)).toBeCloseTo(a + 0.5 * (b - a), 5);
    }
  });
});
