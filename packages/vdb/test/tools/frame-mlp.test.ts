import { describe, expect, it } from "vitest";
import {
  vdbFrameMlpCheck,
  vdbFrameMlpForward,
  vdbFrameMlpFromNeural,
  vdbFrameMlpInputs,
  vdbFrameMlpMipSizes,
  vdbFrameMlpMipTexel,
  vdbFrameMlpSampleLevel,
  vdbFrameMlpCubicReduce,
  vdbFrameMlpCubicSizes,
  vdbFrameMlpCubicTexel,
  vdbFrameMlpReach,
  vdbFrameMlpReachUniform,
  vdbFrameMlpPhaseG,
  vdbFrameMlpPhaseInputs,
  vdbFrameMlpExtraValues,
  vdbFrameMlpExtraInputs,
  vdbFrameMlpFromTza,
  vdbFrameMlpToTza,
  vdbFrameMlpShape,
  VDB_FRAME_MLP_REACH_OFFSET,
  vdbFrameNeuralForward,
  vdbFrameNeuralInputs,
  vdbFrameNeuralMipResolution,
  vdbFrameNeuralWeights,
  type VDBFrameMlp,
  type VDBFrameGridLayout,
  type VDBFrameTexture3d,
} from "../../src/tools/internal.js";

// K6.3 (design §3.6, Q5): the core's experimental generic MLP evaluator runs his 'neural' network unchanged.
describe("K6.3 generic MLP (tools/frame/mlp.ts)", () => {
  let seed = 3;
  const r = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);

  it("the default network as a generic MLP gives the neural forward pass (the same numbers, another layout)", () => {
    const mlp = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    expect(vdbFrameMlpCheck(mlp)).toBeNull();
    expect(mlp.layers.map((l) => [l.inputs, l.outputs, l.activation])).toEqual([
      [20, 32, "relu"],
      [32, 32, "relu"],
      [32, 1, "linear"],
    ]);
    for (let i = 0; i < 200; i++) {
      const x = Array.from({ length: 20 }, () => r() * 3);
      expect(vdbFrameMlpForward(mlp, x)).toBeCloseTo(vdbFrameNeuralForward(vdbFrameNeuralWeights, x), 12);
    }
    // fail-before: one weight moved changes the output
    const moved: VDBFrameMlp = { ...mlp, weights: Float32Array.from(mlp.weights, (w, i) => (i === 7 ? w + 0.5 : w)) };
    const x = Array.from({ length: 20 }, () => 1);
    expect(vdbFrameMlpForward(moved, x)).not.toBeCloseTo(vdbFrameMlpForward(mlp, x), 6);
  });

  it("the inputs equal his feature order (local, toward, away, log(1 + τ), albedo)", () => {
    const sample = (k: number, p: [number, number, number]): [number, number] => [Math.abs(Math.sin(p[0] * 3 + k)) * 2, Math.abs(Math.cos(p[1] + k)) * 0.7];
    for (let i = 0; i < 50; i++) {
      const world: [number, number, number] = [r(), r(), r()];
      const d = [r() - 0.5, r() - 0.5, r() - 0.5];
      const l = Math.hypot(...d);
      const dir: [number, number, number] = [d[0]! / l, d[1]! / l, d[2]! / l];
      const ours = vdbFrameMlpInputs(sample, 6, 0.1, world, dir, 2.5);
      const his = vdbFrameNeuralInputs(sample, 6, 0.1, world, dir, 2.5);
      ours.forEach((v, k) => expect(v).toBeCloseTo(his[k]!, 12));
    }
  });

  it("the feature mips have his level sizes max(1, R >> k), the last repeating past the chain", () => {
    for (const R of [2, 7, 16, 24, 63, 64, 100]) {
      const sizes = vdbFrameMlpMipSizes(R);
      for (let level = 1; level <= 5; level++) expect(sizes[Math.min(level - 1, sizes.length - 1)]).toBe(vdbFrameNeuralMipResolution(R, level));
    }
  });

  it("K6.Nb: the mip chain runs to one voxel (at most 8 mips); 'world' reaches are the side-64 voxel at shifted levels", () => {
    expect(vdbFrameMlpMipSizes(64)).toEqual([32, 16, 8, 4, 2, 1]);
    expect(vdbFrameMlpMipSizes(128)).toEqual([64, 32, 16, 8, 4, 2, 1]);
    expect(vdbFrameMlpMipSizes(1024)).toHaveLength(8);
    const extent = [2.1, 1.4, 2.6];
    const voxelAt = (R: number) => extent.map((e) => 2 ** Math.ceil(Math.log2(e / (R - 1))));
    const h64 = Math.max(...voxelAt(64));
    // 'grid' is (h, 0) at every side; 'world' equals it at 64 and keeps the 64 voxel elsewhere
    for (const R of [16, 32, 64, 80, 96, 128, 200, 256]) {
      const voxel = voxelAt(R);
      expect(vdbFrameMlpReach("grid", extent, voxel)).toEqual({ unit: Math.max(...voxel), shift: 0 });
      const world = vdbFrameMlpReach("world", extent, voxel);
      expect(world.unit).toBe(h64);
      expect(world.unit).toBe(Math.max(...voxel) * 2 ** world.shift);
    }
    expect(vdbFrameMlpReach("world", extent, voxelAt(64))).toEqual(vdbFrameMlpReach("grid", extent, voxelAt(64)));
    expect(vdbFrameMlpReach("world", extent, voxelAt(16)).shift).toBe(-2);
    expect(vdbFrameMlpReach("world", extent, voxelAt(128)).shift).toBe(1);
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.25, shift: -2 }))).toEqual([0.25, -2, 0, 0, 0, 0, 0, 0]);
    expect(VDB_FRAME_MLP_REACH_OFFSET).toBe(144);
    // a shifted reach reads feature level k at level k + shift (0 at least) with the same world reach
    const calls: number[][] = [];
    const sample = (level: number, p: [number, number, number]): [number, number] => {
      calls.push([level, p[0]]);
      return [1 + level, 0.5];
    };
    const x = vdbFrameMlpInputs(sample, 6, 0.5, [0, 0, 0], [1, 0, 0], 1, -2);
    expect(calls.filter((_, i) => i % 3 === 0).map((c) => c[0])).toEqual([0, 0, 0, 1, 2, 3]);
    expect(calls.filter((_, i) => i % 3 === 1).map((c) => c[1])).toEqual([0.5, 1, 2, 4, 8, 16]);
    expect(x[0]).toBeCloseTo(Math.log(1 * 0.5 + 1), 12);
    expect(x[5]).toBeCloseTo(Math.log(4 * 16 + 1), 12);
  });

  it("K6.Nb: an `extra: 'g'` network takes the phase's mean cosine after its 3 L + 2 features", () => {
    const base = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    const n = 20;
    const h = 32;
    const w = new Float32Array(base.weights.length + h);
    for (let j = 0; j < h; j++) {
      w.set(base.weights.subarray(j * n, (j + 1) * n), j * (n + 1));
      w[j * (n + 1) + n] = 0.4 * Math.sin(1.7 * j);
    }
    w.set(base.weights.subarray(h * n), h * (n + 1));
    const g: VDBFrameMlp = { ...base, extra: "g", layers: [{ ...base.layers[0]!, inputs: 21 }, ...base.layers.slice(1)], weights: w };
    expect(vdbFrameMlpCheck(g)).toBeNull();
    expect(vdbFrameMlpCheck({ ...g, extra: undefined })).toMatch(/3 × levels \+ 2/);
    expect(vdbFrameMlpCheck({ ...base, extra: "g" })).toMatch(/extra 'g'/);
    expect(vdbFrameMlpShape(g)[3]).toBe(21);
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.5, shift: 1 }, [0.58]))).toEqual([0.5, 1, 1, 0, Math.fround(0.58), 0, 0, 0]);
    // the input sits at 3 L + 2; with g = 0 the network is the base network (the column multiplies 0)
    const sample = (k: number, p: [number, number, number]): [number, number] => [Math.abs(Math.sin(p[0] * 3 + k)) * 2, 0.3];
    const x = vdbFrameMlpInputs(sample, 6, 0.1, [0.2, 0.3, 0.4], [0, 1, 0], 1.5, 0, [0.58]);
    expect(x).toHaveLength(21);
    expect(x[20]).toBe(0.58);
    const x0 = vdbFrameMlpInputs(sample, 6, 0.1, [0.2, 0.3, 0.4], [0, 1, 0], 1.5, 0, [0]);
    expect(vdbFrameMlpForward(g, x0)).toBeCloseTo(vdbFrameMlpForward(base, x0.slice(0, 20)), 12);
    expect(Math.abs(vdbFrameMlpForward(g, x) - vdbFrameMlpForward(base, x.slice(0, 20)))).toBeGreaterThan(1e-3);
    // the mean cosine: HG g, dual-lobe (1 − w) g + w g_back, isotropic 0, Lorenz-Mie the table's asymmetry
    expect(vdbFrameMlpPhaseG([0.8, 0, 0, 0], [1, 1, 0])).toBeCloseTo(0.8, 12);
    expect(vdbFrameMlpPhaseG([0.8, -0.3, 0.2, 0], [1, 1, 0])).toBeCloseTo(0.58, 12);
    expect(vdbFrameMlpPhaseG([0, 0, 0, 0], [1, 1, 0])).toBe(0);
    expect(vdbFrameMlpPhaseG([0.3, 0, 0, 1], [1, 1, 0])).toBeCloseTo(0.8526, 3);
    // a .tza holds no attributes: `extra` is an option, and the levels follow from it
    const back = vdbFrameMlpFromTza(vdbFrameMlpToTza(g), { extra: "g" });
    expect(back.levels).toBe(6);
    expect(vdbFrameMlpCheck(back)).toBeNull();
  });

  it("K6.Nb2: an `extra: 'phase'` network takes the phase's canonical lobes (g1, g2, w) after its 3 L + 2 features", async () => {
    const base = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    const n = 20;
    const h = 32;
    const w = new Float32Array(base.weights.length + 3 * h);
    for (let j = 0; j < h; j++) {
      w.set(base.weights.subarray(j * n, (j + 1) * n), j * (n + 3));
      for (let c = 0; c < 3; c++) w[j * (n + 3) + n + c] = 0.4 * Math.sin(1.7 * j + c);
    }
    w.set(base.weights.subarray(h * n), h * (n + 3));
    const p: VDBFrameMlp = { ...base, extra: "phase", layers: [{ ...base.layers[0]!, inputs: 23 }, ...base.layers.slice(1)], weights: w };
    expect(vdbFrameMlpCheck(p)).toBeNull();
    expect(vdbFrameMlpExtraInputs(p)).toBe(3);
    expect(vdbFrameMlpCheck({ ...p, extra: "g" })).toMatch(/extra 'g'/);
    expect(vdbFrameMlpCheck({ ...base, extra: "phase" })).toMatch(/\+ 3 \(extra 'phase'\) = 23/);
    expect(vdbFrameMlpShape(p)[3]).toBe(23);
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.5, shift: 0 }, [0.8, -0.3, 0.2]))).toEqual([0.5, 0, 3, 0, Math.fround(0.8), Math.fround(-0.3), Math.fround(0.2), 0]);
    // the lobes: dual-lobe as given (main lobe first), HG (g, g, 0), a back-heavy dual-lobe swapped, equal lobes one lobe,
    // isotropic (0, 0, 0), Lorenz-Mie its asymmetry as one lobe; a spectral phase reads the green channel
    expect(vdbFrameMlpPhaseInputs([0.8, -0.3, 0.2, 0], [1, 1, 0])).toEqual([0.8, -0.3, 0.2]);
    expect(vdbFrameMlpPhaseInputs([0.8, 0, 0, 0], [1, 1, 0])).toEqual([0.8, 0.8, 0]);
    const swapped = vdbFrameMlpPhaseInputs([0.8, -0.3, 0.7, 0], [1, 1, 0]);
    expect(swapped[0]).toBe(-0.3);
    expect(swapped[1]).toBe(0.8);
    expect(swapped[2]).toBeCloseTo(0.3, 12);
    expect(vdbFrameMlpPhaseInputs([0.5, 0.5, 0.4, 0], [1, 1, 0])).toEqual([0.5, 0.5, 0]);
    expect(vdbFrameMlpPhaseInputs([0, 0, 0, 0], [1, 1, 0])).toEqual([0, 0, 0]);
    const mie = vdbFrameMlpPhaseInputs([0, 0, 0, 1], [1, 1, 0]);
    expect(mie[0]).toBeCloseTo(0.8526, 3);
    expect(mie[1]).toBe(mie[0]);
    expect(mie[2]).toBe(0);
    expect(vdbFrameMlpPhaseInputs([0.8, -0.3, 0.2, 0], [0.5, 2, 1])).toEqual([0.8, -0.3, 0.2]);
    expect(vdbFrameMlpExtraValues(p, [0.8, -0.3, 0.2, 0], [1, 1, 0])).toEqual([0.8, -0.3, 0.2]);
    expect(vdbFrameMlpExtraValues({ extra: "g" }, [0.8, -0.3, 0.2, 0], [1, 1, 0])[0]).toBeCloseTo(0.58, 12);
    expect(vdbFrameMlpExtraValues(base, [0.8, -0.3, 0.2, 0], [1, 1, 0])).toEqual([]);
    // the trainer's canonical rule (scripts/k6/neural/inputs.mjs) is the core's
    const inputs = await import(/* @vite-ignore */ new URL("../../../../scripts/k6/neural/inputs.mjs", import.meta.url).href);
    for (const phase of [[0.8, -0.3, 0.2], [0.8, 0, 0], [0.8, -0.3, 0.7], [0.5, 0.5, 0.4], [0.9, 0.1, 0.5], [-0.2, 0.6, 0.45]] as const) {
      const core = vdbFrameMlpPhaseInputs([phase[0], phase[1], phase[2], 0], [1, 1, 0]);
      const mine = inputs.canonicalPhase(phase[0], phase[2] > 0 ? phase[1] : phase[0], phase[2]) as number[];
      mine.forEach((v, i) => expect(v).toBeCloseTo(core[i]!, 12));
    }
    // each lobe input moves the output; the inputs sit at 3 L + 2 .. 3 L + 4
    const sample = (k: number, q: [number, number, number]): [number, number] => [Math.abs(Math.sin(q[0] * 3 + k)) * 2, 0.3];
    const x = vdbFrameMlpInputs(sample, 6, 0.1, [0.2, 0.3, 0.4], [0, 1, 0], 1.5, 0, [0.8, -0.3, 0.2]);
    expect(x.slice(20)).toEqual([0.8, -0.3, 0.2]);
    for (let c = 0; c < 3; c++) {
      const moved = x.slice();
      moved[20 + c]! += 0.3;
      expect(Math.abs(vdbFrameMlpForward(p, moved) - vdbFrameMlpForward(p, x))).toBeGreaterThan(1e-4);
    }
    // .tza: `extra: 'phase'` is an option, the levels follow from it
    const back = vdbFrameMlpFromTza(vdbFrameMlpToTza(p), { extra: "phase" });
    expect(back.levels).toBe(6);
    expect(back.extra).toBe("phase");
    expect(vdbFrameMlpCheck(back)).toBeNull();
    expect(Array.from(back.weights)).toEqual(Array.from(p.weights));
  });

  it("K7.4d-a: the cubic chain reduces each axis to the largest voxel side, and every level is a cube of side h 2^k", () => {
    // the reduction: log2(h / voxel) per axis; cubic voxels give none
    expect(vdbFrameMlpCubicReduce([1, 2, 1])).toEqual([1, 0, 1]); // openvdb.org's smoke at side 64
    expect(vdbFrameMlpCubicReduce([8, 8, 16])).toEqual([1, 1, 0]); // WDAS at 64
    expect(vdbFrameMlpCubicReduce([8, 4, 8])).toEqual([0, 1, 0]); // WDAS at 80
    expect(vdbFrameMlpCubicReduce([0.25, 0.0625, 0.25])).toEqual([0, 2, 0]);
    expect(vdbFrameMlpCubicReduce([0.5, 0.5, 0.5])).toEqual([0, 0, 0]);
    expect(vdbFrameMlpCubicReduce([0, 0, 0])).toEqual([0, 0, 0]);
    // the chain: mip j is level j, R >> e texels per axis at level 0, to one texel (at most 9 mips)
    expect(vdbFrameMlpCubicSizes(64, [1, 0, 1])).toEqual([[32, 64, 32], [16, 32, 16], [8, 16, 8], [4, 8, 4], [2, 4, 2], [1, 2, 1], [1, 1, 1]]);
    expect(vdbFrameMlpCubicSizes(80, [0, 1, 0])).toEqual([[80, 40, 80], [40, 20, 40], [20, 10, 20], [10, 5, 10], [5, 2, 5], [2, 1, 2], [1, 1, 1]]);
    expect(vdbFrameMlpCubicSizes(16, [0, 2, 0])).toEqual([[16, 4, 16], [8, 2, 8], [4, 1, 4], [2, 1, 2], [1, 1, 1]]);
    expect(vdbFrameMlpCubicSizes(1024, [0, 1, 0])).toHaveLength(9);
    // every level of the K6.3 chain on cubic voxels has the cubic chain's size one level up (mip j = level j + 1)
    for (const R of [16, 64, 80, 128]) expect(vdbFrameMlpCubicSizes(R, [0, 0, 0]).slice(1, 9).map((s) => s[0])).toEqual(vdbFrameMlpMipSizes(R));
    // the shape uniform's chain base
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.25, shift: -2 }, [0.5], 1))).toEqual([0.25, -2, 1, 1, 0.5, 0, 0, 0]);
    expect(vdbFrameMlpReachUniform({ unit: 1, shift: 0 })[3]).toBe(0);

    // a grid with voxels (h, h/4, h/2) holding a field that depends on the WORLD position only: R = 16, h = 1
    const R = 16;
    const voxel: [number, number, number] = [1, 0.25, 0.5];
    const reduce = vdbFrameMlpCubicReduce(voxel);
    expect(reduce).toEqual([0, 2, 1]);
    const origin = [3, 1, 2];
    const stack: VDBFrameTexture3d = { data: new Float32Array(24 * 20 * 20 * 4), size: [24, 20, 20], channels: 4 };
    const field = (w: number[]): number => 1 + 0.5 * Math.sin(w[0]! * 0.9) + 0.4 * Math.cos(w[1]! * 2.3) + 0.3 * Math.sin(w[2]! * 1.1 + 0.4);
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const at = (origin[0]! + x + (origin[1]! + y + (origin[2]! + z) * 20) * 24) * 4;
          const e = field([(x + 0.5) * voxel[0], (y + 0.5) * voxel[1], (z + 0.5) * voxel[2]]);
          stack.data[at] = e;
          stack.data[at + 1] = e * 0.25;
          stack.data[at + 2] = e * 2;
        }
    const sizes = vdbFrameMlpCubicSizes(R, reduce);
    expect(sizes[0]).toEqual([16, 4, 8]);
    const chain: VDBFrameTexture3d[] = [];
    sizes.forEach((size, j) => {
      const t: VDBFrameTexture3d = { data: new Float32Array(size[0] * size[1] * size[2] * 4), size, channels: 4 };
      for (let z = 0; z < size[2]; z++)
        for (let y = 0; y < size[1]; y++)
          for (let x = 0; x < size[0]; x++) {
            const v = j === 0 ? vdbFrameMlpCubicTexel(stack, origin, R, reduce, [x, y, z]) : vdbFrameMlpMipTexel(chain[j - 1]!, [0, 0, 0], chain[j - 1]!.size, [x, y, z]);
            t.data.set(v, (x + (y + z * size[1]) * size[0]) * 4);
          }
      chain.push(t);
    });
    // level k texel p is the mean of the voxels in the world cube [p, p + 1) h 2^k: (2^k)(4 2^k)(2 2^k) voxels
    for (let k = 0; k < 3; k++) {
      const size = sizes[k]!;
      const side = 2 ** k;
      for (const p of [[0, 0, 0], [size[0] - 1, size[1] - 1, size[2] - 1], [size[0] >> 1, 0, size[2] >> 1]]) {
        let sum = 0;
        let n = 0;
        for (let z = 0; z < R; z++)
          for (let y = 0; y < R; y++)
            for (let x = 0; x < R; x++) {
              const w = [(x + 0.5) * voxel[0], (y + 0.5) * voxel[1], (z + 0.5) * voxel[2]];
              if (w.every((v, a) => v >= p[a]! * side && v < (p[a]! + 1) * side)) {
                sum += field(w);
                n++;
              }
            }
        expect(n).toBe(side * (4 * side) * (2 * side));
        const got = chain[k]!.data[(p[0]! + (p[1]! + p[2]! * size[1]) * size[0]) * 4]!;
        expect(got).toBeCloseTo(sum / n, 5);
        // the absorption channel is boxed the same way; the rgb variant boxes three channels
        expect(chain[k]!.data[(p[0]! + (p[1]! + p[2]! * size[1]) * size[0]) * 4 + 1]!).toBeCloseTo((sum / n) * 0.25, 5);
      }
    }
    expect(vdbFrameMlpCubicTexel(stack, origin, R, reduce, [5, 2, 3], 3)[2]).toBeCloseTo(vdbFrameMlpCubicTexel(stack, origin, R, reduce, [5, 2, 3])[0]! * 2, 5);
    // fail-before: the K6.3 chain's level 1 (2 x 2 x 2 voxels: a box of 2 x 0.5 x 1) is not the cube's mean
    const k63 = vdbFrameMlpMipTexel(stack, origin, [R, R, R], [2, 1, 2])[0];
    expect(Math.abs(k63 - chain[1]!.data[(2 + (0 + 1 * sizes[1]![1]) * sizes[1]![0]) * 4]!)).toBeGreaterThan(0.02);

    // the lookup: with base 1 level k is mip k of the chain (never the grid), with base 0 level 0 is the grid
    const layout: VDBFrameGridLayout = { count: 1, resolution: R, columns: 1, atlasSize: [1, 1], gridMin: [[0, 0, 0]], gridSize: [[16, 4, 8]], gridVoxel: [voxel] };
    const centre = (k: number, p: number[]): [number, number, number] => [(p[0]! + 0.5) * 2 ** k, (p[1]! + 0.5) * 2 ** k, (p[2]! + 0.5) * 2 ** k];
    for (let k = 0; k < 4; k++) {
      const size = sizes[k]!;
      const p = [size[0] >> 1, size[1] >> 1, size[2] >> 1];
      const got = vdbFrameMlpSampleLevel(layout, stack, origin, chain, k, centre(k, p), 1);
      expect(got[0]).toBeCloseTo(chain[k]!.data[(p[0]! + (p[1]! + p[2]! * size[1]) * size[0]) * 4]!, 6);
    }
    // past the chain: the last mip
    expect(vdbFrameMlpSampleLevel(layout, stack, origin, chain, 12, [3, 1, 2], 1)[0]).toBeCloseTo(chain[chain.length - 1]!.data[0]!, 6);
    // base 0 at a voxel centre is that voxel; base 1 there is the level-0 cube's value (another number)
    const voxelCentre: [number, number, number] = [5.5, 0.125, 2.25];
    expect(vdbFrameMlpSampleLevel(layout, stack, origin, chain, 0, voxelCentre)[0]).toBeCloseTo(field(voxelCentre), 6);
    expect(Math.abs(vdbFrameMlpSampleLevel(layout, stack, origin, chain, 0, voxelCentre, 1)[0] - field(voxelCentre))).toBeGreaterThan(0.01);
    // outside the cascade: 0 in both
    expect(vdbFrameMlpSampleLevel(layout, stack, origin, chain, 0, [17, 1, 1], 1)).toEqual([0, 0]);
  });

  it("checks shapes and packs the shape uniform", () => {
    const mlp = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    expect(vdbFrameMlpCheck({ ...mlp, levels: 5 })).toMatch(/3 × levels \+ 2/);
    expect(vdbFrameMlpCheck({ ...mlp, weights: mlp.weights.slice(1) })).toMatch(/weights/);
    expect(vdbFrameMlpCheck({ ...mlp, layers: [{ inputs: 20, outputs: 65, activation: "relu" }] })).toMatch(/widths/);
    expect(Array.from(vdbFrameMlpShape(mlp).slice(0, 16))).toEqual([3, 6, 1, 20, 20, 32, 1, 0, 32, 32, 1, 672, 32, 1, 0, 1728]);
  });
});
