import { describe, expect, it } from "vitest";
import {
  vdbFrameMlpCheck,
  vdbFrameMlpForward,
  vdbFrameMlpFromNeural,
  vdbFrameMlpInputs,
  vdbFrameMlpMipSizes,
  vdbFrameMlpReach,
  vdbFrameMlpReachUniform,
  vdbFrameMlpPhaseG,
  vdbFrameMlpFromTza,
  vdbFrameMlpToTza,
  vdbFrameMlpShape,
  VDB_FRAME_MLP_REACH_OFFSET,
  vdbFrameNeuralForward,
  vdbFrameNeuralInputs,
  vdbFrameNeuralMipResolution,
  vdbFrameNeuralWeights,
  type VDBFrameMlp,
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
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.25, shift: -2 }))).toEqual([0.25, -2, 0, 0]);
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
    expect(Array.from(vdbFrameMlpReachUniform({ unit: 0.5, shift: 1 }, { inputs: 1, g: 0.58 }))).toEqual([0.5, 1, 1, Math.fround(0.58)]);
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

  it("checks shapes and packs the shape uniform", () => {
    const mlp = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    expect(vdbFrameMlpCheck({ ...mlp, levels: 5 })).toMatch(/3 × levels \+ 2/);
    expect(vdbFrameMlpCheck({ ...mlp, weights: mlp.weights.slice(1) })).toMatch(/weights/);
    expect(vdbFrameMlpCheck({ ...mlp, layers: [{ inputs: 20, outputs: 65, activation: "relu" }] })).toMatch(/widths/);
    expect(Array.from(vdbFrameMlpShape(mlp).slice(0, 16))).toEqual([3, 6, 1, 20, 20, 32, 1, 0, 32, 32, 1, 672, 32, 1, 0, 1728]);
  });
});
