import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  vdbFrameMlpCheck,
  vdbFrameMlpForward,
  vdbFrameMlpFromNeural,
  vdbFrameMlpInputs,
  vdbFrameMlpMipTexel,
  vdbFrameMlpCubicReduce,
  vdbFrameMlpCubicSizes,
  vdbFrameMlpCubicTexel,
  vdbFrameMlpSampleLevel,
  vdbFrameMlpReach,
  vdbFrameNeuralWeights,
} from "../../src/tools/internal.js";

// K6.N: the trainer of our own 'neural' / 'mlp' weights (scripts/k6/neural/*.mjs, derived from his scripts/neural-indirect).
// The scripts are plain ESM without types: loaded by path.
const dir = new URL("../../../../scripts/k6/neural/", import.meta.url);
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const load = async (name: string): Promise<any> => import(/* @vite-ignore */ new URL(name, dir).href);

describe("K6.N neural trainer (scripts/k6/neural)", () => {
  it("its features are the core's inputs (vdbFrameMlpInputs) on a procedural medium", async () => {
    const features = await load("features.mjs");
    const media = await load("media.mjs");
    const medium = media.createMedium("cumulus", 5);
    const { grid, data } = media.buildMediumGrid(medium, { voxelDepth: 3, albedo: 0.8, offset: [0.01, 0.02, 0.03] });
    const levels = features.buildMips(grid, data);
    const sample = (level: number, w: number[]): [number, number] => {
      const u = (w[0]! - grid.min[0]) / grid.size[0];
      const v = (w[1]! - grid.min[1]) / grid.size[1];
      const t = (w[2]! - grid.min[2]) / grid.size[2];
      if (u < 0 || u > 1 || v < 0 || v > 1 || t < 0 || t > 1) return [0, 0];
      const out = features.sampleLevel(levels[level], u, v, t, [0, 0]);
      return [out[0], out[1]];
    };
    let seed = 11;
    const r = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
    let checked = 0;
    for (let i = 0; i < 40; i++) {
      const position = [0, 1, 2].map((k) => grid.min[k] + r() * grid.size[k]);
      const z = 1 - 2 * r();
      const phi = 2 * Math.PI * r();
      const direction = [Math.sqrt(1 - z * z) * Math.cos(phi), Math.sqrt(1 - z * z) * Math.sin(phi), z];
      const depths = features.marchShadow(grid, levels, position, direction, 0.2);
      const mine = features.getFeatures(grid, levels, position, direction, depths, new Float32Array(features.neuralInputs));
      const core = vdbFrameMlpInputs(sample as never, 6, grid.unit, position as never, direction as never, depths[0]);
      for (let k = 0; k < core.length; k++) expect(mine[k]).toBeCloseTo(core[k]!, 4);
      checked++;
    }
    expect(checked).toBe(40);
  });

  it("K6.Nb: its 'world' features are the core's (vdbFrameMlpInputs with the reach of vdbFrameMlpReach) at sides 32 and 128", async () => {
    const features = await load("features.mjs");
    const media = await load("media.mjs");
    const medium = media.createMedium("plume", 9);
    for (const side of [32, 128]) {
      const built = media.buildMediumGrid(medium, { voxelDepth: 2, albedo: 0.9, offset: [0.02, -0.01, 0.03], resolution: side });
      const { grid, data } = built;
      const levels = features.buildMips(grid, data);
      const reach = features.referenceReach(built.boxMin, built.boxMax, grid);
      const extent = [0, 1, 2].map((k) => built.boxMax[k] - built.boxMin[k]);
      const core = vdbFrameMlpReach("world", extent, grid.voxel);
      expect(core).toEqual({ unit: reach.unit, shift: reach.shift });
      expect(reach.shift).toBe(side === 32 ? -1 : 1);
      const sample = (level: number, w: number[]): [number, number] => {
        const u = [0, 1, 2].map((k) => (w[k]! - grid.min[k]) / grid.size[k]);
        if (u.some((v) => v < 0 || v > 1)) return [0, 0];
        const out = features.sampleLevel(levels[Math.min(level, levels.length - 1)], u[0], u[1], u[2], [0, 0]);
        return [out[0], out[1]];
      };
      let seed = 5;
      const r = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
      let moved = 0;
      for (let i = 0; i < 30; i++) {
        const position = [0, 1, 2].map((k) => grid.min[k] + (0.2 + 0.6 * r()) * grid.size[k]);
        const direction = [0.3, -0.5, 0.81].map((v, _, a) => v / Math.hypot(a[0]!, a[1]!, a[2]!));
        const depths = features.marchShadow(grid, levels, position, direction, 0.2);
        const mine = features.getFeatures(grid, levels, position, direction, depths, new Float32Array(features.neuralInputs), reach);
        const twin = vdbFrameMlpInputs(sample as never, 6, core.unit, position as never, direction as never, depths[0], core.shift);
        for (let k = 0; k < twin.length; k++) expect(mine[k]).toBeCloseTo(twin[k]!, 4);
        // fail-before: the grid reach ('grid', his) gives other inputs on this side
        const grid0 = vdbFrameMlpInputs(sample as never, 6, grid.unit, position as never, direction as never, depths[0]);
        if (grid0.some((v, k) => Math.abs(v - twin[k]!) > 1e-3)) moved++;
      }
      expect(moved).toBeGreaterThan(20);
    }
  });

  it("K7.4d-a: its cubic chain (buildCubicMips) is the core's (`mlpFeatures: 'cubic'`), and its features on it the core's inputs", async () => {
    const features = await load("features.mjs");
    const media = await load("media.mjs");
    // cumulus: a box of 2 x 1.4 x 2, so the 64 grid has voxels (h, h/2, h)
    const medium = media.createMedium("cumulus", 5);
    const { grid, data } = media.buildMediumGrid(medium, { voxelDepth: 3, albedo: 0.8, offset: [0.01, 0.02, 0.03] });
    const R = grid.resolution;
    expect(grid.voxel[1]).toBe(grid.unit / 2);
    expect(features.cubicReduce(grid)).toEqual([0, 1, 0]);
    expect(vdbFrameMlpCubicReduce(grid.voxel)).toEqual([0, 1, 0]);
    const levels = features.buildCubicMips(grid, data);
    const sizes = vdbFrameMlpCubicSizes(R, [0, 1, 0]);
    expect(levels.map((l: { size: number[] }) => l.size)).toEqual(sizes);
    // the chain texel for texel against the core twins (level 0 from the grid, each level after from the one before)
    const stack = { data: new Float32Array(R * R * R * 4), size: [R, R, R] as [number, number, number], channels: 4 };
    for (let i = 0; i < R * R * R; i++) {
      stack.data[i * 4] = data[i * 2];
      stack.data[i * 4 + 1] = data[i * 2 + 1];
    }
    const chain = sizes.map((size) => ({ data: new Float32Array(size[0] * size[1] * size[2] * 4), size, channels: 4 }));
    let worst = 0;
    sizes.forEach((size, j) => {
      for (let z = 0; z < size[2]; z++)
        for (let y = 0; y < size[1]; y++)
          for (let x = 0; x < size[0]; x++) {
            const core = j === 0 ? vdbFrameMlpCubicTexel(stack, [0, 0, 0], R, [0, 1, 0], [x, y, z]) : vdbFrameMlpMipTexel(chain[j - 1]!, [0, 0, 0], chain[j - 1]!.size, [x, y, z]);
            const at = x + (y + z * size[1]) * size[0];
            chain[j]!.data.set(core, at * 4);
            worst = Math.max(worst, Math.abs(levels[j].data[at * 2] - core[0]!), Math.abs(levels[j].data[at * 2 + 1] - core[1]!));
          }
    });
    // f32 chain (the trainer) against the f64 twin, values up to ~50
    expect(worst).toBeLessThan(2e-5);
    // the features on the cubic chain against vdbFrameMlpInputs over the core's lookup (base 1); the K6.3 chain differs
    const layout = { count: 1, resolution: R, columns: 1, atlasSize: [1, 1] as [number, number], gridMin: [grid.min], gridSize: [grid.size], gridVoxel: [grid.voxel] };
    const cubic = (level: number, w: [number, number, number]) => vdbFrameMlpSampleLevel(layout, stack, [0, 0, 0], chain, level, w, 1);
    const k63 = features.buildMips(grid, data);
    let seed = 17;
    const r = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
    let moved = 0;
    for (let i = 0; i < 40; i++) {
      const position = [0, 1, 2].map((k) => grid.min[k] + (0.15 + 0.7 * r()) * grid.size[k]);
      const z = 1 - 2 * r();
      const phi = 2 * Math.PI * r();
      const direction = [Math.sqrt(1 - z * z) * Math.cos(phi), Math.sqrt(1 - z * z) * Math.sin(phi), z];
      // the march reads the grid itself in both chains
      const depths = features.marchShadow(grid, k63, position, direction, 0.2);
      const mine = features.getFeatures(grid, levels, position, direction, depths, new Float32Array(features.neuralInputs));
      const core = vdbFrameMlpInputs(cubic as never, 6, grid.unit, position as never, direction as never, depths[0]);
      for (let k = 0; k < core.length; k++) expect(mine[k]).toBeCloseTo(core[k]!, 4);
      const old = features.getFeatures(grid, k63, position, direction, depths, new Float32Array(features.neuralInputs));
      if (core.some((v, k) => Math.abs(v - old[k]) > 1e-3)) moved++;
    }
    expect(moved).toBeGreaterThan(30);
    // cubic voxels: the chain is buildMips (the K6.3 levels)
    const cube = media.buildMediumGrid(media.createMedium("plume", 9), { voxelDepth: 2, albedo: 0.9 });
    expect(features.cubicReduce(cube.grid)).toEqual([0, 0, 0]);
    const a = features.buildCubicMips(cube.grid, cube.data);
    const b = features.buildMips(cube.grid, cube.data);
    expect(a.length).toBe(b.length);
    expect(Array.from(a[2].data.slice(0, 64))).toEqual(Array.from(b[2].data.slice(0, 64)));
  });

  it("its path tracer matches a quadrature of single scattering in a uniform medium; ratio tracking agrees with the grid", async () => {
    const features = await load("features.mjs");
    const trace = await load("trace.mjs");
    const grid = features.fitGrid([-1, -1, -1], [1, 1, 1]);
    const sigma = 0.5;
    const data = new Float32Array(grid.resolution ** 3 * 2);
    for (let i = 0; i < data.length; i += 2) data[i] = sigma;
    const light = [0.3, 0.5, 0.8].map((v, _, a) => v / Math.hypot(a[0]!, a[1]!, a[2]!));
    const scene = trace.createTraceScene(grid, data, light, 1);
    const centre0 = [0, 1, 2].map((k) => grid.min[k] + grid.size[k] * [0.5, 0.45, 0.55][k]!);
    // K6.Nb2: a point near the lit side, where a forward lobe sees short paths toward the light and a back lobe long ones
    const lit = [0, 1, 2].map((k) => grid.min[k] + grid.size[k] * [0.5, 0.5, 0.97][k]!);
    const hgOf = (g: number) => (c: number) => (1 - g * g) / (4 * Math.PI * Math.pow(1 + g * g - 2 * g * c, 1.5));
    // K6.Nb2: a dual-lobe phase (1 − w) HG(g1) + w HG(g2) as the trainer's `{ g1, g2, w }` (the report scenes' 0.8, −0.3, 0.2)
    const dual = { g1: 0.8, g2: -0.3, w: 0.2 };
    const dualPhase = (c: number) => (1 - dual.w) * hgOf(dual.g1)(c) + dual.w * hgOf(dual.g2)(c);
    const exitDistance = (p: number[], d: number[]) => {
      let t = Infinity;
      for (let k = 0; k < 3; k++) {
        if (d[k]! > 0) t = Math.min(t, (grid.min[k]! + grid.size[k]! - p[k]!) / d[k]!);
        else if (d[k]! < 0) t = Math.min(t, (grid.min[k]! - p[k]!) / d[k]!);
      }
      return t;
    };
    // 4π · mean over directions of ∫ σ e^{−σ s} p(l·ω) e^{−σ d_light(q)} ds
    const quadrature = (phase: (c: number) => number, centre = centre0) => {
    const n = 1200;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const z = 1 - (2 * (i + 0.5)) / n;
      const phi = Math.PI * (3 - Math.sqrt(5)) * i;
      const w = [Math.sqrt(1 - z * z) * Math.cos(phi), Math.sqrt(1 - z * z) * Math.sin(phi), z];
      const smax = exitDistance(centre, w);
      const steps = 160;
      const ds = smax / steps;
      let line = 0;
      for (let s = 0; s < steps; s++) {
        const t = (s + 0.5) * ds;
        const q = centre.map((c, k) => c + w[k]! * t);
        line += sigma * Math.exp(-sigma * t) * Math.exp(-sigma * exitDistance(q, light)) * ds;
      }
      sum += phase(light[0]! * w[0]! + light[1]! * w[1]! + light[2]! * w[2]!) * line;
    }
    return 4 * Math.PI * (sum / n);
    };
    const estimate = (nee: string, g: number | typeof dual = 0.8, centre = centre0) => {
      const voxelPoint = centre.map((c, k) => (c - grid.min[k]!) / grid.voxel[k]!);
      const random = features.createRandom(99);
      let total = 0;
      let var2 = 0;
      const batches = 40;
      for (let b = 0; b < batches; b++) {
        const e = trace.estimateScatteredFluence(scene, voxelPoint, 2500, random, g, { maxBounces: 1, nee });
        total += e.mean;
        var2 += e.variance;
      }
      return { mean: total / batches, error: Math.sqrt(var2) / batches };
    };
    const expected = quadrature(hgOf(0.8));
    const byGrid = estimate("grid");
    const byRatio = estimate("ratio");
    expect(Math.abs(byGrid.mean - expected)).toBeLessThan(4 * byGrid.error + 0.01 * expected);
    expect(Math.abs(byRatio.mean - expected)).toBeLessThan(4 * byRatio.error + 0.01 * expected);
    // K6.Nb2: the dual-lobe phase against its own quadrature near the lit side; fail-before: its main lobe alone (HG 0.8,
    // what the shipped network was trained on) is resolved apart there
    const expectedDual = quadrature(dualPhase, lit);
    const byDual = estimate("ratio", dual, lit);
    expect(Math.abs(byDual.mean - expectedDual)).toBeLessThan(4 * byDual.error + 0.01 * expectedDual);
    expect(trace.phaseMeanCosine(dual)).toBeCloseTo(0.58, 12);
    expect(Math.abs(quadrature(hgOf(0.8), lit) - expectedDual)).toBeGreaterThan(8 * byDual.error + 0.01 * expectedDual);
  });

  it("K6.Nb2: its phase sampling has the phase's mean cosine (dual-lobe and HG; E[w] = 1, E[w cos θ] = g)", async () => {
    const features = await load("features.mjs");
    const trace = await load("trace.mjs");
    const random = features.createRandom(7);
    const d = [0.36, -0.48, 0.8];
    const out = [0, 0, 0];
    const mean = (lobes: { g1: number; g2: number; w: number }) => {
      let sum = 0;
      const n = 200000;
      for (let i = 0; i < n; i++) {
        trace.samplePhase(d, lobes, random, out);
        sum += out[0]! * d[0]! + out[1]! * d[1]! + out[2]! * d[2]!;
      }
      return sum / n;
    };
    // the standard error of a mean cosine over 2e5 samples is below 2e-3
    expect(mean({ g1: 0.8, g2: -0.3, w: 0.2 })).toBeCloseTo(0.58, 2);
    expect(mean({ g1: 0.8, g2: 0.8, w: 0 })).toBeCloseTo(0.8, 2);
    expect(mean({ g1: 0.3, g2: -0.6, w: 0.5 })).toBeCloseTo(-0.15, 2);
  });

  it("makes media from seeds alone: deterministic, in [0, 1], and its sources read no asset", async () => {
    const media = await load("media.mjs");
    for (const kind of media.mediumKinds as string[]) {
      const a = media.createMedium(kind, 3);
      const b = media.createMedium(kind, 3);
      let any = 0;
      for (let i = 0; i < 200; i++) {
        const p = [Math.sin(i * 1.7) * 0.9, Math.cos(i * 2.3) * 0.7, Math.sin(i * 0.9 + 1) * 0.9];
        const v = a.density(p[0], p[1], p[2]);
        expect(v).toBe(b.density(p[0], p[1], p[2]));
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
        any += v;
      }
      expect(any).toBeGreaterThan(0);
    }
    // D35 (2): procedural media only. A static guard: the training sources import no file reader or decoder.
    for (const name of ["media.mjs", "features.mjs", "trace.mjs", "inputs.mjs"]) {
      const text = readFileSync(new URL(name, dir), "utf8");
      expect(text).not.toMatch(/node:fs|readFileSync|wvdb|\.vdb|\.nvdb|inflateSync/i);
    }
  });

  it("our weights are a valid generic MLP of the same shape as his, with finite outputs", () => {
    const mlp = vdbFrameMlpFromNeural(vdbFrameNeuralWeights);
    expect(vdbFrameMlpCheck(mlp)).toBeNull();
    expect(mlp.layers.map((l) => [l.inputs, l.outputs])).toEqual([
      [20, 32],
      [32, 32],
      [32, 1],
    ]);
    const x = Array.from({ length: 20 }, (_, i) => (i % 7) * 0.4);
    const y = vdbFrameMlpForward(mlp, x);
    expect(Number.isFinite(y)).toBe(true);
    expect(y).toBeGreaterThan(0);
  });
});
