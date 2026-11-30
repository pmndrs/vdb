// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/webgpu/frameNeuralChunks.js L14–129 (dense layers, getLocalInputs, neuralLight: the
//   inputs of his 'neural' network), src/three-openvdb/frame/webgpu/FrameGridMipMaterial.js L10–66 (the 2x2x2 box mip).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: a generic small-MLP description (layer shapes as data, any activation sequence) instead of his fixed
// 20 → 32 → 32 → 1 vec4 layout; the mips are levels of one 3D texture. CPU twins of the core's 'mlp' kernels (K6.3).
// Divergences: DIVERGES.md (K6.3 rows).

/**
 * K6.3, design §3.6 (Q5): the core's `multipleScattering: 'mlp'` is an EXPERIMENTAL generic small-MLP evaluator. A
 * network is data: its layer shapes become a uniform and its weights a storage buffer, so a new network needs no shader
 * change. The inputs are his `'neural'` features at 3·L + 2 values (L feature levels): log(1 + σ h 2^k) at the voxel,
 * h 2^k toward the light and h 2^k away from it for k < L, then log(1 + direct optical depth) and √(absorption /
 * extinction) of level 1. The output is the scattered light (total − direct) of a light slot. Our trained network (K6.N, D36)
 * ({@link vdbFrameMlpFromNeural} of `vdbFrameNeuralWeights`) is the first network, not the definition.
 */

import type { Vec2, Vec3 } from "./index.js";
import type { VDBFrameNeuralNetwork } from "./neural.js";
import { vdbFramePhaseLobes } from "./ambient.js";
import type { VDBFrameTexture3d } from "./stack.js";
import { vdbFrameTrilinear } from "./stack.js";
import { vdbFrameGridUvw, type VDBFrameGridLayout } from "./grid.js";

/** Most layers and the widest layer of the core evaluator (two 64-wide locals). */
export const VDB_FRAME_MLP_MAX_LAYERS = 8;
export const VDB_FRAME_MLP_MAX_WIDTH = 64;
/** Feature levels L of a network (level 0 the grid, mips 1–5 at the K6.N reaches). */
export const VDB_FRAME_MLP_MAX_LEVELS = 6;
/**
 * K6.Nb: mips of the core's feature chain (to one voxel, at most this many). 'world' reaches on a grid finer than
 * {@link VDB_FRAME_MLP_REFERENCE_RESOLUTION} read levels past 5 (level k + shift); levels 0–5 are the K6.N chain.
 */
export const VDB_FRAME_MLP_MAX_MIPS = 8;
/** K6.Nb: the grid side the networks are trained at (`scripts/k6/neural`): the reference of 'world' reaches. */
export const VDB_FRAME_MLP_REFERENCE_RESOLUTION = 64;

/**
 * K6.Nb `mlpReach`: the feature reaches of a network. `'grid'` (K6.N, his): h 2^k with h the last cascade's largest voxel
 * side, level k (the features move with the grid side). `'world'`: unit 2^k with `unit` the voxel the last cascade would
 * have at {@link VDB_FRAME_MLP_REFERENCE_RESOLUTION} (64) over the same casters, read at mip level k + `shift`
 * (shift = log2(unit / h), an integer: both voxels are powers of two). At side 64 both are the same numbers.
 */
export interface VDBFrameMlpReach {
  /** The world length of feature level 0. */
  unit: number;
  /** The mip level of feature level k is max(k + shift, 0) (clamped to the chain by the sampler). */
  shift: number;
}

/** The largest power-of-two voxel side {@link vdbFrameGridCascades} gives a box of `extent` at side `resolution`. */
const cascadeUnit = (extent: readonly number[], resolution: number): number =>
  Math.max(...[0, 1, 2].map((a) => Math.pow(2, Math.ceil(Math.log2(Math.max(extent[a]!, 1e-6) / (resolution - 1))))));

/**
 * K6.Nb: the reach of a network on the last cascade. `extent`: the world size of the casters' box (the union of the
 * caster boxes, the last cascade's box); `voxel`: the last cascade's voxel. `'grid'` gives (max voxel side, 0).
 */
export function vdbFrameMlpReach(mode: "grid" | "world", extent: readonly number[], voxel: readonly number[]): VDBFrameMlpReach {
  const h = Math.max(voxel[0]!, voxel[1]!, voxel[2]!);
  if (mode !== "world" || !(h > 0)) return { unit: h, shift: 0 };
  const unit = cascadeUnit(extent, VDB_FRAME_MLP_REFERENCE_RESOLUTION);
  return { unit, shift: Math.round(Math.log2(unit / h)) };
}

/**
 * K7.4d-a `mlpFeatures: 'cubic'`: the per-axis reduction of the cubic feature chain. The cascade fitter snaps each axis
 * of the last cascade to its own power-of-two voxel, but a feature level is one length (h 2^k, h the largest voxel
 * side). Axis a has voxels of h / 2^e[a]: level 0 of the cubic chain is the box mean of 2^e[0] × 2^e[1] × 2^e[2] voxels
 * (a cube of side h), every level after it a 2 × 2 × 2 box of the one before (a cube of side h 2^k). (0, 0, 0): the
 * voxels are cubes already, and the chain is the K6.3 one.
 */
export function vdbFrameMlpCubicReduce(voxel: readonly number[]): Vec3 {
  const h = Math.max(voxel[0]!, voxel[1]!, voxel[2]!);
  const e = (v: number): number => (h > 0 && v > 0 ? Math.max(0, Math.round(Math.log2(h / v))) : 0);
  return [e(voxel[0]!), e(voxel[1]!), e(voxel[2]!)];
}

/**
 * K7.4d-a: texels per axis of the cubic feature chain's mips: mip j IS feature level j (mip 0 the level-0 boxes of
 * {@link vdbFrameMlpCubicReduce}), max(1, (R >> e[a]) >> j) on axis a, down to one texel and at most
 * {@link VDB_FRAME_MLP_MAX_MIPS} + 1 mips (levels 0 to 8, as the K6.Nb chain plus the grid).
 */
export function vdbFrameMlpCubicSizes(resolution: number, reduce: readonly number[]): Vec3[] {
  const at = (j: number): Vec3 => [0, 1, 2].map((a) => Math.max(1, (resolution >> reduce[a]!) >> j)) as Vec3;
  const sizes = [at(0)];
  while (sizes.length < VDB_FRAME_MLP_MAX_MIPS + 1 && sizes[sizes.length - 1]!.some((n) => n > 1)) sizes.push(at(sizes.length));
  return sizes;
}

/**
 * K7.4d-a: the cubic chain's first kernel (`vdbFrameGridMipReduceCs`) at texel `p` of level 0: the mean of the
 * 2^e[0] × 2^e[1] × 2^e[2] voxels (p << e) + i of the last cascade (each axis clamped to `resolution` − 1) read at
 * `origin` in the stack. `channels` values (2: extinction, absorption; 3: a spectral stack's rgb).
 */
export function vdbFrameMlpCubicTexel(source: VDBFrameTexture3d, origin: readonly number[], resolution: number, reduce: readonly number[], p: Vec3, channels = 2): number[] {
  const sum = new Array<number>(channels).fill(0);
  const n = [1 << reduce[0]!, 1 << reduce[1]!, 1 << reduce[2]!];
  for (let k = 0; k < n[2]!; k++)
    for (let j = 0; j < n[1]!; j++)
      for (let i = 0; i < n[0]!; i++) {
        const q = [p[0] * n[0]! + i, p[1] * n[1]! + j, p[2] * n[2]! + k].map((v, a) => Math.min(v, resolution - 1) + origin[a]!);
        const at = (q[0]! + (q[1]! + q[2]! * source.size[1]) * source.size[0]) * source.channels;
        for (let c = 0; c < channels; c++) sum[c] = sum[c]! + source.data[at + c]!;
      }
  return sum.map((v) => v / (n[0]! * n[1]! * n[2]!));
}

/** K6.Nb: the extra inputs of a network after its 3 L + 2 features (1 for `extra: 'g'`, K6.Nb2: 3 for `'phase'`). */
export function vdbFrameMlpExtraInputs(mlp: { extra?: VDBFrameMlp["extra"] | undefined }): number {
  return mlp.extra === "g" ? 1 : mlp.extra === "phase" ? 3 : 0;
}

/** K6.Nb2: most extra inputs a network may take (the shape uniform's `extra: vec4f`). */
export const VDB_FRAME_MLP_MAX_EXTRA = 4;

/**
 * K6.Nb: the anisotropy input of `extra: 'g'` networks: the phase's mean cosine, (1 − w) g₁ + w g₂ of its two lobes
 * (`vdbFramePhaseLobes`: the Lorenz-Mie modes at the table's asymmetry; spectral: the green channel).
 */
export function vdbFrameMlpPhaseG(phase: readonly [number, number, number, number], phaseSpectrum: readonly [number, number, number]): number {
  const lobes = vdbFramePhaseLobes([...phase], [...phaseSpectrum]);
  return lobes.g[0][1] + (lobes.g[1][1] - lobes.g[0][1]) * lobes.weight;
}

/**
 * K6.Nb2: the anisotropy inputs of `extra: 'phase'` networks: the phase's two lobes (g₁, g₂, w), the phase being
 * (1 − w) HG(g₁) + w HG(g₂) (`vdbFramePhaseLobes`: the Lorenz-Mie modes at the table's asymmetry; spectral: the green
 * channel). Canonical, so one phase has one input: the lobe of weight ≥ ½ first (w ≤ ½), and one lobe (w = 0, or both
 * lobes equal) is (g, g, 0). The trainer's `canonicalPhase` (scripts/k6/neural/inputs.mjs) is the same rule.
 */
export function vdbFrameMlpPhaseInputs(phase: readonly [number, number, number, number], phaseSpectrum: readonly [number, number, number]): [number, number, number] {
  const lobes = vdbFramePhaseLobes([...phase], [...phaseSpectrum]);
  let g1 = lobes.g[0][1];
  let g2 = lobes.g[1][1];
  let w = lobes.weight;
  if (w > 0.5) [g1, g2, w] = [g2, g1, 1 - w];
  return !(w > 0) || g1 === g2 ? [g1, g1, 0] : [g1, g2, w];
}

/** K6.Nb2: the values of a network's extra inputs for a phase (none, the mean cosine, or the lobes). */
export function vdbFrameMlpExtraValues(mlp: Pick<VDBFrameMlp, "extra">, phase: readonly [number, number, number, number], phaseSpectrum: readonly [number, number, number]): number[] {
  if (mlp.extra === "g") return [vdbFrameMlpPhaseG(phase, phaseSpectrum)];
  if (mlp.extra === "phase") return vdbFrameMlpPhaseInputs(phase, phaseSpectrum);
  return [];
}

/** K6.Nb: the byte offset of `VdbFrameMlp.reach` (after `info` and the layer table); K6.Nb2: `extra` follows it. */
export const VDB_FRAME_MLP_REACH_OFFSET = 16 + 16 * VDB_FRAME_MLP_MAX_LAYERS;

/**
 * K6.Nb: the `reach` and (K6.Nb2) `extra` fields of the shape uniform at {@link VDB_FRAME_MLP_REACH_OFFSET}: `reach` =
 * (unit, shift, extra input count, chain base), `extra` = the extra inputs' values (at most
 * {@link VDB_FRAME_MLP_MAX_EXTRA}, f32). K7.4d-a `base`: 0 = level 0 is the grid and level k ≥ 1 mip k − 1 (K6.3); 1 =
 * the cubic chain on a non-cubic cascade, level k is mip k.
 */
export function vdbFrameMlpReachUniform(reach: VDBFrameMlpReach, extra: readonly number[] = [], base: 0 | 1 = 0): Float32Array {
  const u = new Float32Array(8);
  u[0] = reach.unit;
  u[1] = reach.shift;
  u[2] = Math.min(extra.length, VDB_FRAME_MLP_MAX_EXTRA);
  u[3] = base;
  extra.slice(0, VDB_FRAME_MLP_MAX_EXTRA).forEach((v, i) => (u[4 + i] = v));
  return u;
}

/** One dense layer: `outputs` = activation(W · x + b), W row-major (row j = output j). */
export interface VDBFrameMlpLayer {
  inputs: number;
  outputs: number;
  activation: "relu" | "linear";
}

/** A network for the core's experimental `'mlp'` multiple scattering. */
export interface VDBFrameMlp {
  /** A label for warnings and signatures. */
  name?: string;
  /** Feature levels L (2–6): the first layer takes 3 L + 2 inputs. */
  levels: number;
  layers: readonly VDBFrameMlpLayer[];
  /** The output transform of the last layer's first output: `'exp'` = exp(min(o, 4)) (his), `'linear'` = o. */
  output: "exp" | "linear";
  /**
   * K6.Nb: extra inputs after the 3 L + 2 features. `'g'`: the phase's mean cosine (an anisotropy input: one network
   * for every phase; {@link vdbFrameMlpPhaseG}). K6.Nb2 `'phase'`: the phase's lobes g₁, g₂, w (three inputs,
   * {@link vdbFrameMlpPhaseInputs}). Default none (his layout).
   */
  extra?: "g" | "phase";
  /** Per layer, in order: outputs × inputs weights (row-major), then the outputs biases. */
  weights: Float32Array;
}

/** The weight offset of each layer (its row-major W; the biases follow at offset + outputs × inputs). */
export function vdbFrameMlpOffsets(mlp: Pick<VDBFrameMlp, "layers">): number[] {
  const offsets: number[] = [];
  let at = 0;
  for (const l of mlp.layers) {
    offsets.push(at);
    at += l.outputs * (l.inputs + 1);
  }
  return offsets;
}

/** Checks a network the core evaluator runs; returns a reason, or null when it fits. */
export function vdbFrameMlpCheck(mlp: VDBFrameMlp): string | null {
  if (!Number.isInteger(mlp.levels) || mlp.levels < 2 || mlp.levels > VDB_FRAME_MLP_MAX_LEVELS) return `levels must be 2 to ${VDB_FRAME_MLP_MAX_LEVELS} (got ${mlp.levels})`;
  if (mlp.layers.length < 1 || mlp.layers.length > VDB_FRAME_MLP_MAX_LAYERS) return `1 to ${VDB_FRAME_MLP_MAX_LAYERS} layers (got ${mlp.layers.length})`;
  if (mlp.extra !== undefined && mlp.extra !== "g" && mlp.extra !== "phase") return "extra must be 'g', 'phase' or absent";
  const inputs = 3 * mlp.levels + 2 + vdbFrameMlpExtraInputs(mlp);
  if (mlp.layers[0]!.inputs !== inputs) return `the first layer takes 3 × levels + 2${mlp.extra ? ` + ${vdbFrameMlpExtraInputs(mlp)} (extra '${mlp.extra}')` : ""} = ${inputs} inputs (got ${mlp.layers[0]!.inputs})`;
  for (let i = 0; i < mlp.layers.length; i++) {
    const l = mlp.layers[i]!;
    if (!(l.inputs >= 1 && l.inputs <= VDB_FRAME_MLP_MAX_WIDTH && l.outputs >= 1 && l.outputs <= VDB_FRAME_MLP_MAX_WIDTH)) return `layer ${i}: widths must be 1 to ${VDB_FRAME_MLP_MAX_WIDTH}`;
    if (i > 0 && l.inputs !== mlp.layers[i - 1]!.outputs) return `layer ${i} takes ${l.inputs} inputs, the layer before gives ${mlp.layers[i - 1]!.outputs}`;
    if (l.activation !== "relu" && l.activation !== "linear") return `layer ${i}: activation must be 'relu' or 'linear'`;
  }
  if (mlp.output !== "exp" && mlp.output !== "linear") return "output must be 'exp' or 'linear'";
  const total = mlp.layers.reduce((s, l) => s + l.outputs * (l.inputs + 1), 0);
  if (mlp.weights.length !== total) return `expected ${total} weights, got ${mlp.weights.length}`;
  return null;
}

/**
 * His `'neural'` network (vec4 layout: w1 rows, b1, w2 rows, b2, w3, b3.x) as a generic MLP: the same numbers
 * (his layout is row-major with the biases after each W; the 3 pad floats after b3 are dropped).
 */
export function vdbFrameMlpFromNeural(network: VDBFrameNeuralNetwork): VDBFrameMlp {
  const n = network.inputs;
  const h = network.hidden;
  const total = h * (n + 1) + h * (h + 1) + (h + 1);
  return {
    name: network.name ?? "neural",
    levels: network.levels,
    layers: [
      { inputs: n, outputs: h, activation: "relu" },
      { inputs: h, outputs: h, activation: "relu" },
      { inputs: h, outputs: 1, activation: "linear" },
    ],
    output: "exp",
    weights: network.weights.slice(0, total),
  };
}

/** The shape uniform of the core kernel (`VdbFrameMlp`: info, then (inputs, outputs, activation, offset) per layer). */
export function vdbFrameMlpShape(mlp: VDBFrameMlp): Uint32Array {
  const u = new Uint32Array(4 + 4 * VDB_FRAME_MLP_MAX_LAYERS);
  u[0] = mlp.layers.length;
  u[1] = mlp.levels;
  u[2] = mlp.output === "exp" ? 1 : 0;
  u[3] = 3 * mlp.levels + 2 + vdbFrameMlpExtraInputs(mlp);
  const offsets = vdbFrameMlpOffsets(mlp);
  mlp.layers.forEach((l, i) => {
    u[4 + 4 * i] = l.inputs;
    u[5 + 4 * i] = l.outputs;
    u[6 + 4 * i] = l.activation === "relu" ? 1 : 0;
    u[7 + 4 * i] = offsets[i]!;
  });
  return u;
}

/** The forward pass (f64): the last layer's first output through the output transform. */
export function vdbFrameMlpForward(mlp: VDBFrameMlp, inputs: ArrayLike<number>): number {
  const offsets = vdbFrameMlpOffsets(mlp);
  const w = mlp.weights;
  let x = Array.from(inputs);
  mlp.layers.forEach((l, li) => {
    const at = offsets[li]!;
    const bias = at + l.outputs * l.inputs;
    const out: number[] = [];
    for (let j = 0; j < l.outputs; j++) {
      let s = w[bias + j]!;
      for (let i = 0; i < l.inputs; i++) s += w[at + j * l.inputs + i]! * (x[i] ?? 0);
      out.push(l.activation === "relu" ? Math.max(s, 0) : s);
    }
    x = out;
  });
  return mlp.output === "exp" ? Math.exp(Math.min(x[0]!, 4)) : x[0]!;
}

/**
 * Voxels per side of the core's feature mip chain: mip j has max(1, (R >> 1) >> j), down to one voxel and at most
 * {@link VDB_FRAME_MLP_MAX_MIPS} mips (K6.N had at most 5, levels 1–5; K6.Nb runs on to 1 voxel for 'world' reaches:
 * mips 0–4 and so levels 0–5 are unchanged).
 */
export function vdbFrameMlpMipSizes(resolution: number): number[] {
  const base = Math.max(1, resolution >> 1);
  const sizes = [base];
  while (sizes.length < VDB_FRAME_MLP_MAX_MIPS && sizes[sizes.length - 1]! > 1) sizes.push(Math.max(1, sizes[sizes.length - 1]! >> 1));
  return sizes;
}

/**
 * The `gridMips` kernel (his FrameGridMipMaterial box) at texel `p` of a mip of side `size`: the mean of the 2 × 2 × 2
 * source texels 2p + i (each axis clamped to `sourceSize` − 1) of `source` read at `origin` (.xy: extinction, absorption).
 */
export function vdbFrameMlpMipTexel(source: VDBFrameTexture3d, origin: readonly number[], sourceSize: readonly number[], p: Vec3): Vec2 {
  let a = 0;
  let b = 0;
  for (let i = 0; i < 8; i++) {
    const q = [p[0] * 2 + (i & 1), p[1] * 2 + ((i >> 1) & 1), p[2] * 2 + ((i >> 2) & 1)].map((v, k) => Math.min(v, sourceSize[k]! - 1) + origin[k]!);
    const at = (q[0]! + (q[1]! + q[2]! * source.size[1]) * source.size[0]) * source.channels;
    a += source.data[at]!;
    b += source.data[at + 1]!;
  }
  return [a / 8, b / 8];
}

/**
 * sampleLevel on the core's textures: level 0 the last cascade in the shadow stack (`grid`, its origin), level k ≥ 1
 * mip min(k − 1, mips − 1) (`mips[j]`, its own texture), hardware trilinear clamped to the half-texel box; 0 outside.
 * K7.4d-a `base` 1 (the cubic chain on a non-cubic cascade): level k is mip min(k, mips − 1), the grid is not read.
 */
export function vdbFrameMlpSampleLevel(layout: VDBFrameGridLayout, grid: VDBFrameTexture3d, gridOrigin: readonly number[], mips: readonly VDBFrameTexture3d[], level: number, world: Vec3, base: 0 | 1 = 0): Vec2 {
  const cascade = layout.count - 1;
  const uvw = vdbFrameGridUvw(layout, cascade, world);
  if (uvw.some((v) => v < 0 || v > 1)) return [0, 0];
  if (level === 0 && base === 0) {
    const r = layout.resolution;
    const s = vdbFrameTrilinear(grid, uvw.map((v, k) => gridOrigin[k]! + Math.min(Math.max(v * r, 0.5), r - 0.5)));
    return [s[0]!, s[1]!];
  }
  const t = mips[Math.min(level + base - 1, mips.length - 1)]!;
  const s = vdbFrameTrilinear(t, uvw.map((v, k) => Math.min(Math.max(v * t.size[k]!, 0.5), t.size[k]! - 0.5)));
  return [s[0]!, s[1]!];
}

/**
 * The 3 L + 2 inputs at a world position for a unit direction to the light (his getLocalInputs + neuralLight). `h` is
 * the reach unit; K6.Nb `shift` reads feature level k at mip level max(k + shift, 0) ('world' reaches,
 * {@link vdbFrameMlpReach}; 0: his).
 */
export function vdbFrameMlpInputs(sample: (level: number, world: Vec3) => Vec2, levels: number, h: number, world: Vec3, direction: Vec3, opticalDepth: number, shift = 0, extra: readonly number[] = []): number[] {
  const input = new Array<number>(3 * levels + 2 + extra.length).fill(0);
  extra.forEach((v, i) => (input[3 * levels + 2 + i] = v));
  for (let k = 0; k < levels; k++) {
    const reach = h * 2 ** k;
    const level = Math.max(k + shift, 0);
    const s = sample(level, world);
    input[k] = Math.log(s[0] * reach + 1);
    if (k === 1 && s[0] > 0) input[3 * levels + 1] = Math.sqrt(Math.min(1, Math.max(0, s[1] / Math.max(s[0], 1e-20))));
    input[levels + k] = Math.log(sample(level, [world[0] + direction[0] * reach, world[1] + direction[1] * reach, world[2] + direction[2] * reach])[0] * reach + 1);
    input[2 * levels + k] = Math.log(sample(level, [world[0] - direction[0] * reach, world[1] - direction[1] * reach, world[2] - direction[2] * reach])[0] * reach + 1);
  }
  input[3 * levels] = Math.log(opticalDepth + 1);
  return input;
}

// --- K7.4a: spectral media (the network once per channel) ------------------------------------------------------------

/**
 * K7.4a: the spectral `gridMips` kernel at texel `p` (as {@link vdbFrameMlpMipTexel}): the box mean of channels .xyz
 * (extinction rgb of the extinction stack, or absorption rgb of the absorption stack).
 */
export function vdbFrameMlpMipTexelRgb(source: VDBFrameTexture3d, origin: readonly number[], sourceSize: readonly number[], p: Vec3): Vec3 {
  const sum: Vec3 = [0, 0, 0];
  for (let i = 0; i < 8; i++) {
    const q = [p[0] * 2 + (i & 1), p[1] * 2 + ((i >> 1) & 1), p[2] * 2 + ((i >> 2) & 1)].map((v, k) => Math.min(v, sourceSize[k]! - 1) + origin[k]!);
    const at = (q[0]! + (q[1]! + q[2]! * source.size[1]) * source.size[0]) * source.channels;
    for (let c = 0; c < 3; c++) sum[c] = sum[c]! + source.data[at + c]!;
  }
  return [sum[0] / 8, sum[1] / 8, sum[2] / 8];
}

/** K7.4a: {@link vdbFrameMlpSampleLevel} of channels .xyz (a spectral stack and its mips; K7.4d-a `base`); 0 outside. */
export function vdbFrameMlpSampleLevelRgb(layout: VDBFrameGridLayout, grid: VDBFrameTexture3d, gridOrigin: readonly number[], mips: readonly VDBFrameTexture3d[], level: number, world: Vec3, base: 0 | 1 = 0): Vec3 {
  const cascade = layout.count - 1;
  const uvw = vdbFrameGridUvw(layout, cascade, world);
  if (uvw.some((v) => v < 0 || v > 1)) return [0, 0, 0];
  if (level === 0 && base === 0) {
    const r = layout.resolution;
    const s = vdbFrameTrilinear(grid, uvw.map((v, k) => gridOrigin[k]! + Math.min(Math.max(v * r, 0.5), r - 0.5)));
    return [s[0]!, s[1]!, s[2]!];
  }
  const t = mips[Math.min(level + base - 1, mips.length - 1)]!;
  const s = vdbFrameTrilinear(t, uvw.map((v, k) => Math.min(Math.max(v * t.size[k]!, 0.5), t.size[k]! - 0.5)));
  return [s[0]!, s[1]!, s[2]!];
}

/**
 * K7.4a: the network's scattered light of each channel of a spectral medium (the spectral transmittance kernel's
 * `vdbFrameMlpLight3`): one forward pass per channel c on that channel's inputs ({@link vdbFrameMlpInputs} with
 * extinction c, absorption c and the direct optical depth c). `extinction` / `absorption` sample a feature level of the
 * extinction and absorption stacks (rgb). On a grey medium the three channels are the grey network's value.
 */
export function vdbFrameSpectralMlpLight(
  mlp: VDBFrameMlp,
  extinction: (level: number, world: Vec3) => Vec3,
  absorption: (level: number, world: Vec3) => Vec3,
  h: number,
  world: Vec3,
  direction: Vec3,
  opticalDepth: Vec3,
  shift = 0,
  extra: readonly number[] = [],
): Vec3 {
  const out: Vec3 = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const sample = (level: number, p: Vec3): Vec2 => [extinction(level, p)[c]!, absorption(level, p)[c]!];
    out[c] = vdbFrameMlpForward(mlp, vdbFrameMlpInputs(sample, mlp.levels, h, world, direction, opticalDepth[c]!, shift, extra));
  }
  return out;
}

// --- K6.Na: the packed layout (pmndrs/denoiser `denoiser-wgsl` conv.ts `packWeights` / `packBias`, one tap) -------------
// Portions derived from pmndrs/denoiser (MIT, Copyright (c) 2024 Dennis Smolek), commit 3ad5e98:
//   packages/denoiser-wgsl/src/conv.ts `packWeights` (mat4x4 per (output group, input chunk, tap), column j = input
//   channel j of the chunk, row i = output channel 4 × group + i; padded channels zero) and `packBias` (vec4 groups).
// Changes: a dense layer is its 1 × 1 case (one tap, no second source); every layer of the network goes into one
// `array<vec4f>` (each mat4x4 as its 4 columns, then the layer's bias groups), so the kernel keeps one storage buffer (D10).

/** vec4s of one packed layer: ⌈outputs / 4⌉ × ⌈inputs / 4⌉ mat4x4 (4 vec4 each), then ⌈outputs / 4⌉ bias vec4s. */
export function vdbFrameMlpPackedLayerVectors(l: Pick<VDBFrameMlpLayer, "inputs" | "outputs">): number {
  const out4 = Math.ceil(l.outputs / 4);
  return out4 * Math.ceil(l.inputs / 4) * 4 + out4;
}

/** The vec4 offset of each packed layer (its matrices; the bias groups follow at offset + 4 ⌈out/4⌉ ⌈in/4⌉). */
export function vdbFrameMlpPackedOffsets(mlp: Pick<VDBFrameMlp, "layers">): number[] {
  const offsets: number[] = [];
  let at = 0;
  for (const l of mlp.layers) {
    offsets.push(at);
    at += vdbFrameMlpPackedLayerVectors(l);
  }
  return offsets;
}

/**
 * K6.Na: the weights in the packed layout the core's `mlpRuntime: 'packed'` evaluator reads (`array<vec4f>`): per layer,
 * for each output group o and input chunk k the mat4x4 M[o, k] (column j = input 4k + j, row i = output 4o + i,
 * column-major: element (i, j) at 4j + i), then the biases padded to vec4. Padded inputs and outputs are zero, so a
 * padded output is 0 through ReLU or linear and the next layer's padded inputs read 0.
 */
export function vdbFrameMlpPack(mlp: VDBFrameMlp): Float32Array {
  const offsets = vdbFrameMlpOffsets(mlp);
  const packed = vdbFrameMlpPackedOffsets(mlp);
  const last = mlp.layers[mlp.layers.length - 1]!;
  const out = new Float32Array((packed[packed.length - 1]! + vdbFrameMlpPackedLayerVectors(last)) * 4);
  mlp.layers.forEach((l, li) => {
    const w = offsets[li]!;
    const in4 = Math.ceil(l.inputs / 4);
    const out4 = Math.ceil(l.outputs / 4);
    const base = packed[li]! * 4;
    for (let o = 0; o < out4; o++) {
      for (let k = 0; k < in4; k++) {
        const m = base + (o * in4 + k) * 16;
        for (let j = 0; j < 4; j++) {
          const input = 4 * k + j;
          if (input >= l.inputs) continue;
          for (let i = 0; i < 4; i++) {
            const output = 4 * o + i;
            if (output >= l.outputs) continue;
            out[m + 4 * j + i] = mlp.weights[w + output * l.inputs + input]!;
          }
        }
      }
    }
    const bias = base + out4 * in4 * 16;
    for (let j = 0; j < l.outputs; j++) out[bias + j] = mlp.weights[w + l.outputs * l.inputs + j]!;
  });
  return out;
}

/** The shape uniform of the packed evaluator: as {@link vdbFrameMlpShape}, with each layer's offset in vec4s. */
export function vdbFrameMlpPackedShape(mlp: VDBFrameMlp): Uint32Array {
  const u = vdbFrameMlpShape(mlp);
  vdbFrameMlpPackedOffsets(mlp).forEach((offset, i) => {
    u[7 + 4 * i] = offset;
  });
  return u;
}

/**
 * The packed evaluator's forward pass (f64) on {@link vdbFrameMlpPack} data and the shape: per output group the bias
 * plus M[o, k] · x[k] over the input chunks, then the activation. A check that the packing loses nothing: it equals
 * {@link vdbFrameMlpForward} on the unpacked network (the oracle of both evaluators).
 */
export function vdbFrameMlpForwardPacked(packed: ArrayLike<number>, shape: ArrayLike<number>, inputs: ArrayLike<number>): number {
  const count = shape[0]!;
  let x = Array.from({ length: Math.ceil(inputs.length / 4) * 4 }, (_, i) => inputs[i] ?? 0);
  for (let l = 0; l < count; l++) {
    const n = shape[4 + 4 * l]!;
    const m = shape[5 + 4 * l]!;
    const relu = shape[6 + 4 * l] === 1;
    const at = shape[7 + 4 * l]! * 4;
    const in4 = Math.ceil(n / 4);
    const out4 = Math.ceil(m / 4);
    const next = new Array<number>(out4 * 4).fill(0);
    for (let o = 0; o < out4; o++) {
      const bias = at + (out4 * in4 * 4 + o) * 4;
      for (let i = 0; i < 4; i++) {
        let s = packed[bias + i]!;
        for (let k = 0; k < in4; k++) {
          const mat = at + (o * in4 + k) * 16;
          for (let j = 0; j < 4; j++) s += packed[mat + 4 * j + i]! * (x[4 * k + j] ?? 0);
        }
        next[4 * o + i] = relu ? Math.max(s, 0) : s;
      }
    }
    x = next;
  }
  return shape[2] === 1 ? Math.exp(Math.min(x[0]!, 4)) : x[0]!;
}
