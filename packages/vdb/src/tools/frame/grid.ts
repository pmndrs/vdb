// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/core/frameGrid.js L12–223 (signature helpers, updateGridCascades,
//   getGridRange, getCascadeCasters, updateGridSignatures);
//   src/three-openvdb/frame/webgpu/frameShaderChunks.js L403–414 (frameIsotropicDiffusion),
//   L1061–1194 (createGridNodes: gridUvw, insideGrid, findCascade, sampleTiles, sampleShadows,
//   getGridCell);
//   src/three-openvdb/frame/webgpu/FrameTransmittanceMaterial.js L129–190 (gridExtinction, march,
//   skyTotal), L237–269 (near-extinction skip, slot packing);
//   src/three-openvdb/frame/webgpu/FrameTemporalMaterial.js L119–157 (reprojection, motion blend);
//   src/three-openvdb/frame/webgpu/FrameDensityMaterial.js L172–357 (the grey density pass),
//   FrameLightingMaterial.js L296–436 (the grey lighting pass), FrameEnvironmentGridMaterial.js L92–281
//   (the grey environment grid pass), as CPU twins.
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: engine-free (plain `{ x, y, z }` vectors and boxes instead of three's `Box3`/`Vector3`,
// so `tools` stays free of three; the three adapter passes its own objects, which fit); the shader
// maths as f64 CPU twins (test oracles of the `./three` 'frame' lighting passes); K3.4 adds the octave,
// two-sided and neural (callback) terms; the spectral twins are in spectral.ts (K3.5; they share
// `vdbFrameDensityFroxelSteps`). Divergences: DIVERGES.md (K3.3, K3.4 rows).

/**
 * The world shadow grid of mjurczyk's `'frame'` lighting (K3.3, R1 §6 Step 3), engine-free: the
 * cascade layout (power-of-two voxels, snapped bounds, the last cascade fits every caster), each
 * caster's voxel range in a cascade, the change signatures that skip redraws, and CPU twins of the
 * grid shader maths (atlas cell, cascade search, slice-atlas sampling, the transmittance march,
 * isotropic diffusion, the temporal reprojection). `@pmndrs/vdb/three` `frame/grid.ts` and the
 * 'frame' passes use these; the e2e harness checks the GPU passes against them.
 */

import {
  vdbFrameDistanceFade,
  vdbFrameFroxel,
  vdbFrameNoise,
  vdbFrameOctavesOff,
  vdbFramePhaseColor,
  vdbFrameRand3,
  vdbFrameShadowMarchDepth,
  vdbFrameShadowStep,
  vdbFrameShadowTotal,
  vdbFrameShadowTransmittance,
  vdbFrameShadowedLightColor,
  vdbFrameTwoSidedDiffusion,
  vdbFrameViewPosition,
  type Vec2,
  type Vec3,
  type Vec4, type VDBFrameBeam } from "./index.js";
import { vdbFrameMsExitFactorGrey, vdbFrameMsExitGrey } from "./ms-exit.js";

/** A writable 3-vector (three's `Vector3` fits). */
export interface VDBVec3Like {
  x: number;
  y: number;
  z: number;
}

/** An axis-aligned box (three's `Box3` fits). */
export interface VDBBox3Like {
  min: VDBVec3Like;
  max: VDBVec3Like;
}

const AXES = ["x", "y", "z"] as const;

/** His `pushVector`: x, y (, z (, w)) of a vector into a signature. */
export function vdbSignaturePushVector(values: number[], v: { x: number; y: number; z?: number; w?: number }): void {
  values.push(v.x, v.y);
  if (v.z !== undefined) values.push(v.z);
  if (v.w !== undefined) values.push(v.w);
}

/** His `pushElements`. */
export function vdbSignaturePushElements(values: number[], elements: ArrayLike<number>): void {
  for (let i = 0; i < elements.length; i++) values.push(elements[i]!);
}

/** His `sameValues`: signatures are flat arrays compared value by value. */
export function vdbSameValues(a: ArrayLike<unknown>, b: ArrayLike<unknown>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

const box = { min: { x: 0, y: 0, z: 0 }, max: { x: 0, y: 0, z: 0 } };
const casterBox = { min: { x: 0, y: 0, z: 0 }, max: { x: 0, y: 0, z: 0 } };

const makeEmpty = (b: VDBBox3Like) => {
  b.min.x = b.min.y = b.min.z = Infinity;
  b.max.x = b.max.y = b.max.z = -Infinity;
};
const isEmpty = (b: VDBBox3Like) => b.max.x < b.min.x || b.max.y < b.min.y || b.max.z < b.min.z;
const copyBox = (to: VDBBox3Like, from: VDBBox3Like) => {
  for (const a of AXES) {
    to.min[a] = from.min[a];
    to.max[a] = from.max[a];
  }
};

/**
 * His `updateGridCascades`: the last cascade fits all caster boxes (then far volumes get coarse
 * shadows, not none); finer cascades are around the camera within `shadowDistance`, each half the
 * size of the next; voxels are powers of two and bounds snap to them (shadows stay still while the
 * camera moves). A fine cascade equal to the casters' box is skipped (the last one covers it).
 * Writes `gridMin`, `gridSize`, `gridVoxel` (one entry per cascade); returns the count (0: no casters).
 */
export function vdbFrameGridCascades(
  casterBoxes: readonly VDBBox3Like[],
  cameraPosition: VDBVec3Like,
  shadowDistance: number,
  resolution: number,
  cascades: number,
  gridMin: VDBVec3Like[],
  gridSize: VDBVec3Like[],
  gridVoxel: VDBVec3Like[],
): number {
  makeEmpty(casterBox);
  for (const b of casterBoxes) {
    for (const a of AXES) {
      casterBox.min[a] = Math.min(casterBox.min[a], b.min[a]);
      casterBox.max[a] = Math.max(casterBox.max[a], b.max[a]);
    }
  }
  if (isEmpty(casterBox)) return 0;

  const fineHalfSize = Math.min(
    shadowDistance,
    0.5 * Math.max(casterBox.max.x - casterBox.min.x, casterBox.max.y - casterBox.min.y, casterBox.max.z - casterBox.min.z),
  );

  let count = 0;
  for (let cascade = 0; cascade < cascades; cascade++) {
    if (cascade === cascades - 1) {
      copyBox(box, casterBox);
    } else {
      const halfSize = fineHalfSize / Math.pow(2.0, cascades - 1 - cascade);
      for (const a of AXES) {
        // three Box3.intersect: max of the mins, min of the maxes, then empty when inverted.
        box.min[a] = Math.max(cameraPosition[a] - halfSize, casterBox.min[a]);
        box.max[a] = Math.min(cameraPosition[a] + halfSize, casterBox.max[a]);
      }
      if (isEmpty(box)) makeEmpty(box);
    }

    const equalsCasters = AXES.every((a) => box.min[a] === casterBox.min[a] && box.max[a] === casterBox.max[a]);
    if (isEmpty(box) || (cascade < cascades - 1 && equalsCasters)) continue;

    for (const a of AXES) {
      const extent = Math.max(box.max[a] - box.min[a], 1e-6);
      const voxel = Math.pow(2.0, Math.ceil(Math.log2(extent / (resolution - 1))));
      gridVoxel[count]![a] = voxel;
      gridMin[count]![a] = Math.floor(box.min[a] / voxel) * voxel;
      gridSize[count]![a] = voxel * resolution;
    }
    count++;
  }
  return count;
}

/**
 * K6.Q1b: how the size-adaptive shadow grid picks its cell size per caster (`shadowResolutionMax`). `'optical'`: a cell
 * spans at most {@link VDB_FRAME_ADAPTIVE_OPTICAL_DEPTH} of optical depth at the caster's mean density (the shadow
 * grid interpolates transmittance between cell centres; a thicker cell loses the light's falloff into a dense medium).
 * `'voxels'`: a cell spans at most {@link VDB_FRAME_ADAPTIVE_VOXELS} of the caster's own voxels (a large sparse cloud).
 * `'both'` (the renderer's default): the finer of the two. The K6.R A/B (K6-Q1b handoff): 'optical' alone at half an
 * optical depth asked for 112 to 256 voxels a side (the absorbing bunny 256) and moved the 'neural' MS term; 'voxels'
 * alone missed the dense bunny; 'both' at 2 optical depths gives the large and the dense cloud 80.
 */
export type VDBFrameAdaptiveGridRule = "both" | "optical" | "voxels";

/** K6.Q1b `'optical'`: the optical depth one shadow grid cell may span at the caster's mean density. */
export const VDB_FRAME_ADAPTIVE_OPTICAL_DEPTH = 2;
/** K6.Q1b `'voxels'`: the source voxels one shadow grid cell may span. */
export const VDB_FRAME_ADAPTIVE_VOXELS = 16;
/** K6.Q1b: adaptive resolutions are multiples of this (fewer distinct sizes: fewer grid reallocations). */
export const VDB_FRAME_ADAPTIVE_STEP = 16;

/** One caster for {@link vdbFrameAdaptiveCellSize}: its world box size, voxels across it, and mean extinction. */
export interface VDBFrameAdaptiveCaster {
  /** World size of the caster's box on each axis. */
  size: Vec3;
  /** The source's voxels across the box on each axis (level 0). */
  texels: Vec3;
  /** Extinction coefficient (world units⁻¹) of the shadow grid at the caster's mean non-zero density. */
  meanExtinction: number;
}

/**
 * K6.Q1b: the largest grid cell (world units) the casters ask for under `rule`: the smallest over the casters
 * (Infinity: none asks, e.g. no extinction).
 */
export function vdbFrameAdaptiveCellSize(casters: readonly VDBFrameAdaptiveCaster[], rule: VDBFrameAdaptiveGridRule): number {
  let cell = Infinity;
  for (const c of casters) {
    if (rule !== "optical") {
      for (let a = 0; a < 3; a++) if (c.texels[a]! > 0 && c.size[a]! > 0) cell = Math.min(cell, (VDB_FRAME_ADAPTIVE_VOXELS * c.size[a]!) / c.texels[a]!);
    }
    if (rule !== "voxels" && c.meanExtinction > 0) cell = Math.min(cell, VDB_FRAME_ADAPTIVE_OPTICAL_DEPTH / c.meanExtinction);
  }
  return cell;
}

/**
 * K6.Q1b: the size-adaptive shadow grid resolution. {@link vdbFrameGridCascades} snaps the casters' cascade (the
 * last one) to power-of-two voxels: voxel = 2^⌈log2(extent / (R − 1))⌉, so R alone covers the largest box side with
 * between R / 2 and R cells. This picks the power-of-two voxel at or below `cell` and the smallest R whose cascade
 * uses it (R − 1 ≥ extent / voxel), rounded up to a multiple of {@link VDB_FRAME_ADAPTIVE_STEP}, within [`base`,
 * `max`]. `max` ≤ `base` (the default 0) or no finite `cell` gives `base`: the fixed `shadowResolution`.
 */
export function vdbFrameAdaptiveGridResolution(casterBoxes: readonly VDBBox3Like[], cell: number, base: number, max: number): number {
  if (!(max > base) || !(cell > 0) || !Number.isFinite(cell)) return base;
  let extent = 0;
  for (const a of AXES) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const b of casterBoxes) {
      lo = Math.min(lo, b.min[a]);
      hi = Math.max(hi, b.max[a]);
    }
    if (hi > lo) extent = Math.max(extent, hi - lo);
  }
  if (!(extent > 0)) return base;
  const voxel = Math.pow(2, Math.floor(Math.log2(cell)));
  const need = Math.ceil(extent / voxel - 1e-9) + 1;
  const stepped = Math.ceil(need / VDB_FRAME_ADAPTIVE_STEP) * VDB_FRAME_ADAPTIVE_STEP;
  return Math.max(base, Math.min(Math.floor(max), stepped));
}

const toCell = (value: number, min: number, voxel: number, resolution: number, round: (x: number) => number) =>
  Math.min(resolution, Math.max(0, round((value - min) / voxel)));

/**
 * His `getGridRange`: the voxel rectangle (x0, y0, x1, y1) and the atlas slices (first, count) of a
 * world box in one cascade. Writes `target`; returns false when the box is out of the cascade.
 */
export function vdbFrameGridRange(
  worldBox: VDBBox3Like,
  cascade: number,
  resolution: number,
  gridMin: readonly VDBVec3Like[],
  gridVoxel: readonly VDBVec3Like[],
  target: { rect: { x: number; y: number; z: number; w: number } | Vec4; first: number; count: number },
): boolean {
  const origin = gridMin[cascade]!;
  const voxel = gridVoxel[cascade]!;
  const { min, max } = worldBox;
  const x0 = toCell(min.x, origin.x, voxel.x, resolution, Math.floor);
  const y0 = toCell(min.y, origin.y, voxel.y, resolution, Math.floor);
  const z0 = toCell(min.z, origin.z, voxel.z, resolution, Math.floor);
  const x1 = toCell(max.x, origin.x, voxel.x, resolution, Math.ceil);
  const y1 = toCell(max.y, origin.y, voxel.y, resolution, Math.ceil);
  const z1 = toCell(max.z, origin.z, voxel.z, resolution, Math.ceil);
  if (x1 <= x0 || y1 <= y0 || z1 <= z0) return false;
  if (Array.isArray(target.rect)) {
    target.rect[0] = x0;
    target.rect[1] = y0;
    target.rect[2] = x1;
    target.rect[3] = y1;
  } else {
    const r = target.rect as { x: number; y: number; z: number; w: number };
    r.x = x0;
    r.y = y0;
    r.z = x1;
    r.w = y1;
  }
  target.first = cascade * resolution + z0;
  target.count = z1 - z0;
  return true;
}

/** His `getCascadeCasters`: one item per caster per cascade from `firstCascade`; `pool` is reused. */
export function vdbFrameCascadeCasters<T>(
  casters: readonly T[],
  firstCascade: number,
  count: number,
  pool: { items: { caster: T; cascade: number }[]; entries: { caster: T; cascade: number }[] },
): { caster: T; cascade: number }[] {
  const { items, entries } = pool;
  items.length = 0;
  for (let cascade = firstCascade; cascade < count; cascade++) {
    for (const caster of casters) {
      if (items.length === entries.length) entries.push({ caster, cascade });
      const entry = entries[items.length]!;
      entry.caster = caster;
      entry.cascade = cascade;
      items.push(entry);
    }
  }
  return items;
}

/** The signature state of {@link vdbFrameUpdateGridSignatures} (his renderer fields of the same names). */
export interface VDBFrameGridSignatureState {
  gridSignature: number[];
  nextGridSignature: number[];
  castSignature: number[];
  nextCastSignature: number[];
  casterSignature: number[];
  gridVersion: number;
  castVersion: number;
}

/** A fresh {@link VDBFrameGridSignatureState}. */
export const vdbFrameGridSignatureState = (): VDBFrameGridSignatureState => ({
  gridSignature: [],
  nextGridSignature: [],
  castSignature: [],
  nextCastSignature: [],
  casterSignature: [],
  gridVersion: 0,
  castVersion: 0,
});

/**
 * His `updateGridSignatures`: `gridVersion` changes when the cascades, a caster transform, a caster's
 * data or a caster's shadow props change; `castVersion` only for the last cascade. `pushCaster(values, caster)`
 * adds what the shadow density pass reads of one caster (transform, source identity and version, props).
 * Returns true when `castVersion` changed. Arrays are swapped, never reallocated.
 */
export function vdbFrameUpdateGridSignatures<T>(
  state: VDBFrameGridSignatureState,
  casters: readonly T[],
  count: number,
  resolution: number,
  spectral: boolean,
  gridMin: readonly VDBVec3Like[],
  gridSize: readonly VDBVec3Like[],
  pushCaster: (values: number[], caster: T) => void,
): boolean {
  const casterValues = state.casterSignature;
  const castValues = state.nextCastSignature;
  const gridValues = state.nextGridSignature;

  casterValues.length = 0;
  for (const caster of casters) pushCaster(casterValues, caster);

  // NOTE The cascade count changes the atlas layout, so a new count needs a new draw
  castValues.length = 0;
  castValues.push(casters.length, count, resolution, spectral ? 1 : 0);
  if (count > 0) {
    vdbSignaturePushVector(castValues, gridMin[count - 1]!);
    vdbSignaturePushVector(castValues, gridSize[count - 1]!);
  }
  vdbSignaturePushElements(castValues, casterValues);

  gridValues.length = 0;
  gridValues.push(count);
  for (let i = 0; i < count; i++) {
    vdbSignaturePushVector(gridValues, gridMin[i]!);
    vdbSignaturePushVector(gridValues, gridSize[i]!);
  }
  vdbSignaturePushElements(gridValues, castValues);

  if (!vdbSameValues(gridValues, state.gridSignature)) {
    state.gridVersion++;
    state.nextGridSignature = state.gridSignature;
    state.gridSignature = gridValues;
  }

  const castChanged = !vdbSameValues(castValues, state.castSignature);
  if (castChanged) {
    state.castVersion++;
    state.nextCastSignature = state.castSignature;
    state.castSignature = castValues;
  }
  return castChanged;
}

// ── CPU twins of the grid shader chunks ────────────────────────────────────────────────────────────

/** The grid layout the shaders read (`createGridUniforms`), as plain arrays. */
export interface VDBFrameGridLayout {
  /** Cascades in use (`frameGridCount`). */
  count: number;
  /** Voxels per side (`frameGridResolution`). */
  resolution: number;
  /** Tile columns of the atlas (`frameGridColumns`). */
  columns: number;
  /** Atlas size in texels (`frameGridAtlasSize`). */
  atlasSize: Vec2;
  gridMin: Vec3[];
  gridSize: Vec3[];
  gridVoxel: Vec3[];
}

/** gridUvw: world position → [0, 1]³ of a cascade. */
export function vdbFrameGridUvw(grid: VDBFrameGridLayout, cascade: number, world: Vec3): Vec3 {
  const m = grid.gridMin[cascade]!;
  const s = grid.gridSize[cascade]!;
  return [(world[0] - m[0]) / s[0], (world[1] - m[1]) / s[1], (world[2] - m[2]) / s[2]];
}

/** insideGrid: half a voxel inside the cascade (the linear filter then never reads the clamped edge). */
export function vdbFrameInsideGrid(resolution: number, uvw: Vec3): boolean {
  const inset = 0.5 / resolution;
  return Math.min(uvw[0], uvw[1], uvw[2]) >= inset && Math.max(uvw[0], uvw[1], uvw[2]) <= 1 - inset;
}

/** findCascade: the finest cascade ≥ `firstCascade` that contains the position, or −1. */
export function vdbFrameFindCascade(grid: VDBFrameGridLayout, world: Vec3, firstCascade = 0, maxCascades = 4): number {
  let cascade = -1;
  for (let i = maxCascades - 1; i >= 0; i--) {
    if (i < grid.count && i >= firstCascade && vdbFrameInsideGrid(grid.resolution, vdbFrameGridUvw(grid, i, world))) cascade = i;
  }
  return cascade;
}

/** getGridCell: cascade and grid uvw of an atlas pixel (bottom-left `fragCoord`, a pixel centre). */
export function vdbFrameGridCell(resolution: number, columns: number, fragCoord: Vec2): { cascade: number; gridUvw: Vec3 } {
  const tile: Vec2 = [Math.floor(fragCoord[0] / resolution), Math.floor(fragCoord[1] / resolution)];
  const tileIndex = tile[1] * columns + tile[0];
  const cascade = Math.floor(tileIndex / resolution);
  const z = tileIndex - cascade * resolution;
  return {
    cascade,
    gridUvw: [(fragCoord[0] - tile[0] * resolution) / resolution, (fragCoord[1] - tile[1] * resolution) / resolution, (z + 0.5) / resolution],
  };
}

/**
 * A slice atlas on the CPU: `data` is RGBA (or `channels`) floats, rows **bottom first** (the shaders'
 * `frameFragCoord` convention), `width` × `height` texels. Sampling is the hardware's linear filter
 * with clamp-to-edge, as the render targets are configured (`LinearFilter`).
 */
export interface VDBFrameAtlas {
  data: ArrayLike<number>;
  width: number;
  height: number;
  channels: number;
}

/** Hardware bilinear (texel centres at i + ½, clamp to edge) of a bottom-first atlas at texel coordinates. */
export function vdbFrameAtlasBilinear(atlas: VDBFrameAtlas, x: number, y: number, out: number[] = []): number[] {
  const { data, width, height, channels } = atlas;
  const fx = x - 0.5;
  const fy = y - 0.5;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const ax = fx - x0;
  const ay = fy - y0;
  const cx = (i: number) => Math.min(width - 1, Math.max(0, i));
  const cy = (i: number) => Math.min(height - 1, Math.max(0, i));
  const xa = cx(x0);
  const xb = cx(x0 + 1);
  const ya = cy(y0);
  const yb = cy(y0 + 1);
  for (let c = 0; c < channels; c++) {
    const t00 = data[(ya * width + xa) * channels + c]!;
    const t10 = data[(ya * width + xb) * channels + c]!;
    const t01 = data[(yb * width + xa) * channels + c]!;
    const t11 = data[(yb * width + xb) * channels + c]!;
    out[c] = (t00 * (1 - ax) + t10 * ax) * (1 - ay) + (t01 * (1 - ax) + t11 * ax) * ay;
  }
  out.length = channels;
  return out;
}

/** sampleTiles: hardware bilinear in a slice, linear between slices (z tiles from `tileOffset`). */
export function vdbFrameSampleTiles(atlas: VDBFrameAtlas, resolution: number, tileOffset: number, columns: number, uvw: Vec3): number[] {
  const z = uvw[2] * resolution - 0.5;
  const z0 = Math.min(Math.max(Math.floor(z), 0), resolution - 1);
  const z1 = Math.min(z0 + 1, resolution - 1);
  const blend = Math.min(Math.max(z - z0, 0), 1);
  const xy: Vec2 = [Math.min(Math.max(uvw[0] * resolution, 0.5), resolution - 0.5), Math.min(Math.max(uvw[1] * resolution, 0.5), resolution - 0.5)];
  const tileTexel = (index: number): Vec2 => [(index % columns) * resolution + xy[0], Math.floor(index / columns) * resolution + xy[1]];
  const [ax, ay] = tileTexel(tileOffset + z0);
  const [bx, by] = tileTexel(tileOffset + z1);
  const a = vdbFrameAtlasBilinear(atlas, ax, ay);
  const b = vdbFrameAtlasBilinear(atlas, bx, by);
  return a.map((v, c) => v + (b[c]! - v) * blend);
}

/** sampleGrid: {@link vdbFrameSampleTiles} of one cascade of the grid atlas. */
export function vdbFrameSampleGrid(atlas: VDBFrameAtlas, grid: VDBFrameGridLayout, cascade: number, uvw: Vec3): number[] {
  return vdbFrameSampleTiles(atlas, grid.resolution, cascade * grid.resolution, grid.columns, uvw);
}

/** gridExtinction of the transmittance pass: (extinction, absorption) at a world position, 0 outside the grid. */
export function vdbFrameGridExtinction(atlas: VDBFrameAtlas, grid: VDBFrameGridLayout, world: Vec3): Vec2 {
  const found = vdbFrameFindCascade(grid, world, 0);
  if (found < 0) return [0, 0];
  const s = vdbFrameSampleGrid(atlas, grid, found, vdbFrameGridUvw(grid, found, world));
  return [s[0]!, s[1]!];
}

/**
 * The transmittance pass `march` (grey): one voxel of the finest cascade at the probe per step along the
 * direction's fastest axis, coarser cascades after leaving a fine one, stop outside the grid, at
 * `maxDistance` or past march depth 6 (with octaves, the last octave's). Each step samples `jitter` of the
 * way along it. Returns (direct, total, reduced depth, effective depth); `out.opticalDepth` gets the direct
 * optical depth (the neural input).
 */
export function vdbFrameGridMarch(
  extinctionAt: (world: Vec3) => Vec2,
  grid: VDBFrameGridLayout,
  origin: Vec3,
  direction: Vec3,
  maxDistance: number,
  jitter: number,
  multipleScattering: number,
  octaves: Vec4 = vdbFrameOctavesOff,
  out?: { opticalDepth: number },
  beam: VDBFrameBeam = false,
): Vec4 {
  const depths: Vec3 = [0, 0, 0];
  let traveled = 0;
  const probe: Vec3 = [...origin];
  for (let i = 0; i < 1024; i++) {
    const cascade = vdbFrameFindCascade(grid, probe, 0);
    if (cascade < 0 || traveled >= maxDistance || vdbFrameShadowMarchDepth(depths, multipleScattering, octaves) > 6) break;
    const voxel = grid.gridVoxel[cascade]!;
    const perUnit = Math.max(Math.abs(direction[0]) / voxel[0], Math.abs(direction[1]) / voxel[1], Math.abs(direction[2]) / voxel[2]);
    const step = Math.min(1 / perUnit, maxDistance - traveled);
    const s = extinctionAt([probe[0] + direction[0] * step * jitter, probe[1] + direction[1] * step * jitter, probe[2] + direction[2] * step * jitter]);
    const d = vdbFrameShadowStep(s[0], s[1], multipleScattering);
    depths[0] += d[0] * step;
    depths[1] += d[1] * step;
    depths[2] += d[2] * step;
    for (let c = 0; c < 3; c++) probe[c] = probe[c]! + direction[c]! * step;
    traveled += step;
  }
  // K7.4b-a `beam` (internal `diffusionBeam`): the beam term of the 1D diffusion total
  const t = vdbFrameShadowTransmittance(depths, multipleScattering, octaves, beam);
  if (out) out.opticalDepth = depths[0];
  return [t[0], t[1], depths[2], depths[1]];
}

/**
 * frameIsotropicDiffusion: total transmittance of isotropic light (sky, environment) with diffusion,
 * the two-sided slab 2 (back + z₀) / (front + back + 2 z₀) of the reduced depths (z₀ = ⅔), times
 * exp(−effective front). Opposite directions sum to 2 in a white medium (white furnace).
 */
export function vdbFrameIsotropicDiffusion(frontReduced: number, backReduced: number, frontEffective: number): number {
  const z0 = 2 / 3;
  return ((backReduced + z0) * 2) / (frontReduced + backReduced + 2 * z0) * Math.exp(-frontEffective);
}

/** The shader's `normalize`. */
const normalize3 = (v: Vec3): Vec3 => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 0 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 0];
};

/** One grid light slot of the transmittance pass: position xyz, w < 1.5 a direction to the light, else a position. */
export type VDBFrameShadowLight = Vec4;

/** The multiple scattering modes of the transmittance pass beyond the diffusion value (K3.4). */
export interface VDBFrameTransmittanceModes {
  /** `getFrameScatteringOctaves` (count 0: off). */
  octaves?: Vec4;
  /** multipleScattering 'two-sided': the light slots also march away from the light (frameTwoSidedDiffusion). */
  twoSided?: boolean;
  /**
   * multipleScattering 'neural': the network's scattered light of a slot at a world position, for the unit
   * direction to the light and the slot's direct optical depth (`vdbFrameNeuralLight` bound to its inputs).
   */
  neural?: ((world: Vec3, direction: Vec3, opticalDepth: number) => number) | null;
}

/**
 * The transmittance pass (grey) at one grid voxel: the 4 MRT outputs (vec4 each) his `colorNode` writes,
 * for `lights` (≤ 6 slots) and the sky direction. `fragCoord` is the voxel's atlas pixel (for the jitter
 * noise; `jitter` < 0 is off). Voxels with no extinction within half a voxel keep 1.0 everywhere, as his
 * pass. `modes`: octaves, two-sided or neural (K3.4).
 */
export function vdbFrameTransmittanceVoxel(
  atlas: VDBFrameAtlas,
  grid: VDBFrameGridLayout,
  fragCoord: Vec2,
  lights: readonly VDBFrameShadowLight[],
  skyDirection: Vec3,
  multipleScattering: number,
  jitterValue: number,
  modes: VDBFrameTransmittanceModes = {},
): [Vec4, Vec4, Vec4, Vec4] {
  const octaves = modes.octaves ?? vdbFrameOctavesOff;
  const out: [Vec4, Vec4, Vec4, Vec4] = [
    [1, 1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1],
  ];
  const cell = vdbFrameGridCell(grid.resolution, grid.columns, fragCoord);
  if (cell.cascade >= grid.count) return out;
  const voxel = grid.gridVoxel[cell.cascade]!;
  const m = grid.gridMin[cell.cascade]!;
  const s = grid.gridSize[cell.cascade]!;
  const world: Vec3 = [m[0] + cell.gridUvw[0] * s[0], m[1] + cell.gridUvw[1] * s[1], m[2] + cell.gridUvw[2] * s[2]];
  const extinctionAt = (p: Vec3) => vdbFrameGridExtinction(atlas, grid, p);
  let near = 0;
  for (let i = 0; i < 8; i++) {
    const c: Vec3 = [(i & 1) - 0.5, ((i >> 1) & 1) - 0.5, ((i >> 2) & 1) - 0.5];
    near += extinctionAt([world[0] + c[0] * voxel[0], world[1] + c[1] * voxel[1], world[2] + c[2] * voxel[2]])[0];
  }
  if (!(near > 0)) return out;
  const jitter = vdbFrameNoise(jitterValue, fragCoord);
  const sky = normalize3(skyDirection);
  const slot = (i: number): Vec4 => {
    if (i >= lights.length) return [1, 1, 0, 0];
    const l = lights[i]!;
    const isDirection = l[3] < 1.5;
    const toLight: Vec3 = [l[0] - world[0], l[1] - world[1], l[2] - world[2]];
    const dir = isDirection ? normalize3([l[0], l[1], l[2]]) : normalize3(toLight);
    const optical = { opticalDepth: 0 };
    const result = vdbFrameGridMarch(extinctionAt, grid, world, dir, isDirection ? 1e20 : Math.hypot(...toLight), jitter, multipleScattering, octaves, optical);
    if (modes.twoSided) {
      const back = vdbFrameGridMarch(extinctionAt, grid, world, [-dir[0], -dir[1], -dir[2]], 1e20, jitter, multipleScattering, octaves);
      result[1] = vdbFrameTwoSidedDiffusion(result[0], result[2], result[3], back[2]);
    }
    if (modes.neural) result[1] = result[0] + modes.neural(world, dir, optical.opticalDepth);
    return result;
  };
  const ls = [0, 1, 2, 3, 4, 5].map(slot);
  const up = vdbFrameGridMarch(extinctionAt, grid, world, sky, 1e20, jitter, multipleScattering, octaves);
  const down = vdbFrameGridMarch(extinctionAt, grid, world, [-sky[0], -sky[1], -sky[2]], 1e20, jitter, multipleScattering, octaves);
  const skyTotal = (f: Vec4, b: Vec4) => (multipleScattering > 0 ? vdbFrameIsotropicDiffusion(f[2], b[2], f[3]) : f[1]);
  out[0] = [skyTotal(up, down), skyTotal(down, up), ls[0]![1], ls[1]![1]];
  out[1] = [ls[2]![1], ls[3]![1], ls[4]![1], ls[5]![1]];
  out[2] = [ls[0]![0], ls[1]![0], ls[2]![0], ls[3]![0]];
  out[3] = [ls[4]![0], ls[5]![0], 1, 1];
  return out;
}

/**
 * sampleShadows: the slot atlases at a world position, 1 outside the grid, blended toward the next
 * cascade within 10% of a cascade's sides (no visible cascade borders).
 */
export function vdbFrameSampleShadows(atlases: readonly VDBFrameAtlas[], grid: VDBFrameGridLayout, world: Vec3): number[][] {
  const out = atlases.map(() => [1, 1, 1, 1]);
  const cascade = vdbFrameFindCascade(grid, world, 0);
  if (cascade < 0) return out;
  const uvw = vdbFrameGridUvw(grid, cascade, world);
  atlases.forEach((a, i) => {
    out[i] = vdbFrameSampleGrid(a, grid, cascade, uvw);
  });
  const side = Math.min(uvw[0], uvw[1], uvw[2], 1 - uvw[0], 1 - uvw[1], 1 - uvw[2]);
  const blend = 1 - smoothstep(0, 0.1, side);
  if (blend > 0) {
    const next = vdbFrameFindCascade(grid, world, cascade + 1);
    if (next >= 0) {
      const nextUvw = vdbFrameGridUvw(grid, next, world);
      atlases.forEach((a, i) => {
        const v = vdbFrameSampleGrid(a, grid, next, nextUvw);
        out[i] = out[i]!.map((x, c) => x + (v[c]! - x) * blend);
      });
    }
  }
  return out;
}

/** The inputs of {@link vdbFrameDensityFroxel}: one volume's uniforms and the renderer's, as the density pass reads them. */
export interface VDBFrameDensityInputs {
  /** Froxel grid (width, height, slices), atlas tile columns, the log slice range and the inverse projection. */
  froxelGrid: Vec3;
  columns: number;
  range: Vec2;
  projectionInverse: ArrayLike<number>;
  cameraWorld: ArrayLike<number>;
  /** The volume's view → local unit-box matrix (column-major). */
  viewToLocal: ArrayLike<number>;
  /** Largest texel count of the source (getLod) and its density mip levels (0: no mipmaps). */
  maxTexels: number;
  mipLevels: number;
  worldScale: number;
  subSteps: number;
  /** `frameJitter` (< 0: off). */
  jitter: number;
  fadeRadius: number;
  opacity: number;
  baseColor: Vec3;
  scatterColor: Vec3;
  /** The source's `sampleExtinction(local, lod)` (extinction per world unit). */
  extinctionAt: (local: Vec3, lod: number) => number;
  /**
   * Issue #2 step 2, the stochastic density filter: sub-step i of the slice reads `at(local, lod, xi)` with
   * `xi = vdbFrameRand3(fragCoord, (volume << 16) | i, seed)` (the WGSL `vdbFrameExtinctionStochastic`) instead of
   * `extinctionAt`. `volume` is the record index, `seed` the frame id. Default: none (trilinear).
   */
  stochastic?: { volume: number; seed: number; at: (local: Vec3, lod: number, xi: Vec3) => number } | null;
  /** The 4 transmittance atlases and their layout, or null without shadows. */
  shadows: { atlases: readonly VDBFrameAtlas[]; grid: VDBFrameGridLayout } | null;
  /** K6.2: the 4 transmittance targets at a world position (a stacked 3D texture, `vdbFrameStackShadows`); replaces `shadows`' atlases. */
  shadowsAt?: ((world: Vec3) => number[][]) | null;
  /** K6.2: the source's albedo (base colour × channel) and emission at the visible local position (default: base colour, none). */
  albedoAt?: ((local: Vec3, lod: number) => Vec3) | null;
  emissionAt?: ((local: Vec3, lod: number) => Vec3) | null;
  /** Scene lights with a shadow slot, their positions (slot order) and the renderer phase. */
  sceneLightCount: number;
  lightPositions: readonly Vec4[];
  phase: Vec4;
  /** The renderer's phase spectrum (`getFramePhaseSpectrum`; default (1, 1, 0): one phase) and octaves (K3.4). */
  phaseSpectrum?: Vec3;
  octaves?: Vec4;
  /** Environment mode 'grid': the environment grid atlas (last cascade), its tile columns and the unshadowed light. */
  environmentGrid?: { atlas: VDBFrameAtlas; columns: number; unshadowed: Vec3 } | null;
  /**
   * K6.2b (the core's environment term): the irradiance added as albedo · E / π at the visible world and local
   * position, given the sky up and down totals there (`vdbFrameEnvironmentDensityTerm`).
   */
  environmentAt?: ((world: Vec3, local: Vec3 | null, skyTotals: Vec2) => Vec3) | null;
  /**
   * K6.5b (the core's mesh → volume shadows): the host occluder visibility of slot light `index` at a world position
   * (`vdbFrameOccluderVisibility`); multiplies the slot's direct light (the scattered part is occluded in the
   * transmittance target already). Default: none.
   */
  occluderAt?: ((index: number, world: Vec3) => number) | null;
  /** K6.Q1 shadowed ambient: the sky up / down totals are the fourth target's hemispherical visibilities (z, w). */
  ambientOcclusion?: boolean;
  /**
   * K6.Q1d ('frame' lighting's `ambientPhase: 'dipole'`, no diffusion totals): the phase weight of the visibilities at the visible
   * world position along the froxel's unit view ray, given them (up, down): both × its green channel. The core reads
   * the dipole target there (`vdbFrameStackTarget`) and `vdbFrameAmbientPhaseWeight`. Default none (1).
   */
  ambientWeight?: ((world: Vec3, ray: Vec3, up: number, down: number) => Vec3) | null;
  /**
   * K7.4c (internal `msExit`): the exit code of the scene slots' scattered part (0 isotropic, his; 1 dipole, 2 hg;
   * `vdbFrameMsExitFactorGrey` with the albedo at the visible position). Default 0.
   */
  msExit?: number;
}

/**
 * The density pass of 'frame' lighting at one froxel of one volume (FrameDensityMaterial `buildNodes`,
 * grey, octaves off, no environment term): the slice's sub-step pre-integration through the source,
 * the visible position, and the shadow slots there. Returns the 4 MRT outputs (before additive
 * blending), or null when the froxel is discarded. `fragCoord` is the atlas pixel (bottom-left).
 */
export function vdbFrameDensityFroxel(fragCoord: Vec2, p: VDBFrameDensityInputs): [Vec4, Vec4, Vec4, Vec4] | null {
  const f = vdbFrameDensityFroxelSteps(fragCoord, p);
  if (!f) return null;
  const { viewNear, viewFar, localNear, localFar, t0, segment, steps, subStepLength, lod, jitter, mul } = f;
  const lerp3 = (x: Vec3, y: Vec3, t: number): Vec3 => [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t];
  let extinctionSum = 0;
  let transmittance = 1;
  let visibleWeight = 0;
  let visibleTSum = 0;
  for (let i = 0; i < steps; i++) {
    const t = t0 + segment * ((i + jitter) / steps);
    const e = vdbFrameSliceExtinction(p, fragCoord, i, lerp3(localNear, localFar, t), lod) * p.opacity * vdbFrameDistanceFade(p.fadeRadius, lerp3(viewNear, viewFar, t));
    const stepT = Math.exp(-e * subStepLength);
    const w = transmittance * (1 - stepT);
    visibleWeight += w;
    visibleTSum += w * t;
    extinctionSum += e;
    transmittance *= stepT;
  }
  return densityFroxelTail(p, viewNear, viewFar, mul, extinctionSum, steps, segment, visibleWeight, visibleTSum, { localNear, localFar, lod });
}

/** Sub-step `i`'s extinction in the slice march: `extinctionAt`, or the stochastic filter's one-voxel read (issue #2). */
export function vdbFrameSliceExtinction(p: Pick<VDBFrameDensityInputs, "extinctionAt" | "stochastic">, fragCoord: Vec2, i: number, local: Vec3, lod: number): number {
  const s = p.stochastic;
  return s ? s.at(local, lod, vdbFrameRand3(fragCoord, ((s.volume << 16) | i) >>> 0, s.seed)) : p.extinctionAt(local, lod);
}

/** The froxel geometry of the density pass (and the inject pre-integration): box segment, sub-steps, lods. null: discarded. */
export function vdbFrameDensityFroxelSteps(fragCoord: Vec2, p: Pick<VDBFrameDensityInputs, "froxelGrid" | "columns" | "range" | "projectionInverse" | "viewToLocal" | "maxTexels" | "mipLevels" | "worldScale" | "subSteps" | "jitter">) {
  const froxel = vdbFrameFroxel(p.froxelGrid, p.columns, p.range, p.projectionInverse, fragCoord);
  const mul = (m: ArrayLike<number>, v: Vec3): Vec3 => [0, 1, 2].map((r) => m[r]! * v[0] + m[4 + r]! * v[1] + m[8 + r]! * v[2] + m[12 + r]!) as Vec3;
  const { viewNear, viewFar } = froxel;
  const localNear = mul(p.viewToLocal, viewNear);
  const localFar = mul(p.viewToLocal, viewFar);
  // boxSegment of the unit box
  const dir: Vec3 = [localFar[0] - localNear[0], localFar[1] - localNear[1], localFar[2] - localNear[2]];
  let t0 = 0;
  let t1 = 1;
  {
    let lo = -Infinity;
    let hi = Infinity;
    for (let a = 0; a < 3; a++) {
      const inv = 1 / dir[a]!;
      const ta = (-0.5 - localNear[a]!) * inv;
      const tb = (0.5 - localNear[a]!) * inv;
      lo = Math.max(lo, Math.min(ta, tb));
      hi = Math.min(hi, Math.max(ta, tb));
    }
    t0 = Math.max(0, lo);
    t1 = Math.min(1, hi);
  }
  if (t0 >= t1) return null;
  const segment = t1 - t0;
  const getLod = (size: number) => Math.max(0, Math.log2(size * p.maxTexels));
  const sliceMiddle = (froxel.sliceNear + froxel.sliceFar) * 0.5;
  const a = vdbFrameViewPosition(p.projectionInverse, [froxel.uv[0] + 1 / p.froxelGrid[0], froxel.uv[1]], sliceMiddle);
  const b = vdbFrameViewPosition(p.projectionInverse, froxel.uv, sliceMiddle);
  const widthLod = getLod(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / p.worldScale);
  const sampledLod = p.mipLevels > 0 ? Math.min(widthLod, p.mipLevels) : 0;
  const boxLength = Math.hypot(...dir) * segment;
  const steps = Math.trunc(Math.min(Math.max(Math.ceil(Math.pow(2, getLod(boxLength) - sampledLod) * 2), 1), p.subSteps));
  const subStepLength = (Math.hypot(viewFar[0] - viewNear[0], viewFar[1] - viewNear[1], viewFar[2] - viewNear[2]) * segment) / steps;
  const lod = Math.max(widthLod, getLod(subStepLength / p.worldScale));
  const jitter = vdbFrameNoise(p.jitter, fragCoord);
  return { froxel, viewNear, viewFar, localNear, localFar, t0, segment, steps, subStepLength, lod, jitter, mul };
}

function densityFroxelTail(
  p: VDBFrameDensityInputs,
  viewNear: Vec3,
  viewFar: Vec3,
  mul: (m: ArrayLike<number>, v: Vec3) => Vec3,
  extinctionSum: number,
  steps: number,
  segment: number,
  visibleWeight: number,
  visibleTSum: number,
  at?: { localNear: Vec3; localFar: Vec3; lod: number },
): [Vec4, Vec4, Vec4, Vec4] | null {
  const lerp3 = (x: Vec3, y: Vec3, t: number): Vec3 => [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t];
  const extinction = (extinctionSum / steps) * segment;
  if (!(extinction > 0)) return null;
  const visibleT = visibleWeight > 0 ? visibleTSum / visibleWeight : 0.5;
  const visibleWorld = mul(p.cameraWorld, lerp3(viewNear, viewFar, visibleT));
  const visibleLocal = at ? lerp3(at.localNear, at.localFar, visibleT) : null;
  const albedo: Vec3 = p.albedoAt && visibleLocal ? p.albedoAt(visibleLocal, at!.lod) : [...p.baseColor];
  const sh = p.shadowsAt ? p.shadowsAt(visibleWorld) : p.shadows ? vdbFrameSampleShadows(p.shadows.atlases, p.shadows.grid, visibleWorld) : [1, 2, 3, 4].map(() => [1, 1, 1, 1]);
  const shadow0 = [...sh[0]!];
  const shadow1 = [...sh[1]!];
  const directs = [sh[2]![0]!, sh[2]![1]!, sh[2]![2]!, sh[2]![3]!, sh[3]![0]!, sh[3]![1]!];
  const m = p.cameraWorld;
  const ray = normalize3([0, 1, 2].map((r) => m[r]! * (viewFar[0] - viewNear[0]) + m[4 + r]! * (viewFar[1] - viewNear[1]) + m[8 + r]! * (viewFar[2] - viewNear[2])) as Vec3);
  const slotRef: [number[], number][] = [
    [shadow0, 2],
    [shadow0, 3],
    [shadow1, 0],
    [shadow1, 1],
    [shadow1, 2],
    [shadow1, 3],
  ];
  const octaves = p.octaves ?? vdbFrameOctavesOff;
  const phaseSpectrum = p.phaseSpectrum ?? [1, 1, 0];
  // K7.4c: the slot's total with the scattered part (total − direct) × its exit factor (green); code 0 (and K7.4a-2's 3,
  // whose green factor is 1): his
  const msExitTotal = (direct: number, total: number, v: number, ray: Vec3, lightDir: Vec3) =>
    vdbFrameMsExitGrey(p.msExit ?? 0)
      ? direct * v + (total - direct) * vdbFrameMsExitFactorGrey(p.msExit!, p.phase, phaseSpectrum, ray[0] * lightDir[0] + ray[1] * lightDir[1] + ray[2] * lightDir[2], direct, total - direct, albedo)
      : total - direct * (1 - v);
  slotRef.forEach(([s, c], index) => {
    if (index < p.sceneLightCount) {
      const l = p.lightPositions[index]!;
      const lightDir = l[3] < 1.5 ? ([l[0], l[1], l[2]] as Vec3) : normalize3([l[0] - visibleWorld[0], l[1] - visibleWorld[1], l[2] - visibleWorld[2]]);
      // frameShadowedLight(...).g: the green phase × direct + the scattered light (K6.5b: direct × occluder visibility,
      // passed as (direct·v, total − direct·(1 − v)) so the scattered part total − direct is unchanged)
      const v = p.occluderAt ? p.occluderAt(index, visibleWorld) : 1;
      const direct = directs[index]!;
      // K6.3 octaves: the slot keeps 1 / (1 + depth) unoccluded in the transmittance; both terms take v here
      s[c] =
        octaves[0] > 0
          ? vdbFrameShadowedLightColor(p.phase, phaseSpectrum, octaves, ray, lightDir, [direct, s[c]!])[1] * v
          : vdbFrameShadowedLightColor(p.phase, phaseSpectrum, octaves, ray, lightDir, [direct * v, msExitTotal(direct, s[c]!, v, ray, lightDir)])[1];
    } else {
      s[c] = vdbFrameShadowTotal(s[c]!, octaves);
    }
  });
  shadow0[0] = vdbFrameShadowTotal(shadow0[0]!, octaves);
  shadow0[1] = vdbFrameShadowTotal(shadow0[1]!, octaves);
  // K6.Q1: the hemispherical visibilities replace the sky totals
  if (p.ambientOcclusion) {
    // K6.Q1d: × the phase weight of the pairs' dipole (green)
    const w = p.ambientWeight ? p.ambientWeight(visibleWorld, ray, sh[3]![2]!, sh[3]![3]!)[1] : 1;
    shadow0[0] = sh[3]![2]! * w;
    shadow0[1] = sh[3]![3]! * w;
  }
  const ext = (v: number[]) => v.map((x) => Math.min(x * extinction, 6.0e4)) as Vec4;
  const own = p.emissionAt && visibleLocal ? p.emissionAt(visibleLocal, at!.lod) : ([0, 0, 0] as Vec3);
  const emission: Vec3 = [p.scatterColor[0] + own[0], p.scatterColor[1] + own[1], p.scatterColor[2] + own[2]];
  if (p.environmentGrid && p.shadows) {
    // sampleEnvironmentGrid: the last cascade, its own atlas; the unshadowed light (× the octave total) outside it
    const g = p.shadows.grid;
    const uvw = vdbFrameGridUvw(g, g.count - 1, visibleWorld);
    const outside = vdbFrameShadowTotal(1, octaves);
    const env = vdbFrameInsideGrid(g.resolution, uvw) ? vdbFrameSampleTiles(p.environmentGrid.atlas, g.resolution, 0, p.environmentGrid.columns, uvw) : p.environmentGrid.unshadowed.map((v) => v * outside);
    for (let c = 0; c < 3; c++) emission[c] = emission[c]! + (albedo[c]! * env[c]!) / Math.PI;
  }
  if (p.environmentAt) {
    const env = p.environmentAt(visibleWorld, visibleLocal, [shadow0[0]!, shadow0[1]!]);
    for (let c = 0; c < 3; c++) emission[c] = emission[c]! + (albedo[c]! * env[c]!) / Math.PI;
  }
  return [
    [albedo[0] * extinction, albedo[1] * extinction, albedo[2] * extinction, extinction],
    [emission[0] * extinction, emission[1] * extinction, emission[2] * extinction, visibleT * extinction],
    ext(shadow0),
    ext(shadow1),
  ];
}

/**
 * The environment grid pass (FrameEnvironmentGridMaterial, grey) at one voxel of the last
 * cascade: `fragCoord` is the pixel of the environment grid atlas (`envColumns` tile columns), `lights`
 * the environment lights without a shadow slot, `unshadowed` their colour sum (the value outside the
 * casters). One-voxel steps that stay in the last cascade; with diffusion the two-sided total of the
 * march and the opposite march. Returns the RGBA output.
 */
export function vdbFrameEnvironmentGridVoxel(
  atlas: VDBFrameAtlas,
  grid: VDBFrameGridLayout,
  envColumns: number,
  fragCoord: Vec2,
  lights: readonly { direction: Vec3; color: Vec3 }[],
  unshadowed: Vec3,
  multipleScattering: number,
  octaves: Vec4 = vdbFrameOctavesOff,
): Vec4 {
  const cascade = grid.count - 1;
  const res = grid.resolution;
  const tile: Vec2 = [Math.floor(fragCoord[0] / res), Math.floor(fragCoord[1] / res)];
  const z = tile[1] * envColumns + tile[0];
  const uvw0: Vec3 = [(fragCoord[0] - tile[0] * res) / res, (fragCoord[1] - tile[1] * res) / res, (z + 0.5) / res];
  const voxel = grid.gridVoxel[cascade]!;
  const m = grid.gridMin[cascade]!;
  const s = grid.gridSize[cascade]!;
  const world: Vec3 = [m[0] + uvw0[0] * s[0], m[1] + uvw0[1] * s[1], m[2] + uvw0[2] * s[2]];
  const uvwOf = (p: Vec3): Vec3 => [(p[0] - m[0]) / s[0], (p[1] - m[1]) / s[1], (p[2] - m[2]) / s[2]];
  const sample = (p: Vec3) => vdbFrameSampleGrid(atlas, grid, cascade, uvwOf(p));
  let near = 0;
  for (let i = 0; i < 8; i++) {
    const c: Vec3 = [(i & 1) - 0.5, ((i >> 1) & 1) - 0.5, ((i >> 2) & 1) - 0.5];
    near += sample([world[0] + c[0] * voxel[0], world[1] + c[1] * voxel[1], world[2] + c[2] * voxel[2]])[0]!;
  }
  // Octaves: the unshadowed light gets the octaves too
  const outside = vdbFrameShadowTotal(1, octaves);
  if (!(z < res && near > 0)) return [unshadowed[0] * outside, unshadowed[1] * outside, unshadowed[2] * outside, 1];
  const marchDepths = (dir: Vec3): Vec3 => {
    const perUnit = Math.max(Math.abs(dir[0]) / voxel[0], Math.abs(dir[1]) / voxel[1], Math.abs(dir[2]) / voxel[2]);
    const step = 1 / perUnit;
    const probe: Vec3 = [world[0] + dir[0] * step * 0.5, world[1] + dir[1] * step * 0.5, world[2] + dir[2] * step * 0.5];
    const depths: Vec3 = [0, 0, 0];
    for (let i = 0; i < 1024; i++) {
      const uvw = uvwOf(probe);
      if (uvw.some((v) => v < 0 || v > 1) || vdbFrameShadowMarchDepth(depths, multipleScattering, octaves) > 6) break;
      const v = vdbFrameSampleGrid(atlas, grid, cascade, uvw);
      const d = vdbFrameShadowStep(v[0]!, v[1]!, multipleScattering);
      for (let c = 0; c < 3; c++) {
        depths[c] = depths[c]! + d[c]! * step;
        probe[c] = probe[c]! + dir[c]! * step;
      }
    }
    return depths;
  };
  const irradiance: Vec3 = [0, 0, 0];
  for (const light of lights) {
    const depths = marchDepths(light.direction);
    const total =
      multipleScattering > 0
        ? vdbFrameIsotropicDiffusion(depths[2], marchDepths([-light.direction[0], -light.direction[1], -light.direction[2]])[2], depths[1])
        : vdbFrameShadowTotal(vdbFrameShadowTransmittance(depths, multipleScattering, octaves)[1], octaves);
    for (let c = 0; c < 3; c++) irradiance[c] = irradiance[c]! + light.color[c]! * total;
  }
  return [Math.max(irradiance[0], 0), Math.max(irradiance[1], 0), Math.max(irradiance[2], 0), 1];
}

/**
 * The temporal pass reprojection of a froxel centre (FrameTemporalMaterial L123–157): the previous
 * frame's uv and fractional slice of a world position, and the history blend (the motion of a
 * quarter cell or more uses only the current froxel). Returns null when the point is outside the
 * previous froxel grid (or behind its camera).
 */
export function vdbFrameReproject(
  world: Vec3,
  previousView: ArrayLike<number>,
  previousProjection: ArrayLike<number>,
  previousRange: Vec2,
  grid: Vec3,
  current: { uv: Vec2; slice: number },
  temporalBlend: number,
): { uv: Vec2; slice: number; blend: number } | null {
  const mul = (m: ArrayLike<number>, v: Vec4): Vec4 => {
    const o: Vec4 = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) o[r] = m[r]! * v[0] + m[4 + r]! * v[1] + m[8 + r]! * v[2] + m[12 + r]! * v[3];
    return o;
  };
  const view = mul(previousView, [world[0], world[1], world[2], 1]);
  const clip = mul(previousProjection, view);
  if (!(clip[3] > 0)) return null;
  const uv: Vec2 = [(clip[0] / clip[3]) * 0.5 + 0.5, (clip[1] / clip[3]) * 0.5 + 0.5];
  const t = Math.log(Math.max(-view[2], 1e-6) / previousRange[0]) / Math.log(previousRange[1] / previousRange[0]);
  const slice = t * grid[2] - 0.5;
  const inside = Math.min(uv[0], uv[1]) >= 0 && Math.max(uv[0], uv[1]) <= 1 && slice >= -0.5 && slice <= grid[2] - 0.5;
  if (!inside) return null;
  const motion = Math.hypot((uv[0] - current.uv[0]) * grid[0], (uv[1] - current.uv[1]) * grid[1], slice - current.slice);
  const blend = temporalBlend + (1 - temporalBlend) * Math.min(Math.max(motion * 4, 0), 1);
  return { uv, slice, blend };
}

/** The lights {@link vdbFrameLightingFroxel} reads (the renderer's light uniforms; light probe off). */
export interface VDBFrameLightingInputs {
  ambient: Vec3;
  hemiSky: Vec3;
  hemiGround: Vec3;
  /** Scene lights in slot order: position (w 1 directional, 2 point, 3 spot), colour × intensity; spot (xyz, cos) and penumbra cos; falloff (distance, decay). */
  lights: { position: Vec4; color: Vec3; spot?: Vec4; penumbra?: number; falloff?: Vec2 }[];
  shadowLightCount: number;
  /** The renderer phase (forward g, back g, back weight, Mie mode). */
  phase: Vec4;
  /** `getFrameScatteringOctaves` (K3.4; lights without a shadow slot get the octaves too). */
  octaves?: Vec4;
  /** K3.4 per-channel phases: the renderer's phase spectrum, and the 6 slots' direct transmittance at a world position (sampleShadows of the direct maps). */
  phaseSpectrum?: Vec3;
  directAt?: (world: Vec3) => number[];
  /** Environment lights with a shadow slot (colours), from `environmentShadowSlot`. */
  environmentColors: Vec3[];
  environmentShadowSlot: number;
  /** K6.2: the light probe SH9 (rgb each; three's convention) and the sky direction (default +y) it is read along. */
  probe?: readonly Vec3[];
  sky?: Vec3;
  /**
   * K6.5b: the host occluder visibility of light `index` at the lit world position: lights without a shadow slot are
   * multiplied by it, and with per-channel phases the slot's red / blue direct difference is (the slot values hold it
   * already, `VDBFrameDensityInputs.occluderAt`). Default: none.
   */
  occluderAt?: ((index: number, world: Vec3) => number) | null;
  /** K6.Q1 shadowed ambient: ambient × the mean of the sky up / down values (the hemispherical visibilities). */
  ambientOcclusion?: boolean;
}

/** three's `getShIrradianceAt` (the probe's L2 irradiance at a unit normal). */
function shIrradiance(normal: Vec3, sh: readonly Vec3[]): Vec3 {
  const [x, y, z] = normal;
  const k = [0.886227, 2 * 0.511664 * y, 2 * 0.511664 * z, 2 * 0.511664 * x, 2 * 0.429043 * x * y, 2 * 0.429043 * y * z, z * z * 0.743125 - 0.247708, 2 * 0.429043 * x * z, 0.429043 * (x * x - y * y)];
  return [0, 1, 2].map((c) => k.reduce((sum, w, i) => sum + (sh[i]?.[c] ?? 0) * w, 0)) as Vec3;
}

const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

/** three's `getDistanceAttenuation` (Frostbite window). */
const distanceAttenuation = (d: number, cutoff: number, decay: number) => {
  const falloff = 1 / Math.max(Math.pow(d, decay), 0.01);
  return cutoff > 0 ? falloff * Math.pow(Math.min(Math.max(1 - Math.pow(d / cutoff, 4), 0), 1), 2) : falloff;
};

/**
 * The lighting pass of 'frame' lighting at one froxel (FrameLightingMaterial `createFragmentNode`,
 * grey, light probe off): from the 4 density targets
 * (albedo·σ, σ), (emission·σ, t·σ), (sky up, sky down, slot 0, slot 1)·σ, (slots 2–5)·σ, the froxel's
 * view segment and the camera matrix (column-major). Returns the premultiplied (radiance·α, α), or
 * zeros when σ ≤ 0 (the pass discards; the target is cleared).
 */
export function vdbFrameLightingFroxel(
  density: readonly [Vec4, Vec4, Vec4, Vec4],
  viewNear: Vec3,
  viewFar: Vec3,
  cameraWorld: ArrayLike<number>,
  inputs: VDBFrameLightingInputs,
): Vec4 {
  const [albedoT, emissionT, shadow0T, shadow1T] = density;
  const extinction = albedoT[3];
  if (!(extinction > 0)) return [0, 0, 0, 0];
  const m = cameraWorld;
  const visibleT = Math.min(Math.max(emissionT[3] / extinction, 0), 1);
  const view: Vec3 = [viewNear[0] + (viewFar[0] - viewNear[0]) * visibleT, viewNear[1] + (viewFar[1] - viewNear[1]) * visibleT, viewNear[2] + (viewFar[2] - viewNear[2]) * visibleT];
  const world: Vec3 = [0, 1, 2].map((r) => m[r]! * view[0] + m[4 + r]! * view[1] + m[8 + r]! * view[2] + m[12 + r]!) as Vec3;
  const seg: Vec3 = [viewFar[0] - viewNear[0], viewFar[1] - viewNear[1], viewFar[2] - viewNear[2]];
  const ray = normalize3([0, 1, 2].map((r) => m[r]! * seg[0] + m[4 + r]! * seg[1] + m[8 + r]! * seg[2]) as Vec3);
  const s0 = shadow0T.map((v) => v / extinction);
  const s1 = shadow1T.map((v) => v / extinction);
  const slots = [s0[2]!, s0[3]!, s1[0]!, s1[1]!, s1[2]!, s1[3]!];
  const skyUp = s0[0]! * 0.5;
  const skyDown = s0[1]! * 0.5;
  const spectrum = inputs.phaseSpectrum ?? [1, 1, 0];
  const colorPhase = spectrum[2] > 0.5;
  const directs = colorPhase && inputs.directAt ? inputs.directAt(world) : [1, 1, 1, 1, 1, 1];
  const ambientScale = inputs.ambientOcclusion ? skyUp + skyDown : 1;
  const irradiance: Vec3 = [0, 1, 2].map((c) => inputs.ambient[c]! * ambientScale + inputs.hemiSky[c]! * skyUp + inputs.hemiGround[c]! * skyDown) as Vec3;
  if (inputs.probe) {
    const sky = normalize3(inputs.sky ?? [0, 1, 0]);
    const up = shIrradiance(sky, inputs.probe);
    const down = shIrradiance([-sky[0], -sky[1], -sky[2]], inputs.probe);
    for (let c = 0; c < 3; c++) irradiance[c] = irradiance[c]! + up[c]! * skyUp + down[c]! * skyDown;
  }
  inputs.lights.forEach((light, i) => {
    const p = light.position;
    const toLight: Vec3 = [p[0] - world[0], p[1] - world[1], p[2] - world[2]];
    const lightDistance = Math.hypot(...toLight);
    const dir = p[3] < 1.5 ? ([p[0], p[1], p[2]] as Vec3) : normalize3(toLight);
    const spot = p[3] > 2.5 && light.spot ? smoothstep(light.spot[3], light.penumbra ?? 1, normalize3(toLight)[0] * light.spot[0] + normalize3(toLight)[1] * light.spot[1] + normalize3(toLight)[2] * light.spot[2]) : 1;
    const dist = p[3] > 1.5 ? distanceAttenuation(lightDistance, light.falloff?.[0] ?? 0, light.falloff?.[1] ?? 0) : 1;
    // A light with no shadow slot: no shadow (1, 1); octaves still add their light.
    const unshadowed = vdbFrameShadowedLightColor(inputs.phase, spectrum, inputs.octaves ?? vdbFrameOctavesOff, ray, dir, [1, 1]);
    const hasSlot = i < inputs.shadowLightCount;
    const shadow = i < 6 ? slots[i]! : 1;
    const v = inputs.occluderAt ? inputs.occluderAt(i, world) : 1;
    const factor: Vec3 = hasSlot ? [shadow, shadow, shadow] : [unshadowed[0] * v, unshadowed[1] * v, unshadowed[2] * v];
    // Per-channel phases: the slot holds the green phase; the direct light adds the red and blue difference.
    if (colorPhase && hasSlot) {
      const phase = vdbFramePhaseColor(inputs.phase, spectrum, ray, dir);
      const direct = (i < 6 ? directs[i]! : 1) * v;
      for (let c = 0; c < 3; c++) factor[c] = factor[c]! + (phase[c]! - phase[1]) * direct;
    }
    for (let c = 0; c < 3; c++) irradiance[c] = irradiance[c]! + light.color[c]! * factor[c]! * spot * dist;
  });
  inputs.environmentColors.forEach((color, i) => {
    const slot = inputs.environmentShadowSlot + i;
    const shadow = slot < 6 ? slots[slot]! : 1;
    for (let c = 0; c < 3; c++) irradiance[c] = irradiance[c]! + color[c]! * shadow;
  });
  const alpha = 1 - Math.exp(-extinction * Math.hypot(...seg));
  const out: Vec4 = [0, 0, 0, alpha];
  for (let c = 0; c < 3; c++) {
    const radiance = (albedoT[c]! / extinction) * irradiance[c]! * (1 / Math.PI) + emissionT[c]! / extinction;
    out[c] = radiance * alpha;
  }
  return out;
}
