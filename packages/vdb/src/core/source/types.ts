/**
 * The volume-source seam of the K3 renderer (R1 §4.2): the renderer's shading
 * reads density, mask, albedo and emission through one interface, with two
 * sources behind it, the sparse `VDBGridPool` (K3.2) and dense `.wvdb` levels
 * (`vdbDenseSource`, K3.0). It mirrors mjurczyk's `createVolumeNodes()`
 * (frameShaderChunks.js L834–1028), so his materials port with call-site edits.
 */

import type { VDBSlot } from "../types.js";

/** Optional channels of a source; absent channels compile to constants (mask 1, albedo 1, emission 0). */
export interface VDBVolumeChannels {
  /** True when the source has a mask channel. */
  readonly mask: boolean;
  /** True when the source has an albedo (colour) channel. */
  readonly albedo: boolean;
  /** True when the source has an emission channel. */
  readonly emission: boolean;
}

/** The descriptive half of a source: what every adapter needs, whatever it binds. */
export interface VDBVolumeSourceInfo {
  /** Which backing the source has: the sparse pool or dense textures. */
  readonly kind: "sparse" | "dense";
  /** Voxels across the box at lod 0 (dense: the texture size; sparse: the index bbox extent). */
  readonly texels: readonly [number, number, number];
  /** Prefiltered levels available above level 0 (0 = level 0 only). */
  readonly lodLevels: number;
  /** Which optional channels the source has. */
  readonly channels: VDBVolumeChannels;
  /** `meanNonZero` feeds `normalizeDensity`; `max` bounds the density; `activeVoxels` counts non-zero voxels. */
  readonly stats: { readonly meanNonZero: number; readonly max: number; readonly activeVoxels: number };
  /** Column-major 4x4: local unit box [-0.5, 0.5]³ → source space (dense: uvw in [0, 1]³; sparse: index space). */
  readonly boxToSource: Float32Array;
  /** Bumps when bindings must be rebuilt (new textures after a LOD swap, pool growth). */
  readonly version: number;
  /**
   * K4.22: bumps whenever the volume's content changes, bindings or not (a dense `replace` of the same size writes
   * into the same textures: a sequence frame, a streamed page). Lighting caches key on it (the frame renderer's
   * shadow grid and emission probes). Absent: `version` covers content changes (sparse slots: the image revision).
   */
  readonly revision?: number;
}

/** Options of {@link VDBVolumeSource.wgsl}. */
export interface VDBVolumeSourceWgslOptions {
  /** The bind-group slot the source's bindings start at. */
  readonly slot: VDBSlot;
  /** `march` adds `vdbSrcSkipEmpty` and `vdbSrcMaxIn`. */
  readonly profile: "sample" | "march";
  /** Turn channels the source has off (compiled to constants). Channels it lacks are always constants. */
  readonly channels?: Partial<VDBVolumeChannels>;
}

/**
 * Internal options of {@link VDBVolumeSource.wgsl} (`src/core/internal.ts`, not in the published API): what the
 * frame and reference kernels ask of a source beyond the public options. Both core sources read them. A host's own
 * `VDBVolumeSource` never receives one with the public settings: the kernels pass them only for internal settings
 * (`densityFilter: 'stochastic'`, which then needs `vdbSrcDensityStochastic` from the source).
 */
export interface VDBVolumeSourceWgslInternalOptions extends VDBVolumeSourceWgslOptions {
  /**
   * Issue #2 (stochastic texture filtering, Pharr et al. 2024): also emit
   * `fn vdbSrcDensityStochastic(v: u32, uvw: vec3f, lod: f32, xi: vec3f) -> f32`, the density at lod 0 from ONE
   * voxel picked with probability equal to its trilinear weight (per axis: the upper voxel when `xi.axis < frac`);
   * its expectation over uniform `xi` is `vdbSrcDensity(v, uvw, 0)`. A sparse source reads one tree value instead of
   * eight; a dense source returns `vdbSrcDensity` (its trilinear is already one hardware fetch). The pick replaces the
   * level-0 trilinear wherever `vdbSrcDensity` reads level 0 (lod `'none'`: at every lod; `'coarse-pyramid'`: below the
   * pyramid's base level, blended with the base as `vdbSrcDensity` does; `'node-average'`: at lod 0); elsewhere it is
   * `vdbSrcDensity`. Default false (not emitted). Internal while the frame setting that uses it (`densityFilter`) is.
   */
  readonly stochastic?: boolean;
}

/**
 * A volume source for raw WebGPU kernels. Generated WGSL (all names `vdbSrc*`):
 *
 *   fn vdbSrcDensity (v: u32, uvw: vec3f, lod: f32) -> f32;   // dense: [0, 1]
 *   fn vdbSrcMask    (v: u32, uvw: vec3f, lod: f32) -> f32;   // 1.0 when absent
 *   fn vdbSrcAlbedo  (v: u32, uvw: vec3f, lod: f32) -> vec3f; // vec3(1) when absent
 *   fn vdbSrcEmission(v: u32, uvw: vec3f, lod: f32) -> f32;   // 0.0 when absent
 *   fn vdbSrcTexels  (v: u32) -> vec3f;
 *   fn vdbSrcLodLevels(v: u32) -> f32;
 *   // profile 'march':
 *   fn vdbSrcSkipEmpty(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32) -> f32;
 *   fn vdbSrcSkipSpan (v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, cutoff: f32) -> vec2f; // K6.7/K6.1d; dense: (t0, 1e30)
 *   fn vdbSrcMaxIn   (v: u32, uvwMin: vec3f, uvwMax: vec3f) -> f32;
 *
 * `v` is the volume's source-local slot ({@link VDBVolumeSlot}; a dense source
 * ignores it, its only volume is `v` = 0). `uvw` is in [0, 1]³ of the source box,
 * already offset and wrapped by the caller; `lod` is in levels (log2 of the
 * footprint in lod-0 voxels).
 */
export interface VDBVolumeSource extends VDBVolumeSourceInfo {
  /** Returns the WGSL of the `vdbSrc*` functions for the given slot, profile and channels. */
  wgsl(o: VDBVolumeSourceWgslOptions): string;
  /**
   * Bind group layout entries for the source at `slot` (default visibility compute and fragment).
   *
   * @param slot Where the source's bindings start.
   * @param visibility Shader stages that read them (default compute and fragment).
   */
  layoutEntries(slot: VDBSlot, visibility?: GPUShaderStageFlags): GPUBindGroupLayoutEntry[];
  /** Bind group entries for the source at `slot`; rebuild the bind group when `version` changes. */
  bindEntries(slot: VDBSlot): GPUBindGroupEntry[];
  /** Frees what the source allocated. */
  dispose(): void;
}

/**
 * One volume of a source (K6 group-2 contract, design K6-core-renderer.md §2.1): what `renderer.addVolume` takes.
 * `source` is the object whose `wgsl` / `layoutEntries` / `bindEntries` serve it (volumes that share one source
 * object form one source group: one bind group, one dispatch); `v` is the volume's source-local slot, which the
 * renderer copies into the volume's uniform record and passes as the `v` argument of every `vdbSrc*` call. The
 * {@link VDBVolumeSourceInfo} fields describe this volume (a sparse source serves many volumes, each with its own
 * texels, LOD range, stats and box). A dense source is its own slot (`v` = 0).
 */
export interface VDBVolumeSlot extends VDBVolumeSourceInfo {
  /** The source whose bindings and WGSL serve this volume. */
  readonly source: VDBVolumeSource;
  /** The source-local slot: the `v` of every `vdbSrc*` call for this volume. */
  readonly v: number;
}
