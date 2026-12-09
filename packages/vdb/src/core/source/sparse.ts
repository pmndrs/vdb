// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0), through the TSL sparse source
// (`three/sparse-source.ts`, K3.2): frameShaderChunks.js L729–763 (createVolumeUniforms, the source half) and
// L834–1028 (createVolumeNodes).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: engine-free; one source per pool serving every volume through a uniform table indexed by `v`; the
// coarse pyramids of all volumes packed in one r16float texture. Divergences: DIVERGES.md (K3.2 rows, K6.7 row).

/**
 * `vdbSparseSource(pool, options)` (K6.7, design K6-core-renderer.md §2.1): the sparse volume source of the core
 * renderer, on raw WebGPU. One source serves every volume of one `VDBGridPool`:
 *
 *   const source = vdbSparseSource(pool, { followImage: true });
 *   const slot = source.volume({ density: id });       // a VDBVolumeSlot; slot.v indexes the source's table
 *   // per frame, in the host's encoder:
 *   pool.update(encoder);
 *   source.update(encoder);                             // pyramids, layouts, the table (after the pool's update)
 *   // bind group 2: source.layoutEntries(slot2) / source.bindEntries(slot2) (rebuild when source.version moves)
 *   // WGSL: source.moduleWgsl(slot2) (or the renderer's one module with source.module's helpers) + source.wgsl(...)
 *
 * Group 2 at `slot` = { group, firstBinding: b }: b the pool (the VDB module's storage buffer, D10), b + 1 the volume
 * table (`array<VdbSrcVolume, maxVolumes>`, uniform), and with `lod: 'coarse-pyramid'` b + 2 the packed pyramid
 * atlas (r16float `texture_3d<f32>`) and b + 3 its sampler (linear, clamp to edge).
 *
 * The WGSL depends only on the options (LOD strategy, channels, `maxVolumes`, sampling options): boxes, pool ids,
 * LOD ranges and pyramid placements are values in the table, so adding volumes, a sequence frame (`pool.replace`)
 * or a coarse-first swap (`followImage`) never changes it, and with `types` fixed (the default
 * `VDB_ALL_SCALAR_TYPES`; the pyramid kernels of every type are compiled at creation when following images) a
 * swap creates no pipeline and no shader module (G16a).
 *
 * Per volume (see {@link VDBSparseVolume}): `texels`, `lodLevels`, `stats`, `boxToSource`, `bbox` and `version`
 * describe that volume; the source's own copies of the {@link VDBVolumeSourceInfo} fields are aggregates.
 */

import { VDBError } from "../errors.js";
import { VDBRetireQueue } from "../frame/resources.js";
import type { VDBGridInfo, VDBGridPool } from "../pool/pool.js";
import { VDB_ALL_SCALAR_TYPES, type VDBGridTypeName, type VDBSlot } from "../types.js";
import { vdbModuleEntries, vdbModuleWgsl } from "../wgsl/generate.js";
import type { VDBModuleHelper } from "../wgsl/types.js";
import { vdbBoxPyramidSetFallback, vdbCreateBoxPyramid, warmBoxPyramidPipelines, type VDBBoxPyramid, type VDBBoxPyramidInternalOptions } from "../compute/pyramid.js";
import { vdbBoxPyramidLayout, vdbPackPyramidBlocks, type VDBBoxPyramidLayout } from "../../tools/frame/pyramid-layout.js";
import { vdbSparseDensityStats } from "../../tools/frame/sparse.js";
import type { VDBVolumeChannels, VDBVolumeSlot, VDBVolumeSource, VDBVolumeSourceWgslInternalOptions, VDBVolumeSourceWgslOptions } from "./types.js";
import { packSparseRecord, sparseBindings, sparseRecordBytes, sparseSourceWgsl, SPARSE_FLAG, VDB_SPARSE_NO_FALLBACK, type SparseRecord, type SparseWgslConfig } from "./sparse-wgsl.js";
import { VDBSparseBrickCache, type VDBSparseBrickCounters, type VDBSparseBrickMode } from "./brick-cache.js";
import { VDB_BRICK_KERNELS, vdbBrickKernelUse, type VDBBrickKernel, type VDBBrickKernels } from "../../tools/frame/brick-cache.js";

type Vec3 = [number, number, number];

/** WebGPU flag values (the globals do not exist in Node). */
const BUFFER = { MAP_READ: 0x1, COPY_DST: 0x8, UNIFORM: 0x40 } as const;
const TEXTURE = { COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4 } as const;
const STAGE_FRAGMENT_COMPUTE = 0x2 | 0x4;
/** Updates a replaced GPU object outlives (the core's retire rule: destroyed two updates later). */
const RETIRE_UPDATES = 2;

/** The LOD strategies (R1 §4.3; `three/sparse-source.ts`). */
export type VDBSparseLod = "none" | "coarse-pyramid" | "node-average";

/** Inclusive voxel index box. */
export interface VDBSparseIndexBox {
  /** Smallest voxel index (inclusive). */
  min: Vec3;
  /** Largest voxel index (inclusive). */
  max: Vec3;
}

/** Options of {@link vdbSparseSource}. */
export interface VDBSparseSourceOptions {
  /** LOD strategy (default `'coarse-pyramid'`, the K3.2 pick). */
  lod?: VDBSparseLod;
  /** `'coarse-pyramid'`: base level texels on the longest side at most (default 128). */
  pyramidMax?: number;
  /** `'clamp01'` clamps each density sample to [0, 1] (his 8-bit range); default `'none'`. */
  normalize?: "none" | "clamp01";
  /** Grid types the source's volumes may hold (default `VDB_ALL_SCALAR_TYPES`); the VDB module must decode them. */
  types?: readonly VDBGridTypeName[];
  /**
   * G16a: follow the grids' images. When a channel grid's `imageRevision` moves and every channel grid of the volume
   * is resident, `update()` re-reads its boxes, world box and pyramid size from `pool.info` (values in the table, so
   * nothing recompiles) and bumps the volume's `version`. Not with per-volume `indexBox`, `auxIndexBoxes` or `bbox`.
   */
  followImage?: boolean;
  /** `march` profile: the HDDA empty-space query (`vdbSrcSkipSpan`); default true. False: it never skips (smaller module). */
  skipEmpty?: boolean;
  /** K3.2d: level 0 through `vdbSampleFast` (module helper `'fastTrilinear'`); default true. */
  fastTrilinear?: boolean;
  /** K3.2d: one accessor per invocation across samples (`var<private>`); default true. */
  cacheAccessor?: boolean;
  /** Channels the WGSL compiles (default: grows with the volumes' channels; fixed when given). */
  channels?: Partial<VDBVolumeChannels>;
  /** Volume slots (the WGSL table size, default 64; 224 bytes each, ≤ the device's uniform binding size). */
  maxVolumes?: number;
  /**
   * The `lod: 'coarse-pyramid'` level-0 band (#80, D51); other lods ignore it. `'base'` (default): a lookup finer than
   * the pyramid base level L0 reads level 0, blended toward the base by l / L0. `'mid'`: level 0 only below lod 2.
   * `'narrow'`: level 0 only below lod 1. Narrower bands read the dense pyramid where `'base'` walks the tree: faster
   * and a smaller brick working set on large clouds, at a small loss of detail (WDAS cloud, cache off, single-scattering
   * bias +1.0 / +0.4 points for `'mid'`, +3.5 / +1.6 for `'narrow'`; `'mid'` ~2.1x faster at 960x540, ~1.0x at 1080p;
   * `'narrow'` 5 to 7x and 2x). No effect on grids whose pyramid base L0 is 1 (about 256 voxels across or less).
   */
  pyramidBand?: "base" | "mid" | "narrow";
  /** Label prefix of the GPU objects. */
  label?: string;
}

/**
 * Internal options of {@link vdbSparseSource} (`core/internal.ts`; not part of the public options until the K6.T A/B).
 * K3.2f: the brick cache (`brick-cache.ts`).
 */
export interface VDBSparseSourceInternalOptions extends VDBSparseSourceOptions {
  /** Level-0 density through a brick cache: `'off'` (default), `'f32'` (bit-identical) or `'f16'` (one filtered fetch). */
  brickCache?: "off" | VDBSparseBrickMode;
  /** Most atlas bricks (default: 64 MiB of atlas). */
  brickCapacity?: number;
  /** Most bricks filled per update (default 1024 f32, 256 f16). */
  brickBudget?: number;
  /** Most pages over the volumes (default 2²²); volumes past it read the tree. */
  brickPagesMax?: number;
  /**
   * K3.2f-e: which frame kernels read and mark the cache: `'all'` (default), `'gather-marks'` (all read, the gather
   * marks) or `'gather-only'` (the gather reads and marks, the others read the tree). `tools` `VDBBrickKernels`.
   */
  brickKernels?: VDBBrickKernels;
  /**
   * K3.2f-e: count the marks per kernel (`vdbSparseBrickCacheInfo(source).kernelMarks`): every kernel marks its own
   * section of the marks buffer; the residency still follows `brickKernels`, so the images do not change. Default false.
   */
  brickMarkStats?: boolean;
  /**
   * K3.2f-d: constant pages share no brick: the fill also tests whether a brick's 729 texels are one value, and such
   * pages (read back a few updates later) give their atlas slot back and read the value from their page word
   * (`tools` `VDB_BRICK_CONSTANT_FLAG`). f32 only, not with `partial`. Default false: the K3.2f WGSL and fill byte
   * for byte.
   */
  brickConstant?: boolean;
  /**
   * K3.2f-e1: per-volume admission (default true): a volume whose marked pages do not fit the atlas reads the tree and
   * marks nothing (exact either way), and probes again later. false: K3.2f (an overflowing volume evicts and refills).
   */
  brickAdmission?: boolean;
  /**
   * K4.22a-c2: compile the partial-grid rule in (a volume table field per volume, `vdbSrcPartialLevel0` and the module
   * helper `'leafAddress'`), so {@link VDBSparseVolumeFallback} fallbacks set by `vdbSparseSetFallback` are read.
   * Default false: the WGSL, the module and the table are the ones before it byte for byte.
   */
  partial?: boolean;
}

/**
 * K4.22a-c2 (internal): where a volume's density grid is partly in. `grid`: the pool id of the grid read where a
 * leaf is missing (a coarse-first preview of the same volume, any voxel size; it must be of a compiled type).
 * `arrived`: the byte offset within the density grid's image up to which leaves are in; a leaf whose first byte is
 * at an offset >= `arrived` is missing (NanoVDB's leaves come last, in address order).
 */
export interface VDBSparseVolumeFallback {
  readonly grid: number;
  readonly arrived: number;
}

/**
 * K3.2f-e (internal): `source.wgsl()` options of the frame kernels: which kernel the WGSL is for (`'gather'` when
 * absent), so the brick cache can mark per kernel. A dense source ignores it.
 */
export interface VDBSparseSourceWgslInternalOptions extends VDBVolumeSourceWgslInternalOptions {
  readonly brickKernel?: VDBBrickKernel;
}

/** The pool ids of one volume's channels. `albedo`: one grey grid or three (RGB). */
export interface VDBSparseVolumeGrids {
  /** Pool id of the density grid. */
  density: number;
  /** Pool id of an optional mask grid (multiplies the density). */
  mask?: number;
  /** Pool id of one grey albedo grid, or three ids for RGB. */
  albedo?: number | readonly [number, number, number];
  /** Pool id of an optional emission (temperature) grid. */
  emission?: number;
}

/** Per-volume options of {@link VDBSparseSource.volume}. */
export interface VDBSparseVolumeOptions {
  /** Density index box the unit box covers (default: the grid's index bbox). Not with `followImage`. */
  indexBox?: VDBSparseIndexBox;
  /** Index boxes of the aux grids (default: each grid's own bbox). Not with `followImage`. */
  auxIndexBoxes?: Partial<Record<"mask" | "albedo" | "emission", VDBSparseIndexBox>>;
  /** World box (default: the density cell box through the grid's transform, as an AABB). Not with `followImage`. */
  bbox?: [Vec3, Vec3];
  /** Density stats; default from `image`, else read back from the pool by `update()` once the grid is resident. */
  stats?: { meanNonZero: number; max: number; activeVoxels: number };
  /** The density grid's CPU image (for the stats). */
  image?: Uint32Array;
}

/** One volume of a sparse source: its slot and its own layout (the {@link VDBVolumeSlot} fields describe it). */
export interface VDBSparseVolume extends VDBVolumeSlot {
  readonly kind: "sparse";
  readonly source: VDBSparseSource;
  /** The pool ids of the channels. */
  readonly ids: Readonly<VDBSparseVolumeGrids>;
  /** The density index box the unit box covers. */
  readonly indexBox: VDBSparseIndexBox;
  /** World box (AABB of the density cell box). */
  readonly bbox: [Vec3, Vec3];
  /** `'coarse-pyramid'`: the pyramid layout and where its blocks sit in the packed atlas (null before the first update). */
  readonly pyramid: { readonly layout: VDBBoxPyramidLayout; readonly base: Vec3 | null; readonly atlas: Vec3 | null } | null;
  /** Times the stats were recomputed from a read-back image. */
  readonly statsUpdates: number;
  /** Times the layout was re-read after an image change (`followImage`). */
  readonly layoutUpdates: number;
  /** True once `remove()` ran. */
  readonly removed: boolean;
  /** Frees the slot (its `v` may be reused by a later volume) and its pyramid. */
  remove(): void;
}

/** What `update()` did. */
export interface VDBSparseSourceUpdate {
  /** Pyramid builds recorded into the encoder. */
  readonly pyramidBuilds: number;
  /** Volumes whose layout was re-read (`followImage`). */
  readonly relayouts: number;
  /** True when `version` moved since the previous `update()` (a new atlas texture or pool buffer): rebuild bind group 2. */
  readonly rebind: boolean;
}

/** The sparse source of the core renderer. */
export interface VDBSparseSource extends VDBVolumeSource {
  readonly kind: "sparse";
  readonly pool: VDBGridPool;
  readonly lod: VDBSparseLod;
  readonly followImage: boolean;
  readonly maxVolumes: number;
  /** What the shader's one VDB module must include (profile, helpers, types). */
  readonly module: { readonly profile: "sample" | "march"; readonly helpers: readonly VDBModuleHelper[]; readonly types: readonly VDBGridTypeName[] };
  /** Live volumes, by slot. */
  readonly volumes: readonly VDBSparseVolume[];
  /** GPU bytes the source allocated: the table, the packed atlas, the pyramids' scratch buffers. */
  readonly gpuBytes: { readonly table: number; readonly atlas: number; readonly pyramidScratch: number };
  /** Pyramid builds recorded so far. */
  readonly pyramidBuilds: number;
  /** Adds a volume; returns its slot (lowest free `v`). */
  volume(grids: VDBSparseVolumeGrids, options?: VDBSparseVolumeOptions): VDBSparseVolume;
  /**
   * Records this frame's source work into the host's encoder: re-reads followed layouts, packs and (re)builds the
   * pyramids whose grid image changed or whose block moved, writes the volume table (`queue.writeBuffer`) and
   * starts stats readbacks. Call once per submitted encoder, after `pool.update(encoder)` in the same encoder, and
   * build bind group 2 after it (Traps).
   */
  update(encoder: GPUCommandEncoder): VDBSparseSourceUpdate;
  /** The VDB module for `slot` with this source's needs (plus `helpers`), for shaders that sample only this source. */
  moduleWgsl(slot: VDBSlot, helpers?: Iterable<VDBModuleHelper>): string;
  /** Resolves when the stats readbacks in flight have landed. */
  settled(): Promise<void>;
  /** The packed pyramid atlas (r16float; a 1³ placeholder before the first pyramid), for tests and readbacks. */
  readonly atlas: GPUTexture | null;
}

const bad = (message: string) => new VDBError("VDB_BAD_OPTION", `vdbSparseSource: ${message}`);

function checkSlot(slot: VDBSlot, where: string): VDBSlot {
  if (!slot || !Number.isInteger(slot.group) || slot.group < 0 || !Number.isInteger(slot.firstBinding) || slot.firstBinding < 0) {
    throw bad(`${where}: slot must be { group, firstBinding } with non-negative integers, got ${JSON.stringify(slot)}.`);
  }
  return slot;
}

const copyBox = (b: { min: readonly number[]; max: readonly number[] }): VDBSparseIndexBox => ({ min: [b.min[0]!, b.min[1]!, b.min[2]!], max: [b.max[0]!, b.max[1]!, b.max[2]!] });
const sizeOf = (b: VDBSparseIndexBox): Vec3 => [b.max[0] - b.min[0] + 1, b.max[1] - b.min[1] + 1, b.max[2] - b.min[2] + 1];
const sameBox = (a: VDBSparseIndexBox, b: VDBSparseIndexBox) => a.min.every((v, i) => v === b.min[i]) && a.max.every((v, i) => v === b.max[i]);

/** World AABB of an index cell box through a 3x4 row-major affine (the TSL source's `worldBox`). */
function worldBox(box: VDBSparseIndexBox, m: Float64Array): [Vec3, Vec3] {
  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let c = 0; c < 8; c++) {
    const p = [c & 1 ? box.max[0] + 0.5 : box.min[0] - 0.5, c & 2 ? box.max[1] + 0.5 : box.min[1] - 0.5, c & 4 ? box.max[2] + 0.5 : box.min[2] - 0.5];
    for (let r = 0; r < 3; r++) {
      const v = m[r * 4]! * p[0]! + m[r * 4 + 1]! * p[1]! + m[r * 4 + 2]! * p[2]! + m[r * 4 + 3]!;
      lo[r] = Math.min(lo[r]!, v);
      hi[r] = Math.max(hi[r]!, v);
    }
  }
  return [lo, hi];
}

/** Local unit box → sample index space: p = min − ½ + (local + ½)·size (column-major; the TSL source's). */
function boxToIndex(b: VDBSparseIndexBox): Float32Array {
  const [sx, sy, sz] = sizeOf(b);
  return new Float32Array([sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, b.min[0] - 0.5 + 0.5 * sx, b.min[1] - 0.5 + 0.5 * sy, b.min[2] - 0.5 + 0.5 * sz, 1]);
}

/** A coarse pyramid shared by the volumes with the same density grid and box. */
interface PyramidEntry {
  readonly key: string;
  readonly gridId: number;
  readonly box: VDBSparseIndexBox;
  readonly layout: VDBBoxPyramidLayout;
  refs: number;
  gpu: VDBBoxPyramid | null;
  base: Vec3 | null;
  atlas: Vec3 | null;
  /** A (re)build is needed whatever the grid's revision (new or moved block). */
  dirty: boolean;
}

interface Readback {
  readonly buffer: GPUBuffer;
  readonly revision: number;
  readonly recordedAt: number;
  mapping: Promise<void> | null;
}

class SparseVolume implements VDBSparseVolume {
  readonly kind = "sparse" as const;
  readonly source: SparseSource;
  readonly v: number;
  readonly ids: Readonly<VDBSparseVolumeGrids>;
  readonly channels: VDBVolumeChannels;
  indexBox: VDBSparseIndexBox;
  auxBoxes: Record<"mask" | "albedo" | "emission", VDBSparseIndexBox | null>;
  texels: [number, number, number];
  lodLevels = 0;
  stats: { meanNonZero: number; max: number; activeVoxels: number };
  boxToSource: Float32Array;
  bbox: [Vec3, Vec3];
  statsUpdates = 0;
  layoutUpdates = 0;
  removed = false;
  entry: PyramidEntry | null = null;
  /** The channel grids' newest imageRevision the layout describes (followImage) and the pool revision last checked. */
  layoutRevision = 0;
  layoutPoolRevision = -1;
  /** The density imageRevision the stats describe; -1 = none yet (read back once resident). */
  statsRevision: number;
  readback: Readback | null = null;
  readonly poolIds: number[];
  /** K4.22a-c2: the partial grid's fallback (null: none) and how often it changed (the slot's `revision`). */
  fallback: VDBSparseVolumeFallback | null = null;
  fallbackChanges = 0;
  #versionSeen = { poolRevision: -1, value: 0 };

  constructor(source: SparseSource, v: number, ids: VDBSparseVolumeGrids, o: VDBSparseVolumeOptions) {
    this.source = source;
    this.v = v;
    const albedo = Array.isArray(ids.albedo) ? ([...ids.albedo] as unknown as [number, number, number]) : ids.albedo;
    this.ids = Object.freeze({ ...ids, ...(albedo !== undefined ? { albedo } : {}) });
    this.channels = { mask: ids.mask !== undefined, albedo: ids.albedo !== undefined, emission: ids.emission !== undefined };
    this.poolIds = [...new Set([ids.density, ids.mask, ids.emission, ...(Array.isArray(albedo) ? albedo : [albedo])].filter((x): x is number => x !== undefined))];
    const pool = source.pool;
    const density = pool.info(ids.density);
    this.indexBox = copyBox(o.indexBox ?? density.indexBBox);
    this.texels = sizeOf(this.indexBox);
    if (this.texels.some((t) => !(t > 0))) throw bad("the density index box is empty.");
    const aux = o.auxIndexBoxes ?? {};
    const box = (id: number | undefined, given?: VDBSparseIndexBox) => (id === undefined ? null : copyBox(given ?? pool.info(id).indexBBox));
    this.auxBoxes = { mask: box(ids.mask, aux.mask), albedo: box(this.albedoId, aux.albedo), emission: box(ids.emission, aux.emission) };
    this.boxToSource = boxToIndex(this.indexBox);
    this.bbox = o.bbox ? [[...o.bbox[0]], [...o.bbox[1]]] : worldBox(this.indexBox, density.indexToWorld);
    const clamp01 = source.normalize === "clamp01";
    this.stats = o.stats ? { ...o.stats } : o.image ? vdbSparseDensityStats(o.image, clamp01) : { meanNonZero: 0, max: 0, activeVoxels: 0 };
    this.statsRevision = o.stats || o.image ? density.imageRevision : -1;
    this.layoutRevision = this.poolIds.reduce((r, id) => Math.max(r, pool.info(id).imageRevision), 0);
  }

  get albedoId(): number | undefined {
    const a = this.ids.albedo;
    return Array.isArray(a) ? a[0] : (a as number | undefined);
  }

  /** Content version: the image revision the layout describes (following), else the newest channel imageRevision. */
  get version(): number {
    if (this.source.followImage) return this.layoutRevision;
    const pool = this.source.pool;
    if (pool.revision !== this.#versionSeen.poolRevision) {
      let value = 0;
      for (const id of this.poolIds) {
        try {
          value = Math.max(value, pool.info(id).imageRevision);
        } catch {
          // A removed grid: keep the others' revision.
        }
      }
      this.#versionSeen = { poolRevision: pool.revision, value };
    }
    return this.#versionSeen.value;
  }

  /**
   * K4.22a-c2: bumps when the content changes without an image change (a fallback set, moved or cleared) on top of
   * `version` (equal to `version` without `partial`).
   */
  get revision(): number {
    return this.version + this.fallbackChanges;
  }

  get pyramid(): VDBSparseVolume["pyramid"] {
    const e = this.entry;
    return e ? { layout: e.layout, base: e.base, atlas: e.atlas } : null;
  }

  /** Re-reads every box from the pool (followImage). */
  relayout(): void {
    const pool = this.source.pool;
    const density = pool.info(this.ids.density);
    this.indexBox = copyBox(density.indexBBox);
    this.texels = sizeOf(this.indexBox);
    this.boxToSource = boxToIndex(this.indexBox);
    this.bbox = worldBox(this.indexBox, density.indexToWorld);
    const aux = (id: number | undefined) => (id === undefined ? null : copyBox(pool.info(id).indexBBox));
    this.auxBoxes = { mask: aux(this.ids.mask), albedo: aux(this.albedoId), emission: aux(this.ids.emission) };
    this.layoutUpdates++;
  }

  /** The table record. */
  record(): SparseRecord {
    const ids = this.ids;
    const albedo = ids.albedo === undefined ? [0, 0, 0] : Array.isArray(ids.albedo) ? ids.albedo : [ids.albedo as number, ids.albedo as number, ids.albedo as number];
    const flags =
      (this.channels.mask ? SPARSE_FLAG.mask : 0) |
      (this.channels.albedo ? SPARSE_FLAG.albedo : 0) |
      (Array.isArray(ids.albedo) ? SPARSE_FLAG.albedoRgb : 0) |
      (this.channels.emission ? SPARSE_FLAG.emission : 0);
    const minOf = (b: VDBSparseIndexBox | null) => (b ? b.min : [0, 0, 0]);
    const sizeOfBox = (b: VDBSparseIndexBox | null) => (b ? sizeOf(b) : [1, 1, 1]);
    const e = this.entry;
    const layout = e?.layout;
    return {
      ids: [ids.density, ids.mask ?? 0, ids.emission ?? 0, flags],
      albedo: [albedo[0]!, albedo[1]!, albedo[2]!, 0],
      lod: [this.lodLevels, layout?.level ?? 0, layout?.atlas?.levels.length ?? 0, this.stats.max],
      densityMin: this.indexBox.min,
      densitySize: this.texels,
      maskMin: minOf(this.auxBoxes.mask),
      maskSize: sizeOfBox(this.auxBoxes.mask),
      albedoMin: minOf(this.auxBoxes.albedo),
      albedoSize: sizeOfBox(this.auxBoxes.albedo),
      emissionMin: minOf(this.auxBoxes.emission),
      emissionSize: sizeOfBox(this.auxBoxes.emission),
      pyrBase: e?.base ?? [0, 0, 0],
      pyrSize: layout?.dimensions ?? [1, 1, 1],
      pyrMip: [...(e?.atlas ?? [0, 0, 0]), layout?.atlas?.dimensions[0] ?? 1],
      ...(this.source.partial ? { fallback: [this.fallback?.grid ?? VDB_SPARSE_NO_FALLBACK, this.fallback?.arrived ?? 0, 0, 0] as const } : {}),
    };
  }

  remove(): void {
    this.source.removeVolume(this);
  }
}

class SparseSource implements VDBSparseSource {
  readonly kind = "sparse" as const;
  readonly pool: VDBGridPool;
  readonly lod: VDBSparseLod;
  readonly normalize: "none" | "clamp01";
  readonly followImage: boolean;
  readonly maxVolumes: number;
  /** K4.22a-c2: the partial-grid rule is compiled in. */
  readonly partial: boolean;
  readonly #recordBytes: number;
  readonly module: VDBSparseSource["module"];
  readonly boxToSource = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  pyramidBuilds = 0;
  readonly #device: GPUDevice;
  readonly #label: string;
  readonly #types: readonly VDBGridTypeName[];
  readonly #pyramidMax: number;
  readonly #fixedChannels: Partial<VDBVolumeChannels> | null;
  readonly #channels: { -readonly [K in keyof VDBVolumeChannels]: boolean } = { mask: false, albedo: false, emission: false };
  readonly #wgslBase: Omit<SparseWgslConfig, "slot" | "profile" | "channels">;
  readonly #slots: (SparseVolume | null)[] = [];
  readonly #pyramids = new Map<string, PyramidEntry>();
  readonly #table: GPUBuffer;
  readonly #sampler: GPUSampler | null;
  #atlas: GPUTexture | null = null;
  #ownVersion = 0;
  #lastVersion = -1;
  #packDirty = false;
  #tableDirty = true;
  #updates = 0;
  #retired: { at: number; destroy: () => void }[] = [];
  /** K6.10a: due objects are destroyed in a later task (several updates may share one encoder and one submit). */
  readonly #later = new VDBRetireQueue();
  readonly #mappings = new Set<Promise<void>>();
  #disposed = false;
  /** K3.2f: the brick cache (null when off) and whether its page layout must be redone. */
  readonly #bricks: VDBSparseBrickCache | null;
  /** K3.2f-e: which kernels read and mark the cache, and whether each marks its own section (counts per kernel). */
  readonly #brickKernels: VDBBrickKernels;
  readonly #brickMarkStats: boolean;
  #bricksLayout = true;

  constructor(pool: VDBGridPool, o: VDBSparseSourceInternalOptions) {
    if (!pool || typeof (pool as { info?: unknown }).info !== "function" || !(pool as { device?: unknown }).device) throw bad("pass a VDBGridPool.");
    this.pool = pool;
    this.#device = pool.device;
    this.#label = o.label ?? "vdb sparse source";
    const lod = o.lod ?? "coarse-pyramid";
    if (lod !== "none" && lod !== "coarse-pyramid" && lod !== "node-average") throw bad(`unknown lod ${JSON.stringify(lod)}; use 'none', 'coarse-pyramid' or 'node-average'.`);
    this.lod = lod;
    const normalize = o.normalize ?? "none";
    if (normalize !== "none" && normalize !== "clamp01") throw bad(`unknown normalize ${JSON.stringify(normalize)}; use 'none' or 'clamp01'.`);
    this.normalize = normalize;
    if (o.followImage !== undefined && typeof o.followImage !== "boolean") throw bad("followImage must be a boolean.");
    this.followImage = o.followImage ?? false;
    const types = o.types ?? VDB_ALL_SCALAR_TYPES;
    if (!Array.isArray(types) || types.length === 0 || types.some((t) => !VDB_ALL_SCALAR_TYPES.includes(t))) throw bad(`types must list grid types (${VDB_ALL_SCALAR_TYPES.join(", ")}), got ${JSON.stringify(types)}.`);
    this.#types = Object.freeze([...types]);
    this.#pyramidMax = o.pyramidMax ?? 128;
    if (!Number.isInteger(this.#pyramidMax) || this.#pyramidMax < 1) throw bad(`pyramidMax must be a positive integer, got ${o.pyramidMax}.`);
    const skipEmpty = o.skipEmpty ?? true;
    const fastTrilinear = o.fastTrilinear ?? true;
    const cacheAccessor = o.cacheAccessor ?? true;
    const uniformLimit = (this.#device.limits as { maxUniformBufferBindingSize?: number } | undefined)?.maxUniformBufferBindingSize ?? 65536;
    if (o.partial !== undefined && typeof o.partial !== "boolean") throw bad("partial must be a boolean.");
    this.partial = o.partial ?? false;
    this.#recordBytes = sparseRecordBytes(this.partial);
    const maxVolumes = o.maxVolumes ?? 64;
    const cap = Math.floor(uniformLimit / this.#recordBytes);
    if (!Number.isInteger(maxVolumes) || maxVolumes < 1 || maxVolumes > cap) throw bad(`maxVolumes must be an integer in [1, ${cap}] (${this.#recordBytes} B each in one uniform binding), got ${o.maxVolumes}.`);
    this.maxVolumes = maxVolumes;
    this.#fixedChannels = o.channels ? { ...o.channels } : null;
    if (this.#fixedChannels) Object.assign(this.#channels, { mask: !!o.channels!.mask, albedo: !!o.channels!.albedo, emission: !!o.channels!.emission });
    const brick = o.brickCache ?? "off";
    if (brick !== "off" && brick !== "f32" && brick !== "f16") throw bad(`brickCache must be 'off', 'f32' or 'f16', got ${JSON.stringify(o.brickCache)}.`);
    const pyramidBand = o.pyramidBand ?? "base";
    if (pyramidBand !== "base" && pyramidBand !== "narrow" && pyramidBand !== "mid") throw bad(`pyramidBand must be 'base', 'narrow' or 'mid', got ${JSON.stringify(o.pyramidBand)}.`);
    if (o.brickConstant !== undefined && typeof o.brickConstant !== "boolean") throw bad("brickConstant must be a boolean.");
    const brickConstant = o.brickConstant === true && brick !== "off";
    if (brickConstant && brick !== "f32") throw bad("brickConstant needs brickCache 'f32'.");
    if (brickConstant && this.partial) throw bad("brickConstant is not supported with partial.");
    this.#wgslBase = {
      lod,
      fastTrilinear,
      cacheAccessor,
      clamp01: normalize === "clamp01",
      skipEmpty,
      maxVolumes,
      ...(brick !== "off" ? { brick } : {}),
      ...(brickConstant ? { brickConstant: true } : {}),
      ...(this.partial ? { partial: true } : {}),
      ...(pyramidBand !== "base" && lod === "coarse-pyramid" ? { pyramidBand } : {}),
    };
    const brickKernels = o.brickKernels ?? "all";
    if (brickKernels !== "all" && brickKernels !== "gather-marks" && brickKernels !== "gather-only") throw bad(`brickKernels must be 'all', 'gather-marks' or 'gather-only', got ${JSON.stringify(o.brickKernels)}.`);
    if (o.brickMarkStats !== undefined && typeof o.brickMarkStats !== "boolean") throw bad("brickMarkStats must be a boolean.");
    this.#brickKernels = brickKernels;
    this.#brickMarkStats = o.brickMarkStats ?? false;
    const helpers: VDBModuleHelper[] = [];
    if (skipEmpty) helpers.push("cellBoundTrilinear", "hddaCellEnd");
    if (lod === "node-average") helpers.push("nodeAverage");
    if (fastTrilinear) helpers.push("fastTrilinear");
    if (this.partial) helpers.push("leafAddress");
    this.module = Object.freeze({ profile: skipEmpty || lod === "node-average" ? "march" : "sample", helpers: Object.freeze(helpers), types: this.#types });

    this.#table = this.#device.createBuffer({ label: `${this.#label} volumes`, size: maxVolumes * this.#recordBytes, usage: BUFFER.UNIFORM | BUFFER.COPY_DST });
    if (lod === "coarse-pyramid") {
      this.#sampler = this.#device.createSampler({
        label: `${this.#label} pyramid sampler`,
        magFilter: "linear",
        minFilter: "linear",
        mipmapFilter: "nearest",
        addressModeU: "clamp-to-edge",
        addressModeV: "clamp-to-edge",
        addressModeW: "clamp-to-edge",
      });
      this.#atlas = this.#newAtlas([1, 1, 1]);
      // G16a: a following source compiles the pyramid kernels of every type now, so a swap creates no pipeline.
      if (this.followImage) warmBoxPyramidPipelines(this.#device, this.#types, this.partial);
    } else {
      this.#sampler = null;
    }
    this.#bricks =
      brick === "off"
        ? null
        : new VDBSparseBrickCache(
            this.#device,
            pool,
            {
              mode: brick,
              types: this.#types,
              maxVolumes,
              label: this.#label,
              ...(o.brickCapacity !== undefined ? { capacity: o.brickCapacity } : {}),
              ...(o.brickBudget !== undefined ? { budget: o.brickBudget } : {}),
              ...(o.brickPagesMax !== undefined ? { pagesMax: o.brickPagesMax } : {}),
              kernels: brickKernels,
              markStats: this.#brickMarkStats,
              ...(brickConstant ? { constant: true } : {}),
              ...(o.brickAdmission !== undefined ? { admission: o.brickAdmission } : {}),
              ...(this.partial ? { partial: true } : {}),
            },
            { retire: (destroy) => this.#retire(destroy), rebind: () => this.#ownVersion++ },
          );
  }

  /** K3.2f: the brick cache (null when off), for counters, tests and probes. */
  get brickCache(): VDBSparseBrickCache | null {
    return this.#bricks;
  }

  // ---- VDBVolumeSourceInfo (aggregates over the live volumes; per volume, read the slot) ----

  get channels(): VDBVolumeChannels {
    return { ...this.#channels };
  }

  get texels(): [number, number, number] {
    const t: Vec3 = [1, 1, 1];
    for (const s of this.volumes) for (let a = 0; a < 3; a++) t[a] = Math.max(t[a]!, s.texels[a]!);
    return t;
  }

  get lodLevels(): number {
    return this.volumes.reduce((m, s) => Math.max(m, s.lodLevels), 0);
  }

  get stats(): { meanNonZero: number; max: number; activeVoxels: number } {
    let sum = 0;
    let count = 0;
    let max = 0;
    for (const s of this.volumes) {
      sum += s.stats.meanNonZero * s.stats.activeVoxels;
      count += s.stats.activeVoxels;
      max = Math.max(max, s.stats.max);
    }
    return { meanNonZero: count > 0 ? sum / count : 0, max, activeVoxels: count };
  }

  /** Bumps when bind group 2 must be rebuilt: a new atlas texture, or the pool's buffer replaced (`pool.version`). */
  get version(): number {
    return this.#ownVersion + this.pool.version;
  }

  get volumes(): readonly SparseVolume[] {
    return this.#slots.filter((s): s is SparseVolume => s !== null);
  }

  get atlas(): GPUTexture | null {
    return this.#atlas;
  }

  get gpuBytes(): VDBSparseSource["gpuBytes"] {
    const a = this.#atlas;
    let scratch = 0;
    for (const e of this.#pyramids.values()) scratch += e.gpu?.gpuBytes.scratch ?? 0;
    return { table: this.#table.size, atlas: a ? 2 * a.width * a.height * a.depthOrArrayLayers : 0, pyramidScratch: scratch };
  }

  // ---- volumes ----

  #check(): void {
    if (this.#disposed) throw new VDBError("VDB_DISPOSED", "vdbSparseSource: the source was disposed; create a new one.");
  }

  #checkTypes(infos: readonly { id: number; type: VDBGridTypeName }[], what: string): void {
    const missing = infos.filter((i) => !this.#types.includes(i.type));
    if (missing.length === 0) return;
    throw new VDBError(
      "VDB_TYPE_NOT_COMPILED",
      `vdbSparseSource: ${what} is ${missing.map((m) => `grid ${m.id}: ${m.type}`).join(", ")}, but the source compiles only ${this.#types.join(", ")}; ` +
        `it would read 0. Make the source with types that include every type the images will have (a coarse-first stream lists them in VDBCoarseFirstEvent.types).`,
    );
  }

  volume(grids: VDBSparseVolumeGrids, o: VDBSparseVolumeOptions = {}): VDBSparseVolume {
    this.#check();
    if (!grids || !Number.isInteger(grids.density)) throw bad("volume(): grids.density must be a pool grid id.");
    if (Array.isArray(grids.albedo) && grids.albedo.length !== 3) throw bad("volume(): albedo must be one id or three (RGB).");
    if (this.followImage) {
      const fixed = (["indexBox", "auxIndexBoxes", "bbox"] as const).filter((k) => o[k] !== undefined);
      if (fixed.length) throw bad(`followImage re-reads every box from the pool; drop ${fixed.join(", ")} (fixed boxes).`);
    }
    const ids = [grids.density, grids.mask, grids.emission, ...(Array.isArray(grids.albedo) ? grids.albedo : [grids.albedo])].filter((x): x is number => x !== undefined);
    const infos: VDBGridInfo[] = ids.map((id) => this.pool.info(id));
    this.#checkTypes(infos, "a channel grid");
    if (this.lod === "node-average" && !infos[0]!.hasStats) throw bad("lod 'node-average' reads node statistics; this grid has none (rebuild it with stats).");
    const channels = { mask: grids.mask !== undefined, albedo: grids.albedo !== undefined, emission: grids.emission !== undefined };
    if (this.#fixedChannels) {
      const off = (Object.keys(channels) as (keyof VDBVolumeChannels)[]).filter((k) => channels[k] && !this.#channels[k]);
      if (off.length) throw bad(`volume(): the source compiles channels ${JSON.stringify(this.#channels)}; this volume has ${off.join(", ")} (make the source with channels that include it).`);
    }
    let v = this.#slots.indexOf(null);
    if (v < 0) v = this.#slots.length;
    if (v >= this.maxVolumes) throw new VDBError("VDB_POOL_FULL", `vdbSparseSource: all ${this.maxVolumes} volume slots are used (maxVolumes).`);
    const volume = new SparseVolume(this, v, grids, o);
    this.#slots[v] = volume;
    for (const k of Object.keys(channels) as (keyof VDBVolumeChannels)[]) if (channels[k]) this.#channels[k] = true;
    this.#attachPyramid(volume);
    this.#tableDirty = true;
    this.#bricksLayout = true;
    return volume;
  }

  /** K4.22a-c2: sets or clears a volume's fallback (see {@link vdbSparseSetFallback}). */
  setFallback(v: number, fallback: VDBSparseVolumeFallback | null): void {
    this.#check();
    if (!this.partial) throw bad("setFallback needs a source made with partial: true (the rule is compiled in only then).");
    const volume = Number.isInteger(v) ? this.#slots[v] : undefined;
    if (!volume) throw bad(`setFallback: no volume at slot ${v}.`);
    let next: VDBSparseVolumeFallback | null = null;
    if (fallback !== null) {
      if (!fallback || !Number.isInteger(fallback.grid) || fallback.grid < 0 || fallback.grid >= VDB_SPARSE_NO_FALLBACK) throw bad(`setFallback: grid must be a pool grid id, got ${JSON.stringify(fallback?.grid)}.`);
      if (!Number.isInteger(fallback.arrived) || fallback.arrived < 0 || fallback.arrived > 0xffffffff) throw bad(`setFallback: arrived must be a byte offset (an integer in [0, 2^32)), got ${fallback.arrived}.`);
      this.#checkTypes([{ id: fallback.grid, type: this.pool.info(fallback.grid).type }], "the fallback grid");
      next = { grid: fallback.grid, arrived: fallback.arrived };
    }
    const prev = volume.fallback;
    if (prev === next || (prev && next && prev.grid === next.grid && prev.arrived === next.arrived)) return;
    volume.fallback = next;
    volume.fallbackChanges++;
    this.#tableDirty = true;
  }

  removeVolume(volume: SparseVolume): void {
    if (volume.removed || this.#slots[volume.v] !== volume) return;
    volume.removed = true;
    this.#slots[volume.v] = null;
    while (this.#slots.length && this.#slots[this.#slots.length - 1] === null) this.#slots.pop();
    this.#detachPyramid(volume);
    const r = volume.readback;
    // Not mapping yet: its copy may sit in an encoder that is not submitted (mapping ones free themselves).
    if (r && !r.mapping) this.#retire(() => r.buffer.destroy());
    this.#tableDirty = true;
    this.#bricksLayout = true;
  }

  #attachPyramid(volume: SparseVolume): void {
    if (this.lod !== "coarse-pyramid") {
      volume.lodLevels = this.lod === "node-average" ? 7 : 0;
      return;
    }
    const box = volume.indexBox;
    const key = `${volume.ids.density}:${box.min.join(",")}:${box.max.join(",")}`;
    let entry = this.#pyramids.get(key);
    if (!entry) {
      entry = { key, gridId: volume.ids.density, box: copyBox(box), layout: vdbBoxPyramidLayout(sizeOf(box), { pyramidMax: this.#pyramidMax }), refs: 0, gpu: null, base: null, atlas: null, dirty: true };
      this.#pyramids.set(key, entry);
      this.#packDirty = true;
    }
    entry.refs++;
    volume.entry = entry;
    volume.lodLevels = entry.layout.lodLevels;
  }

  #detachPyramid(volume: SparseVolume): void {
    const entry = volume.entry;
    volume.entry = null;
    if (!entry || --entry.refs > 0) return;
    this.#pyramids.delete(entry.key);
    const gpu = entry.gpu;
    if (gpu) this.#retire(() => gpu.destroy());
    this.#packDirty = true;
  }

  #retire(destroy: () => void): void {
    this.#retired.push({ at: this.#updates, destroy });
  }

  #newAtlas(size: Vec3): GPUTexture {
    return this.#device.createTexture({
      label: `${this.#label} pyramid atlas`,
      size,
      dimension: "3d",
      format: "r16float",
      usage: TEXTURE.TEXTURE_BINDING | TEXTURE.COPY_DST | TEXTURE.COPY_SRC,
    });
  }

  /** Packs every pyramid's blocks; grows the atlas when they no longer fit; moved or new blocks rebuild. */
  #pack(): void {
    this.#packDirty = false;
    const entries = [...this.#pyramids.values()];
    const blocks: (readonly number[])[] = [];
    for (const e of entries) {
      blocks.push(e.layout.dimensions);
      if (e.layout.atlas) blocks.push(e.layout.atlas.dimensions);
    }
    const max = (this.#device.limits as { maxTextureDimension3D?: number } | undefined)?.maxTextureDimension3D ?? 2048;
    const packing = vdbPackPyramidBlocks(blocks, [max, max, max]);
    const old = this.#atlas!;
    const grow = packing.size.some((s, a) => s > [old.width, old.height, old.depthOrArrayLayers][a]!);
    if (grow) {
      const size: Vec3 = [Math.max(old.width, packing.size[0]), Math.max(old.height, packing.size[1]), Math.max(old.depthOrArrayLayers, packing.size[2])];
      this.#atlas = this.#newAtlas(size);
      this.#retire(() => old.destroy());
      this.#ownVersion++;
    }
    let i = 0;
    for (const e of entries) {
      const base = packing.origins[i++]!;
      const atlas = e.layout.atlas ? packing.origins[i++]! : null;
      const moved = !e.base || e.base.some((v, a) => v !== base[a]) || (atlas !== null && (!e.atlas || e.atlas.some((v, a) => v !== atlas[a])));
      if (!moved && !grow && e.gpu) continue;
      e.base = [...base];
      e.atlas = atlas ? [...atlas] : null;
      const previous = e.gpu;
      if (previous) this.#retire(() => previous.destroy());
      const target = this.#atlas!;
      e.gpu = vdbCreateBoxPyramid(this.#device, this.pool, e.gridId, {
        indexBox: e.box,
        level: e.layout.level,
        targets: { base: target, atlas: e.layout.atlas ? target : null, baseOrigin: e.base, ...(e.atlas ? { atlasOrigin: e.atlas } : {}) },
        label: `${this.#label} pyramid grid ${e.gridId}`,
        // K4.22a-c7: a partial source's pyramids filter the partial rule per voxel (the fallback set below, per update).
        ...(this.partial ? { partial: { types: this.#types } } : {}),
      } as VDBBoxPyramidInternalOptions);
      e.dirty = true;
    }
    this.#tableDirty = true;
  }

  /**
   * K4.22a-c7: hands a pyramid the fallback of the volumes that read it (they share the density grid and box; the first
   * volume with a fallback gives it), so its base kernel filters what level 0 shows: the preview where a leaf is missing.
   * The pyramid rebuilds when the fallback, its arrived offset or the fallback's image changes, and from the full grid
   * once the fallback is cleared.
   */
  #syncPyramidFallback(e: PyramidEntry, gpu: VDBBoxPyramid): void {
    let fb: VDBSparseVolumeFallback | null = null;
    for (const s of this.volumes) {
      if (s.entry === e && s.fallback) {
        fb = s.fallback;
        break;
      }
    }
    vdbBoxPyramidSetFallback(gpu, fb);
  }

  /** G16a: re-reads a following volume's layout once every channel grid's new image is resident. */
  #syncLayout(volume: SparseVolume): boolean {
    const pool = this.pool;
    if (pool.revision === volume.layoutPoolRevision) return false;
    let revision = 0;
    let resident = true;
    const infos: { id: number; type: VDBGridTypeName }[] = [];
    for (const id of volume.poolIds) {
      let i: VDBGridInfo;
      try {
        i = pool.info(id);
      } catch {
        return false; // a removed grid: keep the last layout
      }
      revision = Math.max(revision, i.imageRevision);
      if (!i.resident) resident = false;
      infos.push({ id, type: i.type });
    }
    if (revision === volume.layoutRevision) {
      volume.layoutPoolRevision = pool.revision;
      return false;
    }
    if (!resident) return false; // look again once the update has written it
    this.#checkTypes(infos, "a channel grid's new image");
    const before = copyBox(volume.indexBox);
    volume.relayout();
    if (this.lod === "coarse-pyramid" && !sameBox(before, volume.indexBox)) {
      this.#detachPyramid(volume);
      this.#attachPyramid(volume);
    }
    volume.layoutRevision = revision;
    volume.layoutPoolRevision = pool.revision;
    this.#tableDirty = true;
    this.#bricksLayout = true;
    return true;
  }

  update(encoder: GPUCommandEncoder): VDBSparseSourceUpdate {
    this.#check();
    this.#updates++;
    // Retire: destroyed two updates after they were replaced (an encoder recorded before may still name them), in a
    // later task (K6.10a: updates recorded into one encoder before its submit in this task)
    const keep: { at: number; destroy: () => void }[] = [];
    for (const r of this.#retired) {
      if (this.#updates - r.at > RETIRE_UPDATES) this.#later.retireAfterTask(r);
      else keep.push(r);
    }
    this.#retired = keep;

    let relayouts = 0;
    if (this.followImage) for (const s of this.volumes) if (this.#syncLayout(s)) relayouts++;
    if (this.#packDirty) this.#pack();

    let builds = 0;
    for (const e of this.#pyramids.values()) {
      const gpu = e.gpu;
      if (!gpu) continue;
      if (this.partial) this.#syncPyramidFallback(e, gpu);
      let info: VDBGridInfo;
      try {
        info = this.pool.info(e.gridId);
      } catch {
        continue; // removed from the pool: keep the last pyramid
      }
      if (!info.resident) continue; // the update that writes it is still to come
      if (e.dirty) {
        gpu.record(encoder);
        e.dirty = false;
        builds++;
      } else if (gpu.update(encoder)) {
        builds++;
      }
    }
    this.pyramidBuilds += builds;

    this.#stats(encoder);

    // K3.2f: the brick cache after the pool's update (its fills read the resident images) and before the frame's passes.
    if (this.#bricks) {
      if (this.#bricksLayout) {
        this.#bricksLayout = false;
        this.#bricks.layout(this.volumes);
      }
      this.#bricks.update(encoder);
    }

    if (this.#tableDirty) {
      this.#tableDirty = false;
      const bytes = new ArrayBuffer(Math.max(1, this.#slots.length) * this.#recordBytes);
      for (const s of this.volumes) packSparseRecord(bytes, s.v * this.#recordBytes, s.record());
      this.#device.queue.writeBuffer(this.#table, 0, new Uint8Array(bytes));
    }
    const version = this.version;
    const rebind = version !== this.#lastVersion;
    this.#lastVersion = version;
    return { pyramidBuilds: builds, relayouts, rebind };
  }

  /** K3.2e: a changed density image's stats, read back from the pool: copied in this encoder, mapped next update. */
  #stats(encoder: GPUCommandEncoder): void {
    const clamp01 = this.normalize === "clamp01";
    for (const s of this.volumes) {
      const r = s.readback;
      if (r && !r.mapping && r.recordedAt < this.#updates) {
        // The encoder that holds the copy was submitted (one update per submitted encoder).
        const mapping = r.buffer
          .mapAsync(0x1)
          .then(() => {
            if (s.removed) return;
            s.stats = vdbSparseDensityStats(new Uint32Array(r.buffer.getMappedRange().slice(0)), clamp01);
            s.statsRevision = r.revision;
            s.statsUpdates++;
            this.#tableDirty = true;
          })
          .catch(() => {})
          .finally(() => {
            r.buffer.destroy();
            if (s.readback === r) s.readback = null;
            this.#mappings.delete(mapping);
          });
        r.mapping = mapping;
        this.#mappings.add(mapping);
        continue;
      }
      if (r) continue;
      let info: VDBGridInfo;
      try {
        info = this.pool.info(s.ids.density);
      } catch {
        continue;
      }
      if (info.imageRevision === s.statsRevision || !info.resident || info.imageOffset === null) continue;
      const bytes = Math.ceil(info.imageBytes / 4) * 4;
      const buffer = this.#device.createBuffer({ label: `${this.#label} stats readback`, size: bytes, usage: BUFFER.MAP_READ | BUFFER.COPY_DST });
      encoder.copyBufferToBuffer(this.pool.buffer, info.imageOffset, buffer, 0, bytes);
      s.readback = { buffer, revision: info.imageRevision, recordedAt: this.#updates, mapping: null };
    }
  }

  async settled(): Promise<void> {
    while (this.#mappings.size) await Promise.all([...this.#mappings]);
    await this.#bricks?.settled();
  }

  // ---- group-2 contract ----

  #config(o: VDBSparseSourceWgslInternalOptions): SparseWgslConfig {
    const slot = checkSlot(o.slot, "wgsl");
    if (o.profile !== "sample" && o.profile !== "march") throw bad(`wgsl: profile must be 'sample' or 'march', got ${JSON.stringify(o.profile)}.`);
    const on = (k: keyof VDBVolumeChannels) => this.#channels[k] && o.channels?.[k] !== false;
    // K3.2f-e: the kernel's use of the brick cache (absent for the K3.2f defaults: the WGSL is the K3.2f text)
    const kernel = o.brickKernel ?? "gather";
    if (!VDB_BRICK_KERNELS.includes(kernel)) throw bad(`wgsl: brickKernel must be one of ${VDB_BRICK_KERNELS.join(", ")}, got ${JSON.stringify(kernel)}.`);
    const brickUse = this.#wgslBase.brick && (this.#brickKernels !== "all" || this.#brickMarkStats) ? { brickUse: vdbBrickKernelUse(this.#brickKernels, kernel, this.#brickMarkStats) } : {};
    return { ...this.#wgslBase, ...brickUse, slot, profile: o.profile, channels: { mask: on("mask"), albedo: on("albedo"), emission: on("emission") }, stochastic: o.stochastic === true };
  }

  wgsl(o: VDBVolumeSourceWgslOptions): string {
    this.#check();
    return sparseSourceWgsl(this.#config(o));
  }

  moduleWgsl(slot: VDBSlot, helpers: Iterable<VDBModuleHelper> = []): string {
    this.#check();
    return vdbModuleWgsl({ slot: checkSlot(slot, "moduleWgsl"), types: this.#types, profile: this.module.profile, helpers: new Set([...this.module.helpers, ...helpers]) });
  }

  layoutEntries(slot: VDBSlot, visibility: GPUShaderStageFlags = STAGE_FRAGMENT_COMPUTE): GPUBindGroupLayoutEntry[] {
    this.#check();
    const b = sparseBindings(checkSlot(slot, "layoutEntries"), this.lod, this.#wgslBase.brick);
    const entries: GPUBindGroupLayoutEntry[] = [
      ...vdbModuleEntries({ slot, visibility }),
      { binding: b.table, visibility, buffer: { type: "uniform", minBindingSize: this.maxVolumes * this.#recordBytes } },
    ];
    if (b.pyramid !== null) {
      entries.push({ binding: b.pyramid, visibility, texture: { sampleType: "float", viewDimension: "3d" } });
      entries.push({ binding: b.sampler!, visibility, sampler: { type: "filtering" } });
    }
    if (b.brick) entries.push(...this.#bricks!.layoutEntries(b.brick, visibility));
    return entries;
  }

  bindEntries(slot: VDBSlot): GPUBindGroupEntry[] {
    this.#check();
    const b = sparseBindings(checkSlot(slot, "bindEntries"), this.lod, this.#wgslBase.brick);
    const entries: GPUBindGroupEntry[] = [this.pool.bindGroupEntry(slot), { binding: b.table, resource: { buffer: this.#table } }];
    if (b.pyramid !== null) {
      entries.push({ binding: b.pyramid, resource: this.#atlas!.createView({ dimension: "3d" }) });
      entries.push({ binding: b.sampler!, resource: this.#sampler! });
    }
    if (b.brick) entries.push(...this.#bricks!.bindEntries(b.brick));
    return entries;
  }

  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    for (const r of this.#retired) r.destroy();
    this.#retired = [];
    this.#later.drain();
    for (const e of this.#pyramids.values()) e.gpu?.destroy();
    this.#pyramids.clear();
    for (const s of this.volumes) {
      s.removed = true;
      if (s.readback && !s.readback.mapping) s.readback.buffer.destroy();
    }
    this.#slots.length = 0;
    this.#atlas?.destroy();
    this.#atlas = null;
    this.#bricks?.dispose();
    this.#table.destroy();
  }
}

/**
 * A sparse volume source over the volumes of one `VDBGridPool` (see the file comment). The source owns its volume
 * table, the packed pyramid atlas and the pyramids' scratch buffers; it never touches the pool's buffer or the
 * device. `dispose()` frees what it allocated.
 *
 * @param pool The pool whose grids the volumes read (the source creates its objects on `pool.device`).
 * @param options LOD, normalization, types, `followImage`, `skipEmpty`, sampling and size options.
 */
export function vdbSparseSource(pool: VDBGridPool, options: VDBSparseSourceOptions = {}): VDBSparseSource {
  return new SparseSource(pool, options);
}

/**
 * K4.22a-c2 (internal): sets (or, with null, clears) volume `v`'s fallback on a source made with `partial: true`.
 * Values in the volume table: no WGSL change, so `version` does not move; the slot's `revision` does (lighting caches
 * redraw). Written at the next `update()`.
 */
export function vdbSparseSetFallback(source: VDBSparseSource, v: number, fallback: VDBSparseVolumeFallback | null): void {
  const s = source as unknown as { setFallback?: (v: number, f: VDBSparseVolumeFallback | null) => void };
  if (typeof s.setFallback !== "function") throw bad("vdbSparseSetFallback: not a core vdbSparseSource.");
  s.setFallback(v, fallback);
}

/** K3.2f (internal): the brick cache's counters of a source made with `brickCache` (null when off). */
export function vdbSparseBrickCacheInfo(source: VDBSparseSource): VDBSparseBrickCounters | null {
  return (source as unknown as { brickCache?: VDBSparseBrickCache | null }).brickCache?.counters ?? null;
}

/** K3.2f (internal): the brick cache of a source (null when off), for tests and probes. */
export function vdbSparseBrickCache(source: VDBSparseSource): VDBSparseBrickCache | null {
  return (source as unknown as { brickCache?: VDBSparseBrickCache | null }).brickCache ?? null;
}
