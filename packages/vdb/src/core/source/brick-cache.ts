/**
 * K3.2f: the brick cache of the core sparse source (`vdbSparseSource`, internal option `brickCache`; design in
 * docs/archive/handoffs/K3-2d.md, built and measured in K3-2f.md). CPU side and twins: `tools/frame/brick-cache.ts`.
 *
 * The level-0 density samples of a sparse source read the tree: 8 lower-node lookups and value decodes per sample
 * (K3.2d). The cache decodes the 8³ blocks the frames touch into a dense atlas of 9³ bricks (the block plus a
 * +x/+y/+z apron, so the 8 taps of every sample based in the block sit in one brick) and keeps a page table:
 *
 * - **Pages buffer** (storage, read): a header of 4 words per volume slot (first page, pages per axis; first page
 *   `0xffffffff` = no pages, the volume reads the tree), then one word per page: 0 = not resident, else brick slot + 1.
 * - **Marks buffer** (storage, read_write): one bit per page, set by the sampler on every page it reads (resident or
 *   not). `update()` copies it into a readback buffer and clears it; once mapped, {@link VDBBrickResidency} gives the
 *   marked pages without a brick a slot (least recently marked out first) and the next `update()` records the fills.
 * - **Atlas**: `'f32'`: r32float, filled through a storage texture, sampled with 8 `textureLoad`s and the vendored
 *   lerp order: bit-identical to the tree sampler. `'f16'`: r16float (core WebGPU has no r16float storage texture:
 *   f16 words in a staging buffer, then one `copyBufferToTexture` per brick), sampled with ONE hardware-filtered fetch;
 *   not identical (f16 values, quantized filter weights on some GPUs): the bound is `vdbBrickHalfBound`.
 *
 * A page that is not resident is a miss: the sampler reads the tree, so the f32 cache is exact from the first frame
 * and only gets faster; a page marked in frame k is resident from about frame k + 2 (the marks' readback latency).
 * An image change (`imageRevision`) drops the volume's bricks; a layout change (volumes added, removed or re-laid
 * out) keeps the bricks of volumes whose page range is unchanged.
 */

import { VDBError } from "../errors.js";
import type { VDBGridPool, VDBGridInfo } from "../pool/pool.js";
import type { VDBGridTypeName } from "../types.js";
import { vdbModuleEntries, vdbModuleWgsl } from "../wgsl/generate.js";
import { COMPUTE_SLOT } from "../compute/shared.js";
import {
  VDBBrickResidency,
  VDB_BRICK_KERNELS,
  VDB_BRICK_NO_PAGES,
  VDB_BRICK_SIDE,
  vdbBrickMarkSections,
  vdbBrickOrigin,
  vdbBrickPageLayout,
  vdbBrickPolicyPages,
  vdbBrickAdmit,
  vdbBrickAdmitBackoff,
  type VDBBrickKernels,
  type VDBBrickPageLayout,
} from "../../tools/frame/brick-cache.js";

/** The atlas format of the cache. */
export type VDBSparseBrickMode = "f32" | "f16";

/** Internal options of the brick cache (`VDBSparseSourceInternalOptions`). */
export interface VDBSparseBrickOptions {
  /** `'f32'` (bit-identical to the tree) or `'f16'` (one filtered fetch; bounded). */
  readonly mode: VDBSparseBrickMode;
  /** Most bricks the atlas may hold (default: what fits in 64 MiB of atlas, rows padded to 256 bytes). */
  readonly capacity?: number;
  /** Most bricks filled per `update()` (default 1024 for f32, 256 for f16: its staging is 20.25 KiB a brick). */
  readonly budget?: number;
  /** Most pages over all volumes; volumes past it read the tree (default 2²², 16 MiB of page table). */
  readonly pagesMax?: number;
  /** K3.2f-e: which kernels' marks take bricks (`'all'`, default; else the gather's only). */
  readonly kernels?: VDBBrickKernels;
  /** K3.2f-e: one marks section per kernel, counted per kernel (`kernelMarks`). Default false (one section). */
  readonly markStats?: boolean;
  /**
   * K4.22a-c3: the source is in partial mode (streamed grids with a preview fallback): the fill kernel tests the
   * leaves a brick reads against the volume's `arrived` and fills from the preview where one is missing. Default false
   * (the fill kernel is the K3.2f text byte for byte).
   */
  readonly partial?: boolean;
  /**
   * K3.2f-d: constant pages give their brick back (f32 only, not partial): the fill kernel also writes, per job, the
   * constant page word (`tools` `vdbBrickConstantWord`) or 0; read back a few updates later, a constant page's slot is
   * freed and its page word holds the value. Default false (the K3.2f fill kernel and jobs byte for byte).
   */
  readonly constant?: boolean;
  /**
   * K3.2f-e1: per-volume admission (default true). A volume whose marked pages do not fit what the atlas can give it
   * (`tools` `vdbBrickAdmit`) is denied: its header reads "no pages", so it reads the tree and marks nothing, and its
   * bricks are freed; it probes again after a wait that doubles per denial. false: K3.2f (every volume marks and
   * competes for bricks; an overflowing one evicts and refills every window).
   */
  readonly admission?: boolean;
}

/** K3.2f-e1: a volume's admission state (`VDBSparseBrickCache.admission(v)`). */
export interface VDBSparseBrickAdmission {
  /** The volume reads and marks the cache (its header is open). */
  readonly admitted: boolean;
  /** Admitted again for a probe, not judged yet. */
  readonly probing: boolean;
  /** Its policy pages in the last judged observation (-1: none yet). */
  readonly pages: number;
  /** Denied: the update at which it probes again (0 while admitted). */
  readonly retryAt: number;
  /** The wait of its last denial (0: never denied). */
  readonly backoff: number;
}

/** K4.22a-c3: a volume's preview fallback as the cache reads it (the source's `setFallback`). */
export interface VDBBrickFallback {
  /** Pool id of the preview grid. */
  readonly grid: number;
  /** Bytes of the full grid's image that have arrived: a leaf whose first byte is at or past it is missing. */
  readonly arrived: number;
}

/** K3.2f-e: one kernel's marks in the last applied observation (with `brickMarkStats`). */
export interface VDBSparseBrickKernelCounters {
  /** Pages it marked (read at level 0) in the window. */
  readonly marked: number;
  /**
   * The most pages it marked in any one observation so far: its working set when it runs (the 'frame' grid density
   * and emission passes run only when their grids are redrawn, so the last window may hold none of their marks).
   */
  readonly markedPeak: number;
  /** Of those, pages without a brick when the observation was applied (it read the tree there). */
  readonly misses: number;
  /** Pages no other kernel marked in the window. */
  readonly only: number;
  /** Of its marked pages, the ones given a brick by this observation; and the total over all observations. */
  readonly fillsLast: number;
  readonly fills: number;
}

/** K3.2f-e: the marks per kernel (with `brickMarkStats`; null without). */
export interface VDBSparseBrickKernelMarks {
  /** Pages any kernel marked in the window, and the most in any one observation so far. */
  readonly union: number;
  readonly unionPeak: number;
  readonly gather: VDBSparseBrickKernelCounters;
  readonly grid: VDBSparseBrickKernelCounters;
  readonly emission: VDBSparseBrickKernelCounters;
}

/** What the cache did (K3.2f counters; `vdbSparseBrickCacheInfo`). */
export interface VDBSparseBrickCounters {
  readonly mode: VDBSparseBrickMode;
  /** Atlas slots now (grows by layers up to `capacityMax`). */
  readonly capacity: number;
  readonly capacityMax: number;
  /** Pages over all volumes, and the volumes that have none (past `pagesMax`). */
  readonly pages: number;
  readonly volumesWithoutPages: number;
  /** Pages with a brick. */
  readonly resident: number;
  /** The last observation: pages the sampler marked, marked pages without a brick, misses left without one. */
  readonly marked: number;
  readonly misses: number;
  readonly overflow: number;
  /** Totals: bricks filled, bricks evicted, observations applied, bricks dropped by image or layout changes. */
  readonly fills: number;
  readonly fillsLast: number;
  readonly evictions: number;
  readonly observations: number;
  readonly dropped: number;
  /** GPU bytes the cache allocated. */
  readonly bytes: { readonly atlas: number; readonly pages: number; readonly marks: number; readonly staging: number; readonly readback: number; readonly jobs: number };
  /** K3.2f-e: which kernels' marks take bricks, and the marks per kernel (null without `brickMarkStats`). */
  readonly kernels: VDBBrickKernels;
  readonly kernelMarks: VDBSparseBrickKernelMarks | null;
  /** K3.2f-d (`constant`): pages that read their constant from the page word now, and slots freed so (total). */
  readonly constant: number;
  readonly constantFreed: number;
  /**
   * K3.2f-e1: admission. `denied`: volumes now reading the tree; `deniedPages`: their policy pages when last judged;
   * `denials` / `probes` / `admits`: totals (a probe is a denied volume opened again; an admit, a probe that fitted).
   */
  readonly admission: { readonly enabled: boolean; readonly denied: number; readonly deniedPages: number; readonly denials: number; readonly probes: number; readonly admits: number; readonly strayMarks: number };
}

const BUFFER = { MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, STORAGE: 0x80 } as const;
const TEXTURE = { COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8 } as const;
const STAGE_COMPUTE = 0x4;
/** Bricks per atlas row and column (the atlas grows along z, one layer of 16 × 16 bricks at a time). */
const ATLAS_BRICKS_XY = 16;
const LAYER = ATLAS_BRICKS_XY * ATLAS_BRICKS_XY;
/** f16 staging: one brick is 81 rows of 256 bytes (64 words): 9 texels of 2 bytes per row, padded. */
const STAGING_ROW_WORDS = 64;
const STAGING_BRICK_BYTES = VDB_BRICK_SIDE * VDB_BRICK_SIDE * STAGING_ROW_WORDS * 4;
const DEFAULT_ATLAS_BYTES = 64 * 1024 * 1024;
const DEFAULT_PAGES_MAX = 1 << 22;
const align = (n: number, a: number) => Math.ceil(n / a) * a;
/** K4.22a-c3: the module helper that gives a voxel's leaf address (agent A's), and its "no leaf" value. */
const PARTIAL_LEAF_HELPER = "leafAddress";
const PARTIAL_NO_LEAF = "0u";

const bad = (message: string) => new VDBError("VDB_BAD_OPTION", `vdbSparseSource: ${message}`);

/** Bytes of the zero-filled atlas (Dawn clears a new texture through one buffer, rows padded to 256 bytes; Traps). */
function atlasClearBytes(mode: VDBSparseBrickMode, layers: number): number {
  const row = align(ATLAS_BRICKS_XY * VDB_BRICK_SIDE * (mode === "f32" ? 4 : 2), 256);
  return row * ATLAS_BRICKS_XY * VDB_BRICK_SIDE * layers * VDB_BRICK_SIDE;
}

/** The f16 fill's f32 -> f16 pack (the leading newline is part of the K3.2f text). */
const BRICK_HALF_WGSL = `
// f32 -> f16 bits, round to nearest even (tools vdbFloatToHalf, after NanoVDB HalfLite; as K7.3's msHalf).
fn brickHalf(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let ui = bits & 0x7fffffffu;
    var h = (bits >> 16u) & 0x8000u;
    if ui >= 0x38800000u {
        if ui >= 0x7f800000u {
            h = h | 0x7c00u;
            if ui == 0x7f800000u {
                return h;
            }
            let m = (ui & 0x7fffffu) >> 13u;
            return h | m | select(0u, 1u, m == 0u);
        }
        if ui > 0x477fefffu {
            return h | 0x7c00u;
        }
        let r = ui - 0x38000000u;
        return h | ((r + 0x00000fffu + ((r >> 13u) & 1u)) >> 13u);
    }
    if ui < 0x33000001u {
        return h;
    }
    let shift = 0x7eu - (ui >> 23u);
    let m = 0x800000u | (ui & 0x7fffffu);
    let r = m << (32u - shift);
    h = h | (m >> shift);
    if r > 0x80000000u || (r == 0x80000000u && (h & 1u) != 0u) {
        h = h + 1u;
    }
    return h;
}`;

/**
 * The fill kernels: one workgroup per brick, the 9³ tree values through `vdbReadValue` (twin `vdbBrickFillCpu`).
 *
 * K4.22a-c3 (`partial`): the job's second word holds the preview grid (-1: none) and the full grid's `arrived` bytes.
 * When a preview is set, the brick reads the full grid only if the block's leaf and the 7 leaves its +x/+y/+z apron
 * reaches have arrived (`vdbLeafAddress` < arrived; a tile or no leaf counts as arrived), else every texel is the
 * preview's trilinear sample at the voxel centre's world position (as K4.22 upsamples a coarser LOD). Twin:
 * `nvdbPartialBrickFillCpu`.
 */
export function vdbBrickFillWgsl(mode: VDBSparseBrickMode, types: readonly VDBGridTypeName[], partial = false, constant = false): string {
  if (partial) return brickFillPartialWgsl(mode, types);
  if (constant) return brickFillConstantWgsl(types);
  const out =
    mode === "f32"
      ? `@group(1) @binding(1) var brickOut: texture_storage_3d<r32float, write>;`
      : `@group(1) @binding(1) var<storage, read_write> brickOut: array<u32>;`;
  const body =
    mode === "f32"
      ? `    let n = textureDimensions(brickOut) / 9u;
    let o = vec3u(slot % n.x, (slot / n.x) % n.y, slot / (n.x * n.y)) * 9u;
    for (var i = lid.x; i < 729u; i += 64u) {
        let l = vec3u(i % 9u, (i / 9u) % 9u, i / 81u);
        textureStore(brickOut, o + l, vec4f(vdbReadValue(&acc, origin + vec3i(l)), 0.0, 0.0, 0.0));
    }`
      : `    // 81 rows of 5 words (texels 2w, 2w + 1; texel 9 is padding) at 64 words a row.
    for (var i = lid.x; i < 405u; i += 64u) {
        let w = i % 5u;
        let row = i / 5u;
        let ijk = origin + vec3i(vec3u(2u * w, row % 9u, row / 9u));
        let lo = brickHalf(vdbReadValue(&acc, ijk));
        var hi = 0u;
        if w < 4u {
            hi = brickHalf(vdbReadValue(&acc, ijk + vec3i(1, 0, 0)));
        }
        brickOut[wid.x * ${VDB_BRICK_SIDE * VDB_BRICK_SIDE * STAGING_ROW_WORDS}u + row * ${STAGING_ROW_WORDS}u + w] = lo | (hi << 16u);
    }`;
  const half = mode === "f16" ? BRICK_HALF_WGSL : "";
  return `${vdbModuleWgsl({ slot: COMPUTE_SLOT, types, profile: "read" })}
// K3.2f brick fill (${mode}): job = (brick origin xyz, slot), then (grid id, 0, 0, 0).
@group(1) @binding(0) var<storage, read> brickJobs: array<vec4i>;
${out}
${half}
@compute @workgroup_size(64)
fn vdbBrickFillCs(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let a = brickJobs[2u * wid.x];
    let origin = a.xyz;
    let slot = u32(a.w);
    var acc = vdbAccessorInit(u32(brickJobs[2u * wid.x + 1u].x));
${body}
}
`;
}

/**
 * K3.2f-d: the f32 fill that also tests the brick for one value (see {@link vdbBrickFillWgsl}); its own pipeline, so
 * the K3.2f text never moves. Job j's result word (binding 2) is the constant page word or 0 (twin
 * `vdbBrickConstantWord`: same bits everywhere, low mantissa bit 0, not -0, finite).
 */
function brickFillConstantWgsl(types: readonly VDBGridTypeName[]): string {
  return `${vdbModuleWgsl({ slot: COMPUTE_SLOT, types, profile: "read" })}
// K3.2f-d brick fill (f32, constant test): job = (brick origin xyz, slot), then (grid id, 0, 0, 0); one result word per job.
@group(1) @binding(0) var<storage, read> brickJobs: array<vec4i>;
@group(1) @binding(1) var brickOut: texture_storage_3d<r32float, write>;
@group(1) @binding(2) var<storage, read_write> brickConst: array<u32>;
var<workgroup> brickDiffers: atomic<u32>;

fn brickConstantWord(c: u32) -> u32 {
    if (c & 1u) != 0u || c == 0x80000000u || (c & 0x7f800000u) == 0x7f800000u {
        return 0u;
    }
    return 0x80000000u | (c >> 1u);
}

@compute @workgroup_size(64)
fn vdbBrickFillCs(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let a = brickJobs[2u * wid.x];
    let origin = a.xyz;
    let slot = u32(a.w);
    var acc = vdbAccessorInit(u32(brickJobs[2u * wid.x + 1u].x));
    let first = bitcast<u32>(vdbReadValue(&acc, origin));
    let n = textureDimensions(brickOut) / 9u;
    let o = vec3u(slot % n.x, (slot / n.x) % n.y, slot / (n.x * n.y)) * 9u;
    for (var i = lid.x; i < 729u; i += 64u) {
        let l = vec3u(i % 9u, (i / 9u) % 9u, i / 81u);
        let value = vdbReadValue(&acc, origin + vec3i(l));
        textureStore(brickOut, o + l, vec4f(value, 0.0, 0.0, 0.0));
        if bitcast<u32>(value) != first {
            atomicOr(&brickDiffers, 1u);
        }
    }
    workgroupBarrier();
    if lid.x == 0u {
        var word = 0u;
        if atomicLoad(&brickDiffers) == 0u {
            word = brickConstantWord(first);
        }
        brickConst[wid.x] = word;
    }
}
`;
}

/** K4.22a-c3: the partial fill (see {@link vdbBrickFillWgsl}); its own pipeline, so the K3.2f text never moves. */
function brickFillPartialWgsl(mode: VDBSparseBrickMode, types: readonly VDBGridTypeName[]): string {
  const value = (ijk: string) => `brickValue(&acc, &accP, full, g, pg, ${ijk})`;
  const out =
    mode === "f32"
      ? `@group(1) @binding(1) var brickOut: texture_storage_3d<r32float, write>;`
      : `@group(1) @binding(1) var<storage, read_write> brickOut: array<u32>;`;
  const body =
    mode === "f32"
      ? `    let n = textureDimensions(brickOut) / 9u;
    let o = vec3u(slot % n.x, (slot / n.x) % n.y, slot / (n.x * n.y)) * 9u;
    for (var i = lid.x; i < 729u; i += 64u) {
        let l = vec3u(i % 9u, (i / 9u) % 9u, i / 81u);
        textureStore(brickOut, o + l, vec4f(${value("origin + vec3i(l)")}, 0.0, 0.0, 0.0));
    }`
      : `    for (var i = lid.x; i < 405u; i += 64u) {
        let w = i % 5u;
        let row = i / 5u;
        let ijk = origin + vec3i(vec3u(2u * w, row % 9u, row / 9u));
        let lo = brickHalf(${value("ijk")});
        var hi = 0u;
        if w < 4u {
            hi = brickHalf(${value("ijk + vec3i(1, 0, 0)")});
        }
        brickOut[wid.x * ${VDB_BRICK_SIDE * VDB_BRICK_SIDE * STAGING_ROW_WORDS}u + row * ${STAGING_ROW_WORDS}u + w] = lo | (hi << 16u);
    }`;
  return `${vdbModuleWgsl({ slot: COMPUTE_SLOT, types, profile: "sample", helpers: [PARTIAL_LEAF_HELPER] })}
// K4.22a-c3 partial brick fill (${mode}): job = (brick origin xyz, slot), then (grid id, preview id or -1, arrived, 0).
@group(1) @binding(0) var<storage, read> brickJobs: array<vec4i>;
${out}
${mode === "f16" ? BRICK_HALF_WGSL : ""}
// Every leaf the brick reads (its block's and the 7 its +x/+y/+z apron reaches) has arrived; a tile or no leaf has.
fn brickArrived(acc: ptr<function, VdbAccessor>, origin: vec3i, arrived: u32) -> bool {
    for (var k = 0u; k < 8u; k++) {
        let a = vdbLeafAddress(acc, origin + vec3i(vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u) * 8u));
        if a != ${PARTIAL_NO_LEAF} && a >= arrived {
            return false;
        }
    }
    return true;
}

// A texel: the full grid's value, or the preview's trilinear sample at the voxel centre's world position.
fn brickValue(acc: ptr<function, VdbAccessor>, accP: ptr<function, VdbAccessor>, full: bool, g: u32, pg: u32, ijk: vec3i) -> f32 {
    if full {
        return vdbReadValue(acc, ijk);
    }
    return vdbSample(accP, vdbWorldToIndex(pg, vdbIndexToWorld(g, vec3f(ijk))));
}

@compute @workgroup_size(64)
fn vdbBrickFillCs(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let a = brickJobs[2u * wid.x];
    let origin = a.xyz;
    let slot = u32(a.w);
    let job = brickJobs[2u * wid.x + 1u];
    let g = u32(job.x);
    var acc = vdbAccessorInit(g);
    var full = true;
    var pg = 0u;
    if job.y >= 0 {
        pg = u32(job.y);
        full = brickArrived(&acc, origin, bitcast<u32>(job.z));
    }
    var accP = vdbAccessorInit(pg);
${body}
}
`;
}

interface FillPipeline {
  readonly pipeline: GPUComputePipeline;
  readonly group0: GPUBindGroupLayout;
  readonly group1: GPUBindGroupLayout;
}

const fillPipelines = new WeakMap<GPUDevice, Map<string, FillPipeline>>();

function fillPipeline(device: GPUDevice, mode: VDBSparseBrickMode, types: readonly VDBGridTypeName[], partial: boolean, constant = false): FillPipeline {
  let byKey = fillPipelines.get(device);
  if (!byKey) fillPipelines.set(device, (byKey = new Map()));
  const key = `${mode}:${types.join(",")}${partial ? ":partial" : ""}${constant ? ":constant" : ""}`;
  const hit = byKey.get(key);
  if (hit) return hit;
  const group0 = device.createBindGroupLayout({ label: `vdb brick fill ${mode} group 0`, entries: vdbModuleEntries({ slot: COMPUTE_SLOT, visibility: STAGE_COMPUTE }) });
  const group1 = device.createBindGroupLayout({
    label: `vdb brick fill ${mode} group 1`,
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      mode === "f32"
        ? { binding: 1, visibility: STAGE_COMPUTE, storageTexture: { access: "write-only", format: "r32float", viewDimension: "3d" } }
        : { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
      ...(constant ? [{ binding: 2, visibility: STAGE_COMPUTE, buffer: { type: "storage" as const } }] : []),
    ],
  });
  const module = device.createShaderModule({ label: `vdb brick fill ${mode}`, code: vdbBrickFillWgsl(mode, types, partial, constant) });
  const pipeline = device.createComputePipeline({
    label: `vdb brick fill ${mode}`,
    layout: device.createPipelineLayout({ bindGroupLayouts: [group0, group1] }),
    compute: { module, entryPoint: "vdbBrickFillCs" },
  });
  const p = { pipeline, group0, group1 };
  byKey.set(key, p);
  return p;
}

/** A volume of the source, as the cache sees it. */
export interface VDBBrickVolume {
  readonly v: number;
  readonly removed: boolean;
  readonly ids: { readonly density: number };
  readonly indexBox: { readonly min: readonly number[]; readonly max: readonly number[] };
  /** K4.22a-c3: the volume's preview fallback (read at every update; partial sources only). */
  readonly fallback?: VDBBrickFallback | null;
}

interface Region {
  readonly volume: VDBBrickVolume;
  readonly gridId: number;
  readonly layout: VDBBrickPageLayout;
  /** First page (global), or -1 when the volume has no pages. */
  readonly base: number;
  /** The density imageRevision the bricks hold (-1: none yet). */
  revision: number;
  /** The grid is resident with that revision: its pages may be filled. */
  ready: boolean;
  /**
   * K4.22a-c3: the fallback the bricks were filled under ("" none), and the preview's imageRevision. A brick filled
   * from the preview is stale once its leaves arrive, so any change of either drops the region's bricks (as an image
   * change does): the pages are marked again and refilled under the new fallback.
   */
  fallbackKey: string;
  previewRevision: number;
  /**
   * K3.2f-e1: admission. `admitted`: the header is open (the volume reads and marks); `openedAt`: the update whose
   * frames first saw it open (an observation is judged for the volume only if its window starts at or after it);
   * `probing`: opened again after a denial and not judged yet; `pages`: policy pages when last judged; `retryAt`,
   * `backoff`: when a denied volume probes again, and the wait that gave it.
   */
  admitted: boolean;
  openedAt: number;
  probing: boolean;
  pages: number;
  retryAt: number;
  backoff: number;
  /** K3.2f-e1: the update whose frames first saw the header closed (a window from it on holds none of its marks). */
  closedAt: number;
}

/** K3.2f-d: the constant results of one fill, on their way back. */
interface ConstantReadback {
  readonly buffer: GPUBuffer;
  /** The filled `[page, slot]` pairs, in job order. */
  readonly jobs: readonly (readonly [number, number])[];
  /** `#constantGen` when filled: a drop or layout change since makes the results stale. */
  readonly gen: number;
  readonly recordedAt: number;
  mapping: Promise<void> | null;
  words: Uint32Array | null;
}

interface MarksReadback {
  readonly buffer: GPUBuffer;
  readonly epoch: number;
  readonly recordedAt: number;
  /** K3.2f-e1: the update at which this window's marks started (the clear before it): frames after updates `windowFrom … recordedAt − 1`. */
  readonly windowFrom: number;
  mapping: Promise<void> | null;
}

/** The cache of one sparse source (owned by it; see the file comment). */
export class VDBSparseBrickCache {
  readonly mode: VDBSparseBrickMode;
  readonly #device: GPUDevice;
  readonly #pool: VDBGridPool;
  readonly #types: readonly VDBGridTypeName[];
  readonly #label: string;
  readonly #maxVolumes: number;
  readonly #budget: number;
  readonly #pagesMax: number;
  readonly #capacityMax: number;
  readonly #retire: (destroy: () => void) => void;
  readonly #rebind: () => void;
  /** K4.22a-c3: partial mode (the partial fill kernel; regions follow their volume's fallback). */
  readonly #partial: boolean;
  readonly #residency: VDBBrickResidency;
  /** K3.2f-e: the residency policy and the marks sections (1, or one per kernel with `markStats`). */
  readonly #kernels: VDBBrickKernels;
  readonly #sections: number;
  #kernelMarks: { union: number; unionPeak: number; byKernel: { marked: number; markedPeak: number; misses: number; only: number; fillsLast: number; fills: number }[] } | null = null;
  #regions: Region[] = [];
  #pages = 0;
  /** CPU mirror of the pages buffer (header, then entries) and its dirty word range. */
  #table: Uint32Array<ArrayBuffer>;
  #dirty: [number, number] = [0, 0];
  #pagesBuffer: GPUBuffer;
  #marks: GPUBuffer;
  #atlas: GPUTexture;
  #layers = 1;
  #sampler: GPUSampler | null;
  #staging: GPUBuffer | null = null;
  #jobs: GPUBuffer | null = null;
  #readback: MarksReadback | null = null;
  #spare: GPUBuffer | null = null;
  #observation: { bits: Uint32Array; epoch: number; windowFrom: number } | null = null;
  /** K3.2f-e1: per-volume admission on. */
  readonly #admission: boolean;
  #admissionCounters = { denials: 0, probes: 0, admits: 0, strayMarks: 0 };
  #epoch = 0;
  #updates = 0;
  /** The update at which the marks buffer was last cleared or made (its marks start after it). */
  #marksFrom = 1;
  readonly #mappings = new Set<Promise<void>>();
  #counters = { marked: 0, misses: 0, overflow: 0, fills: 0, fillsLast: 0, evictions: 0, observations: 0, dropped: 0, constantFreed: 0 };
  /** K3.2f-d: constant pages (`constant`): page -> its page word; the results buffer and the readbacks in flight. */
  readonly #constantOn: boolean;
  readonly #constant = new Map<number, number>();
  #constantGen = 0;
  #constantResults: GPUBuffer | null = null;
  /** The last fill's jobs, whose results the next update copies out (the fill's results buffer holds them until then). */
  #constantPending: { jobs: readonly (readonly [number, number])[]; gen: number } | null = null;
  #constantReadbacks: ConstantReadback[] = [];

  constructor(
    device: GPUDevice,
    pool: VDBGridPool,
    o: VDBSparseBrickOptions & { types: readonly VDBGridTypeName[]; maxVolumes: number; label: string },
    hooks: { retire: (destroy: () => void) => void; rebind: () => void },
  ) {
    if (o.mode !== "f32" && o.mode !== "f16") throw bad(`brickCache must be 'off', 'f32' or 'f16', got ${JSON.stringify(o.mode)}.`);
    this.mode = o.mode;
    this.#device = device;
    this.#pool = pool;
    this.#types = o.types;
    this.#label = `${o.label} bricks`;
    this.#maxVolumes = o.maxVolumes;
    this.#retire = hooks.retire;
    this.#rebind = hooks.rebind;
    this.#partial = o.partial ?? false;
    this.#constantOn = o.constant ?? false;
    if (this.#constantOn && (o.mode !== "f32" || this.#partial)) throw bad("brickConstant needs brickCache 'f32' and no partial.");
    if (o.admission !== undefined && typeof o.admission !== "boolean") throw bad("brickAdmission must be a boolean.");
    this.#admission = o.admission ?? true;
    const limits = (device.limits ?? {}) as { maxTextureDimension3D?: number; maxBufferSize?: number };
    const maxLayers = Math.max(1, Math.floor((limits.maxTextureDimension3D ?? 2048) / VDB_BRICK_SIDE));
    // Dawn's zero-fill of a new texture goes through one buffer of its padded size: stay under half maxBufferSize.
    const clearCap = Math.max(1, Math.floor(Math.min(DEFAULT_ATLAS_BYTES, (limits.maxBufferSize ?? 268435456) / 2) / atlasClearBytes(o.mode, 1)));
    const layersMax = Math.min(maxLayers, clearCap);
    const capacity = o.capacity ?? layersMax * LAYER;
    if (!Number.isInteger(capacity) || capacity < 1) throw bad(`brickCapacity must be a positive integer, got ${o.capacity}.`);
    this.#capacityMax = Math.min(capacity, maxLayers * LAYER);
    this.#budget = o.budget ?? (o.mode === "f32" ? 1024 : 256);
    if (!Number.isInteger(this.#budget) || this.#budget < 1 || this.#budget > 65535) throw bad(`brickBudget must be an integer in [1, 65535], got ${o.budget}.`);
    this.#kernels = o.kernels ?? "all";
    if (this.#kernels !== "all" && this.#kernels !== "gather-marks" && this.#kernels !== "gather-only") throw bad(`brickKernels must be 'all', 'gather-marks' or 'gather-only', got ${JSON.stringify(o.kernels)}.`);
    this.#sections = o.markStats ? VDB_BRICK_KERNELS.length : 1;
    if (o.markStats) this.#kernelMarks = { union: 0, unionPeak: 0, byKernel: VDB_BRICK_KERNELS.map(() => ({ marked: 0, markedPeak: 0, misses: 0, only: 0, fillsLast: 0, fills: 0 })) };
    this.#pagesMax = o.pagesMax ?? DEFAULT_PAGES_MAX;
    if (!Number.isInteger(this.#pagesMax) || this.#pagesMax < 0) throw bad(`brickPagesMax must be a non-negative integer, got ${o.pagesMax}.`);
    this.#residency = new VDBBrickResidency(Math.min(LAYER, this.#capacityMax));
    this.#table = new Uint32Array(4 * this.#maxVolumes).fill(VDB_BRICK_NO_PAGES);
    this.#pagesBuffer = this.#newPages(this.#table.length);
    this.#dirty = [0, this.#table.length];
    this.#marks = this.#newMarks(0);
    this.#atlas = this.#newAtlas(1);
    this.#sampler =
      o.mode === "f16"
        ? device.createSampler({
            label: `${this.#label} sampler`,
            magFilter: "linear",
            minFilter: "linear",
            mipmapFilter: "nearest",
            addressModeU: "clamp-to-edge",
            addressModeV: "clamp-to-edge",
            addressModeW: "clamp-to-edge",
          })
        : null;
  }

  #newPages(words: number): GPUBuffer {
    return this.#device.createBuffer({ label: `${this.#label} pages`, size: align(words * 4, 16), usage: BUFFER.STORAGE | BUFFER.COPY_DST });
  }

  /** Bytes of one marks section for `pages` (K3.2f-e: the buffer holds `#sections` of them; the WGSL splits it by `arrayLength`). */
  static #sectionBytes(pages: number): number {
    return Math.max(16, align(Math.ceil(pages / 32) * 4, 16));
  }

  #newMarks(pages: number): GPUBuffer {
    return this.#device.createBuffer({ label: `${this.#label} marks`, size: this.#sections * VDBSparseBrickCache.#sectionBytes(pages), usage: BUFFER.STORAGE | BUFFER.COPY_SRC | BUFFER.COPY_DST });
  }

  #newAtlas(layers: number): GPUTexture {
    const n = ATLAS_BRICKS_XY * VDB_BRICK_SIDE;
    return this.#device.createTexture({
      label: `${this.#label} atlas`,
      size: [n, n, layers * VDB_BRICK_SIDE],
      dimension: "3d",
      format: this.mode === "f32" ? "r32float" : "r16float",
      usage: TEXTURE.TEXTURE_BINDING | TEXTURE.COPY_SRC | TEXTURE.COPY_DST | (this.mode === "f32" ? TEXTURE.STORAGE_BINDING : 0),
    });
  }

  /** The atlas (for probes and readbacks). */
  get atlas(): GPUTexture {
    return this.#atlas;
  }

  /** Pages buffer words before the first page entry (the per-volume header). */
  get headerWords(): number {
    return 4 * this.#maxVolumes;
  }

  /** The CPU mirror of the pages buffer (header, then entries), for tests. */
  get table(): Uint32Array {
    return this.#table;
  }

  /** The page layout of a volume slot and its first page (-1: no pages), for tests and probes. */
  region(v: number): { base: number; layout: VDBBrickPageLayout; gridId: number } | null {
    const r = this.#regions.find((x) => x.volume.v === v);
    return r ? { base: r.base, layout: r.layout, gridId: r.gridId } : null;
  }

  /** K3.2f-e1: a volume slot's admission state, for tests and probes (null: no such volume). */
  admission(v: number): VDBSparseBrickAdmission | null {
    const r = this.#regions.find((x) => x.volume.v === v);
    return r ? { admitted: r.admitted, probing: r.probing, pages: r.pages, retryAt: r.admitted ? 0 : r.retryAt, backoff: r.backoff } : null;
  }

  get counters(): VDBSparseBrickCounters {
    const t = this.#atlas;
    const c = this.#counters;
    const km = this.#kernelMarks;
    const kernelMarks: VDBSparseBrickKernelMarks | null = km
      ? ({ union: km.union, unionPeak: km.unionPeak, ...Object.fromEntries(VDB_BRICK_KERNELS.map((k, i) => [k, { ...km.byKernel[i]! }])) } as unknown as VDBSparseBrickKernelMarks)
      : null;
    return {
      mode: this.mode,
      capacity: this.#residency.capacity,
      capacityMax: this.#capacityMax,
      pages: this.#pages,
      volumesWithoutPages: this.#regions.filter((r) => r.base < 0).length,
      resident: this.#residency.resident,
      marked: c.marked,
      misses: c.misses,
      overflow: c.overflow,
      fills: c.fills,
      fillsLast: c.fillsLast,
      evictions: c.evictions,
      observations: c.observations,
      dropped: c.dropped,
      bytes: {
        atlas: t.width * t.height * t.depthOrArrayLayers * (this.mode === "f32" ? 4 : 2),
        pages: this.#pagesBuffer.size,
        marks: this.#marks.size,
        staging: this.#staging?.size ?? 0,
        readback: (this.#readback?.buffer.size ?? 0) + (this.#spare?.size ?? 0),
        jobs: this.#jobs?.size ?? 0,
      },
      kernels: this.#kernels,
      kernelMarks,
      constant: this.#constant.size,
      constantFreed: c.constantFreed,
      admission: {
        enabled: this.#admission,
        denied: this.#regions.filter((r) => r.base >= 0 && !r.admitted).length,
        deniedPages: this.#regions.reduce((n, r) => n + (r.base >= 0 && !r.admitted ? Math.max(0, r.pages) : 0), 0),
        ...this.#admissionCounters,
      },
    };
  }

  // ---- layout ----

  /** Re-lays the page ranges out over `volumes` (slot order); keeps the bricks of unchanged ranges. */
  layout(volumes: readonly VDBBrickVolume[]): void {
    const old = this.#regions;
    const next: Region[] = [];
    let pages = 0;
    for (const volume of [...volumes].sort((a, b) => a.v - b.v)) {
      const layout = vdbBrickPageLayout(volume.indexBox);
      const fits = pages + layout.count <= this.#pagesMax;
      const prev = old.find((r) => r.volume === volume);
      const same = prev && prev.base >= 0 && fits && prev.gridId === volume.ids.density && prev.layout.blockMin.every((x, a) => x === layout.blockMin[a]) && prev.layout.dims.every((x, a) => x === layout.dims[a]);
      next.push({
        volume,
        gridId: volume.ids.density,
        layout,
        base: fits ? pages : -1,
        revision: same ? prev.revision : -1,
        ready: same ? prev.ready : false,
        fallbackKey: same ? prev.fallbackKey : "",
        previewRevision: same ? prev.previewRevision : -1,
        // K3.2f-e1: a kept range keeps its admission (a denied one stays denied until its retry); a new one starts
        // admitted. The marks start again after this layout, so every open volume is judged from the next window.
        admitted: same ? prev.admitted : true,
        openedAt: this.#updates + 1,
        probing: same ? prev.probing : false,
        pages: same ? prev.pages : -1,
        retryAt: same ? prev.retryAt : 0,
        closedAt: same ? prev.closedAt : 0,
        backoff: same ? prev.backoff : 0,
      });
      if (fits) pages += layout.count;
    }
    // Pages of kept regions move to their new base; every other brick is freed.
    const to = (page: number): number => {
      const r = old.find((x) => x.base >= 0 && page >= x.base && page < x.base + x.layout.count);
      const n = r ? next.find((x) => x.volume === r.volume && x.revision >= 0 && x.base >= 0) : undefined;
      return r && n ? page - r.base + n.base : -1;
    };
    this.#counters.dropped += this.#residency.drop((page) => to(page) >= 0).length;
    this.#residency.remap(to);
    this.#regions = next;
    // K3.2f-d: constant pages are not carried over (the table is rebuilt from the residency); marked again, they
    // refill and are found constant again.
    this.#constant.clear();
    this.#constantGen++;
    const sectionBytes = this.#marks.size / this.#sections;
    const grewMarks = Math.ceil(pages / 32) * 4 > sectionBytes;
    this.#pages = pages;
    this.#epoch++;
    this.#observation = null;
    // The whole table again: the header, then each resident page's slot.
    const table = new Uint32Array(this.headerWords + pages).fill(0);
    table.fill(VDB_BRICK_NO_PAGES, 0, this.headerWords);
    for (const r of next) {
      if (r.base < 0) continue;
      table.set([r.admitted ? r.base : VDB_BRICK_NO_PAGES, ...r.layout.dims], 4 * r.volume.v);
    }
    for (const [page, slot] of this.#residency.entries()) table[this.headerWords + page] = slot + 1;
    this.#table = table;
    this.#dirty = [0, table.length];
    if (table.length * 4 > this.#pagesBuffer.size) {
      const old = this.#pagesBuffer;
      this.#retire(() => old.destroy());
      this.#pagesBuffer = this.#newPages(table.length + (table.length >> 1));
      this.#rebind();
    }
    // New page numbers: the marks of the old layout mean nothing now, start from a clear buffer.
    const oldMarks = this.#marks;
    this.#retire(() => oldMarks.destroy());
    this.#marks = this.#newMarks(grewMarks ? pages + (pages >> 1) : Math.max(pages, (sectionBytes / 4) * 32));
    // layout() runs in the source's update just before this cache's: that update's frame is the first to mark it.
    this.#marksFrom = this.#updates + 1;
    this.#rebind();
  }

  // ---- per update ----

  #setEntry(page: number, value: number): void {
    this.#setWord(this.headerWords + page, value);
  }

  /** K3.2f-e1: opens (first page) or closes (`VDB_BRICK_NO_PAGES`) a volume's header. */
  #setHeader(r: Region): void {
    if (r.base >= 0) this.#setWord(4 * r.volume.v, r.admitted ? r.base : VDB_BRICK_NO_PAGES);
  }

  #setWord(w: number, value: number): void {
    this.#table[w] = value;
    this.#dirty = this.#dirty[0] === this.#dirty[1] ? [w, w + 1] : [Math.min(this.#dirty[0], w), Math.max(this.#dirty[1], w + 1)];
  }

  /** Drops a region's bricks (its image changed). */
  #dropRegion(r: Region): void {
    if (r.base < 0) return;
    const dropped = this.#residency.drop((page) => page < r.base || page >= r.base + r.layout.count);
    for (const page of dropped) this.#setEntry(page, 0);
    this.#counters.dropped += dropped.length;
    if (this.#constantOn) {
      this.#constantGen++;
      for (const page of [...this.#constant.keys()]) {
        if (page < r.base || page >= r.base + r.layout.count) continue;
        this.#constant.delete(page);
        this.#setEntry(page, 0);
      }
    }
  }

  /**
   * K4.22a-c3: drops the region's bricks when its fallback or the preview's image changed since they were filled (a
   * brick filled from the preview must not outlive the arrival of its leaves), and holds its fills while the preview
   * is not resident (the misses read the source's partial rule meanwhile).
   */
  #followFallback(r: Region): void {
    const f = r.volume.fallback ?? null;
    let previewRevision = -1;
    if (f) {
      let info: VDBGridInfo | null = null;
      try {
        info = this.#pool.info(f.grid);
      } catch {
        info = null;
      }
      if (!info || !info.resident) {
        r.ready = false;
        return;
      }
      previewRevision = info.imageRevision;
    }
    const key = f ? `${f.grid}:${f.arrived}` : "";
    if (key !== r.fallbackKey || previewRevision !== r.previewRevision) {
      if (r.revision >= 0) this.#dropRegion(r);
      r.fallbackKey = key;
      r.previewRevision = previewRevision;
    }
  }

  /** Grows the atlas by layers (copying the old one) so `slots` fit, up to the capacity; returns the new capacity. */
  #grow(encoder: GPUCommandEncoder, slots: number): void {
    const want = Math.min(this.#capacityMax, slots);
    if (want <= this.#residency.capacity) return;
    let layers = this.#layers;
    while (layers * LAYER < want) layers *= 2;
    layers = Math.min(layers, Math.ceil(this.#capacityMax / LAYER));
    const old = this.#atlas;
    const next = this.#newAtlas(layers);
    encoder.copyTextureToTexture({ texture: old }, { texture: next }, [old.width, old.height, old.depthOrArrayLayers]);
    this.#retire(() => old.destroy());
    this.#atlas = next;
    this.#layers = layers;
    this.#residency.grow(Math.min(this.#capacityMax, layers * LAYER));
    this.#rebind();
  }

  /**
   * One update (after the pool's, in the same encoder): drops the bricks of changed images, applies the last marks
   * (allocations, evictions, fills recorded into `encoder`), writes the page table, and copies this window's marks out.
   */
  update(encoder: GPUCommandEncoder): void {
    this.#updates++;
    for (const r of this.#regions) {
      let info: VDBGridInfo;
      try {
        info = this.#pool.info(r.gridId);
      } catch {
        r.ready = false;
        continue;
      }
      if (info.imageRevision !== r.revision) {
        if (r.revision >= 0) this.#dropRegion(r);
        r.ready = false;
        if (info.resident) {
          r.revision = info.imageRevision;
          r.ready = true;
        }
      } else if (!info.resident) {
        r.ready = false;
      } else {
        r.ready = true;
      }
      if (this.#partial) this.#followFallback(r);
      // K3.2f-e1: a denied volume whose wait is over opens its header again for a probe (judged from the next window).
      if (this.#admission && !r.admitted && r.base >= 0 && this.#updates >= r.retryAt) {
        r.admitted = true;
        r.probing = true;
        r.openedAt = this.#updates;
        this.#setHeader(r);
        this.#admissionCounters.probes++;
      }
    }
    if (this.#constantOn) this.#constantIn(encoder);
    const obs = this.#observation;
    if (obs && obs.epoch === this.#epoch) {
      this.#observation = null;
      this.#apply(encoder, obs.bits, obs.windowFrom);
    }
    if (this.#dirty[1] > this.#dirty[0]) {
      const [lo, hi] = this.#dirty;
      this.#device.queue.writeBuffer(this.#pagesBuffer, lo * 4, new Uint8Array(this.#table.buffer as ArrayBuffer, lo * 4, (hi - lo) * 4));
      this.#dirty = [0, 0];
    }
    this.#marksOut(encoder);
  }

  #apply(encoder: GPUCommandEncoder, bits: Uint32Array, windowFrom: number): void {
    // K3.2f-e1: with admission, only volumes whose header was open for the whole window count (a denied volume's
    // marks from before its header closed, and a probe's partial window, take no bricks).
    let ready = this.#regions.filter((r) => r.ready && r.base >= 0 && (!this.#admission || (r.admitted && r.openedAt <= windowFrom)));
    const regionOf = (page: number) => ready.find((r) => page >= r.base && page < r.base + r.layout.count);
    // Only pages of resident images take a brick (the others keep reading the tree).
    const isReady = (page: number) => regionOf(page) !== undefined;
    // K3.2f-e: the marks of each section (one per kernel with markStats), then the pages the policy gives bricks to.
    const raw = vdbBrickMarkSections(bits, this.#sections, this.#pages);
    if (this.#admission) {
      // K3.2f-e1: marks of volumes closed for the whole window (the GPU must leave none: a check, not a policy).
      const closed = this.#regions.filter((r) => r.base >= 0 && !r.admitted && r.closedAt <= windowFrom);
      let stray = 0;
      for (const list of raw) for (const page of list) if (closed.some((r) => page >= r.base && page < r.base + r.layout.count)) stray++;
      this.#admissionCounters.strayMarks = stray;
    }
    let sections = raw.map((list) => list.filter(isReady));
    let marked = vdbBrickPolicyPages(this.#kernels, sections);
    // K3.2f-d: a constant page reads its page word; it takes no brick (nor counts for admission).
    if (this.#constant.size) marked = marked.filter((page) => !this.#constant.has(page));
    const markedAll = marked.length;
    if (this.#admission) {
      const admitted = this.#admit(ready, marked);
      if (admitted.size < ready.length) {
        ready = ready.filter((r) => admitted.has(r.volume.v));
        sections = sections.map((list) => list.filter(isReady));
        marked = marked.filter(isReady);
      }
    }
    let missing = 0;
    for (const page of marked) if (this.#residency.slotOf(page) < 0) missing++;
    const kernelMisses = this.#kernelMarks ? sections.map((list) => list.reduce((n, page) => n + (this.#residency.slotOf(page) < 0 ? 1 : 0), 0)) : null;
    if (this.#residency.resident + Math.min(missing, this.#budget) > this.#residency.capacity) this.#grow(encoder, this.#residency.resident + Math.min(missing, this.#budget));
    const o = this.#residency.observe(marked, this.#updates, this.#budget);
    if (this.#kernelMarks && kernelMisses) this.#countKernels(sections, kernelMisses, o.allocated);
    const c = this.#counters;
    c.observations++;
    c.marked = markedAll;
    c.misses = o.misses;
    c.overflow = o.overflow;
    c.evictions += o.evicted.length;
    c.fillsLast = o.allocated.length;
    for (const page of o.evicted) this.#setEntry(page, 0);
    if (o.allocated.length === 0) return;
    const jobs = new Int32Array(o.allocated.length * 8);
    o.allocated.forEach(([page, slot], j) => {
      const r = ready.find((x) => page >= x.base && page < x.base + x.layout.count)!;
      const origin = vdbBrickOrigin(r.layout, page - r.base);
      const f = this.#partial ? (r.volume.fallback ?? null) : null;
      jobs.set([origin[0], origin[1], origin[2], slot, r.gridId, f ? f.grid : this.#partial ? -1 : 0, f ? f.arrived | 0 : 0, 0], j * 8);
      this.#setEntry(page, slot + 1);
    });
    this.#fill(encoder, jobs, o.allocated.map(([, slot]) => slot));
    if (this.#constantOn) this.#constantPending = { jobs: o.allocated.map(([page, slot]) => [page, slot] as const), gen: this.#constantGen };
    c.fills += o.allocated.length;
  }

  /**
   * K3.2f-e1: judges the volumes of a window (`ready`: open for all of it) on their policy pages (`marked`, ascending)
   * with `vdbBrickAdmit` against the atlas's largest capacity. A denied volume's header closes (it reads the tree and
   * marks nothing from the next frame on), its bricks are freed, and it probes again after its wait.
   */
  #admit(ready: readonly Region[], marked: readonly number[]): Set<number> {
    const counts = new Map<Region, number>(ready.map((r) => [r, 0]));
    let i = 0;
    for (const r of [...ready].sort((a, b) => a.base - b.base)) {
      while (i < marked.length && marked[i]! < r.base) i++;
      let n = 0;
      while (i < marked.length && marked[i]! < r.base + r.layout.count) {
        n++;
        i++;
      }
      counts.set(r, n);
    }
    const admitted = vdbBrickAdmit(
      ready.map((r) => ({ v: r.volume.v, pages: counts.get(r)!, probing: r.probing })),
      this.#capacityMax,
    );
    for (const r of ready) {
      r.pages = counts.get(r)!;
      if (admitted.has(r.volume.v)) {
        if (r.probing) this.#admissionCounters.admits++;
        r.probing = false;
        continue;
      }
      r.admitted = false;
      r.probing = false;
      r.backoff = vdbBrickAdmitBackoff(r.backoff);
      r.retryAt = this.#updates + r.backoff;
      r.closedAt = this.#updates;
      this.#setHeader(r);
      this.#dropRegion(r);
      this.#admissionCounters.denials++;
    }
    return admitted;
  }

  /** K3.2f-e: the per-kernel counters of one observation (`markStats`). */
  #countKernels(sections: readonly (readonly number[])[], misses: readonly number[], allocated: readonly (readonly [number, number])[]): void {
    const km = this.#kernelMarks!;
    // A bit per kernel for each page any kernel marked.
    const who = new Uint8Array(this.#pages);
    sections.forEach((list, k) => {
      for (const page of list) who[page]! |= 1 << k;
    });
    let union = 0;
    for (let page = 0; page < who.length; page++) if (who[page] !== 0) union++;
    km.union = union;
    km.unionPeak = Math.max(km.unionPeak, union);
    const filled = new Set(allocated.map(([page]) => page));
    sections.forEach((list, k) => {
      const c = km.byKernel[k]!;
      c.marked = list.length;
      c.markedPeak = Math.max(c.markedPeak, list.length);
      c.misses = misses[k]!;
      c.only = list.reduce((n, page) => n + (who[page] === 1 << k ? 1 : 0), 0);
      c.fillsLast = list.reduce((n, page) => n + (filled.has(page) ? 1 : 0), 0);
      c.fills += c.fillsLast;
    });
  }

  #fill(encoder: GPUCommandEncoder, jobs: Int32Array, slots: readonly number[]): void {
    const device = this.#device;
    const count = slots.length;
    if (!this.#jobs || this.#jobs.size < jobs.byteLength) {
      const old = this.#jobs;
      if (old) this.#retire(() => old.destroy());
      this.#jobs = device.createBuffer({ label: `${this.#label} jobs`, size: align(Math.max(jobs.byteLength, this.#budget * 32), 16), usage: BUFFER.STORAGE | BUFFER.COPY_DST });
    }
    device.queue.writeBuffer(this.#jobs, 0, new Uint8Array(jobs.buffer as ArrayBuffer));
    if (this.mode === "f16" && (!this.#staging || this.#staging.size < count * STAGING_BRICK_BYTES)) {
      const old = this.#staging;
      if (old) this.#retire(() => old.destroy());
      this.#staging = device.createBuffer({ label: `${this.#label} staging`, size: Math.max(count, Math.min(this.#budget, 64)) * STAGING_BRICK_BYTES, usage: BUFFER.STORAGE | BUFFER.COPY_SRC });
    }
    const p = fillPipeline(device, this.mode, this.#types, this.#partial, this.#constantOn);
    if (this.#constantOn && (!this.#constantResults || this.#constantResults.size < count * 4)) {
      const old = this.#constantResults;
      if (old) this.#retire(() => old.destroy());
      this.#constantResults = device.createBuffer({ label: `${this.#label} constants`, size: align(Math.max(count, this.#budget) * 4, 16), usage: BUFFER.STORAGE | BUFFER.COPY_SRC });
    }
    const group0 = device.createBindGroup({ label: `${this.#label} fill group 0`, layout: p.group0, entries: [this.#pool.bindGroupEntry(COMPUTE_SLOT)] });
    const group1 = device.createBindGroup({
      label: `${this.#label} fill group 1`,
      layout: p.group1,
      entries: [
        { binding: 0, resource: { buffer: this.#jobs, size: align(jobs.byteLength, 16) } },
        { binding: 1, resource: this.mode === "f32" ? this.#atlas.createView({ dimension: "3d" }) : { buffer: this.#staging! } },
        ...(this.#constantOn ? [{ binding: 2, resource: { buffer: this.#constantResults! } }] : []),
      ],
    });
    const pass = encoder.beginComputePass({ label: `${this.#label} fill` });
    pass.setPipeline(p.pipeline);
    pass.setBindGroup(0, group0);
    pass.setBindGroup(1, group1);
    pass.dispatchWorkgroups(count);
    pass.end();
    if (this.mode === "f16") {
      slots.forEach((slot, j) => {
        const origin = [slot % ATLAS_BRICKS_XY, Math.floor(slot / ATLAS_BRICKS_XY) % ATLAS_BRICKS_XY, Math.floor(slot / LAYER)].map((c) => c * VDB_BRICK_SIDE);
        encoder.copyBufferToTexture(
          { buffer: this.#staging!, offset: j * STAGING_BRICK_BYTES, bytesPerRow: STAGING_ROW_WORDS * 4, rowsPerImage: VDB_BRICK_SIDE },
          { texture: this.#atlas, origin: { x: origin[0]!, y: origin[1]!, z: origin[2]! } },
          [VDB_BRICK_SIDE, VDB_BRICK_SIDE, VDB_BRICK_SIDE],
        );
      });
    }
  }

  /**
   * K3.2f-d: one update's constant work: applies the results that have landed (a page still holding the slot it was
   * filled into, with no drop or layout change since, gives the slot back and takes its constant page word), maps
   * the readbacks recorded in earlier updates, and copies the last fill's results out (before this update's fill
   * reuses the buffer).
   */
  #constantIn(encoder: GPUCommandEncoder): void {
    const freed = new Map<number, number>();
    for (const r of this.#constantReadbacks) {
      if (!r.words || r.gen !== this.#constantGen) continue;
      r.jobs.forEach(([page, slot], j) => {
        const word = r.words![j]!;
        if (word !== 0 && this.#residency.slotOf(page) === slot) freed.set(page, word);
      });
    }
    this.#constantReadbacks = this.#constantReadbacks.filter((r) => !r.words);
    if (freed.size) {
      this.#residency.drop((page) => !freed.has(page));
      for (const [page, word] of freed) {
        this.#constant.set(page, word);
        this.#setEntry(page, word);
      }
      this.#counters.constantFreed += freed.size;
    }
    for (const r of this.#constantReadbacks) {
      if (r.mapping || r.recordedAt >= this.#updates) continue;
      const mapping = r.buffer
        .mapAsync(0x1)
        .then(() => {
          r.words = new Uint32Array(r.buffer.getMappedRange().slice(0));
          r.buffer.unmap();
        })
        .catch(() => {
          r.words = new Uint32Array(r.jobs.length);
        })
        .finally(() => {
          this.#mappings.delete(mapping);
          this.#retire(() => r.buffer.destroy());
        });
      r.mapping = mapping;
      this.#mappings.add(mapping);
    }
    const pending = this.#constantPending;
    this.#constantPending = null;
    if (!pending || pending.gen !== this.#constantGen || !this.#constantResults) return;
    const size = align(pending.jobs.length * 4, 16);
    const buffer = this.#device.createBuffer({ label: `${this.#label} constants readback`, size, usage: BUFFER.MAP_READ | BUFFER.COPY_DST });
    encoder.copyBufferToBuffer(this.#constantResults, 0, buffer, 0, size);
    this.#constantReadbacks.push({ buffer, jobs: pending.jobs, gen: pending.gen, recordedAt: this.#updates, mapping: null, words: null });
  }

  /** The marks readback: map one copied in an earlier (submitted) update, or copy this window's marks and clear them. */
  #marksOut(encoder: GPUCommandEncoder): void {
    const r = this.#readback;
    if (r) {
      if (!r.mapping && r.recordedAt < this.#updates) {
        const mapping = r.buffer
          .mapAsync(0x1)
          .then(() => {
            const bits = new Uint32Array(r.buffer.getMappedRange().slice(0));
            r.buffer.unmap();
            if (r.epoch === this.#epoch) this.#observation = { bits, epoch: r.epoch, windowFrom: r.windowFrom };
          })
          .catch(() => {})
          .finally(() => {
            this.#mappings.delete(mapping);
            if (this.#readback === r) this.#readback = null;
            if (r.buffer.size === this.#marks.size && !this.#spare) this.#spare = r.buffer;
            else this.#retire(() => r.buffer.destroy());
          });
        r.mapping = mapping;
        this.#mappings.add(mapping);
      }
      return;
    }
    // An observation not applied yet: its marks are still the newest; copy again after it is applied.
    // Nor before a frame has sampled since the marks were cleared (the copy would be empty).
    if (this.#observation || this.#pages === 0 || this.#updates <= this.#marksFrom) return;
    const size = this.#marks.size;
    let buffer = this.#spare;
    this.#spare = null;
    if (!buffer || buffer.size !== size) {
      if (buffer) {
        const b = buffer;
        this.#retire(() => b.destroy());
      }
      buffer = this.#device.createBuffer({ label: `${this.#label} marks readback`, size, usage: BUFFER.MAP_READ | BUFFER.COPY_DST });
    }
    encoder.copyBufferToBuffer(this.#marks, 0, buffer, 0, size);
    encoder.clearBuffer(this.#marks, 0, size);
    const windowFrom = this.#marksFrom;
    this.#marksFrom = this.#updates;
    this.#readback = { buffer, epoch: this.#epoch, recordedAt: this.#updates, windowFrom, mapping: null };
  }

  /** Resolves when the marks readback in flight has landed. */
  async settled(): Promise<void> {
    while (this.#mappings.size) await Promise.all([...this.#mappings]);
  }

  // ---- group 2 ----

  layoutEntries(b: { pages: number; marks: number; atlas: number; sampler: number | null }, visibility: GPUShaderStageFlags): GPUBindGroupLayoutEntry[] {
    const out: GPUBindGroupLayoutEntry[] = [
      { binding: b.pages, visibility, buffer: { type: "read-only-storage" } },
      { binding: b.marks, visibility, buffer: { type: "storage" } },
      { binding: b.atlas, visibility, texture: { sampleType: this.mode === "f32" ? "unfilterable-float" : "float", viewDimension: "3d" } },
    ];
    if (b.sampler !== null) out.push({ binding: b.sampler, visibility, sampler: { type: "filtering" } });
    return out;
  }

  bindEntries(b: { pages: number; marks: number; atlas: number; sampler: number | null }): GPUBindGroupEntry[] {
    const out: GPUBindGroupEntry[] = [
      { binding: b.pages, resource: { buffer: this.#pagesBuffer } },
      { binding: b.marks, resource: { buffer: this.#marks } },
      { binding: b.atlas, resource: this.#atlas.createView({ dimension: "3d" }) },
    ];
    if (b.sampler !== null) out.push({ binding: b.sampler, resource: this.#sampler! });
    return out;
  }

  dispose(): void {
    for (const b of [this.#pagesBuffer, this.#marks, this.#staging, this.#jobs, this.#spare, this.#constantResults]) b?.destroy();
    for (const r of this.#constantReadbacks) if (!r.mapping) r.buffer.destroy();
    if (this.#readback && !this.#readback.mapping) this.#readback.buffer.destroy();
    this.#atlas.destroy();
  }
}
