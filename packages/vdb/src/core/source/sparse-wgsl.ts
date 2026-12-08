// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/webgpu/frameShaderChunks.js L838–877 (sampleMipAtlas / sampleMipmapped, here over the
//   packed pyramid atlas) and L914–936 (sampleExtinction's density read).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: the WGSL the TSL sparse source (`three/sparse-source.ts`, K3.2–K3.2d, G16a) wraps in `wgslFn`s, lifted
// into raw WGSL over a per-volume uniform table (one source serves every volume of a pool) and one packed r16float
// pyramid atlas. Divergences: DIVERGES.md (K3.2 rows; K6.7 row).

/**
 * The WGSL and the uniform record of the core sparse source (K6.7, `vdbSparseSource`). Every `vdbSrc*` function
 * takes `v: u32`, the volume's source-local slot, which indexes `vdbSrcVolumes`. The maths is the TSL source's
 * (`three/sparse-source.ts`): the same sample position, the same three LOD strategies and the same HDDA rules.
 */

import type { VDBSlot } from "../types.js";
import type { VDBBrickKernelUse } from "../../tools/frame/brick-cache.js";

/** One field of the per-volume record: a name and a 16-byte WGSL type. */
interface RecordField {
  readonly name: string;
  readonly type: "vec4u" | "vec4f";
  readonly doc: string;
}

/**
 * The per-volume record (`VdbSrcVolume`), one field list for the WGSL struct and the TS packer. Every field is a
 * 16-byte vector, so offsets are `index × 16` and the struct has no padding.
 */
export const VDB_SPARSE_RECORD_FIELDS: readonly RecordField[] = [
  { name: "ids", type: "vec4u", doc: "pool ids: density, mask, emission; w: flags (1 mask, 2 albedo, 4 albedo rgb, 8 emission)" },
  { name: "albedo", type: "vec4u", doc: "albedo pool ids r, g, b (grey: three times the same id)" },
  { name: "lod", type: "vec4f", doc: "x: levels above level 0, y: pyramid base level L0, z: pyramid atlas levels, w: density stats max" },
  { name: "densityMin", type: "vec4f", doc: "density index box min (xyz)" },
  { name: "densitySize", type: "vec4f", doc: "density index box size in voxels (xyz)" },
  { name: "maskMin", type: "vec4f", doc: "mask index box min" },
  { name: "maskSize", type: "vec4f", doc: "mask index box size" },
  { name: "albedoMin", type: "vec4f", doc: "albedo index box min" },
  { name: "albedoSize", type: "vec4f", doc: "albedo index box size" },
  { name: "emissionMin", type: "vec4f", doc: "emission index box min" },
  { name: "emissionSize", type: "vec4f", doc: "emission index box size" },
  { name: "pyrBase", type: "vec4f", doc: "pyramid base origin in the packed atlas (texels)" },
  { name: "pyrSize", type: "vec4f", doc: "pyramid base size (texels)" },
  { name: "pyrMip", type: "vec4f", doc: "xyz: mip atlas origin in the packed atlas; w: his atlas width" },
];

/**
 * K4.22a-c2: the field a source made with `partial: true` appends (two u32 words per volume read by the partial
 * rule: the fallback grid and the arrived byte offset; z, w reserved, 0). Absent without `partial`, so the record
 * and the WGSL of every other source are the K6.7 ones byte for byte.
 */
export const VDB_SPARSE_PARTIAL_FIELD: RecordField = {
  name: "fallback",
  type: "vec4u",
  doc: "K4.22a-c partial grid: x fallback pool id (0xffffffff none), y arrived (bytes of the density image), zw 0",
};

/** The record's fields: the K6.7 list, plus {@link VDB_SPARSE_PARTIAL_FIELD} with `partial`. */
export function sparseRecordFields(partial = false): readonly RecordField[] {
  return partial ? [...VDB_SPARSE_RECORD_FIELDS, VDB_SPARSE_PARTIAL_FIELD] : VDB_SPARSE_RECORD_FIELDS;
}

/** Bytes of one `VdbSrcVolume` (without `partial`). */
export const VDB_SPARSE_RECORD_BYTES = VDB_SPARSE_RECORD_FIELDS.length * 16;

/** Bytes of one `VdbSrcVolume` of a source with or without `partial`. */
export function sparseRecordBytes(partial = false): number {
  return sparseRecordFields(partial).length * 16;
}

/** `fallbackGrid` when a volume has no fallback (K4.22a-c2). */
export const VDB_SPARSE_NO_FALLBACK = 0xffffffff;

/** Byte offset of a record field (`fallback`: the partial record's). */
export function sparseRecordOffset(name: string): number {
  const i = sparseRecordFields(true).findIndex((f) => f.name === name);
  if (i < 0) throw new Error(`sparse record: no field ${name}`);
  return i * 16;
}

/** Record flags (`ids.w`). */
export const SPARSE_FLAG = { mask: 1, albedo: 2, albedoRgb: 4, emission: 8 } as const;

/** The values of one record (see {@link VDB_SPARSE_RECORD_FIELDS}). */
export interface SparseRecord {
  ids: readonly [number, number, number, number];
  albedo: readonly [number, number, number, number];
  lod: readonly [number, number, number, number];
  densityMin: readonly number[];
  densitySize: readonly number[];
  maskMin: readonly number[];
  maskSize: readonly number[];
  albedoMin: readonly number[];
  albedoSize: readonly number[];
  emissionMin: readonly number[];
  emissionSize: readonly number[];
  pyrBase: readonly number[];
  pyrSize: readonly number[];
  pyrMip: readonly number[];
  /** K4.22a-c2 (`partial` sources only): fallback pool id ({@link VDB_SPARSE_NO_FALLBACK}: none), arrived bytes, 0, 0. */
  fallback?: readonly [number, number, number, number];
}

/** Writes `record` at byte `offset` of `bytes` (the packer of the generated struct; with `fallback`, the partial record). */
export function packSparseRecord(bytes: ArrayBuffer, offset: number, record: SparseRecord): void {
  const partial = record.fallback !== undefined;
  const words = sparseRecordBytes(partial) / 4;
  const u = new Uint32Array(bytes, offset, words);
  const f = new Float32Array(bytes, offset, words);
  sparseRecordFields(partial).forEach((field, i) => {
    const value = record[field.name as keyof SparseRecord]!;
    for (let c = 0; c < 4; c++) {
      const x = value[c] ?? 0;
      if (field.type === "vec4u") u[i * 4 + c] = x >>> 0;
      else f[i * 4 + c] = x;
    }
  });
}

/** The generated struct text (with `partial`, the K4.22a-c2 record). */
export function sparseRecordStructWgsl(partial = false): string {
  return `struct VdbSrcVolume {\n${sparseRecordFields(partial).map((f) => `    ${f.name}: ${f.type}, // ${f.doc}`).join("\n")}\n}`;
}

/** What the WGSL depends on (the source's compile-time configuration). */
export interface SparseWgslConfig {
  readonly slot: VDBSlot;
  readonly profile: "sample" | "march";
  readonly lod: "none" | "coarse-pyramid" | "node-average";
  readonly channels: { readonly mask: boolean; readonly albedo: boolean; readonly emission: boolean };
  readonly fastTrilinear: boolean;
  readonly cacheAccessor: boolean;
  readonly clamp01: boolean;
  readonly skipEmpty: boolean;
  readonly maxVolumes: number;
  /** Issue #2: emit `vdbSrcDensityStochastic` (one level-0 voxel per call). */
  readonly stochastic?: boolean;
  /** K3.2f: level-0 density through the brick cache (absent: off, the WGSL is the K6.7 text byte for byte). */
  readonly brick?: "f32" | "f16";
  /**
   * K3.2f-e: how this kernel uses the cache (`tools` `vdbBrickKernelUse`). Absent: read and mark one section (the
   * K3.2f text byte for byte).
   */
  readonly brickUse?: VDBBrickKernelUse;
  /**
   * K3.2f-d: constant pages (a flagged page word, `tools` `VDB_BRICK_CONSTANT_FLAG`) return their value without a
   * brick. Absent: the K3.2f text byte for byte.
   */
  readonly brickConstant?: boolean;
  /**
   * K4.22a-c2: the partial-grid rule (`vdbSrcPartialLevel0`; the record's `fallback` field). Absent: the WGSL is the
   * text before it byte for byte. Needs the module helper `'leafAddress'`.
   */
  readonly partial?: boolean;
  /**
   * K3.2f-e2: the 'coarse-pyramid' level-0 band. Absent (`'base'`): level 0 below the pyramid base L0, blended toward
   * the base by l / L0 (the text before it byte for byte). `'narrow'`: level 0 only below lod B = min(L0, 1), blended
   * by l / B; the pyramid base from B to L0 (twin `tools` `vdbSparseDensityCpu` with `pyramidBand`).
   */
  readonly pyramidBand?: "narrow" | "mid";
}

/** The brick cache's bindings (K3.2f): pages, marks, atlas and, for f16, its sampler. */
export interface SparseBrickBindings {
  readonly pages: number;
  readonly marks: number;
  readonly atlas: number;
  readonly sampler: number | null;
}

/** Bindings after the pool's (which is at `slot.firstBinding`, declared by the VDB module); the brick cache's last. */
export function sparseBindings(
  slot: VDBSlot,
  lod: SparseWgslConfig["lod"],
  brick?: SparseWgslConfig["brick"],
): { table: number; pyramid: number | null; sampler: number | null; brick: SparseBrickBindings | null } {
  const b = slot.firstBinding;
  const base = lod === "coarse-pyramid" ? { table: b + 1, pyramid: b + 2, sampler: b + 3 } : { table: b + 1, pyramid: null, sampler: null };
  const next = lod === "coarse-pyramid" ? b + 4 : b + 2;
  return { ...base, brick: brick ? { pages: next, marks: next + 1, atlas: next + 2, sampler: brick === "f16" ? next + 3 : null } : null };
}

const R = "vdbSrcVolumes[v]";

/**
 * K3.2f: the brick cache's level-0 density (twins `tools/frame/brick-cache.ts`). The page of the base voxel's 8³ block
 * is marked (one bit, set once per window); a resident page reads its brick, any other the tree (`vdbSrcLevel0`).
 * f32: the 8 taps by `textureLoad` and the vendored lerp order (bit-identical to the tree sampler); f16: one filtered
 * fetch at the brick-local position (f16 values, the hardware's filter weights).
 */
function brickWgsl(
  mode: "f32" | "f16",
  maxVolumes: number,
  use: VDBBrickKernelUse = { read: true, mark: true, section: 0, sections: 1 },
  miss = BRICK_MISS,
  constant = false,
): string {
  const sample =
    mode === "f32"
      ? `fn vdbSrcBrickSample(s: u32, p: vec3f) -> f32 {
    let b = vec3i(floor(p));
    let o = vdbSrcBrickTexel(s, b);
    let c0 = vec4f(textureLoad(vdbSrcBrickAtlas, o, 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(1, 0, 0), 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(0, 1, 0), 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(1, 1, 0), 0).x);
    let c1 = vec4f(textureLoad(vdbSrcBrickAtlas, o + vec3i(0, 0, 1), 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(1, 0, 1), 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(0, 1, 1), 0).x, textureLoad(vdbSrcBrickAtlas, o + vec3i(1, 1, 1), 0).x);
    let u = p - vec3f(b);
    return mix(mix(mix(c0.x, c0.y, u.x), mix(c0.z, c0.w, u.x), u.y), mix(mix(c1.x, c1.y, u.x), mix(c1.z, c1.w, u.x), u.y), u.z);
}`
      : `fn vdbSrcBrickSample(s: u32, p: vec3f) -> f32 {
    let b = vec3i(floor(p));
    let t = vec3f(vdbSrcBrickTexel(s, b)) + (p - vec3f(b)) + vec3f(0.5);
    return textureSampleLevel(vdbSrcBrickAtlas, vdbSrcBrickSampler, t / vec3f(textureDimensions(vdbSrcBrickAtlas)), 0.0).x;
}`;
  return `
// K3.2f brick cache (${mode}). Pages buffer: 4 words per volume slot (first page, pages per axis), then a word per page
// (0: not resident, else atlas slot + 1). Marks: a bit per page.
fn vdbSrcBrickTexel(s: u32, b: vec3i) -> vec3i {
    let n = textureDimensions(vdbSrcBrickAtlas) / 9u;
    return vec3i(vec3u(s % n.x, (s / n.x) % n.y, s / (n.x * n.y)) * 9u) + (b & vec3i(7));
}
${sample}
${brickLevel0Wgsl(maxVolumes, use, miss, constant)}`;
}

/**
 * The brick cache's miss (and non-reading kernel) read: the tree. K4.22a-c3: a partial source passes its partial
 * level-0 rule instead (full grid where every tap's leaf arrived, else the preview), the rule its fill kernel applies
 * per brick.
 */
const BRICK_MISS = "vdbSrcLevel0(g, p)";

/** K3.2f / K3.2f-e: the level-0 read of one kernel: mark (into its section), read a resident brick, else the tree. */
function brickLevel0Wgsl(maxVolumes: number, use: VDBBrickKernelUse, miss: string, constant = false): string {
  if (!use.mark && !use.read) {
    return `// K3.2f-e: this kernel neither reads nor marks the cache (brickKernels 'gather-only'): the tree.
fn vdbSrcBrickLevel0(v: u32, g: u32, p: vec3f) -> f32 {
    return ${miss};
}`;
  }
  const word = use.sections === 1 ? "page >> 5u" : "word";
  const mark = use.mark
    ? `
        let bit = 1u << (page & 31u);${
          use.sections === 1
            ? ""
            : `
        // K3.2f-e (brickMarkStats): section ${use.section} of ${use.sections}, one per kernel
        let word = ${use.section}u * (arrayLength(&vdbSrcBrickMarks) / ${use.sections}u) + (page >> 5u);`
        }
        if (atomicLoad(&vdbSrcBrickMarks[${word}]) & bit) == 0u {
            atomicOr(&vdbSrcBrickMarks[${word}], bit);
        }`
    : "";
  const read = use.read
    ? `
        let e = vdbSrcBrickPages[${4 * maxVolumes}u + page];
        if e != 0u {${
          constant
            ? `
            // K3.2f-d: a constant page (flag bit 31): every texel holds bitcast<f32>(e << 1)
            if (e & 0x80000000u) != 0u {
                return bitcast<f32>(e << 1u);
            }`
            : ""
        }
            return vdbSrcBrickSample(e - 1u, p);
        }`
    : "";
  return `fn vdbSrcBrickLevel0(v: u32, g: u32, p: vec3f) -> f32 {
    let h = vec4u(vdbSrcBrickPages[4u * v], vdbSrcBrickPages[4u * v + 1u], vdbSrcBrickPages[4u * v + 2u], vdbSrcBrickPages[4u * v + 3u]);
    let c = vec3u((vec3i(floor(p)) >> vec3u(3u)) - (vec3i(${R}.densityMin.xyz) >> vec3u(3u)));
    if h.x != 0xffffffffu && all(c < h.yzw) {
        let page = h.x + c.x + (c.y + c.z * h.z) * h.y;${mark}${read}
    }
    return ${miss};
}`;
}

/**
 * K4.22a-c2: the level-0 density of a volume whose full grid is partly in (twin `tools` `nvdbPartialSampleCpu`, mode
 * 'sample'). With a fallback in the record, the trilinear cell's 8 taps are looked up (`vdbLeafAddress`, one loop call
 * site: SwiftShader compiles 8 inlined walks slowly); if any tap sits in a leaf at a byte offset >= arrived (a missing
 * leaf), the sample is the fallback grid's trilinear at the same world position (index -> world through the density
 * grid's affine, world -> index through the fallback's). Tiles and the background count as arrived (address 0).
 */
function partialWgsl(cacheAccessor: boolean, call: string, form: { head: string; tail: string } = PARTIAL_LEVEL0): string {
  const open = cacheAccessor
    ? `        if vdbSrcAccGrid != g {
            vdbSrcAcc = vdbAccessorInit(g);
            vdbSrcAccGrid = g;
        }
        var a = vdbSrcAcc;`
    : `        var a = vdbAccessorInit(g);`;
  return `
${form.head} {
    let fb = ${R}.fallback;
    if fb.x != 0xffffffffu {
${open}
        let b = vec3i(floor(p));
        var missing = false;
        for (var k = 0u; k < 8u; k++) {
            let l = vdbLeafAddress(&a, b + vec3i(vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u)));
            missing = missing || (l != 0u && l >= fb.y);
        }${cacheAccessor ? "\n        vdbSrcAcc = a;" : ""}
        if missing {
            var f = vdbAccessorInit(fb.x);
            return ${call}(&f, vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p)));
        }
    }
    return ${form.tail};
}`;
}

/** The level-0 rule's signature and full-grid read (K4.22a-c2). */
const PARTIAL_LEVEL0 = { head: "fn vdbSrcPartialLevel0(v: u32, g: u32, p: vec3f) -> f32", tail: "vdbSrcLevel0(g, p)" };

/**
 * K4.22a-c8: the stochastic pick of a partial grid (twin `tools` `nvdbPartialStochasticCpu`). The same cell test as
 * the level-0 rule: where a tap of the cell at p is missing, the trilinear rule reads the preview's trilinear, so the
 * pick returns that value (deterministic, so its mean is the rule's value); else the picked voxel `ijk` of the full grid.
 */
const PARTIAL_VOXEL0 = { head: "fn vdbSrcPartialVoxel0(v: u32, g: u32, p: vec3f, ijk: vec3i) -> f32", tail: "vdbSrcVoxel0(g, ijk)" };

/**
 * K4.22a-c8: the level-0 read of a mask / albedo / emission grid of a partial source. A volume's fallback describes
 * its DENSITY grid (`ids.x`), so a channel whose pool id is the density grid's takes the partial rule; a channel on
 * another grid reads it whole (the source holds no fallback for it: a host binds a channel grid only once it is in).
 */
const CHANNEL_LEVEL0 = `
// K4.22a-c8: a channel on the density's own grid follows its fallback; any other channel grid is read whole.
fn vdbSrcChannelLevel0(v: u32, id: u32, p: vec3f) -> f32 {
    if id == ${R}.ids.x {
        return vdbSrcPartialLevel0(v, id, p);
    }
    return vdbSrcLevel0(id, p);
}`;

/** The `vdbSrc*` WGSL (without the VDB module, which must precede it in the same shader). */
export function sparseSourceWgsl(c: SparseWgslConfig): string {
  const { slot } = c;
  const bind = sparseBindings(slot, c.lod, c.brick);
  const out: string[] = [
    `// vdbSparseSource (K6.7): ${c.lod}, ${c.maxVolumes} volumes. Needs the VDB module at group ${slot.group}, binding ${slot.firstBinding}.`,
    sparseRecordStructWgsl(c.partial === true),
    `@group(${slot.group}) @binding(${bind.table}) var<uniform> vdbSrcVolumes: array<VdbSrcVolume, ${c.maxVolumes}>;`,
  ];
  if (bind.pyramid !== null) {
    out.push(`@group(${slot.group}) @binding(${bind.pyramid}) var vdbSrcPyramid: texture_3d<f32>;`);
    out.push(`@group(${slot.group}) @binding(${bind.sampler}) var vdbSrcSampler: sampler;`);
  }
  const bb = bind.brick;
  if (bb) {
    out.push(`@group(${slot.group}) @binding(${bb.pages}) var<storage, read> vdbSrcBrickPages: array<u32>;`);
    out.push(`@group(${slot.group}) @binding(${bb.marks}) var<storage, read_write> vdbSrcBrickMarks: array<atomic<u32>>;`);
    out.push(`@group(${slot.group}) @binding(${bb.atlas}) var vdbSrcBrickAtlas: texture_3d<f32>;`);
    if (bb.sampler !== null) out.push(`@group(${slot.group}) @binding(${bb.sampler}) var vdbSrcBrickSampler: sampler;`);
  }

  // uvw → sample index position, clamped to the voxels (his clamp-to-edge); voxel centres at integers.
  out.push(`
fn vdbSrcSamplePos(bmin: vec3f, bsize: vec3f, uvw: vec3f) -> vec3f {
    return clamp(bmin + uvw * bsize - 0.5, bmin, bmin + bsize - 1.0);
}`);

  // Level 0 (K3.2d): vdbSampleFast and/or one accessor per invocation kept in a private variable (copied in and
  // out: WGSL can't pass a ptr<private> where the API takes ptr<function>). Same values either way.
  const call = c.fastTrilinear ? "vdbSampleFast" : "vdbSample";
  out.push(
    c.cacheAccessor
      ? `
var<private> vdbSrcAcc: VdbAccessor;
var<private> vdbSrcAccGrid: u32 = 0xffffffffu;
fn vdbSrcLevel0(g: u32, xyz: vec3f) -> f32 {
    if vdbSrcAccGrid != g {
        vdbSrcAcc = vdbAccessorInit(g);
        vdbSrcAccGrid = g;
    }
    var a = vdbSrcAcc;
    let value = ${call}(&a, xyz);
    vdbSrcAcc = a;
    return value;
}`
      : `
fn vdbSrcLevel0(g: u32, xyz: vec3f) -> f32 {
    var a = vdbAccessorInit(g);
    return ${call}(&a, xyz);
}`,
  );

  // K4.22a-c2: a partial grid's level 0 (the fallback rule; without the brick cache it is the density's level-0 read).
  if (c.partial) out.push(partialWgsl(c.cacheAccessor, call));

  // K3.2f: the level-0 density read (the brick cache's, which falls back to vdbSrcLevel0 on a miss).
  const level0 = (p: string) => (bb ? `vdbSrcBrickLevel0(v, g, ${p})` : c.partial ? `vdbSrcPartialLevel0(v, g, ${p})` : `vdbSrcLevel0(g, ${p})`);
  if (bb) out.push(brickWgsl(c.brick!, c.maxVolumes, c.brickUse, c.partial ? "vdbSrcPartialLevel0(v, g, p)" : undefined, c.brickConstant ?? false));

  if (c.lod === "node-average") {
    // K4.22a-c7: with partial, a leaf-level (dim 8) tap on a leaf at or past arrived (a stand-in, whose statistics hold no
    // active voxel) reads the fallback's trilinear at the leaf's centre instead (twin tools nvdbPartialNodeAverageCpu).
    // Lower-node taps (dim 128) read the full grid's statistics, which arrive with the internal nodes.
    const nv = c.partial ? "v, " : "";
    const tap = c.partial
      ? `
        let cell = c + vec3i(vec3u(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u)) * i32(dim);
        n[k] = vdbNodeAverage(&acc, cell, dim);
        if dim == 8u && fb.x != 0xffffffffu {
            let l = vdbLeafAddress(&acc, cell);
            if l != 0u && l >= fb.y {
                var f = vdbAccessorInit(fb.x);
                n[k] = ${call}(&f, vdbWorldToIndex(fb.x, vdbIndexToWorld(g, vec3f(cell) + vec3f(3.5))));
            }
        }`
      : `
        n[k] = vdbNodeAverage(&acc, c + vec3i(vec3u(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u)) * i32(dim), dim);`;
    out.push(`
fn vdbSrcNodeAverage(${c.partial ? "v: u32, " : ""}g: u32, p: vec3f, dim: u32) -> f32 {${c.partial ? `
    let fb = ${R}.fallback;` : ""}
    var acc = vdbAccessorInit(g);
    let fd = f32(dim);
    let q = (p - vec3f(0.5 * fd - 0.5)) / fd;
    let base = floor(q);
    let w = q - base;
    let c = vec3i(base) * i32(dim);
    // One call site in a loop: SwiftShader compiles 8 inlined tree walks very slowly.
    var n: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {${tap}
    }
    let x00 = n[0] + w.x * (n[1] - n[0]);
    let x10 = n[2] + w.x * (n[3] - n[2]);
    let x01 = n[4] + w.x * (n[5] - n[4]);
    let x11 = n[6] + w.x * (n[7] - n[6]);
    let y0 = x00 + w.y * (x10 - x00);
    let y1 = x01 + w.y * (x11 - x01);
    return y0 + w.z * (y1 - y0);
}
// Level 0 -> 3 (leaf averages) -> 7 (lower-node averages), two taps at most; one level-0 call site.
fn vdbSrcNodeLod(${bb || c.partial ? "v: u32, " : ""}g: u32, p: vec3f, lod: f32) -> f32 {
    let fine = lod < 3.0;
    var a = 0.0;
    if fine {
        a = ${level0("p")};
    } else {
        a = vdbSrcNodeAverage(${nv}g, p, 8u);
    }
    if lod <= 0.0 {
        return a;
    }
    if lod >= 7.0 {
        return vdbSrcNodeAverage(${nv}g, p, 128u);
    }
    let b = vdbSrcNodeAverage(${nv}g, p, select(128u, 8u, fine));
    let t = select((lod - 3.0) / 4.0, lod / 3.0, fine);
    return mix(a, b, t);
}`);
  }

  if (c.lod === "coarse-pyramid") {
    // His sampleMipAtlas / sampleMipmapped over the volume's blocks of the packed atlas. Every tap clamps to its
    // level's half-texel box, so a block never reads its neighbours.
    out.push(`
fn vdbSrcPyrTap(texel: vec3f) -> f32 {
    return textureSampleLevel(vdbSrcPyramid, vdbSrcSampler, texel / vec3f(textureDimensions(vdbSrcPyramid)), 0.0).r;
}
fn vdbSrcPyrBase(v: u32, uvw: vec3f) -> f32 {
    let size = ${R}.pyrSize.xyz;
    return vdbSrcPyrTap(clamp(uvw * size, vec3f(0.5), size - 0.5) + ${R}.pyrBase.xyz);
}
fn vdbSrcPyrMipAtlas(v: u32, level: f32, uvw: vec3f) -> f32 {
    let atlasWidth = ${R}.pyrMip.w;
    let size = max(vec3f(1.0), ceil(${R}.pyrSize.xyz / exp2(level)));
    let offset = atlasWidth - atlasWidth / exp2(level - 1.0);
    let texel = clamp(uvw * size, vec3f(0.5), size - 0.5);
    return vdbSrcPyrTap(vec3f(texel.x + offset, texel.y, texel.z) + ${R}.pyrMip.xyz);
}
// lod relative to the base level L0.
fn vdbSrcPyrSample(v: u32, uvw: vec3f, lod: f32) -> f32 {
    let levels = ${R}.lod.z;
    let level = min(lod, levels);
    if level <= 0.0 {
        return vdbSrcPyrBase(v, uvw);
    }
    let level0 = floor(level);
    var low = 0.0;
    if level0 < 0.5 {
        low = vdbSrcPyrBase(v, uvw);
    } else {
        low = vdbSrcPyrMipAtlas(v, level0, uvw);
    }
    let high = vdbSrcPyrMipAtlas(v, min(level0 + 1.0, levels), uvw);
    return mix(low, high, level - level0);
}`);
  }

  const norm = (e: string) => (c.clamp01 ? `clamp(${e}, 0.0, 1.0)` : e);
  let density: string;
  if (c.lod === "none") {
    density = `    return ${norm(level0("p"))};`;
  } else if (c.lod === "node-average") {
    density = `    let l = clamp(lod, 0.0, ${R}.lod.x);
    return ${norm(`vdbSrcNodeLod(${bb || c.partial ? "v, " : ""}g, p, l)`)};`;
  } else {
    // lod in (0, L0) blends level 0 toward the pyramid base; lod >= L0 samples the pyramid. One level-0 call site.
    // K3.2f-e2 'narrow': the band ends at B = min(L0, 1); in [B, L0) vdbSrcPyrSample(l - L0 <= 0) is the base.
    // 'mid' (#80 option 3): the same with B = min(L0, 2).
    const B = c.pyramidBand ? "B" : "L0";
    const band = c.pyramidBand ? `\n    let B = min(L0, ${c.pyramidBand === "mid" ? "2.0" : "1.0"});` : "";
    density = `    let l = clamp(lod, 0.0, ${R}.lod.x);
    let L0 = ${R}.lod.y;${band}
    var fine = 0.0;
    if l < ${B} {
        fine = ${level0("p")};
    }
    var r = 0.0;
    if l <= 0.0 {
        r = fine;
    } else if l < ${B} {
        r = mix(fine, vdbSrcPyrSample(v, uvw, 0.0), l / ${B});
    } else {
        r = vdbSrcPyrSample(v, uvw, l - L0);
    }
    return ${norm("r")};`;
  }
  const { mask, albedo, emission } = c.channels;
  // K4.22a-c8: under partial a channel read goes through vdbSrcChannelLevel0 (the density's own grid follows its fallback).
  const partialChannels = c.partial === true && (mask || albedo || emission);
  const channel = (id: string, p: string) => (partialChannels ? `vdbSrcChannelLevel0(v, ${id}, ${p})` : `vdbSrcLevel0(${id}, ${p})`);
  if (partialChannels) out.push(CHANNEL_LEVEL0);
  out.push(`
fn vdbSrcDensity(v: u32, uvw: vec3f, lod: f32) -> f32 {
    let g = ${R}.ids.x;
    let p = vdbSrcSamplePos(${R}.densityMin.xyz, ${R}.densitySize.xyz, uvw);
${density}
}`);
  if (c.stochastic) {
    // Issue #2 (Pharr et al. 2024, stochastic trilinear): one voxel of the 2x2x2 cell, the upper one per axis with
    // probability frac (its trilinear weight), read with ONE tree lookup. Like vdbSample in the source's module
    // (outside 'background') it reads the tree everywhere; the sample position is clamped to the box anyway.
    const read = c.cacheAccessor
      ? `    if vdbSrcAccGrid != g {
        vdbSrcAcc = vdbAccessorInit(g);
        vdbSrcAccGrid = g;
    }
    var a = vdbSrcAcc;
    let value = vdbReadValue(&a, ijk);
    vdbSrcAcc = a;
    return value;`
      : `    var a = vdbAccessorInit(g);
    return vdbReadValue(&a, ijk);`;
    // K6.S2: the pick stands in for the level-0 trilinear wherever vdbSrcDensity reads level 0 ('none': at every lod;
    // 'coarse-pyramid': below L0, blended with the pyramid base as vdbSrcDensity does, linear so still unbiased;
    // 'node-average': at lod 0 only, its node blends keep their taps).
    const fallback =
      c.lod === "none"
        ? ""
        : c.lod === "coarse-pyramid"
          ? `    let l = clamp(lod, 0.0, ${R}.lod.x);
    let L0 = ${R}.lod.y;${c.pyramidBand ? `\n    let B = min(L0, ${c.pyramidBand === "mid" ? "2.0" : "1.0"});` : ""}
    if l >= ${c.pyramidBand ? "B" : "L0"} {
        return vdbSrcDensity(v, uvw, lod);
    }
`
          : `    if lod > 0.0 {
        return vdbSrcDensity(v, uvw, lod);
    }
`;
    // K4.22a-c8: a partial source picks through the rule's cell test (vdbSrcPartialVoxel0).
    const voxel = c.partial ? "vdbSrcPartialVoxel0(v, g, p, ijk)" : "vdbSrcVoxel0(g, ijk)";
    const value =
      c.lod === "coarse-pyramid"
        ? `    let fine = ${voxel};
    if l <= 0.0 {
        return ${norm("fine")};
    }
    return ${norm(`mix(fine, vdbSrcPyrSample(v, uvw, 0.0), l / ${c.pyramidBand ? "B" : "L0"})`)};`
        : `    return ${norm(voxel)};`;
    out.push(`fn vdbSrcVoxel0(g: u32, ijk: vec3i) -> f32 {
${read}
}${c.partial ? partialWgsl(c.cacheAccessor, call, PARTIAL_VOXEL0) : ""}
fn vdbSrcDensityStochastic(v: u32, uvw: vec3f, lod: f32, xi: vec3f) -> f32 {
${fallback}    let g = ${R}.ids.x;
    let p = vdbSrcSamplePos(${R}.densityMin.xyz, ${R}.densitySize.xyz, uvw);
    let b = floor(p);
    let ijk = vec3i(b) + select(vec3i(0), vec3i(1), xi < p - b);
${value}
}`);
  }
  out.push(`
fn vdbSrcMask(v: u32, uvw: vec3f, lod: f32) -> f32 {
${
  mask
    ? `    if (${R}.ids.w & ${SPARSE_FLAG.mask}u) == 0u {
        return 1.0;
    }
    return ${channel(`${R}.ids.y`, `vdbSrcSamplePos(${R}.maskMin.xyz, ${R}.maskSize.xyz, uvw)`)};`
    : "    return 1.0;"
}
}
fn vdbSrcAlbedo(v: u32, uvw: vec3f, lod: f32) -> vec3f {
${
  albedo
    ? `    let flags = ${R}.ids.w;
    if (flags & ${SPARSE_FLAG.albedo}u) == 0u {
        return vec3f(1.0);
    }
    let p = vdbSrcSamplePos(${R}.albedoMin.xyz, ${R}.albedoSize.xyz, uvw);
    let ids = ${R}.albedo;
    let n = select(1u, 3u, (flags & ${SPARSE_FLAG.albedoRgb}u) != 0u);
    var rgb = vec3f(0.0);
    for (var k = 0u; k < n; k++) {
        rgb[k] = ${channel("ids[k]", "p")};
    }
    if n == 1u {
        rgb = vec3f(rgb.x);
    }
    return clamp(rgb, vec3f(0.0), vec3f(1.0));`
    : "    return vec3f(1.0);"
}
}
fn vdbSrcEmission(v: u32, uvw: vec3f, lod: f32) -> f32 {
${
  emission
    ? `    if (${R}.ids.w & ${SPARSE_FLAG.emission}u) == 0u {
        return 0.0;
    }
    return ${channel(`${R}.ids.z`, `vdbSrcSamplePos(${R}.emissionMin.xyz, ${R}.emissionSize.xyz, uvw)`)};`
    : "    return 0.0;"
}
}
fn vdbSrcTexels(v: u32) -> vec3f {
    return ${R}.densitySize.xyz;
}
fn vdbSrcLodLevels(v: u32) -> f32 {
    return ${R}.lod.x;
}`);

  if (c.profile === "march") {
    if (!c.skipEmpty) {
      out.push(`
fn vdbSrcSkipSpan(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, cutoff: f32) -> vec2f {
    return vec2f(t0, 1e30);
}`);
    } else {
      let rules = "";
      if (c.lod === "node-average") {
        rules = `
    let l = clamp(lod, 0.0, ${R}.lod.x);
    if l > 0.0 {
        dilate = 1u;
        if l > 3.0 {
            enabled = false;
        }
    }`;
      } else if (c.lod === "coarse-pyramid") {
        rules = `
    let l = clamp(lod, 0.0, ${R}.lod.x);
    if l > 0.0 {
        dilate = 1u;
        if ${R}.lod.y > 2.0 || l > 2.0 {
            enabled = false;
        }
    }`;
      }
      // K4.22a-c7: with a fallback, a cell whose samples may read a missing leaf (the cell's 2x2x2 block, dilated 3x3x3)
      // has no bound: the preview stands in there and the stand-in leaf's statistics do not bound it (twin tools
      // nvdbPartialSkipEmptyCpu). Without partial the text is the K3.2 one byte for byte.
      const partialArgs = c.partial ? ", fb: vec2u" : "";
      const partialBound = c.partial
        ? `
        var missing = false;
        if fb.x != 0xffffffffu {
            let n = select(8u, 27u, dilate != 0u);
            for (var k = 0u; k < n; k++) {
                let near = vec3i(vec3u(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u));
                let ring = vec3i(i32(k % 3u) - 1, i32((k / 3u) % 3u) - 1, i32(k / 9u) - 1);
                let l = vdbLeafAddress(&acc, h.voxel + select(near, ring, dilate != 0u) * 8);
                missing = missing || (l != 0u && l >= fb.y);
            }
        }
        if missing {
            b = 1e30;
        } else if dilate == 0u {`
        : `
        if dilate == 0u {`;
      out.push(`
// The HDDA empty-space query (K3.2; twin tools vdbFrameSkipEmpty): over 8^3 cells of o + d t in index space.
fn vdbSrcSkipCells(g: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, cutoff: f32, dilate: u32${partialArgs}) -> vec2f {
    var acc = vdbAccessorInit(g);
    var h: VdbHdda;
    vdbHddaInit(&h, o, t0, d, t1, 8u);
    let back = 1e-3 / max(length(d), 1e-6);
    var ts = t0;
    for (var n = 0u; n < 64u; n++) {
        let te = vdbHddaCellEnd(&h);
        var b = 0.0;${partialBound}
            b = vdbCellBoundTrilinear(&acc, h.voxel, 8u);
        } else {
            b = -1e30;
            for (var k = 0u; k < 27u; k++) {
                let c = vec3i(i32(k % 3u) - 1, i32((k / 3u) % 3u) - 1, i32(k / 9u) - 1) * 8;
                b = max(b, vdbNodeMax(&acc, h.voxel + c, 8u));
            }
        }
        if b > cutoff {
            return vec2f(max(t0, ts - back), te);
        }
        ts = te;
        if !vdbHddaStep(&h) {
            return vec2f(t1, t1);
        }
    }
    let r = max(t0, ts - back);
    return vec2f(r, r);
}
// The march o + d t is in uvw (the source box [0, 1]^3, no offset or wrap: callers that offset or wrap must not
// skip) and its samples are read at lod. Returns (ts, te): every sample with t < ts is exactly 0, the samples in
// [ts, te) must be read, ask again from te; (t0, 1e30) when no exact bound exists (coarse levels past the
// dilated block) or lod > 3 (the K3.2 cost rule). cutoff: the caller's density cutoff (0 with a mask).
fn vdbSrcSkipSpan(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, cutoff: f32) -> vec2f {
    var enabled = lod <= 3.0;
    var dilate = 0u;${rules}
    if !enabled {
        return vec2f(t0, 1e30);
    }
    let bmin = ${R}.densityMin.xyz;
    let bsize = ${R}.densitySize.xyz;
    var c = max(cutoff, 0.0);${
      mask
        ? `
    if (${R}.ids.w & ${SPARSE_FLAG.mask}u) != 0u {
        c = 0.0;
    }`
        : ""
    }
    return vdbSrcSkipCells(${R}.ids.x, bmin - 0.5 + o * bsize, d * bsize, t0, t1, c, dilate${c.partial ? `, ${R}.fallback.xy` : ""});
}`);
    }
    out.push(`
// The frozen group-2 form: exact for level-0 samples with any density cutoff >= 0.
fn vdbSrcSkipEmpty(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32) -> f32 {
    return vdbSrcSkipSpan(v, o, d, t0, t1, 0.0, 0.0).x;
}
// Conservative: the volume's density stats max (the box is ignored).
fn vdbSrcMaxIn(v: u32, uvwMin: vec3f, uvwMax: vec3f) -> f32 {
    return ${R}.lod.w;
}`);
  }
  return out.join("\n") + "\n";
}
