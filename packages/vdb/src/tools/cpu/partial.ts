/**
 * K4.22a-c2: CPU twin of the core sparse source's partial-grid rule (`vdbSrcPartialLevel0`, `partial: true`), design
 * K4-22a.md §(c) step 3 "without the brick cache".
 *
 * A partial NanoVDB grid is complete down to its lower nodes; its leaves are in up to a byte offset `arrived` (a leaf
 * whose first byte is at an offset >= `arrived` is missing). A level-0 trilinear sample at the full grid's index
 * position `p` reads the full grid when each of its 8 taps (`floor(p) + {0, 1}³`) lies in a tile, the background or a
 * leaf below `arrived`; otherwise it reads the fallback (preview) grid's trilinear at the same world position. The
 * GPU takes that world position through the density grid's index-to-world affine and the fallback's world-to-index
 * affine (the pool's f32 records); this twin does the same in f32, in the WGSL's `dot` order (GPUs may fuse, so parity
 * allows a tolerance where the fallback is read).
 */
import { cellBoundTrilinear, getDim, hddaCellEnd, hddaInit, hddaStep, indexBBox, isActive, leafAddress, nodeAverage, nodeMax, vdbReadValueF32Cpu, type Vec3 } from "./march.js";
import { vdbBoxMipAtlasF32, type VDBBoxPyramid } from "../frame/sparse.js";
import { vdbBoxPyramidLayout } from "../frame/pyramid-layout.js";
import { sampleTrilinearF32 } from "./level-set.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../nanovdb/bytes.js";
import { VDBToolsError } from "../errors.js";

const f = Math.fround;

/** The world <-> index affines of a grid: 3x4 row-major (`out_r = m_r0 x + m_r1 y + m_r2 z + t_r`). */
export interface NvdbPartialAffines {
  readonly worldToIndex: ArrayLike<number>;
  readonly indexToWorld: ArrayLike<number>;
}

/** Options of {@link nvdbPartialSampleCpu}. */
export interface NvdbPartialSampleOptions {
  /**
   * `'sample'` (default): the no-cache rule (every tap's leaf). `'brick'` (K4.22a-c3): the value of a RESIDENT brick
   * (`brickCache: 'f32'`): the 8 taps from the brick of `floor(p)`'s 8³ block, filled from the full grid only when that
   * block's leaf and the 7 its apron reaches have arrived ({@link nvdbPartialBrickArrived}), else from the preview at
   * each tap's voxel centre; blended as the f32 brick sample does. A page that is not resident reads `'sample'`.
   */
  readonly mode?: "sample" | "brick";
  /** `'world'` (default): `p` is a world position. `'index'`: `p` is the full grid's index position (the GPU's input). */
  readonly space?: "world" | "index";
  /** The full grid's affines (default: its file map, as the pool records it without `setTransform`). */
  readonly fullAffines?: NvdbPartialAffines;
  /** The preview's affines (default: its file map). */
  readonly previewAffines?: NvdbPartialAffines;
}

/** What {@link nvdbPartialSampleDetailCpu} returns. */
export interface NvdbPartialSample {
  /** The density. */
  readonly value: number;
  /** True when a tap sat in a missing leaf, so `value` is the preview's. */
  readonly fallback: boolean;
  /** The full grid's index position sampled (f32). */
  readonly p: Vec3;
  /** The preview's index position (f32; computed whether or not it was read). */
  readonly q: Vec3;
}

function words(image: Uint8Array | Uint32Array, what: string): Uint32Array {
  if (image instanceof Uint32Array) return image;
  if (!(image instanceof Uint8Array)) throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialSampleCpu: ${what} must be a Uint8Array or Uint32Array.`);
  if (image.byteOffset % 4 === 0) return new Uint32Array(image.buffer, image.byteOffset, image.byteLength >>> 2);
  const copy = new Uint8Array(image.byteLength & ~3);
  copy.set(image.subarray(0, copy.byteLength));
  return new Uint32Array(copy.buffer);
}

/** The file map's affines rounded to f32, as the pool records them (`core/pool/affine.ts` `fileAffines`). */
export function nvdbFileAffinesF32(image: Uint32Array): { worldToIndex: Float32Array; indexToWorld: Float32Array } {
  const view = new DataView(image.buffer, image.byteOffset, image.byteLength);
  const d = (off: number, i: number) => view.getFloat64(GRID_OFF_MAP + off + i * 8, true);
  const mat = Array.from({ length: 9 }, (_, i) => d(MAP_OFF_MATD, i));
  const inv = Array.from({ length: 9 }, (_, i) => d(MAP_OFF_INVMATD, i));
  const vec = Array.from({ length: 3 }, (_, i) => d(MAP_OFF_VECD, i));
  const i2w = new Float32Array(12);
  const w2i = new Float32Array(12);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      i2w[r * 4 + c] = mat[r * 3 + c]!;
      w2i[r * 4 + c] = inv[r * 3 + c]!;
    }
    i2w[r * 4 + 3] = vec[r]!;
    w2i[r * 4 + 3] = 0 - (inv[r * 3]! * vec[0]! + inv[r * 3 + 1]! * vec[1]! + inv[r * 3 + 2]! * vec[2]!);
  }
  return { worldToIndex: w2i, indexToWorld: i2w };
}

/** `vdb_affine`: `dot(row, vec4(p, 1))` per row in f32 (x, y, z, w order). */
function affineF32(m: ArrayLike<number>, p: readonly number[]): Vec3 {
  const out: Vec3 = [0, 0, 0];
  for (let r = 0; r < 3; r++) {
    const a = f(f(m[r * 4]!) * f(p[0]!));
    const b = f(f(m[r * 4 + 1]!) * f(p[1]!));
    const c = f(f(m[r * 4 + 2]!) * f(p[2]!));
    out[r] = f(f(f(a + b) + c) + f(m[r * 4 + 3]!));
  }
  return out;
}

/** True when every tap of the trilinear cell at `p` is in a tile, the background or a leaf below `arrived`. */
export function nvdbPartialTapsArrived(full: Uint32Array, arrived: number, p: readonly number[]): boolean {
  const b: Vec3 = [Math.floor(p[0]!), Math.floor(p[1]!), Math.floor(p[2]!)];
  for (let k = 0; k < 8; k++) {
    const l = leafAddress(full, [b[0] + (k & 1), b[1] + ((k >> 1) & 1), b[2] + ((k >> 2) & 1)]);
    if (l !== 0 && l >= arrived) return false;
  }
  return true;
}

/**
 * K4.22a-c3: the brick cache's fill rule. True when the leaf of the 8³ block at `origin` (a multiple of 8) and the 7
 * leaves its +x/+y/+z apron reaches (`origin + 8 {0, 1}³`) are in a tile, the background or below `arrived`: the
 * brick is then filled from the full grid, else wholly from the preview.
 */
export function nvdbPartialBrickArrived(full: Uint32Array, arrived: number, origin: readonly number[]): boolean {
  for (let k = 0; k < 8; k++) {
    const l = leafAddress(full, [origin[0]! + 8 * (k & 1), origin[1]! + 8 * ((k >> 1) & 1), origin[2]! + 8 * (k >> 2)]);
    if (l !== 0 && l >= arrived) return false;
  }
  return true;
}

/** One texel of a partial brick: the full grid's value, or the preview's f32 trilinear at the voxel centre's world position. */
function partialBrickTexel(fw: Uint32Array, pw: Uint32Array, fa: NvdbPartialAffines, pa: NvdbPartialAffines, full: boolean, ijk: Vec3): number {
  if (full) return vdbReadValueF32Cpu(fw, ijk);
  return sampleTrilinearF32(pw, affineF32(pa.worldToIndex, affineF32(fa.indexToWorld, ijk)));
}

/**
 * K4.22a-c3: twin of the brick cache's partial fill kernel (`vdbBrickFillWgsl(mode, types, true)`): the 9³ values of
 * the brick at voxel `origin` (x fastest; `origin` a multiple of 8), from the full grid when
 * {@link nvdbPartialBrickArrived}, else the preview's trilinear at each voxel centre's world position.
 */
export function nvdbPartialBrickFillCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  origin: readonly [number, number, number],
  opts: Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> = {},
): { values: Float32Array; fallback: boolean } {
  const fw = words(full, "full");
  const pw = words(preview, "preview");
  const fa = opts.fullAffines ?? nvdbFileAffinesF32(fw);
  const pa = opts.previewAffines ?? nvdbFileAffinesF32(pw);
  const ok = nvdbPartialBrickArrived(fw, arrived, origin);
  const values = new Float32Array(729);
  let i = 0;
  for (let z = 0; z < 9; z++)
    for (let y = 0; y < 9; y++) for (let x = 0; x < 9; x++) values[i++] = partialBrickTexel(fw, pw, fa, pa, ok, [origin[0] + x, origin[1] + y, origin[2] + z]);
  return { values, fallback: !ok };
}

/** {@link nvdbPartialSampleCpu} with the positions and which grid was read. */
export function nvdbPartialSampleDetailCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  pWorld: readonly [number, number, number],
  opts: NvdbPartialSampleOptions = {},
): NvdbPartialSample {
  const mode = opts.mode ?? "sample";
  if (mode !== "sample" && mode !== "brick") throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialSampleCpu: mode must be 'sample' or 'brick', got '${String(mode)}'.`);
  if (!Number.isInteger(arrived) || arrived < 0) throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialSampleCpu: arrived must be a non-negative integer byte offset, got ${arrived}.`);
  const fw = words(full, "full");
  const pw = words(preview, "preview");
  const fa = opts.fullAffines ?? nvdbFileAffinesF32(fw);
  const pa = opts.previewAffines ?? nvdbFileAffinesF32(pw);
  const space = opts.space ?? "world";
  const p: Vec3 = space === "index" ? [f(pWorld[0]), f(pWorld[1]), f(pWorld[2])] : affineF32(fa.worldToIndex, pWorld);
  const q = affineF32(pa.worldToIndex, affineF32(fa.indexToWorld, p));
  if (mode === "brick") {
    // K4.22a-c3: the 8 taps from the brick of the base voxel's block, filled by the brick rule.
    const b: Vec3 = [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];
    const origin: Vec3 = [b[0] & ~7, b[1] & ~7, b[2] & ~7];
    const full = nvdbPartialBrickArrived(fw, arrived, origin);
    const taps: number[] = [];
    for (let k = 0; k < 8; k++) taps.push(partialBrickTexel(fw, pw, fa, pa, full, [b[0] + (k & 1), b[1] + ((k >> 1) & 1), b[2] + (k >> 2)]));
    const u = [f(p[0] - b[0]), f(p[1] - b[1]), f(p[2] - b[2])];
    // WGSL mix(a, b, t) as SwiftShader evaluates it: a + (b - a) t in f32; x, then y, then z (the f32 brick sample).
    const mix = (a: number, c: number, t: number) => f(a + f(f(c - a) * t));
    const x00 = mix(taps[0]!, taps[1]!, u[0]!);
    const x10 = mix(taps[2]!, taps[3]!, u[0]!);
    const x01 = mix(taps[4]!, taps[5]!, u[0]!);
    const x11 = mix(taps[6]!, taps[7]!, u[0]!);
    return { value: mix(mix(x00, x10, u[1]!), mix(x01, x11, u[1]!), u[2]!), fallback: !full, p, q };
  }
  if (nvdbPartialTapsArrived(fw, arrived, p)) return { value: sampleTrilinearF32(fw, p), fallback: false, p, q };
  return { value: sampleTrilinearF32(pw, q), fallback: true, p, q };
}

/**
 * The density a partial grid shows at `pWorld` (twin of the core sparse source's `vdbSrcPartialLevel0`, mode
 * `'sample'`): the full grid's f32 trilinear when every tap's leaf has arrived (byte offset < `arrived`; tiles and the
 * background count as arrived), else the preview's f32 trilinear at the same world position.
 *
 * @param full The full grid's image (stand-in leaves past `arrived` are never read).
 * @param arrived Byte offset within `full` up to which leaves are in.
 * @param preview The fallback grid's image (a coarse-first preview of the same volume).
 * @param pWorld The position: world space, or with `space: 'index'` the full grid's index space.
 */
export function nvdbPartialSampleCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  pWorld: readonly [number, number, number],
  opts: NvdbPartialSampleOptions = {},
): number {
  return nvdbPartialSampleDetailCpu(full, arrived, preview, pWorld, opts).value;
}

// ---------------------------------------------------------------------------------------------------------------
// K4.22a-c7: the LODs of a partial grid (the coarse pyramid's base kernel and the HDDA skip)

/** Options of {@link nvdbPartialBoxPyramidCpu}. */
export interface NvdbPartialBoxPyramidOptions extends Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> {
  /** Inclusive voxel index box (default: the full grid's index bbox). */
  readonly indexBox?: { min: Vec3; max: Vec3 };
  /** Texels on the longest side of the base at most (default 128). */
  readonly pyramidMax?: number;
  /** Base level override. */
  readonly level?: number;
}

/**
 * K4.22a-c7: the value and activity a partial grid's coarse pyramid reads at voxel `ijk` (twin of the partial base
 * kernel's `pyrVoxel`): the full grid's voxel when `ijk` lies in a tile, the background or a leaf below `arrived`;
 * else the preview's f32 trilinear at the voxel centre's world position, active when it is not 0. `preview` null (no
 * fallback): the full grid everywhere.
 */
export function nvdbPartialVoxelCpu(
  full: Uint32Array,
  arrived: number,
  preview: Uint32Array | null,
  ijk: Vec3,
  fa: NvdbPartialAffines,
  pa: NvdbPartialAffines | null,
): { value: number; active: boolean; fallback: boolean } {
  if (preview && pa) {
    const l = leafAddress(full, ijk);
    if (l !== 0 && l >= arrived) {
      const value = sampleTrilinearF32(preview, affineF32(pa.worldToIndex, affineF32(fa.indexToWorld, ijk)));
      return { value, active: value !== 0, fallback: true };
    }
  }
  return { value: vdbReadValueF32Cpu(full, ijk), active: isActive(full, ijk), fallback: false };
}

/**
 * K4.22a-c7: twin of the coarse pyramid a partial sparse source builds while a volume has a fallback
 * (`vdbCreateBoxPyramid` with the internal `partial` option: `csPyrBase` reads `pyrVoxel`): the base kernel's
 * area-weighted box filter (exact integer overlaps, x then y then z, f32 in the kernel's order) over
 * {@link nvdbPartialVoxelCpu}, the empty-tile shortcut and the 8³-texel block mask, then his 2x2x2 mips
 * (`vdbBoxMipAtlasF32`). With `preview` null it is the plain kernel's twin (`vdbBoxPyramid` within f32 rounding).
 */
export function nvdbPartialBoxPyramidCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array | null,
  opts: NvdbPartialBoxPyramidOptions = {},
): VDBBoxPyramid {
  const fw = words(full, "full");
  const pw = preview ? words(preview, "preview") : null;
  const fa = opts.fullAffines ?? nvdbFileAffinesF32(fw);
  const pa = pw ? (opts.previewAffines ?? nvdbFileAffinesF32(pw)) : null;
  const box = opts.indexBox ?? indexBBox(fw);
  const T: Vec3 = [box.max[0] - box.min[0] + 1, box.max[1] - box.min[1] + 1, box.max[2] - box.min[2] + 1];
  if (T.some((t) => !(t > 0))) throw new VDBToolsError("VDB_BAD_OPTION", "nvdbPartialBoxPyramidCpu: empty index box");
  const layout = vdbBoxPyramidLayout(T, { ...(opts.pyramidMax !== undefined ? { pyramidMax: opts.pyramidMax } : {}), ...(opts.level !== undefined ? { level: opts.level } : {}) });
  const D: Vec3 = [layout.dimensions[0], layout.dimensions[1], layout.dimensions[2]];
  const data = new Float32Array(D[0] * D[1] * D[2]);
  const blocks: Vec3 = [Math.ceil(D[0] / 8), Math.ceil(D[1] / 8), Math.ceil(D[2] / 8)];
  const flags = new Uint8Array(blocks[0] * blocks[1] * blocks[2]);
  const block = (x: number, y: number, z: number) => (x >> 3) + ((y >> 3) + (z >> 3) * blocks[1]) * blocks[0];
  for (let jz = 0; jz < D[2]; jz++) {
    for (let jy = 0; jy < D[1]; jy++) {
      for (let jx = 0; jx < D[0]; jx++) {
        const j = [jx, jy, jz];
        const b0 = j.map((v, a) => v * T[a]!);
        const b1 = b0.map((v, a) => v + T[a]!);
        const r0 = b0.map((v, a) => Math.floor(v / D[a]!));
        const r1 = b1.map((v, a) => Math.floor((v + D[a]! - 1) / D[a]!) - 1);
        let empty = true;
        const c0 = r0.map((v, a) => (box.min[a]! + v) >> 3);
        const c1 = r1.map((v, a) => (box.min[a]! + v) >> 3);
        for (let cz = c0[2]!; cz <= c1[2]! && empty; cz++) {
          for (let cy = c0[1]!; cy <= c1[1]! && empty; cy++) {
            for (let cx = c0[0]!; cx <= c1[0]! && empty; cx++) {
              const c: Vec3 = [cx * 8, cy * 8, cz * 8];
              empty = getDim(fw, c) > 1 && vdbReadValueF32Cpu(fw, c) === 0 && !isActive(fw, c);
            }
          }
        }
        if (empty) continue; // 0, no active tap
        let touched = false;
        let sz = 0;
        const w = (a: number, r: number) => f(f(Math.min(b1[a]!, (r + 1) * D[a]!) - Math.max(b0[a]!, r * D[a]!)) / f(T[a]!));
        for (let z = r0[2]!; z <= r1[2]!; z++) {
          const wz = w(2, z);
          let sy = 0;
          for (let y = r0[1]!; y <= r1[1]!; y++) {
            const wy = w(1, y);
            let sx = 0;
            for (let x = r0[0]!; x <= r1[0]!; x++) {
              const v = nvdbPartialVoxelCpu(fw, arrived, pw, [box.min[0] + x, box.min[1] + y, box.min[2] + z], fa, pa);
              sx = f(sx + f(w(0, x) * v.value));
              touched ||= v.active;
            }
            sy = f(sy + f(wy * sx));
          }
          sz = f(sz + f(wz * sy));
        }
        data[jx + (jy + jz * D[1]) * D[0]] = sz;
        if (touched) flags[block(jx, jy, jz)] = 1;
      }
    }
  }
  for (let jz = 0; jz < D[2]; jz++) {
    for (let jy = 0; jy < D[1]; jy++) for (let jx = 0; jx < D[0]; jx++) if (!flags[block(jx, jy, jz)]) data[jx + (jy + jz * D[1]) * D[0]] = 0;
  }
  const atlas = vdbBoxMipAtlasF32(data, D);
  return { level: layout.level, dimensions: D, data, atlas, lodLevels: layout.level + (atlas?.levels ?? 0) };
}

/**
 * K4.22a-c7: twin of a partial source's `vdbSrcNodeAverage(v, g, p, dim)` (`lod: 'node-average'`): tools
 * `vdbFrameNodeAverageSample` (trilinear over the aligned `dim`-cells' averages, f32 in WGSL order), except that a
 * leaf-level tap (`dim` 8) on a leaf at or past `arrived` reads the preview's f32 trilinear at the leaf's centre (origin
 * + 3.5) through the world round trip. `preview` null: no fallback. `p` is the full grid's index position.
 */
export function nvdbPartialNodeAverageCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array | null,
  p: readonly number[],
  dim: number,
  opts: Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> = {},
): number {
  const fw = words(full, "full");
  const pw = preview ? words(preview, "preview") : null;
  const fa = opts.fullAffines ?? nvdbFileAffinesF32(fw);
  const pa = pw ? (opts.previewAffines ?? nvdbFileAffinesF32(pw)) : null;
  const fd = f(dim);
  const half = f(f(0.5 * fd) - 0.5);
  const q = [0, 1, 2].map((a) => f(f(f(p[a]!) - half) / fd));
  const base = q.map(Math.floor);
  const w = q.map((v, a) => f(v - base[a]!));
  const v: number[] = [];
  for (let k = 0; k < 8; k++) {
    const cell: Vec3 = [(base[0]! + (k & 1)) * dim, (base[1]! + ((k >> 1) & 1)) * dim, (base[2]! + ((k >> 2) & 1)) * dim];
    let n = nodeAverage(fw, cell, dim);
    if (dim === 8 && pw && pa) {
      const l = leafAddress(fw, cell);
      if (l !== 0 && l >= arrived) n = sampleTrilinearF32(pw, affineF32(pa.worldToIndex, affineF32(fa.indexToWorld, [f(cell[0] + 3.5), f(cell[1] + 3.5), f(cell[2] + 3.5)])));
    }
    v.push(n);
  }
  const mix = (a: number, b: number, t: number) => f(a + f(t * f(b - a)));
  const x00 = mix(v[0]!, v[1]!, w[0]!);
  const x10 = mix(v[2]!, v[3]!, w[0]!);
  const x01 = mix(v[4]!, v[5]!, w[0]!);
  const x11 = mix(v[6]!, v[7]!, w[0]!);
  return mix(mix(x00, x10, w[1]!), mix(x01, x11, w[1]!), w[2]!);
}

/**
 * K4.22a-c7: twin of a partial source's `vdbSrcNodeLod(v, g, p, lod)` (`'node-average'` density at `lod`, clamped by the
 * caller): level 0 through the partial rule below 3, leaf averages at 3, lower-node averages from 7, blended between
 * (WGSL `mix` as `a + (b - a) t`). `preview` null: no fallback.
 */
export function nvdbPartialNodeLodCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array | null,
  p: readonly number[],
  lod: number,
  opts: Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> = {},
): number {
  const fw = words(full, "full");
  const avg = (dim: number) => nvdbPartialNodeAverageCpu(fw, arrived, preview, p, dim, opts);
  const l = f(lod);
  const fine = l < 3;
  const level0 = () => (preview ? nvdbPartialSampleCpu(fw, arrived, preview, [p[0]!, p[1]!, p[2]!], { ...opts, space: "index" }) : sampleTrilinearF32(fw, p));
  const a = fine ? level0() : avg(8);
  if (l <= 0) return a;
  if (l >= 7) return avg(128);
  const b = avg(fine ? 8 : 128);
  const t = fine ? f(l / 3) : f(f(l - 3) / 4);
  return f(a + f(f(b - a) * t));
}

/**
 * K4.22a-c7: true when a level-0 trilinear sample whose base voxel lies in the 8³ cell at `voxel` (`dilate` false:
 * the cell and its +x/+y/+z neighbours, `cellBoundTrilinear`'s 2x2x2 block) or a coarse tap within 8 voxels of it
 * (`dilate`: the 3x3x3 block) may read a missing leaf, whose node statistics do not bound what is read there (the
 * preview stands in). The partial HDDA skip never skips such a cell.
 */
export function nvdbPartialCellMissing(full: Uint32Array, arrived: number, voxel: readonly number[], dilate: boolean): boolean {
  const n = dilate ? 27 : 8;
  for (let k = 0; k < n; k++) {
    const c: Vec3 = dilate
      ? [voxel[0]! + ((k % 3) - 1) * 8, voxel[1]! + ((Math.floor(k / 3) % 3) - 1) * 8, voxel[2]! + (Math.floor(k / 9) - 1) * 8]
      : [voxel[0]! + (k & 1) * 8, voxel[1]! + ((k >> 1) & 1) * 8, voxel[2]! + ((k >> 2) & 1) * 8];
    const l = leafAddress(full, c);
    if (l !== 0 && l >= arrived) return true;
  }
  return false;
}

/**
 * K4.22a-c7: twin of the partial source's HDDA empty-space query (`vdbSrcSkipCells` with a fallback): tools
 * `vdbFrameSkipEmpty`, except that a cell {@link nvdbPartialCellMissing} reports has no bound (never skipped).
 */
export function nvdbPartialSkipEmptyCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  o: Vec3,
  d: Vec3,
  t0: number,
  t1: number,
  cutoff: number,
  dilate: boolean,
  maxCells = 64,
): [number, number] {
  const fw = words(full, "full");
  const h = hddaInit(o, t0, d, t1, 8);
  const back = f(1e-3 / Math.max(Math.hypot(d[0], d[1], d[2]), 1e-6));
  let ts = t0;
  for (let n = 0; n < maxCells; n++) {
    const te = hddaCellEnd(h);
    let b: number;
    if (nvdbPartialCellMissing(fw, arrived, h.voxel, dilate)) b = Infinity;
    else if (!dilate) b = cellBoundTrilinear(fw, h.voxel, 8);
    else {
      b = -Infinity;
      for (let k = 0; k < 27; k++) {
        const c: Vec3 = [h.voxel[0] + ((k % 3) - 1) * 8, h.voxel[1] + ((Math.floor(k / 3) % 3) - 1) * 8, h.voxel[2] + (Math.floor(k / 9) - 1) * 8];
        b = Math.max(b, nodeMax(fw, c, 8));
      }
    }
    if (b > cutoff) return [Math.max(t0, f(ts - back)), te];
    ts = te;
    if (!hddaStep(h)) return [t1, t1];
  }
  return [Math.max(t0, f(ts - back)), Math.max(t0, f(ts - back))];
}

// ---------------------------------------------------------------------------------------------------------------
// K4.22a-c8: the other reads of a partial grid (the stochastic pick, the mask / albedo / emission channels)

/** What {@link nvdbPartialStochasticCpu} returns. */
export interface NvdbPartialStochastic {
  /** The picked voxel's value, or the preview's trilinear where the cell has a missing tap. */
  readonly value: number;
  /** True when a tap of the cell sat in a missing leaf, so `value` is the preview's (whatever `xi`). */
  readonly fallback: boolean;
  /** The voxel the pick chose (read only when `fallback` is false). */
  readonly ijk: Vec3;
}

/**
 * K4.22a-c8: twin of the partial source's stochastic pick (`vdbSrcPartialVoxel0`, under `vdbSrcDensityStochastic`).
 * The cell at the full grid's index position `p` is tested as the level-0 rule tests it
 * ({@link nvdbPartialTapsArrived}): with every tap in, the voxel picked by `xi` (per axis the upper one when
 * `xi < frac`) of the full grid; else the preview's f32 trilinear at the same world position, which is the rule's value
 * ({@link nvdbPartialSampleCpu}), so the pick's mean over uniform `xi` is the rule's value in both cases.
 *
 * @param p The full grid's index position (rounded to f32, as the GPU's sample position).
 * @param xi Three uniform numbers in [0, 1).
 */
export function nvdbPartialStochasticCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  p: readonly [number, number, number],
  xi: readonly [number, number, number],
  opts: Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> = {},
): NvdbPartialStochastic {
  if (!Number.isInteger(arrived) || arrived < 0) throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialStochasticCpu: arrived must be a non-negative integer byte offset, got ${arrived}.`);
  const fw = words(full, "full");
  const pf: Vec3 = [f(p[0]), f(p[1]), f(p[2])];
  const b: Vec3 = [Math.floor(pf[0]), Math.floor(pf[1]), Math.floor(pf[2])];
  const ijk = [0, 1, 2].map((a) => b[a]! + (f(xi[a]!) < f(pf[a]! - b[a]!) ? 1 : 0)) as Vec3;
  if (nvdbPartialTapsArrived(fw, arrived, pf)) return { value: vdbReadValueF32Cpu(fw, ijk), fallback: false, ijk };
  const s = nvdbPartialSampleDetailCpu(fw, arrived, preview, pf, { ...opts, space: "index" });
  return { value: s.value, fallback: true, ijk };
}

/**
 * K4.22a-c8: twin of a partial source's mask / albedo / emission level-0 read (`vdbSrcChannelLevel0`). A volume's
 * fallback describes its density grid: a channel on that same grid (`channel` null) reads through the level-0 rule
 * ({@link nvdbPartialSampleDetailCpu}); a channel on another grid reads that grid's f32 trilinear whole.
 *
 * @param full The density grid's image (the partial grid).
 * @param channel The channel grid's image, or null when the channel's pool id is the density grid's.
 * @param p The channel grid's index position.
 */
export function nvdbPartialChannelCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  channel: Uint8Array | Uint32Array | null,
  p: readonly [number, number, number],
  opts: Pick<NvdbPartialSampleOptions, "fullAffines" | "previewAffines"> = {},
): { value: number; fallback: boolean } {
  const pf: Vec3 = [f(p[0]), f(p[1]), f(p[2])];
  if (channel !== null) return { value: sampleTrilinearF32(words(channel, "channel"), pf), fallback: false };
  const s = nvdbPartialSampleDetailCpu(full, arrived, preview, pf, { ...opts, space: "index" });
  return { value: s.value, fallback: s.fallback };
}
