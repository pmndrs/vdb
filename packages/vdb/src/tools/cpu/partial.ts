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
import { leafAddress, vdbReadValueF32Cpu, type Vec3 } from "./march.js";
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
