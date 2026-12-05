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
import { leafAddress, type Vec3 } from "./march.js";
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
   * `'sample'` (default): the no-cache rule (every tap's leaf). `'brick'` (the brick cache's fill rule) is K4.22a-c's
   * other half and not built here.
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

/** {@link nvdbPartialSampleCpu} with the positions and which grid was read. */
export function nvdbPartialSampleDetailCpu(
  full: Uint8Array | Uint32Array,
  arrived: number,
  preview: Uint8Array | Uint32Array,
  pWorld: readonly [number, number, number],
  opts: NvdbPartialSampleOptions = {},
): NvdbPartialSample {
  const mode = opts.mode ?? "sample";
  if (mode !== "sample") throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialSampleCpu: mode '${String(mode)}' is not built (K4.22a-c: the brick cache's rule).`);
  if (!Number.isInteger(arrived) || arrived < 0) throw new VDBToolsError("VDB_BAD_OPTION", `nvdbPartialSampleCpu: arrived must be a non-negative integer byte offset, got ${arrived}.`);
  const fw = words(full, "full");
  const pw = words(preview, "preview");
  const fa = opts.fullAffines ?? nvdbFileAffinesF32(fw);
  const pa = opts.previewAffines ?? nvdbFileAffinesF32(pw);
  const space = opts.space ?? "world";
  const p: Vec3 = space === "index" ? [f(pWorld[0]), f(pWorld[1]), f(pWorld[2])] : affineF32(fa.worldToIndex, pWorld);
  const q = affineF32(pa.worldToIndex, affineF32(fa.indexToWorld, p));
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
