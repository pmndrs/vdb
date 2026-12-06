/**
 * K3.2f: the CPU side and the CPU twins of the core sparse source's brick cache (`core/source/brick-cache.ts`,
 * design: docs/archive/handoffs/K3-2d.md "Design note: a brick cache", built in K3-2f.md).
 *
 * The cache serves level-0 density samples of a sparse source from a dense atlas instead of the tree:
 *
 * - **Pages.** One page per 8³ block of a volume's density index box, the blocks aligned to the grid's leaves
 *   (block `c` holds voxels `8c … 8c + 7`). A trilinear sample with base voxel `b = floor(p)` reads `b … b + 1`, all
 *   inside the 9³ voxels `8c … 8c + 8` of the block `c = b >> 3` holding `b`.
 * - **Bricks.** A resident page names a brick of the atlas: those 9³ voxels (the block plus a +x/+y/+z apron), decoded
 *   from the tree. Every sample whose base voxel lies in the block reads its 8 taps from that one brick.
 * - **Residency.** The sampler marks the pages it reads (a bit per page); the source reads the marks back, and
 *   {@link VDBBrickResidency} gives each marked page that is not resident a brick (evicting the least recently marked
 *   ones when the atlas is full). A page that is not resident is a miss: the sampler reads the tree (exact).
 *
 * Twins: {@link vdbBrickFillCpu} (the fill kernel), {@link vdbBrickSampleCpu} (the f32 brick sample, eight taps, and
 * the r16f one, a hardware-filtered fetch over f16 texels with exact weights), {@link vdbBrickPageCpu} (the page
 * lookup) and {@link vdbBrickHalfBound} (how far an r16f sample may sit from the tree's).
 *
 * Engine-free and core-free (D20).
 */

import { vdbReadValueF32Cpu } from "../cpu/march.js";
import { vdbFloatToHalf, vdbHalfToFloat } from "../nanovdb/half.js";

type Vec3 = [number, number, number];

/** Voxels per page side (one leaf). */
export const VDB_BRICK_BLOCK = 8;
/** Texels per brick side: the block plus the +x/+y/+z apron. */
export const VDB_BRICK_SIDE = 9;
/** Texels per brick. */
export const VDB_BRICK_TEXELS = VDB_BRICK_SIDE ** 3;
/** A page-table header base that marks a volume without pages (it always reads the tree). */
export const VDB_BRICK_NO_PAGES = 0xffffffff;

/** The pages of one volume: the 8³ blocks its density index box touches. */
export interface VDBBrickPageLayout {
  /** First block (`indexBox.min >> 3`, floor division). */
  readonly blockMin: Vec3;
  /** Blocks per axis. */
  readonly dims: Vec3;
  /** Pages (`dims` product). */
  readonly count: number;
}

/** The pages of a density index box (inclusive voxel box). */
export function vdbBrickPageLayout(box: { readonly min: readonly number[]; readonly max: readonly number[] }): VDBBrickPageLayout {
  const blockMin = [0, 1, 2].map((a) => box.min[a]! >> 3) as Vec3;
  const dims = [0, 1, 2].map((a) => (box.max[a]! >> 3) - blockMin[a]! + 1) as Vec3;
  if (dims.some((d) => !(d > 0))) throw new RangeError(`vdbBrickPageLayout: empty box ${JSON.stringify(box)}`);
  return { blockMin, dims, count: dims[0] * dims[1] * dims[2] };
}

/**
 * Twin of the sampler's page lookup: the page (local to the volume, `x + (y + z·dy)·dx`) holding the base voxel of
 * the index-space sample position `p`, or -1 when the base lies outside the layout (the sampler then reads the tree).
 */
export function vdbBrickPageCpu(layout: VDBBrickPageLayout, p: readonly number[]): number {
  const c = [0, 1, 2].map((a) => (Math.floor(p[a]!) >> 3) - layout.blockMin[a]!);
  if (c.some((v, a) => v < 0 || v >= layout.dims[a]!)) return -1;
  return c[0]! + (c[1]! + c[2]! * layout.dims[1]) * layout.dims[0];
}

/**
 * K3.2f-e: the frame kernels that read a sparse source's level-0 density, in mark-section order: the gather (the view
 * slices; in 'volume' lighting also the shadow marches), the 'frame' lighting grid density pass, the emission
 * direction pass. A source's WGSL made for no kernel (probes, the reference renderer) counts as the gather.
 */
export const VDB_BRICK_KERNELS = ["gather", "grid", "emission"] as const;
/** One of {@link VDB_BRICK_KERNELS}. */
export type VDBBrickKernel = (typeof VDB_BRICK_KERNELS)[number];

/**
 * K3.2f-e: which kernels use the cache. `'all'` (default, K3.2f): every kernel reads through it and marks its pages.
 * `'gather-marks'`: every kernel reads through it (hits read the brick, misses the tree), only the gather marks, so
 * only the gather's pages take bricks. `'gather-only'`: only the gather reads and marks; the others read the tree.
 */
export type VDBBrickKernels = "all" | "gather-marks" | "gather-only";

/** How one kernel's WGSL uses the cache (see {@link vdbBrickKernelUse}). */
export interface VDBBrickKernelUse {
  /** Read resident bricks (else every sample reads the tree). */
  readonly read: boolean;
  /** Set the page's mark bit. */
  readonly mark: boolean;
  /** The marks section it sets (with `sections` > 1, one per kernel). */
  readonly section: number;
  /** Sections of the marks buffer: 1, or one per kernel with the internal `brickMarkStats`. */
  readonly sections: number;
}

/**
 * K3.2f-e: a kernel's use of the cache under `kernels`. With `stats` (the internal `brickMarkStats`) every kernel marks
 * its own section of the marks buffer, so the source can count which kernel read which page; the residency still
 * follows `kernels` (the gather's section only, unless `'all'`), so the images are the ones without `stats`.
 */
export function vdbBrickKernelUse(kernels: VDBBrickKernels, kernel: VDBBrickKernel, stats = false): VDBBrickKernelUse {
  const k = VDB_BRICK_KERNELS.indexOf(kernel);
  if (k < 0) throw new RangeError(`vdbBrickKernelUse: unknown kernel ${JSON.stringify(kernel)}`);
  if (kernels !== "all" && kernels !== "gather-marks" && kernels !== "gather-only") throw new RangeError(`vdbBrickKernelUse: unknown kernels ${JSON.stringify(kernels)}`);
  return {
    read: kernels !== "gather-only" || kernel === "gather",
    mark: stats || kernels === "all" || kernel === "gather",
    section: stats ? k : 0,
    sections: stats ? VDB_BRICK_KERNELS.length : 1,
  };
}

/** Twin of the sampler's mark address: the word of `page` in `section` of a marks buffer of `sectionWords` per section. */
export function vdbBrickMarkWordCpu(page: number, section: number, sectionWords: number): number {
  return section * sectionWords + (page >> 5);
}

/**
 * K3.2f-e: the pages each section of a marks readback holds (ascending), pages ≥ `pages` dropped. `bits` holds
 * `sections` equal sections (the buffer the WGSL splits by `arrayLength / sections`).
 */
export function vdbBrickMarkSections(bits: Uint32Array, sections: number, pages: number): number[][] {
  if (!Number.isInteger(sections) || sections < 1 || bits.length % sections !== 0) throw new RangeError(`vdbBrickMarkSections: ${bits.length} words do not split into ${sections} sections`);
  const words = bits.length / sections;
  const out: number[][] = [];
  for (let s = 0; s < sections; s++) {
    const list: number[] = [];
    for (let w = 0; w < words; w++) {
      let word = bits[s * words + w]!;
      while (word !== 0) {
        const bit = 31 - Math.clz32(word & -word);
        word &= word - 1;
        const page = w * 32 + bit;
        if (page < pages) list.push(page);
      }
    }
    out.push(list);
  }
  return out;
}

/**
 * K3.2f-e: the pages that take bricks from one observation: the union of the sections (ascending) under `'all'`, else
 * the gather's section (section 0; with one section it holds whatever marked).
 */
export function vdbBrickPolicyPages(kernels: VDBBrickKernels, sections: readonly (readonly number[])[]): number[] {
  if (kernels !== "all" || sections.length === 1) return [...(sections[0] ?? [])];
  const all = new Set<number>();
  for (const s of sections) for (const p of s) all.add(p);
  return [...all].sort((a, b) => a - b);
}

/**
 * K3.2f-e1: per-volume admission. A volume whose marked pages do not fit what the atlas can give it stops marking and
 * reads the tree (its page-table header reads "no pages"), so it costs what the cache off costs; volumes that fit keep
 * the cache. Exact either way: a miss reads the tree, which is what a brick holds.
 */
export const VDB_BRICK_ADMIT_RETRY = 16;
/** K3.2f-e1: the longest wait (updates) before a denied volume probes again (the wait doubles per denial). */
export const VDB_BRICK_ADMIT_RETRY_MAX = 256;
/** K3.2f-e1: a probing volume is admitted only if it fits in this share of what is left (hysteresis). */
export const VDB_BRICK_ADMIT_HYSTERESIS = 7 / 8;

/** K3.2f-e1: one volume as the admission sees it (a judged observation: its whole window marked under an open header). */
export interface VDBBrickAdmissionVolume {
  /** Volume slot. */
  readonly v: number;
  /** Pages of the volume the policy would give bricks in the observation (`vdbBrickPolicyPages`). */
  readonly pages: number;
  /** The volume was denied before and is probing again (admitted only within the hysteresis share). */
  readonly probing: boolean;
}

/**
 * K3.2f-e1: which volumes keep the cache. Smallest working set first (ties by slot), a volume is admitted when the
 * admitted pages before it plus its own fit `capacity` (a probing volume: `capacity · hysteresis`); the others are
 * denied. Smallest first keeps the most volumes cached and makes the answer independent of the order volumes came in.
 */
export function vdbBrickAdmit(volumes: readonly VDBBrickAdmissionVolume[], capacity: number, hysteresis = VDB_BRICK_ADMIT_HYSTERESIS): Set<number> {
  const admitted = new Set<number>();
  let used = 0;
  for (const x of [...volumes].sort((a, b) => a.pages - b.pages || a.v - b.v)) {
    const limit = x.probing ? Math.floor(capacity * hysteresis) : capacity;
    if (used + x.pages <= limit) {
      admitted.add(x.v);
      used += x.pages;
    }
  }
  return admitted;
}

/** K3.2f-e1: the wait after a denial (`backoff` is the previous wait, 0 for the first): doubles up to the max. */
export function vdbBrickAdmitBackoff(backoff: number): number {
  return backoff <= 0 ? VDB_BRICK_ADMIT_RETRY : Math.min(2 * backoff, VDB_BRICK_ADMIT_RETRY_MAX);
}

/** The first voxel of a page's brick (`8 · block`). */
export function vdbBrickOrigin(layout: VDBBrickPageLayout, page: number): Vec3 {
  const [dx, dy] = layout.dims;
  const c = [page % dx, Math.floor(page / dx) % dy, Math.floor(page / (dx * dy))];
  return [0, 1, 2].map((a) => (layout.blockMin[a]! + c[a]!) * VDB_BRICK_BLOCK) as Vec3;
}

/**
 * Twin of the fill kernel: the 9³ tree values of the brick at voxel `origin` (x fastest), read as the sampler's
 * taps read them (`vdbReadValueF32Cpu`; on Fp grids the GPU decode may differ by 1 f32 ulp, as for every reader).
 */
export function vdbBrickFillCpu(image: Uint32Array, origin: readonly number[]): Float32Array {
  const out = new Float32Array(VDB_BRICK_TEXELS);
  let i = 0;
  for (let z = 0; z < VDB_BRICK_SIDE; z++)
    for (let y = 0; y < VDB_BRICK_SIDE; y++)
      for (let x = 0; x < VDB_BRICK_SIDE; x++) out[i++] = vdbReadValueF32Cpu(image, [origin[0]! + x, origin[1]! + y, origin[2]! + z]);
  return out;
}

/**
 * K3.2f-d: the page-word flag of a constant page. A page word is 0 (not resident), `slot + 1` (< 2³¹: a brick), or
 * `VDB_BRICK_CONSTANT_FLAG | (bits >>> 1)`: every texel of the page's 9³ brick holds the f32 `bits`, and the sampler
 * returns `bitcast<f32>(word << 1)` without an atlas slot.
 */
export const VDB_BRICK_CONSTANT_FLAG = 0x80000000;

/**
 * K3.2f-d, twin of the constant fill kernel: the page word of a brick whose 729 texels share one f32 bit pattern, or
 * 0 when it keeps a brick. Only values the word holds exactly and that a trilinear blend returns unchanged qualify:
 * the low mantissa bit must be 0 (the word drops it), and -0, infinities and NaNs keep their brick (the tree's lerp
 * `a + w (b - a)` gives +0 for -0 and NaN for an infinity).
 */
export function vdbBrickConstantWord(brick: Float32Array): number {
  const bits = new Uint32Array(brick.buffer, brick.byteOffset, brick.length);
  const c = bits[0]!;
  for (let i = 1; i < bits.length; i++) if (bits[i] !== c) return 0;
  return vdbBrickConstantWordOf(c);
}

/** K3.2f-d: the constant page word for the f32 bit pattern `bits` (0 when it does not qualify; see {@link vdbBrickConstantWord}). */
export function vdbBrickConstantWordOf(bits: number): number {
  const c = bits >>> 0;
  if ((c & 1) !== 0 || c === 0x80000000 || (c & 0x7f800000) === 0x7f800000) return 0;
  return (VDB_BRICK_CONSTANT_FLAG | (c >>> 1)) >>> 0;
}

/** K3.2f-d: the value of a constant page word (twin of the sampler's `bitcast<f32>(word << 1u)`). */
export function vdbBrickConstantValue(word: number): number {
  const u = new Uint32Array([(word << 1) >>> 0]);
  return new Float32Array(u.buffer)[0]!;
}

/** The r16f brick: each value rounded to binary16, nearest even (the fill kernel's pack; NanoVDB `FloatToHalf`). */
export function vdbBrickToHalf(values: Float32Array): Uint16Array {
  const out = new Uint16Array(values.length);
  for (let i = 0; i < values.length; i++) out[i] = vdbFloatToHalf(values[i]!);
  return out;
}

/** The values of an r16f brick. */
export function vdbBrickFromHalf(bits: Uint16Array): Float32Array {
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = vdbHalfToFloat(bits[i]!);
  return out;
}

/** The 8 taps of the base voxel `b` from a brick (c000, c100, c010, c110, c001, c101, c011, c111). */
export function vdbBrickTaps(brick: Float32Array, b: readonly number[]): number[] {
  const l = [b[0]! & 7, b[1]! & 7, b[2]! & 7];
  const taps: number[] = [];
  for (let k = 0; k < 8; k++) {
    const x = l[0]! + (k & 1);
    const y = l[1]! + ((k >> 1) & 1);
    const z = l[2]! + (k >> 2);
    taps.push(brick[x + (y + z * VDB_BRICK_SIDE) * VDB_BRICK_SIDE]!);
  }
  return taps;
}

/**
 * Twin of the brick sample at index-space position `p` from the brick of the block holding `floor(p)`: the trilinear
 * blend (the vendored lerp order: x, then y, then z) of its 8 taps, in f64. For an f32 brick it is the tree's
 * trilinear sample (`vdbSampleTrilinearCpu`) to f32 rounding; for an r16f brick (values from {@link vdbBrickFromHalf})
 * it is the hardware filter with exact weights.
 */
export function vdbBrickSampleCpu(brick: Float32Array, p: readonly number[]): number {
  const b = [Math.floor(p[0]!), Math.floor(p[1]!), Math.floor(p[2]!)];
  const u = [p[0]! - b[0]!, p[1]! - b[1]!, p[2]! - b[2]!];
  const t = vdbBrickTaps(brick, b);
  const lerp = (a: number, c: number, w: number) => a + w * (c - a);
  const x00 = lerp(t[0]!, t[1]!, u[0]!);
  const x10 = lerp(t[2]!, t[3]!, u[0]!);
  const x01 = lerp(t[4]!, t[5]!, u[0]!);
  const x11 = lerp(t[6]!, t[7]!, u[0]!);
  return lerp(lerp(x00, x10, u[1]!), lerp(x01, x11, u[1]!), u[2]!);
}

/**
 * The bound on |r16f brick sample − tree sample| at a sample whose 8 tree taps are `taps` (K3.2f, justified in
 * K3-2f.md):
 *
 * - values: each tap rounds to binary16 to nearest, an error ≤ half an ulp: ≤ 2⁻¹¹ |v| for normal halves, ≤ 2⁻²⁵ for
 *   subnormal ones; a convex blend of the taps keeps the largest (2⁻¹¹ max|v| + 2⁻²⁵);
 * - weights: `weightError` per axis (0 for exact weights; the hardware filter quantizes the fraction: 8 bits on Apple
 *   GPUs, ≤ 2⁻⁹ per axis), three nested lerps, each moving the result by ≤ weightError · (max − min of its inputs);
 * - f32 arithmetic of the blend: 2⁻²¹ max|v| (a few roundings of values ≤ max|v|).
 */
export function vdbBrickHalfBound(taps: readonly number[], weightError = 0): number {
  let lo = Infinity;
  let hi = -Infinity;
  let big = 0;
  for (const v of taps) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
    big = Math.max(big, Math.abs(v));
  }
  // Past the largest half (65504) a tap rounds to infinity: no bound.
  if (big > 65504) return Infinity;
  return 2 ** -11 * big + 2 ** -25 + 3 * weightError * (hi - lo) + 2 ** -21 * big;
}

/** What one {@link VDBBrickResidency.observe} did. */
export interface VDBBrickObservation {
  /** Pages given a brick: `[page, slot]` (the fill must write those bricks before the pages are sampled). */
  readonly allocated: readonly (readonly [number, number])[];
  /** Pages that lost their brick (their entry must read 0 again). */
  readonly evicted: readonly number[];
  /** Marked pages that were not resident (each read the tree since the previous observation). */
  readonly misses: number;
  /** Misses left without a brick (the fill budget, or every brick marked in this observation). */
  readonly overflow: number;
}

/**
 * The brick allocator of the cache: which page holds which atlas slot, least recently marked first out. Pure (no
 * GPU); the core source applies its answers to the page table and records the fills.
 *
 * `observe(marked, now, budget)` takes the pages the sampler marked since the previous observation: a marked
 * resident page is stamped `now`; a marked page without a brick takes a free slot, else the slot of the resident
 * page with the oldest stamp, never one stamped `now` (a page every frame reads is never evicted for another one the
 * same frames read: such misses overflow instead, and read the tree).
 */
export class VDBBrickResidency {
  /** Atlas slots. */
  capacity: number;
  readonly #slotOf = new Map<number, number>();
  #pageOf: Int32Array;
  #stamp: Float64Array;
  #free: number[] = [];

  constructor(capacity: number) {
    if (!Number.isInteger(capacity) || capacity < 0) throw new RangeError(`VDBBrickResidency: capacity must be a non-negative integer, got ${capacity}`);
    this.capacity = capacity;
    this.#pageOf = new Int32Array(capacity).fill(-1);
    this.#stamp = new Float64Array(capacity);
    for (let s = capacity - 1; s >= 0; s--) this.#free.push(s);
  }

  /** Resident pages. */
  get resident(): number {
    return this.#slotOf.size;
  }

  /** The slot of `page`, or -1. */
  slotOf(page: number): number {
    return this.#slotOf.get(page) ?? -1;
  }

  /** The page in `slot`, or -1. */
  pageOf(slot: number): number {
    return this.#pageOf[slot] ?? -1;
  }

  /** Resident pages with their slots. */
  entries(): [number, number][] {
    return [...this.#slotOf.entries()];
  }

  /** More slots (the atlas grew; slots keep their numbers). */
  grow(capacity: number): void {
    if (capacity <= this.capacity) return;
    const pageOf = new Int32Array(capacity).fill(-1);
    pageOf.set(this.#pageOf);
    const stamp = new Float64Array(capacity);
    stamp.set(this.#stamp);
    for (let s = this.capacity; s < capacity; s++) this.#free.push(s);
    // A stack popped from the end: lowest slot last.
    this.#free.sort((a, b) => b - a);
    this.#pageOf = pageOf;
    this.#stamp = stamp;
    this.capacity = capacity;
  }

  observe(marked: Iterable<number>, now: number, budget = Infinity): VDBBrickObservation {
    const missing: number[] = [];
    for (const page of marked) {
      const s = this.#slotOf.get(page);
      if (s === undefined) missing.push(page);
      else this.#stamp[s] = now;
    }
    const allocated: [number, number][] = [];
    const evicted: number[] = [];
    let want = Math.min(missing.length, budget);
    // Free slots first (lowest slot first: the atlas fills front to back), then the oldest stamps.
    const victims: number[] = [];
    if (want > this.#free.length) {
      for (let s = 0; s < this.capacity; s++) if (this.#pageOf[s]! >= 0 && this.#stamp[s]! < now) victims.push(s);
      victims.sort((a, b) => this.#stamp[a]! - this.#stamp[b]! || a - b);
    }
    let v = 0;
    for (const page of missing) {
      if (want <= 0) break;
      let slot = this.#free.pop();
      if (slot === undefined) {
        if (v >= victims.length) break;
        slot = victims[v++]!;
        const old = this.#pageOf[slot]!;
        this.#slotOf.delete(old);
        evicted.push(old);
      }
      this.#pageOf[slot] = page;
      this.#slotOf.set(page, slot);
      this.#stamp[slot] = now;
      allocated.push([page, slot]);
      want--;
    }
    return { allocated, evicted, misses: missing.length, overflow: missing.length - allocated.length };
  }

  /** Frees the bricks of the pages `keep` rejects (an image or layout change); returns the dropped pages. */
  drop(keep: (page: number) => boolean): number[] {
    const dropped: number[] = [];
    for (const [page, slot] of [...this.#slotOf]) {
      if (keep(page)) continue;
      this.#slotOf.delete(page);
      this.#pageOf[slot] = -1;
      this.#stamp[slot] = 0;
      this.#free.push(slot);
      dropped.push(page);
    }
    // Lowest free slot next.
    this.#free.sort((a, b) => b - a);
    return dropped;
  }

  /** Renumbers resident pages (a layout change moved a volume's page range); `to` returns the new page. */
  remap(to: (page: number) => number): void {
    const moved = [...this.#slotOf].map(([page, slot]) => [to(page), slot] as const);
    this.#slotOf.clear();
    for (const [page, slot] of moved) {
      this.#slotOf.set(page, slot);
      this.#pageOf[slot] = page;
    }
  }
}
