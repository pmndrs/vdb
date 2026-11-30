/**
 * P1.16: an instrumented twin of the lean reader (`core/wgsl/lean.ts`, `reader: 'lean'`), statement for statement,
 * that counts every `vdb_load` it makes: how many pool words one `vdbAccessorInit`, `vdbReadValue`, `vdbIsActive` or
 * `vdbSample` reads, for each accessor cache (`'leaf'`, `'lower'`, `'lowerLeaf'`), each init (checked, unchecked)
 * and each grid type. Counts, never timings.
 *
 * It returns the values too (f32, the WGSL's decode; `mix(a, b, t)` as `a + (b - a) * t`, the form SwiftShader
 * evaluates, so the samples equal the GPU's bit for bit there; WGSL allows `a * (1 - t) + b * t` too), so a test holds it against
 * `vdbReadValueF32Cpu` / `vdbSampleTrilinearCpu`: a twin that read the wrong word would return the wrong value.
 *
 * It runs on the grid image alone. The pool-table words an init reads (grid count, the record's flags, type, image
 * offset and index bbox) are counted as loads of named pseudo-words, since their values come from the image here.
 *
 * Tools internal (`src/tools/internal.ts`), not a package export.
 */
import { vdbHalfToFloat } from "../nanovdb/half.js";
import { VDBToolsError } from "../errors.js";
import { indexBBox } from "./march.js";

/** What the lean accessor caches (the module option `cache`). */
export type LeanCache = "leaf" | "lower" | "lowerLeaf";

/** Options of {@link LeanReadCounter}: the module options that change what a read loads. */
export interface LeanReadOptions {
  /** The accessor cache. Default `'leaf'`. */
  cache?: LeanCache;
  /** `'zero'`: taps outside the index bbox read 0 without a load, and an init reads the bbox. Default `'background'`. */
  outside?: "background" | "zero";
  /** Grid types the module compiles: with 1 (default) the unchecked init does not read the record's type. */
  compiledTypes?: number;
}

/** The lean `VdbAccessor`. */
export interface LeanAccessor {
  ok: boolean;
  /** Leaf cache: origin (`ijk & -8`) and byte address (0 = none); with cache `'lower'` the lower node (`ijk & -128`). */
  lk: [number, number, number];
  la: number;
  /** `'lowerLeaf'`: the lower node. */
  qk: [number, number, number];
  qa: number;
}

/** Loads since the last {@link LeanReadCounter.reset}. */
export interface LeanReadCounts {
  /** Pool-table words (the grid count and the grid's record). */
  table: number;
  /** Words of the grid image. */
  image: number;
  /** Different words among them (a word loaded twice counts once). */
  distinct: number;
}

const GRID_SIZE = 672;
const GRID_TYPE_WORD = 636 >>> 2;
const TYPE = { float: 1, half: 9, fp4: 13, fp8: 14, fp16: 15, fpn: 16 } as const;
const f = Math.fround;

/** Pseudo-addresses of the pool-table words (negative: never an image word). */
const T_COUNT = -1;
const T_FLAGS = -2;
const T_TYPE = -3;
const T_OFFSET = -4;
const T_BBOX = -10;

/** The lean reader on one grid image, counting loads. */
export class LeanReadCounter {
  readonly image: Uint32Array;
  readonly cache: LeanCache;
  readonly zero: boolean;
  readonly gridType: number;
  private readonly compiledTypes: number;
  private readonly lo: [number, number, number];
  private readonly hi: [number, number, number];
  private table = 0;
  private loads = 0;
  private readonly seen = new Set<number>();

  constructor(image: Uint32Array, options: LeanReadOptions = {}) {
    this.image = image;
    this.cache = options.cache ?? "leaf";
    this.zero = (options.outside ?? "background") === "zero";
    this.compiledTypes = options.compiledTypes ?? 1;
    this.gridType = image[GRID_TYPE_WORD] as number;
    if (!(Object.values(TYPE) as number[]).includes(this.gridType)) {
      throw new VDBToolsError("VDB_UNSUPPORTED", `LeanReadCounter: grid type ${this.gridType} is not Float, Half, Fp4, Fp8, Fp16 or FpN.`);
    }
    const { min, max } = indexBBox(image);
    this.lo = [min[0], min[1], min[2]];
    this.hi = [max[0], max[1], max[2]];
  }

  /** Forget the loads counted so far. */
  reset(): void {
    this.table = 0;
    this.loads = 0;
    this.seen.clear();
  }

  /** Loads since the last `reset()`. */
  get counts(): LeanReadCounts {
    return { table: this.table, image: this.loads, distinct: this.seen.size };
  }

  private rec(word: number): void {
    this.table++;
    this.seen.add(word);
  }

  /** `vdb_ln_w`. */
  private w(a: number): number {
    this.loads++;
    this.seen.add(a >>> 2);
    return this.image[a >>> 2] as number;
  }

  private bit(m: number, n: number): number {
    return (this.w(m + 4 * (n >>> 5)) >>> (n & 31)) & 1;
  }

  /** `vdb_live(g)`: the grid count and the record's flags. */
  private live(): void {
    this.rec(T_COUNT);
    this.rec(T_FLAGS);
  }

  private root = 0;

  /**
   * `vdbAccessorInit(g)` (`'checked'`) or the helper `vdbAccessorInitUnchecked(g)`.
   * Checked: `vdbGridType` (live check, type), the image offset, the root offset (an image word) and, with
   * `outside: 'zero'`, `vdbIndexMin` and `vdbIndexMax` (a live check and 3 words each).
   * Unchecked: the type (only in a module of several types), the image offset, the root offset, the 6 bbox words.
   */
  accessor(init: "checked" | "unchecked" = "checked"): LeanAccessor {
    if (init === "checked") {
      this.live();
      this.rec(T_TYPE);
      this.rec(T_OFFSET);
      this.root = GRID_SIZE + this.w(GRID_SIZE + 24);
      if (this.zero) {
        for (let side = 0; side < 2; side++) {
          this.live();
          for (let k = 0; k < 3; k++) this.rec(T_BBOX - side * 3 - k);
        }
      }
    } else {
      if (this.compiledTypes > 1) this.rec(T_TYPE);
      this.rec(T_OFFSET);
      this.root = GRID_SIZE + this.w(GRID_SIZE + 24);
      if (this.zero) for (let k = 0; k < 6; k++) this.rec(T_BBOX - k);
    }
    return { ok: true, lk: [0, 0, 0], la: 0, qk: [0, 0, 0], qa: 0 };
  }

  /** `vdb_ln_lower`: (address, level) with level 1 the lower node, 2 upper tile, 3 root tile, 4 background; then (mask word address, bit). */
  private lower(i: number, j: number, k: number): [number, number, number, number] {
    const ux = i >>> 0;
    const uy = j >>> 0;
    const uz = k >>> 0;
    const kl = ((uz >>> 12) | ((uy >>> 12) << 21)) >>> 0;
    const kh = ((uy >>> 23) | ((ux >>> 12) << 10)) >>> 0;
    const r = this.root;
    const n = this.w(r + 24);
    for (let t = 0; t < n; t++) {
      const e = r + 64 + t * 32;
      if (this.w(e) !== kl || this.w(e + 4) !== kh) continue;
      const c = this.w(e + 8);
      if (c === 0 && this.w(e + 12) === 0) return [e + 20, 3, e + 16, 0];
      const p = r + c;
      const un = (((ux & 4095) >>> 7) << 10) | (((uy & 4095) >>> 7) << 5) | ((uz & 4095) >>> 7);
      const ue = p + 8256 + 8 * un;
      if (this.bit(p + 4128, un) === 0) return [ue, 2, p + 32, un];
      return [p + this.w(ue), 1, 0, 0];
    }
    return [r + 28, 4, 0, 0];
  }

  /** `vdb_ln_down`: the lower node's child lookup: (address, level 0 leaf / 1 lower tile, mask word address, bit). */
  private down(q: number, i: number, j: number, k: number): [number, number, number, number] {
    const ln = (((i & 127) >>> 3) << 8) | (((j & 127) >>> 3) << 4) | ((k & 127) >>> 3);
    const fe = q + 1088 + 8 * ln;
    if (this.bit(q + 544, ln) === 0) return [fe, 1, q + 32, ln];
    const l = q + this.w(fe);
    return [l, 0, l + 16, ((i & 7) << 6) | ((j & 7) << 3) | (k & 7)];
  }

  /** `vdb_ln_find`: the whole descent. */
  private find(i: number, j: number, k: number): [number, number, number, number] {
    const lw = this.lower(i, j, k);
    if (lw[1] !== 1) return lw;
    return this.down(lw[0], i, j, k);
  }

  private f32(a: number): number {
    const u = this.w(a);
    return new Float32Array(new Uint32Array([u]).buffer)[0] as number;
  }

  /** `vdb_ln_tile`: a tile or background slot. */
  private tile(a: number): number {
    if (this.gridType === TYPE.half) return vdbHalfToFloat((this.w(a) >>> ((a & 2) << 3)) & 0xffff);
    return this.f32(a);
  }

  /** `vdb_ln_leaf`: voxel `n` of the leaf at `l`. */
  private leaf(l: number, n: number): number {
    const t = this.gridType;
    if (t === TYPE.float) return this.f32(l + 96 + 4 * n);
    if (t === TYPE.half) return vdbHalfToFloat((this.w(l + 96 + 2 * n) >>> ((n & 1) << 4)) & 0xffff);
    const lb = t === TYPE.fp4 ? 2 : t === TYPE.fp8 ? 3 : t === TYPE.fp16 ? 4 : this.w(l + 12) >>> 29;
    const pw = 5 - lb;
    const bits = 1 << lb;
    const mask = bits === 32 ? 0xffffffff : (1 << bits) - 1;
    const c = ((this.w(l + 96 + ((n >>> pw) << 2)) >>> ((n & ((1 << pw) - 1)) << lb)) & mask) >>> 0;
    const quantum = this.f32(l + 84);
    const minimum = this.f32(l + 80);
    return f(f(f(c) * quantum) + minimum);
  }

  private differs(key: [number, number, number], i: number, j: number, k: number, m: number): boolean {
    return (i & m) !== key[0] || (j & m) !== key[1] || (k & m) !== key[2];
  }

  /** `vdbReadValue(&acc, ijk)`. */
  readValue(acc: LeanAccessor, ijk: readonly [number, number, number]): number {
    if (!acc.ok) return 0;
    const [i, j, k] = ijk;
    const n = ((i & 7) << 6) | ((j & 7) << 3) | (k & 7);
    if (this.cache === "leaf") {
      if (acc.la === 0 || this.differs(acc.lk, i, j, k, -8)) {
        const fd = this.find(i, j, k);
        if (fd[1] !== 0) return this.tile(fd[0]);
        acc.la = fd[0];
        acc.lk = [i & -8, j & -8, k & -8];
      }
      return this.leaf(acc.la, n);
    }
    const both = this.cache === "lowerLeaf";
    if (both && !(acc.la === 0 || this.differs(acc.lk, i, j, k, -8))) return this.leaf(acc.la, n);
    // The lower node: the cached one, else a walk from the root.
    let q = both ? acc.qa : acc.la;
    if (q === 0 || this.differs(both ? acc.qk : acc.lk, i, j, k, -128)) {
      const lw = this.lower(i, j, k);
      if (lw[1] !== 1) return this.tile(lw[0]);
      q = lw[0];
      const key: [number, number, number] = [i & -128, j & -128, k & -128];
      if (both) {
        acc.qa = q;
        acc.qk = key;
      } else {
        acc.la = q;
        acc.lk = key;
      }
    }
    const d = this.down(q, i, j, k);
    if (d[1] !== 0) return this.tile(d[0]);
    if (both) {
      acc.la = d[0];
      acc.lk = [i & -8, j & -8, k & -8];
      return this.leaf(acc.la, n);
    }
    return this.leaf(d[0], d[3]);
  }

  /** `vdbIsActive(&acc, ijk)` (no cache: a walk from the root every time). */
  isActive(acc: LeanAccessor, ijk: readonly [number, number, number]): boolean {
    if (!acc.ok) return false;
    const fd = this.find(ijk[0], ijk[1], ijk[2]);
    return fd[1] < 4 && this.bit(fd[2], fd[3]) !== 0;
  }

  private tap(acc: LeanAccessor, i: number, j: number, k: number): number {
    if (this.zero && (i < this.lo[0] || j < this.lo[1] || k < this.lo[2] || i > this.hi[0] || j > this.hi[1] || k > this.hi[2])) return 0;
    return this.readValue(acc, [i, j, k]);
  }

  /** `vdbSample(&acc, xyz)`, trilinear (and `vdbSampleFast`, the same function under the lean reader). */
  sample(acc: LeanAccessor, xyz: readonly [number, number, number]): number {
    const bx = Math.floor(xyz[0]);
    const by = Math.floor(xyz[1]);
    const bz = Math.floor(xyz[2]);
    if (!acc.ok) return 0;
    if (this.zero && (bx < this.lo[0] - 1 || by < this.lo[1] - 1 || bz < this.lo[2] - 1 || bx > this.hi[0] || by > this.hi[1] || bz > this.hi[2])) return 0;
    const ux = f(xyz[0] - bx);
    const uy = f(xyz[1] - by);
    const uz = f(xyz[2] - bz);
    const mix = (a: number, b: number, t: number): number => f(a + f(f(b - a) * t));
    const x00 = mix(this.tap(acc, bx, by, bz), this.tap(acc, bx + 1, by, bz), ux);
    const x10 = mix(this.tap(acc, bx, by + 1, bz), this.tap(acc, bx + 1, by + 1, bz), ux);
    const x01 = mix(this.tap(acc, bx, by, bz + 1), this.tap(acc, bx + 1, by, bz + 1), ux);
    const x11 = mix(this.tap(acc, bx, by + 1, bz + 1), this.tap(acc, bx + 1, by + 1, bz + 1), ux);
    return mix(mix(x00, x10, uy), mix(x01, x11, uy), uz);
  }
}
