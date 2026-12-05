/**
 * inflate.ts — pure-TypeScript DEFLATE (RFC 1951) + zlib (RFC 1950) decoder.
 *
 * Deviation from the original task brief: the brief called for `unzlibSync`
 * from `fflate`. In v1, `fflate` was a dependency of the sibling
 * `nanovdb-wgsl` package but NOT of `vdb-web-tools`, so it did not resolve
 * from there. Since K0 merged both into `@pmndrs/vdb`, `fflate` resolves
 * from this package; switching to it is an optional K4 follow-up. Rather
 * than block v1 zlib support on that, this
 * module implements RFC 1950/1951 directly — a self-contained ~250-line
 * decoder with zero runtime dependencies, which is arguably a *better* fit
 * for "pure TypeScript, zero wasm in the default install" (D3) than an
 * external codec would have been. See the phase handoff for the follow-up:
 * either wire in `fflate` as a real dependency later, or keep this.
 *
 * Algorithm follows the public-domain RFC 1951 reference approach (canonical
 * Huffman via per-length counts + a sorted symbol table, as in Mark Adler's
 * `puff.c`) — written fresh from the RFC text, not transcribed from any
 * existing implementation.
 */

import { VdbFormatError } from "./errors.js";

const MAX_BITS = 15;
/** Default output cap (1 GiB) for callers that do not know the expected size. */
const DEFAULT_MAX_OUT = 1 << 30;

class BitReader {
  private pos = 0;
  private bitBuf = 0;
  private bitCount = 0;

  constructor(private readonly data: Uint8Array) {}

  private byte(): number {
    if (this.pos >= this.data.length) {
      throw new VdbFormatError("inflate: unexpected end of compressed data");
    }
    return this.data[this.pos++]!;
  }

  /** Reads `n` bits (n <= 24), LSB-first accumulation per RFC 1951 §3.1.1. */
  bits(n: number): number {
    while (this.bitCount < n) {
      this.bitBuf |= this.byte() << this.bitCount;
      this.bitCount += 8;
    }
    const value = this.bitBuf & ((1 << n) - 1);
    this.bitBuf >>>= n;
    this.bitCount -= n;
    return value;
  }

  /** Discards any partial byte in the bit buffer (stored-block alignment). */
  alignToByte(): void {
    this.bitBuf = 0;
    this.bitCount = 0;
  }

  readU16LE(): number {
    return this.byte() | (this.byte() << 8);
  }

  get bytePos(): number {
    return this.pos;
  }

  /** Advances the raw byte cursor (only valid right after `alignToByte()`). */
  skipBytes(n: number): void {
    this.pos += n;
  }
}

interface HuffTable {
  counts: Uint16Array; // counts[len] = number of codes of that length
  symbols: Uint16Array; // symbols sorted by (length, code)
}

function buildHuffman(lengths: ArrayLike<number>): HuffTable {
  const counts = new Uint16Array(MAX_BITS + 1);
  for (let i = 0; i < lengths.length; i++) counts[lengths[i]!]!++;
  counts[0] = 0;

  const offsets = new Uint16Array(MAX_BITS + 2);
  for (let len = 1; len <= MAX_BITS; len++) {
    offsets[len + 1] = offsets[len]! + counts[len]!;
  }

  const symbols = new Uint16Array(lengths.length);
  const cursor = offsets.slice(0, MAX_BITS + 1);
  for (let sym = 0; sym < lengths.length; sym++) {
    const len = lengths[sym]!;
    if (len !== 0) symbols[cursor[len]!++] = sym;
  }
  return { counts, symbols };
}

/** Canonical-Huffman symbol decode (count/symbol-table walk, per `puff.c`). */
function decodeSymbol(br: BitReader, table: HuffTable): number {
  let code = 0;
  let first = 0;
  let index = 0;
  for (let len = 1; len <= MAX_BITS; len++) {
    code |= br.bits(1);
    const count = table.counts[len]!;
    if (code - first < count) return table.symbols[index + (code - first)]!;
    index += count;
    first += count;
    first <<= 1;
    code <<= 1;
  }
  throw new VdbFormatError("inflate: invalid Huffman code");
}

let fixedLitLen: HuffTable | undefined;
let fixedDist: HuffTable | undefined;

function getFixedLitLenTable(): HuffTable {
  if (!fixedLitLen) {
    const lengths = new Uint8Array(288);
    lengths.fill(8, 0, 144);
    lengths.fill(9, 144, 256);
    lengths.fill(7, 256, 280);
    lengths.fill(8, 280, 288);
    fixedLitLen = buildHuffman(lengths);
  }
  return fixedLitLen;
}

function getFixedDistTable(): HuffTable {
  if (!fixedDist) {
    fixedDist = buildHuffman(new Uint8Array(30).fill(5));
  }
  return fixedDist;
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function readDynamicTables(br: BitReader): { litLen: HuffTable; dist: HuffTable } {
  const hlit = br.bits(5) + 257;
  const hdist = br.bits(5) + 1;
  const hclen = br.bits(4) + 4;
  if (hlit > 286 || hdist > 30) throw new VdbFormatError(`inflate: too many length/distance codes (${hlit}/${hdist})`);

  const clLengths = new Uint8Array(19);
  for (let i = 0; i < hclen; i++) clLengths[CL_ORDER[i]!] = br.bits(3);
  const clTable = buildHuffman(clLengths);

  const lengths = new Uint8Array(hlit + hdist);
  let i = 0;
  while (i < lengths.length) {
    const sym = decodeSymbol(br, clTable);
    if (sym < 16) {
      lengths[i++] = sym;
    } else if (sym === 16) {
      if (i === 0) throw new VdbFormatError("inflate: repeat code with no previous length");
      const repeat = br.bits(2) + 3;
      const prev = lengths[i - 1]!;
      if (i + repeat > lengths.length) throw new VdbFormatError("inflate: code-length repeat overruns the table");
      for (let r = 0; r < repeat; r++) lengths[i++] = prev;
    } else if (sym === 17) {
      const repeat = br.bits(3) + 3;
      if (i + repeat > lengths.length) throw new VdbFormatError("inflate: code-length repeat overruns the table");
      for (let r = 0; r < repeat; r++) lengths[i++] = 0;
    } else if (sym === 18) {
      const repeat = br.bits(7) + 11;
      if (i + repeat > lengths.length) throw new VdbFormatError("inflate: code-length repeat overruns the table");
      for (let r = 0; r < repeat; r++) lengths[i++] = 0;
    } else {
      throw new VdbFormatError(`inflate: invalid code-length symbol ${sym}`);
    }
  }

  return {
    litLen: buildHuffman(lengths.subarray(0, hlit)),
    dist: buildHuffman(lengths.subarray(hlit)),
  };
}

const LENGTH_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
  163, 195, 227, 258,
];
const LENGTH_EXTRA = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
  3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

/** A growable byte buffer that supports LZ77's overlapping back-references. */
class ByteSink {
  private buf: Uint8Array;
  len = 0;

  constructor(
    initialCapacity: number,
    private readonly maxOut: number,
  ) {
    this.buf = new Uint8Array(Math.min(initialCapacity, maxOut));
  }

  private ensure(extra: number): void {
    if (this.len + extra > this.maxOut) {
      throw new VdbFormatError(`inflate: output exceeds the expected ${this.maxOut} bytes`);
    }
    if (this.len + extra <= this.buf.length) return;
    let cap = Math.max(this.buf.length * 2, 16);
    while (cap < this.len + extra) cap *= 2;
    cap = Math.min(cap, this.maxOut);
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }

  pushByte(b: number): void {
    this.ensure(1);
    this.buf[this.len++] = b;
  }

  pushBytes(src: Uint8Array): void {
    this.ensure(src.length);
    this.buf.set(src, this.len);
    this.len += src.length;
  }

  /** Copies `length` bytes from `distance` bytes back — byte-by-byte, since
   *  `distance < length` (overlapping runs) is the normal LZ77 repeat case. */
  copyBack(distance: number, length: number): void {
    if (distance <= 0 || distance > this.len) {
      throw new VdbFormatError(`inflate: back-reference distance ${distance} exceeds output so far`);
    }
    this.ensure(length);
    let src = this.len - distance;
    for (let i = 0; i < length; i++) {
      this.buf[this.len++] = this.buf[src++]!;
    }
  }

  result(): Uint8Array {
    return this.buf.subarray(0, this.len);
  }
}

function inflateBlockData(br: BitReader, sink: ByteSink, litLen: HuffTable, dist: HuffTable): void {
  for (;;) {
    const sym = decodeSymbol(br, litLen);
    if (sym < 256) {
      sink.pushByte(sym);
    } else if (sym === 256) {
      return;
    } else {
      const li = sym - 257;
      if (li >= LENGTH_BASE.length) throw new VdbFormatError(`inflate: invalid length symbol ${sym}`);
      const length = LENGTH_BASE[li]! + br.bits(LENGTH_EXTRA[li]!);
      const dsym = decodeSymbol(br, dist);
      if (dsym >= DIST_BASE.length) throw new VdbFormatError(`inflate: invalid distance symbol ${dsym}`);
      const distance = DIST_BASE[dsym]! + br.bits(DIST_EXTRA[dsym]!);
      sink.copyBack(distance, length);
    }
  }
}

/** Raw DEFLATE (RFC 1951) decompression, no zlib/gzip framing. */
export function inflateRaw(data: Uint8Array, maxOut: number = DEFAULT_MAX_OUT): Uint8Array {
  const br = new BitReader(data);
  const sink = new ByteSink(Math.max(1 << 16, data.length * 3), maxOut);

  let final = false;
  while (!final) {
    final = br.bits(1) === 1;
    const type = br.bits(2);
    if (type === 0) {
      br.alignToByte();
      const len = br.readU16LE();
      const nlen = br.readU16LE();
      if ((len ^ 0xffff) !== nlen) {
        throw new VdbFormatError("inflate: stored-block length/~length mismatch");
      }
      const start = br.bytePos;
      if (start + len > data.length) {
        throw new VdbFormatError("inflate: stored block runs past end of input");
      }
      sink.pushBytes(data.subarray(start, start + len));
      br.skipBytes(len);
    } else if (type === 1 || type === 2) {
      const { litLen, dist } = type === 1
        ? { litLen: getFixedLitLenTable(), dist: getFixedDistTable() }
        : readDynamicTables(br);
      inflateBlockData(br, sink, litLen, dist);
    } else {
      throw new VdbFormatError(`inflate: invalid block type ${type}`);
    }
  }
  return sink.result();
}

function adler32(data: Uint8Array): number {
  const MOD = 65521;
  const NMAX = 5552;
  let a = 1;
  let b = 0;
  let i = 0;
  const n = data.length;
  while (i < n) {
    const chunk = Math.min(NMAX, n - i);
    for (let j = 0; j < chunk; j++, i++) {
      a += data[i]!;
      b += a;
    }
    a %= MOD;
    b %= MOD;
  }
  return ((b << 16) | a) >>> 0;
}

/** Thrown inside {@link ZlibInflateStream} when the input so far ends mid-item; never escapes it. */
const NEED_INPUT: unique symbol = Symbol("inflate: need input");

/** Lookup bits of the fast Huffman tables; longer codes take the canonical walk. */
const LUT_BITS = 9;

interface FastTable extends HuffTable {
  /** Indexed by the next LUT_BITS input bits (LSB first): (symbol << 4) | code length, or -1 for a longer code. */
  lut: Int32Array;
}

function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | (code & 1);
    code >>>= 1;
  }
  return r;
}

function buildFast(lengths: ArrayLike<number>): FastTable {
  const table = buildHuffman(lengths) as FastTable;
  const lut = new Int32Array(1 << LUT_BITS).fill(-1);
  // Canonical codes, in (length, symbol) order (RFC 1951 §3.2.2).
  let code = 0;
  let index = 0;
  for (let len = 1; len <= MAX_BITS; len++) {
    const count = table.counts[len]!;
    for (let k = 0; k < count; k++, code++) {
      const sym = table.symbols[index + k]!;
      if (len <= LUT_BITS) {
        const rev = reverseBits(code, len);
        for (let fill = rev; fill < 1 << LUT_BITS; fill += 1 << len) lut[fill] = (sym << 4) | len;
      }
    }
    index += count;
    code <<= 1;
  }
  table.lut = lut;
  return table;
}

let fixedFast: { litLen: FastTable; dist: FastTable } | undefined;

const enum Mode {
  ZlibHeader,
  BlockHeader,
  Stored,
  Huffman,
  Trailer,
  Done,
}

/**
 * Incremental zlib (RFC 1950) decoder into a fixed output buffer (K4.22a-c4).
 *
 * The compressed bytes accumulate in one buffer (the caller's: `push(input,
 * available)` says how many bytes of it are in); every call decodes as far as
 * those bytes allow and stops at the last whole item (a literal, a match, a
 * block header, a stored run), so `produced` advances with the input and the
 * work per call is the new bytes plus at most one block header re-read. The
 * output buffer is the whole decoded stream, so it is also the LZ77 window:
 * nothing is copied. Bytes of `output` past `produced` are never read, so a
 * caller may write there between calls (stand-in leaves, K4.22a-c1); bytes
 * below it must stay as decoded.
 *
 * `finish()` checks the stream ended exactly at `output.length` bytes with a
 * matching Adler-32 (zlib's `uncompress` checks it; fflate does not). Trailing
 * bytes after the Adler-32 are ignored, as fflate's `unzlibSync` ignores them.
 */
export class ZlibInflateStream {
  readonly #out: Uint8Array;
  #in: Uint8Array = new Uint8Array(0);
  #avail = 0;
  #pos = 0;
  #bitBuf = 0;
  #bitCount = 0;
  #len = 0;
  #mode: Mode = Mode.ZlibHeader;
  #final = false;
  #stored = 0;
  #litLen: FastTable | null = null;
  #dist: FastTable | null = null;
  #adler = 0;
  #cpPos = 0;
  #cpBitBuf = 0;
  #cpBitCount = 0;

  /** @param output The decoded stream's buffer, exactly its expected size. */
  constructor(output: Uint8Array) {
    this.#out = output;
  }

  /** Decoded bytes so far (a prefix of `output`). */
  get produced(): number {
    return this.#len;
  }

  /** True once the final block and the Adler-32 trailer were read. */
  get done(): boolean {
    return this.#mode === Mode.Done;
  }

  /**
   * Decodes what the first `available` bytes of `input` allow. `input` must be
   * the same buffer (or hold the same bytes) on every call, `available` must
   * not go down.
   */
  push(input: Uint8Array, available: number = input.length): number {
    if (available < this.#avail || available > input.length) {
      throw new VdbFormatError(`inflate: available input went from ${this.#avail} to ${available} (buffer ${input.length})`);
    }
    this.#in = input;
    this.#avail = available;
    try {
      for (;;) {
        this.#commit();
        switch (this.#mode) {
          case Mode.ZlibHeader: {
            const cmf = this.#byte();
            const flg = this.#byte();
            if ((cmf & 0x0f) !== 8) throw new VdbFormatError(`zlib: unsupported compression method ${cmf & 0x0f} (expected 8/deflate)`);
            if (((cmf << 8) + flg) % 31 !== 0) throw new VdbFormatError("zlib: header checksum (FCHECK) failed");
            if (flg & 0x20) throw new VdbFormatError("zlib: preset dictionaries (FDICT) are not supported");
            this.#mode = Mode.BlockHeader;
            break;
          }
          case Mode.BlockHeader: {
            if (this.#final) {
              this.#mode = Mode.Trailer;
              break;
            }
            const final = this.#bits(1) === 1;
            const type = this.#bits(2);
            if (type === 0) {
              this.#align();
              const len = this.#byte() | (this.#byte() << 8);
              const nlen = this.#byte() | (this.#byte() << 8);
              if ((len ^ 0xffff) !== nlen) throw new VdbFormatError("inflate: stored-block length/~length mismatch");
              this.#stored = len;
              this.#mode = Mode.Stored;
            } else if (type === 1) {
              fixedFast ??= {
                litLen: buildFast(Array.from({ length: 288 }, (_, i) => (i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8))),
                dist: buildFast(new Uint8Array(30).fill(5)),
              };
              this.#litLen = fixedFast.litLen;
              this.#dist = fixedFast.dist;
              this.#mode = Mode.Huffman;
            } else if (type === 2) {
              this.#readDynamic();
              this.#mode = Mode.Huffman;
            } else {
              throw new VdbFormatError(`inflate: invalid block type ${type}`);
            }
            this.#final = final;
            break;
          }
          case Mode.Stored: {
            const n = Math.min(this.#stored, this.#avail - this.#pos);
            if (n > 0) {
              this.#reserve(n);
              this.#out.set(this.#in.subarray(this.#pos, this.#pos + n), this.#len);
              this.#len += n;
              this.#pos += n;
              this.#stored -= n;
            }
            if (this.#stored === 0) this.#mode = Mode.BlockHeader;
            else {
              this.#commit(); // the bytes copied so far stay copied
              throw NEED_INPUT;
            }
            break;
          }
          case Mode.Huffman:
            this.#huffman();
            this.#mode = Mode.BlockHeader;
            break;
          case Mode.Trailer: {
            this.#align();
            const a = ((this.#byte() << 24) | (this.#byte() << 16) | (this.#byte() << 8) | this.#byte()) >>> 0;
            this.#adler = a;
            this.#mode = Mode.Done;
            return this.#len;
          }
          case Mode.Done:
            return this.#len;
        }
      }
    } catch (err) {
      if (err !== NEED_INPUT) throw err;
      // Back to the start of the item that did not fit (its output was not written yet).
      this.#pos = this.#cpPos;
      this.#bitBuf = this.#cpBitBuf;
      this.#bitCount = this.#cpBitCount;
      return this.#len;
    }
  }

  /** Checks that the stream is complete, filled `output` exactly and matches its Adler-32. */
  finish(): void {
    if (this.#mode !== Mode.Done) {
      throw new VdbFormatError(`inflate: the compressed data ended after ${this.#len} of ${this.#out.length} output bytes`);
    }
    if (this.#len !== this.#out.length) {
      throw new VdbFormatError(`inflate: the stream decoded to ${this.#len} bytes, expected ${this.#out.length}`);
    }
    const actual = adler32(this.#out);
    if (actual !== this.#adler) {
      throw new VdbFormatError(
        `zlib: Adler-32 checksum mismatch (expected ${this.#adler.toString(16)}, got ${actual.toString(16)}) — decompressed output is likely corrupt`,
      );
    }
  }

  #byte(): number {
    if (this.#pos >= this.#avail) throw NEED_INPUT;
    return this.#in[this.#pos++]!;
  }

  #bits(n: number): number {
    while (this.#bitCount < n) {
      this.#bitBuf |= this.#byte() << this.#bitCount;
      this.#bitCount += 8;
    }
    const v = this.#bitBuf & ((1 << n) - 1);
    this.#bitBuf >>>= n;
    this.#bitCount -= n;
    return v;
  }

  #reserve(n: number): void {
    if (this.#len + n > this.#out.length) {
      throw new VdbFormatError(`inflate: output exceeds the expected ${this.#out.length} bytes`);
    }
  }

  /** One Huffman symbol: the lookup table when LUT_BITS bits are in, else the canonical walk bit by bit. */
  #symbol(t: FastTable): number {
    while (this.#bitCount < LUT_BITS && this.#pos < this.#avail) {
      this.#bitBuf |= this.#in[this.#pos++]! << this.#bitCount;
      this.#bitCount += 8;
    }
    if (this.#bitCount >= LUT_BITS) {
      const e = t.lut[this.#bitBuf & ((1 << LUT_BITS) - 1)]!;
      if (e >= 0) {
        const len = e & 15;
        this.#bitBuf >>>= len;
        this.#bitCount -= len;
        return e >> 4;
      }
    }
    let code = 0;
    let first = 0;
    let index = 0;
    for (let len = 1; len <= MAX_BITS; len++) {
      code |= this.#bits(1);
      const count = t.counts[len]!;
      if (code - first < count) return t.symbols[index + (code - first)]!;
      index += count;
      first += count;
      first <<= 1;
      code <<= 1;
    }
    throw new VdbFormatError("inflate: invalid Huffman code");
  }

  /** Decodes items of the current Huffman block up to its end-of-block code; commits after each item. */
  #huffman(): void {
    const out = this.#out;
    const litLen = this.#litLen!;
    const dist = this.#dist!;
    for (;;) {
      const sym = this.#symbol(litLen);
      if (sym < 256) {
        this.#reserve(1);
        out[this.#len++] = sym;
      } else if (sym === 256) {
        return;
      } else {
        const li = sym - 257;
        if (li >= LENGTH_BASE.length) throw new VdbFormatError(`inflate: invalid length symbol ${sym}`);
        const length = LENGTH_BASE[li]! + this.#bits(LENGTH_EXTRA[li]!);
        const dsym = this.#symbol(dist);
        if (dsym >= DIST_BASE.length) throw new VdbFormatError(`inflate: invalid distance symbol ${dsym}`);
        const distance = DIST_BASE[dsym]! + this.#bits(DIST_EXTRA[dsym]!);
        if (distance > this.#len) throw new VdbFormatError(`inflate: back-reference distance ${distance} exceeds output so far`);
        this.#reserve(length);
        let src = this.#len - distance;
        let dst = this.#len;
        if (distance >= length) out.copyWithin(dst, src, src + length);
        else for (let i = 0; i < length; i++) out[dst++] = out[src++]!;
        this.#len += length;
      }
      // Commit: the next symbol starts here.
      this.#commit();
    }
  }

  /** Marks the current state as the rollback point: everything before it is decoded and written. */
  #commit(): void {
    this.#cpPos = this.#pos;
    this.#cpBitBuf = this.#bitBuf;
    this.#cpBitCount = this.#bitCount;
  }

  /** Drops the bits of the partial byte; whole bytes the bit buffer read ahead go back to the input. */
  #align(): void {
    this.#pos -= this.#bitCount >> 3;
    this.#bitBuf = 0;
    this.#bitCount = 0;
  }

  #readDynamic(): void {
    const hlit = this.#bits(5) + 257;
    const hdist = this.#bits(5) + 1;
    const hclen = this.#bits(4) + 4;
    if (hlit > 286 || hdist > 30) throw new VdbFormatError(`inflate: too many length/distance codes (${hlit}/${hdist})`);
    const clLengths = new Uint8Array(19);
    for (let i = 0; i < hclen; i++) clLengths[CL_ORDER[i]!] = this.#bits(3);
    const clTable = buildFast(clLengths);
    const lengths = new Uint8Array(hlit + hdist);
    let i = 0;
    while (i < lengths.length) {
      const sym = this.#symbol(clTable);
      if (sym < 16) lengths[i++] = sym;
      else {
        let repeat: number;
        let value = 0;
        if (sym === 16) {
          if (i === 0) throw new VdbFormatError("inflate: repeat code with no previous length");
          repeat = this.#bits(2) + 3;
          value = lengths[i - 1]!;
        } else if (sym === 17) repeat = this.#bits(3) + 3;
        else if (sym === 18) repeat = this.#bits(7) + 11;
        else throw new VdbFormatError(`inflate: invalid code-length symbol ${sym}`);
        if (i + repeat > lengths.length) throw new VdbFormatError("inflate: code-length repeat overruns the table");
        lengths.fill(value, i, i + repeat);
        i += repeat;
      }
    }
    this.#litLen = buildFast(lengths.subarray(0, hlit));
    this.#dist = buildFast(lengths.subarray(hlit));
  }
}

/** zlib (RFC 1950) decompression: 2-byte header + DEFLATE stream + Adler-32. */
export function inflateZlib(data: Uint8Array, maxOut: number = DEFAULT_MAX_OUT): Uint8Array {
  if (data.length < 6) throw new VdbFormatError("zlib: stream too short to contain a header/trailer");
  const cmf = data[0]!;
  const flg = data[1]!;
  if ((cmf & 0x0f) !== 8) {
    throw new VdbFormatError(`zlib: unsupported compression method ${cmf & 0x0f} (expected 8/deflate)`);
  }
  if (((cmf << 8) + flg) % 31 !== 0) {
    throw new VdbFormatError("zlib: header checksum (FCHECK) failed");
  }
  let offset = 2;
  if (flg & 0x20) {
    throw new VdbFormatError("zlib: preset dictionaries (FDICT) are not supported");
  }
  const raw = inflateRaw(data.subarray(offset, data.length - 4), maxOut);
  const expected =
    (data[data.length - 4]! << 24) |
    (data[data.length - 3]! << 16) |
    (data[data.length - 2]! << 8) |
    data[data.length - 1]!;
  const actual = adler32(raw) | 0;
  if (actual !== expected) {
    throw new VdbFormatError(
      `zlib: Adler-32 checksum mismatch (expected ${(expected >>> 0).toString(16)}, got ${(actual >>> 0).toString(16)}) — decompressed output is likely corrupt`,
    );
  }
  return raw;
}
