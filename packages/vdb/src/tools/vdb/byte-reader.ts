/**
 * byte-reader.ts — a seekable little-endian cursor over a `.vdb` buffer.
 *
 * All primitive VDB stream fields (per the `OpenVDBReader`/`vdb-rs` format
 * facts, docs/archive/handoffs and docs/archive/v1/DECISIONS.md D3) are little-endian; strings are a
 * u32 length prefix + raw bytes (no terminator). OpenVDB writes `std::string` bytes as they are, so
 * names and string metadata are UTF-8 in practice; {@link ByteReader.string} decodes UTF-8 and
 * falls back to latin1 for bytes that are not valid UTF-8 (K7.17, his VDB-173).
 */

import { VdbFormatError } from "./errors.js";

/**
 * One char per byte, in chunks: about 12x faster than a per-byte `+=` loop
 * (64 MiB: ~0.3 s against ~3.3 s, Node 22, M-series Mac), which matters for
 * a hostile string length.
 */
function latin1(raw: Uint8Array): string {
  const CHUNK = 8192;
  let s = "";
  for (let i = 0; i < raw.length; i += CHUNK) {
    s += String.fromCharCode.apply(null, raw.subarray(i, i + CHUNK) as unknown as number[]);
  }
  return s;
}

/** Fatal: invalid UTF-8 throws (then {@link decodeVdbString} takes latin1). `ignoreBOM` keeps a
 *  leading U+FEFF in the string, as the bytes say. */
const UTF8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

/**
 * UTF-8 when the bytes are valid UTF-8, else latin1 (one char per byte, never fails). ASCII
 * decodes the same either way. A hostile length costs one native decode pass that stops at
 * the first invalid byte, plus the chunked latin1 pass: linear, no per-byte JS loop (K7.17).
 */
export function decodeVdbString(raw: Uint8Array): string {
  try {
    return UTF8.decode(raw);
  } catch {
    return latin1(raw);
  }
}

export class ByteReader {
  private readonly view: DataView;
  private readonly bytes: Uint8Array;
  pos = 0;

  constructor(buffer: ArrayBuffer) {
    this.bytes = new Uint8Array(buffer);
    this.view = new DataView(buffer);
  }

  get length(): number {
    return this.bytes.length;
  }

  private need(count: number): void {
    if (this.pos + count > this.bytes.length) {
      throw new VdbFormatError(
        `unexpected end of buffer (wanted ${count} bytes at offset ${this.pos}, have ${this.bytes.length})`,
      );
    }
  }

  seek(pos: number): void {
    if (pos < 0 || pos > this.bytes.length) {
      throw new VdbFormatError(`seek out of range: ${pos} (buffer length ${this.bytes.length})`);
    }
    this.pos = pos;
  }

  skip(count: number): void {
    this.seek(this.pos + count);
  }

  u8(): number {
    this.need(1);
    return this.bytes[this.pos++]!;
  }

  bool(): boolean {
    return this.u8() !== 0;
  }

  u16(): number {
    this.need(2);
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }

  i32(): number {
    this.need(4);
    const v = this.view.getInt32(this.pos, true);
    this.pos += 4;
    return v;
  }

  u32(): number {
    this.need(4);
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }

  u64(): bigint {
    this.need(8);
    const v = this.view.getBigUint64(this.pos, true);
    this.pos += 8;
    return v;
  }

  /** u64 narrowed to `number` — safe for stream offsets/counts on real files
   *  (well under 2^53), throws rather than silently truncating otherwise. */
  u64AsNumber(): number {
    const v = this.u64();
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new VdbFormatError(`u64 value ${v} exceeds safe integer range`);
    }
    return Number(v);
  }

  f32(): number {
    this.need(4);
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }

  f64(): number {
    this.need(8);
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }

  f16AsF32(halfToFloat: (h: number) => number): number {
    this.need(2);
    const h = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return halfToFloat(h);
  }

  bytes_(count: number): Uint8Array {
    this.need(count);
    const out = this.bytes.subarray(this.pos, this.pos + count);
    this.pos += count;
    return out;
  }

  /** u32 length prefix + that many bytes (VDB's `readString`), as UTF-8 with a latin1 fallback. */
  string(): string {
    const len = this.u32();
    return decodeVdbString(this.bytes_(len));
  }

  /** Fixed-length string (no length prefix): `string` metadata values, as UTF-8 with a latin1 fallback. */
  textOf(len: number): string {
    return decodeVdbString(this.bytes_(len));
  }

  /** Fixed-length ASCII string (no length prefix), one char per byte: the UUID. */
  fixedString(len: number): string {
    return latin1(this.bytes_(len));
  }

  vec3i(): [number, number, number] {
    return [this.i32(), this.i32(), this.i32()];
  }

  vec3d(): [number, number, number] {
    return [this.f64(), this.f64(), this.f64()];
  }

  /** Reads `bitCount` mask bits as `bitCount/32` little-endian u32 words.
   *  (On disk these are u64 LE words; splitting each into two u32 LE words
   *  preserves bit-for-bit ordinal position — see bit-utils.ts.) */
  maskWords(bitCount: number): Uint32Array {
    if (bitCount % 32 !== 0) {
      throw new VdbFormatError(`mask bit count ${bitCount} is not a multiple of 32`);
    }
    const words = new Uint32Array(bitCount / 32);
    for (let i = 0; i < words.length; i++) words[i] = this.u32();
    return words;
  }
}
