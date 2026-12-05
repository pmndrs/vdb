// K4.22a-c4: the incremental zlib decoder (ZlibInflateStream) against the one-shot decoders.

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";
import { unzlibSync, zlibSync } from "fflate";
import { describe, expect, it } from "vitest";
import { inflateZlib, ZlibInflateStream } from "../../src/tools/vdb/inflate.js";

/** Deterministic PRNG (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Mixed data: runs, repeats at every distance class, noise and float-like words (stored, fixed and dynamic blocks). */
function sample(n: number, seed: number): Uint8Array {
  const r = rng(seed);
  const out = new Uint8Array(n);
  let i = 0;
  while (i < n) {
    const kind = Math.floor(r() * 4);
    const len = Math.min(n - i, 1 + Math.floor(r() * 3000));
    if (kind === 0) out.fill(Math.floor(r() * 256), i, i + len);
    else if (kind === 1 && i > 0) {
      const d = 1 + Math.floor(r() * Math.min(i, 40000));
      for (let k = 0; k < len; k++, i++) out[i] = out[i - d]!;
      continue;
    } else if (kind === 2) for (let k = 0; k < len; k++) out[i + k] = Math.floor(r() * 256);
    else {
      const f = new Float32Array(Math.ceil(len / 4));
      for (let k = 0; k < f.length; k++) f[k] = Math.round(r() * 16) / 16;
      out.set(new Uint8Array(f.buffer).subarray(0, len), i);
    }
    i += len;
  }
  return out;
}

/** Streams `z` into a buffer of `size` bytes in chunks drawn by `step`; checks `produced` only grows and ends at size. */
function streamed(z: Uint8Array, size: number, step: () => number): { out: Uint8Array; pushes: number; advances: number } {
  const out = new Uint8Array(size);
  const s = new ZlibInflateStream(out);
  let avail = 0;
  let last = 0;
  let pushes = 0;
  let advances = 0;
  while (avail < z.length) {
    avail = Math.min(z.length, avail + step());
    const p = s.push(z, avail);
    pushes++;
    if (p < last) throw new Error(`produced went down: ${last} -> ${p}`);
    if (p > last) advances++;
    last = p;
  }
  s.finish();
  return { out, pushes, advances };
}

const eq = (a: Uint8Array, b: Uint8Array) => Buffer.from(a).equals(Buffer.from(b));

describe("ZlibInflateStream (K4.22a-c4)", () => {
  it("equals fflate's and our one-shot inflate on random data, levels and chunkings", () => {
    for (let seed = 1; seed <= 12; seed++) {
      const data = sample(20_000 + seed * 7919, seed);
      for (const level of [0, 1, 6, 9] as const) {
        const z = zlibSync(data, { level });
        const ref = unzlibSync(z);
        expect(eq(ref, data)).toBe(true);
        expect(eq(inflateZlib(z), data)).toBe(true);
        const r = rng(seed * 31 + level);
        for (const step of [() => z.length, () => 1, () => 7, () => 4093, () => 1 + Math.floor(r() * 300)]) {
          expect(eq(streamed(z, data.length, step).out, data)).toBe(true);
        }
      }
    }
  });

  it("equals real zlib's streams (node:zlib: levels, Huffman-only, RLE, fixed codes, small windows)", () => {
    const data = sample(150_000, 77);
    const C = zlib.constants;
    const opts: zlib.ZlibOptions[] = [
      { level: 1 },
      { level: 6 },
      { level: 9 },
      { level: 9, strategy: C.Z_HUFFMAN_ONLY },
      { level: 9, strategy: C.Z_RLE },
      { level: 9, strategy: C.Z_FIXED },
      { level: 9, windowBits: 9, memLevel: 1 },
      { level: 0 },
    ];
    for (const o of opts) {
      const z = new Uint8Array(zlib.deflateSync(data, o));
      for (const step of [() => 1, () => 13, () => 65536]) expect(eq(streamed(z, data.length, step).out, data)).toBe(true);
    }
  });

  it("handles tiny and edge streams (empty, one byte, all stored, long matches)", () => {
    for (const data of [new Uint8Array(0), new Uint8Array([42]), new Uint8Array(70_000).fill(7), sample(100_000, 99)]) {
      for (const level of [0, 9] as const) {
        const z = zlibSync(data, { level });
        expect(eq(streamed(z, data.length, () => 1).out, data)).toBe(true);
        expect(eq(streamed(z, data.length, () => 3).out, data)).toBe(true);
      }
    }
  });

  it("output advances with the input (not only at the end)", () => {
    const data = sample(200_000, 5);
    const z = zlibSync(data, { level: 9 });
    const { advances, pushes } = streamed(z, data.length, () => 1024);
    expect(advances).toBeGreaterThan(pushes * 0.8);
  });

  it("rejects corrupt and mis-sized streams", () => {
    const data = sample(30_000, 3);
    const z = zlibSync(data, { level: 6 });
    // Wrong expected size: too small fails while decoding, too large at finish().
    expect(() => streamed(z, data.length - 1, () => 512)).toThrow(/exceeds the expected/);
    expect(() => streamed(z, data.length + 1, () => 512)).toThrow(/decoded to 30000 bytes/);
    // Adler-32 mismatch.
    const bad = z.slice();
    bad[bad.length - 1]! ^= 1;
    expect(() => streamed(bad, data.length, () => 512)).toThrow(/Adler-32/);
    // Truncated: finish() before the end.
    const s = new ZlibInflateStream(new Uint8Array(data.length));
    s.push(z, z.length - 10);
    expect(() => s.finish()).toThrow(/ended after/);
    // A bad header.
    const hdr = z.slice();
    hdr[1]! ^= 1;
    expect(() => new ZlibInflateStream(new Uint8Array(data.length)).push(hdr)).toThrow(/FCHECK/);
    // Available input may not go down.
    const t = new ZlibInflateStream(new Uint8Array(data.length));
    t.push(z, 100);
    expect(() => t.push(z, 50)).toThrow(/available input/);
  });

  const SMOKE = fileURLToPath(new URL("../../../../fixtures/parity/coarse-first/smoke-zip.nvdb", import.meta.url));

  it.skipIf(!existsSync(SMOKE))("1-byte pushes stay linear on a real grid payload (smoke-zip)", () => {
    // The first grid's payload: FileHeader 16, every FileMetaData + name, then u64 size + zlib stream.
    const file = new Uint8Array(readFileSync(SMOKE));
    const dv = new DataView(file.buffer, file.byteOffset, file.byteLength);
    const grids = dv.getUint16(12, true);
    let at = 16;
    const sizes: number[] = [];
    for (let g = 0; g < grids; g++) {
      sizes.push(Number(dv.getBigUint64(at, true)));
      const nameSize = dv.getUint32(at + 136, true);
      at += 176 + nameSize;
    }
    let total = 0;
    for (let g = 0; g < grids; g++) {
      const n = Number(dv.getBigUint64(at, true));
      const z = file.subarray(at + 8, at + 8 + n);
      const ref = unzlibSync(z);
      expect(ref.length).toBe(sizes[g]);
      const t0 = performance.now();
      const { out } = streamed(z, ref.length, () => 1);
      total += performance.now() - t0;
      expect(eq(out, ref)).toBe(true);
      at += 8 + n;
    }
    // ~680 KB of payload in 1-byte pushes (~3.2 MB out): a quadratic decoder would take minutes.
    expect(total).toBeLessThan(30_000);
  }, 120_000);
});
