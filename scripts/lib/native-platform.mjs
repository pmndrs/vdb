// Native results that legitimately differ between the platforms native parity runs on (issue #34).
// Pure helpers, unit-tested by packages/vdb/test/scripts/native-platform.test.mjs.
//
// 1. Quantized (Fp4/8/16/N) decode: native computes `code * quantum + minimum` in f32. Whether the compiler
//    fuses it into one FMA depends on the build and the CPU: cmake's nanovdb_convert fuses on arm64 (one
//    rounding: Math.fround of our f64 value) and does not on x86_64 (no FMA in the baseline ISA: two
//    roundings, which is what vdbReadValueF32Cpu, the WGSL twin, computes). The two differ by an ulp or two on
//    some voxels. A native value is right if it is EITHER of the two; any other value is a real mismatch.
// 2. NaN bit patterns: an arithmetic NaN (inf - inf in GridStats) is the CPU's "default NaN": 0x7fc00000 on
//    arm64, 0xffc00000 (sign bit set) on x86_64 SSE. NanoVDB stores ave/stddev as f32, so a node whose stats
//    are NaN has different bits per platform. NaN-ness is the value; its sign and payload carry nothing.

/** True when `native` (an f32 value) equals our decode fused (fround of the f64 value) or unfused (f32 twin). */
export function nativeQuantizedMatches(native, oursF64, oursF32Unfused) {
  const want = Math.fround(native);
  return Math.fround(oursF64) === want || oursF32Unfused === want;
}

export const F32_CANONICAL_NAN = 0x7fc00000;

/** f32 bits (unsigned) with every NaN replaced by the canonical quiet NaN; other values unchanged. */
export function canonicalF32NanBits(bits) {
  const u = bits >>> 0;
  return (u & 0x7f800000) === 0x7f800000 && (u & 0x007fffff) !== 0 ? F32_CANONICAL_NAN : u;
}

/** FNV-1a 32 over `bytes`, continuing from `hash` (bake_half.cpp's fnv1a). */
export function fnv1a(bytes, hash = 0x811c9dc5) {
  let h = hash >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/** Byte offsets of a Half leaf's f32 ave / stddev (NanoVDB LeafData<Half>), and its size. */
export const HALF_LEAF_AVE = 84;
export const HALF_LEAF_STDDEV = 88;
export const HALF_LEAF_BYTES = 1120;

/**
 * bake_half.cpp's leafBlocksFnv1a (every leaf block in memory order), over the image bytes at
 * `leafAddresses`. With `nanBits` the leaves' ave / stddev NaNs hash as that NaN (e.g. the other platform's).
 */
export function halfLeafBlocksHash(image, leafAddresses, { nanBits } = {}) {
  let h = 0x811c9dc5;
  for (const address of [...leafAddresses].sort((a, b) => a - b)) {
    const block = image.slice(address, address + HALF_LEAF_BYTES);
    if (nanBits !== undefined) {
      const v = new DataView(block.buffer, block.byteOffset, block.byteLength);
      for (const off of [HALF_LEAF_AVE, HALF_LEAF_STDDEV]) {
        if (canonicalF32NanBits(v.getUint32(off, true)) === F32_CANONICAL_NAN) v.setUint32(off, nanBits, true);
      }
    }
    h = fnv1a(block, h);
  }
  return h;
}

/** The two default NaNs: arm64 (and the canonical one), x86_64 SSE. */
export const F32_DEFAULT_NANS = [F32_CANONICAL_NAN, 0xffc00000];

/**
 * A Half sidecar (bake_half.cpp) with every `ave` / `stddev` NaN canonical and leafBlocksFnv1a left out: it
 * hashes NaN bytes, so the caller checks it against the fresh leaves under each default NaN
 * (`halfLeafBlocksHash(…, { nanBits })`).
 */
export function canonicalHalfSidecar(sidecar) {
  const walk = (x) => {
    if (Array.isArray(x)) return x.map(walk);
    if (x === null || typeof x !== "object") return x;
    const out = {};
    for (const [k, v] of Object.entries(x)) {
      out[k] = (k === "ave" || k === "stddev") && typeof v === "number" ? canonicalF32NanBits(v) : walk(v);
    }
    return out;
  };
  const out = walk(sidecar);
  if (out.native) {
    const { leafBlocksFnv1a: _, ...native } = out.native;
    out.native = native;
  }
  return out;
}
