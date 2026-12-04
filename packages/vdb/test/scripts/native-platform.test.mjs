import { describe, expect, it } from "vitest";
import {
  F32_CANONICAL_NAN,
  F32_DEFAULT_NANS,
  HALF_LEAF_AVE,
  HALF_LEAF_BYTES,
  HALF_LEAF_STDDEV,
  canonicalF32NanBits,
  canonicalHalfSidecar,
  fnv1a,
  halfLeafBlocksHash,
  nativeQuantizedMatches,
} from "../../../../scripts/lib/native-platform.mjs";

// Issue #34: native parity on Linux x86_64 vs macOS arm64 (scripts/lib/native-platform.mjs). Native's f32
// quantized decode is fused on one and unfused on the other, and an arithmetic NaN has the sign bit set on x86_64.

const f = Math.fround;

/** A code / quantum / minimum whose f32 decode rounds differently fused (one rounding) and unfused (two). */
function splitDecode() {
  const quantum = f(0.8 / 255);
  const minimum = f(0.0123);
  for (let code = 1; code < 256; code++) {
    const fused = f(code * quantum + minimum); // exact product in f64, one rounding to f32
    const unfused = f(f(code * quantum) + minimum);
    if (fused !== unfused) return { f64: code * quantum + minimum, fused, unfused };
  }
  throw new Error("no split case");
}

const bits = (x) => {
  const v = new DataView(new ArrayBuffer(4));
  v.setFloat32(0, x, true);
  return v.getUint32(0, true);
};
const nextUp = (x) => {
  const v = new DataView(new ArrayBuffer(4));
  v.setUint32(0, bits(x) + 1, true);
  return v.getFloat32(0, true);
};

describe("nativeQuantizedMatches", () => {
  const c = splitDecode();
  it("accepts native's fused (arm64) and unfused (x86_64) f32 decode", () => {
    expect(nativeQuantizedMatches(c.fused, c.f64, c.unfused)).toBe(true);
    expect(nativeQuantizedMatches(c.unfused, c.f64, c.unfused)).toBe(true);
  });
  it("rejects any other value", () => {
    const other = nextUp(Math.max(c.fused, c.unfused));
    expect(nativeQuantizedMatches(other, c.f64, c.unfused)).toBe(false);
    expect(nativeQuantizedMatches(f(c.fused + 1e-3), c.f64, c.unfused)).toBe(false);
  });
});

describe("canonicalF32NanBits", () => {
  it("maps every NaN (either sign, any payload) to one NaN, and nothing else", () => {
    for (const nan of [...F32_DEFAULT_NANS, 0x7f800001, 0xffffffff, 0x7fffffff]) expect(canonicalF32NanBits(nan)).toBe(F32_CANONICAL_NAN);
    for (const x of [0x7f800000, 0xff800000, 0, 0x80000000, bits(1), bits(-2.5), 0x7f7fffff]) expect(canonicalF32NanBits(x)).toBe(x);
  });
});

describe("Half sidecar comparison", () => {
  const sidecar = (ave, stddev, extra = 0) => ({
    native: { root: { min: 64512, max: 31744, ave, stddev }, leafBlocksFnv1a: 123 + extra, leafValuesFnv1a: 456 },
    leaves: [{ origin: [0, 0, 8], stats: { min: 64512, max: 49664, ave, stddev } }],
  });
  it("equal when only the NaN bits differ, without leafBlocksFnv1a", () => {
    const mac = canonicalHalfSidecar(sidecar(0x7fc00000, 0x7fc00000));
    const linux = canonicalHalfSidecar(sidecar(0xffc00000, 0xffc00000, 1));
    expect(JSON.stringify(linux)).toBe(JSON.stringify(mac));
    expect(mac.native.leafBlocksFnv1a).toBeUndefined();
    expect(mac.native.leafValuesFnv1a).toBe(456);
  });
  it("still sees a NaN that became infinity, or a changed finite value", () => {
    const mac = JSON.stringify(canonicalHalfSidecar(sidecar(0x7fc00000, 0x7fc00000)));
    expect(JSON.stringify(canonicalHalfSidecar(sidecar(0x7f800000, 0x7fc00000)))).not.toBe(mac);
    const a = JSON.stringify(canonicalHalfSidecar(sidecar(bits(1), bits(0.5))));
    expect(JSON.stringify(canonicalHalfSidecar(sidecar(bits(1), bits(0.25))))).not.toBe(a);
  });
});

describe("halfLeafBlocksHash", () => {
  it("is bake_half.cpp's FNV-1a", () => {
    expect(fnv1a(new TextEncoder().encode("a"))).toBe(0xe40c292c);
    expect(fnv1a(new Uint8Array(0))).toBe(0x811c9dc5);
  });

  /** Two leaf blocks; leaf 1 has the given ave / stddev bits. */
  const image = (ave, stddev) => {
    const b = new Uint8Array(2 * HALF_LEAF_BYTES);
    for (let i = 0; i < b.length; i++) b[i] = (i * 7) & 255;
    const v = new DataView(b.buffer);
    v.setUint32(HALF_LEAF_BYTES + HALF_LEAF_AVE, ave, true);
    v.setUint32(HALF_LEAF_BYTES + HALF_LEAF_STDDEV, stddev, true);
    return b;
  };
  const leaves = [HALF_LEAF_BYTES, 0]; // any order: hashed in memory order

  it("hashes the x86_64 leaves as the arm64 ones under nanBits, and only the NaN words", () => {
    const linux = image(0xffc00000, 0xffc00000);
    const mac = image(0x7fc00000, 0x7fc00000);
    expect(halfLeafBlocksHash(linux, leaves)).not.toBe(halfLeafBlocksHash(mac, leaves));
    expect(halfLeafBlocksHash(linux, leaves, { nanBits: 0x7fc00000 })).toBe(halfLeafBlocksHash(mac, leaves));
    expect(halfLeafBlocksHash(mac, leaves, { nanBits: 0xffc00000 })).toBe(halfLeafBlocksHash(linux, leaves));
    // Infinity is a value, not a NaN: it is never rewritten.
    const inf = image(0x7f800000, 0xffc00000);
    expect(halfLeafBlocksHash(inf, leaves, { nanBits: 0x7fc00000 })).toBe(halfLeafBlocksHash(image(0x7f800000, 0x7fc00000), leaves));
    expect(halfLeafBlocksHash(inf, leaves, { nanBits: 0x7fc00000 })).not.toBe(halfLeafBlocksHash(mac, leaves));
  });
});
