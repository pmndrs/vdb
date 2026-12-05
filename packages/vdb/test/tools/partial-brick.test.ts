/**
 * K4.22a-c3: the twin of the brick cache's partial fill rule (`nvdbPartialSampleCpu` mode `'brick'`,
 * `nvdbPartialBrickFillCpu`, `nvdbPartialBrickArrived`). A brick is filled from the full grid only when the leaf of its
 * 8³ block and the 7 leaves its +x/+y/+z apron reaches have arrived, else wholly from the preview at the voxel centres;
 * the GPU side is e2e/k4-partial-brick.spec.ts.
 */
import { describe, expect, it } from "vitest";
import {
  leafAddress,
  nvdbFileAffinesF32,
  nvdbPartialBrickArrived,
  nvdbPartialBrickFillCpu,
  nvdbPartialSampleDetailCpu,
  vdbBrickFillCpu,
  vdbBuildFromDense,
} from "../../src/tools/internal.js";

type Vec3 = [number, number, number];

const field = (x: number, y: number, z: number) => 0.5 + 0.3 * Math.sin(1.7 * x + 0.4) * Math.cos(1.3 * y - 0.2) + 0.15 * Math.sin(2.1 * z);

function dense(dims: Vec3, origin: Vec3, voxel: number, worldOrigin: Vec3): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++)
    for (let y = 0; y < dims[1]; y++)
      for (let z = 0; z < dims[2]; z++) values[(x * dims[1] + y) * dims[2] + z] = field(worldOrigin[0] + x * voxel, worldOrigin[1] + y * voxel, worldOrigin[2] + z * voxel);
  return vdbBuildFromDense(values, dims, { origin, voxelSize: voxel, worldOrigin });
}

// The full grid at an unaligned negative origin (blocks straddle its box), and a preview of twice the voxel size.
const ORIGIN: Vec3 = [-5, -3, 2];
const FULL_WORLD: Vec3 = [ORIGIN[0] * 0.25, ORIGIN[1] * 0.25, ORIGIN[2] * 0.25];
const full = dense([32, 24, 24], ORIGIN, 0.25, FULL_WORLD);
const preview = dense([17, 13, 13], [0, 0, 0], 0.5, [FULL_WORLD[0] - 0.125, FULL_WORLD[1] - 0.125, FULL_WORLD[2] - 0.125]);
const ALL = full.byteLength;
const fa = nvdbFileAffinesF32(full);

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

/** Index positions inside the full grid's voxels. */
function points(n: number, seed: number): Vec3[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => [ORIGIN[0] + r() * 31, ORIGIN[1] + r() * 23, ORIGIN[2] + r() * 23].map(Math.fround) as Vec3);
}

const detail = (arrived: number, p: Vec3, mode: "sample" | "brick") => nvdbPartialSampleDetailCpu(full, arrived, preview, p, { mode, space: "index" });

describe("partial brick twin (K4.22a-c3)", () => {
  it("with every leaf in, the brick mode is the full grid's trilinear (the sample mode) to f32 rounding", () => {
    for (const p of points(200, 1)) {
      const b = detail(ALL, p, "brick");
      const s = detail(ALL, p, "sample");
      expect(b.fallback).toBe(false);
      expect(Math.abs(b.value - s.value)).toBeLessThanOrEqual(4e-7 * Math.max(1, Math.abs(s.value)));
    }
  });

  it("with no leaf in, every tap is the preview's trilinear at its voxel centre (a blend of preview samples)", () => {
    let fallbacks = 0;
    for (const p of points(200, 2)) {
      const d = detail(1, p, "brick");
      const b: Vec3 = [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];
      const brick = nvdbPartialBrickFillCpu(full, 1, preview, [b[0] & ~7, b[1] & ~7, b[2] & ~7]);
      expect(brick.fallback).toBe(d.fallback);
      if (!d.fallback) continue;
      fallbacks++;
      const l = [b[0] & 7, b[1] & 7, b[2] & 7];
      const tap = (k: number) => brick.values[l[0]! + (k & 1) + 9 * (l[1]! + ((k >> 1) & 1) + 9 * (l[2]! + (k >> 2)))]!;
      const u = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
      const lerp = (a: number, c: number, t: number) => a + (c - a) * t;
      const want = lerp(lerp(lerp(tap(0), tap(1), u[0]!), lerp(tap(2), tap(3), u[0]!), u[1]!), lerp(lerp(tap(4), tap(5), u[0]!), lerp(tap(6), tap(7), u[0]!), u[1]!), u[2]!);
      expect(Math.abs(d.value - want)).toBeLessThanOrEqual(1e-6);
      // Not the sample mode's preview read at p (a blend of blends differs from one trilinear of the preview).
    }
    expect(fallbacks).toBe(200);
  });

  it("fills a whole brick from the full grid exactly as the K3.2f fill twin when its leaves are in", () => {
    const origin: Vec3 = [-8, -8, 0];
    const brick = nvdbPartialBrickFillCpu(full, ALL, preview, origin);
    expect(brick.fallback).toBe(false);
    expect(Array.from(brick.values)).toEqual(Array.from(vdbBrickFillCpu(full, origin)));
  });

  it("a block whose own leaf is in but an apron leaf is not: the brick reads the preview, the sample rule the full grid", () => {
    // A block one of whose apron leaves sits at a higher address than its own: arrived just past its own leaf.
    let found: { origin: Vec3; arrived: number; all: number } | null = null;
    for (let x = -8; x < 24 && !found; x += 8)
      for (let y = -8; y < 16 && !found; y += 8)
        for (let z = 0; z < 24 && !found; z += 8) {
          const leaves = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => leafAddress(full, [x + 8 * (k & 1), y + 8 * ((k >> 1) & 1), z + 8 * (k >> 2)]));
          const own = leaves[0]!;
          if (own !== 0 && leaves.some((a) => a > own)) found = { origin: [x, y, z], arrived: own + 1, all: Math.max(...leaves) + 1 };
        }
    expect(found).not.toBeNull();
    const { origin, arrived, all } = found!;
    expect(nvdbPartialBrickArrived(full, arrived, origin)).toBe(false);
    expect(nvdbPartialBrickArrived(full, all - 1, origin)).toBe(false);
    expect(nvdbPartialBrickArrived(full, all, origin)).toBe(true);
    // A cell inside the block (taps in its own leaf only): the sample rule reads the full grid, the brick the preview.
    const p: Vec3 = [origin[0] + 3.25, origin[1] + 2.5, origin[2] + 4.75];
    const s = detail(arrived, p, "sample");
    const b = detail(arrived, p, "brick");
    expect(s.fallback).toBe(false);
    expect(b.fallback).toBe(true);
    expect(Math.abs(s.value - b.value)).toBeGreaterThan(1e-4);
    // Once the neighbour is in, the brick is the full grid's.
    const after = detail(all, p, "brick");
    expect(after.fallback).toBe(false);
    expect(Math.abs(after.value - s.value)).toBeLessThanOrEqual(4e-7);
  });

  it("uses the pool's affines when given (a transformed preview moves the brick's texels)", () => {
    const shifted = { worldToIndex: nvdbFileAffinesF32(preview).worldToIndex.map((v, i) => (i % 4 === 3 ? v + 1 : v)), indexToWorld: nvdbFileAffinesF32(preview).indexToWorld };
    const p: Vec3 = [2.5, 3.5, 6.5];
    const a = nvdbPartialSampleDetailCpu(full, 1, preview, p, { mode: "brick", space: "index", fullAffines: fa });
    const b = nvdbPartialSampleDetailCpu(full, 1, preview, p, { mode: "brick", space: "index", fullAffines: fa, previewAffines: shifted });
    expect(a.value).not.toBe(b.value);
  });

  it("rejects an unknown mode", () => {
    expect(() => nvdbPartialSampleDetailCpu(full, 1, preview, [0, 0, 0], { mode: "nearest" as never })).toThrow(/mode/);
  });
});
