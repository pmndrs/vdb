/**
 * K3.7c: `vdbLevelSetMesh`, the table-free surface-nets mesh of a level set.
 *
 * Oracles independent of the mesher:
 * - topology: edge counts over the triangle list (every undirected edge in exactly two triangles, opposite
 *   directions), Euler characteristic, the divergence-theorem volume;
 * - analytic sphere and torus level sets built here (clamped signed distance, interior tiles, class LevelSet);
 * - the trilinear field itself (`sampleTrilinearF32`) and the trace twin (`levelSetHit`), which share no code
 *   with the mesher beyond the value reader.
 */

import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  buildFromVdb,
  levelSetHit,
  parseVdb,
  sampleTrilinearF32,
  vdbBuildFromLeavesDetailed,
  vdbLevelSetMesh,
  vdbQuantize,
  VDB_FLOAT_LEAF_CODEC,
  type VDBLevelSetMesh,
} from "../../src/tools/internal.js";
import { VDBToolsError } from "../../src/tools/errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../../src/tools/nanovdb/bytes.js";

type V3 = [number, number, number];
const VOXEL = 0.05;

/** A narrow-band level set of `sdf` (index units in; values clamp(sdf * voxelSize, -bg, bg), interior tiles -bg). */
function buildLevelSet(sdf: (p: V3) => number, lo: V3, hi: V3, voxelSize = VOXEL, band = 3): Uint32Array {
  const bg = band * voxelSize;
  const leaves = [];
  const tiles = [];
  const a = lo.map((v) => Math.floor(v / 8) * 8) as V3;
  const b = hi.map((v) => Math.ceil(v / 8) * 8) as V3;
  for (let x = a[0]; x < b[0]; x += 8) {
    for (let y = a[1]; y < b[1]; y += 8) {
      for (let z = a[2]; z < b[2]; z += 8) {
        const values = new Float32Array(512);
        const valueMask = new Uint32Array(16);
        let active = 0;
        let inside = 0;
        for (let n = 0; n < 512; n++) {
          const d = sdf([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)]) * voxelSize;
          values[n] = Math.min(bg, Math.max(-bg, d));
          if (Math.abs(d) < bg) {
            valueMask[n >> 5]! |= 1 << (n & 31);
            active++;
          } else if (d < 0) inside++;
        }
        if (active > 0) leaves.push({ origin: [x, y, z] as V3, values, valueMask });
        else if (inside === 512) tiles.push({ origin: [x, y, z] as V3, dim: 8, value: -bg, active: false });
      }
    }
  }
  return vdbBuildFromLeavesDetailed(leaves, VDB_FLOAT_LEAF_CODEC, { voxelSize, background: bg, gridClass: "LevelSet", tiles }).image;
}

const C: V3 = [3.3, -2.6, 1.7];
const R = 21.5;
const sphereSdf = (p: V3) => Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R;
const SPHERE = buildLevelSet(sphereSdf, [-24, -30, -24], [30, 24, 30]);
const TOR_R = 16;
const TOR_r = 5.5;
const torusSdf = (p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - TOR_R, p[1]) - TOR_r;
const TORUS = buildLevelSet(torusSdf, [-28, -12, -28], [28, 12, 28]);
const SPHERE_FP8 = vdbQuantize(SPHERE, "fp8");
const SPHERE_HALF = vdbQuantize(SPHERE, "half");
const TORUS_FP8 = vdbQuantize(TORUS, "fp8");

interface Topology {
  V: number;
  E: number;
  F: number;
  /** Undirected edges not used by exactly two triangles of opposite direction. */
  badEdges: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  euler: number;
  /** Divergence-theorem volume of `positions` (the mesh's own space). */
  volume: number;
  /** Triangles of area below 1e-9 (in the mesh's units squared). */
  degenerate: number;
}

function topology(m: VDBLevelSetMesh): Topology {
  const n = m.vertexCount;
  let volume = 0;
  let degenerate = 0;
  const P = m.positions;
  // One key per directed edge: 2 * (min * n + max) + (a < b ? 0 : 1); sorted, equal undirected edges are adjacent.
  const keys = new Float64Array(3 * m.triangleCount);
  for (let t = 0; t < m.triangleCount; t++) {
    const i = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
    for (let e = 0; e < 3; e++) {
      const a = i[e]!;
      const b = i[(e + 1) % 3]!;
      keys[3 * t + e] = 2 * (Math.min(a, b) * n + Math.max(a, b)) + (a < b ? 0 : 1);
    }
    const p = i.map((k) => [P[3 * k]!, P[3 * k + 1]!, P[3 * k + 2]!]);
    const u = [p[1]![0]! - p[0]![0]!, p[1]![1]! - p[0]![1]!, p[1]![2]! - p[0]![2]!];
    const w = [p[2]![0]! - p[0]![0]!, p[2]![1]! - p[0]![1]!, p[2]![2]! - p[0]![2]!];
    const c = [u[1]! * w[2]! - u[2]! * w[1]!, u[2]! * w[0]! - u[0]! * w[2]!, u[0]! * w[1]! - u[1]! * w[0]!];
    if (0.5 * Math.hypot(c[0]!, c[1]!, c[2]!) < 1e-9) degenerate++;
    volume += (p[0]![0]! * c[0]! + p[0]![1]! * c[1]! + p[0]![2]! * c[2]!) / 6;
  }
  keys.sort();
  let edges = 0;
  let bad = 0;
  let boundary = 0;
  let nonManifold = 0;
  for (let k = 0; k < keys.length; ) {
    const und = Math.floor(keys[k]! / 2);
    let fwd = 0;
    let bwd = 0;
    for (; k < keys.length && Math.floor(keys[k]! / 2) === und; k++) {
      if (keys[k]! % 2 === 0) fwd++;
      else bwd++;
    }
    edges++;
    if (fwd === 1 && bwd === 1) continue;
    bad++;
    if (fwd + bwd === 1) boundary++;
    else nonManifold++;
  }
  return { V: n, E: edges, F: m.triangleCount, badEdges: bad, boundaryEdges: boundary, nonManifoldEdges: nonManifold, euler: n - edges + m.triangleCount, volume, degenerate };
}

const idx = (m: VDBLevelSetMesh, i: number): V3 => [m.positions[3 * i]!, m.positions[3 * i + 1]!, m.positions[3 * i + 2]!];

describe("vdbLevelSetMesh: topology (closed oriented 2-manifold)", () => {
  const sphere = vdbLevelSetMesh(SPHERE, { space: "index", normals: true });
  const sphereWorld = vdbLevelSetMesh(SPHERE);

  it("sphere: every edge in two triangles of opposite direction, Euler 2, no degenerate triangle", () => {
    const t = topology(sphere);
    console.log("K3.7c sphere", { vertices: t.V, triangles: t.F, edges: t.E, degenerate: t.degenerate, bytes: sphere.positions.byteLength + sphere.indices.byteLength + sphere.normals!.byteLength });
    expect(t.badEdges).toBe(0);
    expect(t.euler).toBe(2);
    expect(t.degenerate).toBe(0);
    expect(t.F).toBe(2 * t.V - 4); // a closed triangle mesh of genus 0
  });

  it("sphere: the signed volume is positive (outward normals) and within 3 % of 4/3 pi R^3", () => {
    const vIndex = topology(sphere).volume;
    const analytic = (4 / 3) * Math.PI * R ** 3;
    console.log("K3.7c sphere volume / analytic", vIndex / analytic);
    expect(vIndex).toBeGreaterThan(0);
    expect(Math.abs(vIndex / analytic - 1)).toBeLessThan(0.03);
    // World space: voxel 0.05, so the volume scales by 0.05^3.
    expect(topology(sphereWorld).volume / (analytic * VOXEL ** 3)).toBeCloseTo(vIndex / analytic, 5);
  });

  for (const [name, image] of [
    ["torus", TORUS],
    ["torus fp8", TORUS_FP8],
  ] as const) {
    it(`${name}: closed, oriented, Euler 0, volume 2 pi^2 R r^2 within 3 %`, () => {
      const m = vdbLevelSetMesh(image, { space: "index" });
      const t = topology(m);
      console.log(`K3.7c ${name}`, { vertices: t.V, triangles: t.F, degenerate: t.degenerate });
      expect(t.badEdges).toBe(0);
      expect(t.euler).toBe(0);
      expect(t.degenerate).toBe(0);
      expect(Math.abs(t.volume / (2 * Math.PI ** 2 * TOR_R * TOR_r ** 2) - 1)).toBeLessThan(0.03);
    });
  }

  for (const [name, image] of [
    ["sphere fp8", SPHERE_FP8],
    ["sphere half", SPHERE_HALF],
  ] as const) {
    it(`${name}: closed, oriented, Euler 2`, () => {
      const m = vdbLevelSetMesh(image, { space: "index" });
      const t = topology(m);
      console.log(`K3.7c ${name}`, { vertices: t.V, triangles: t.F, degenerate: t.degenerate });
      expect(t.badEdges).toBe(0);
      expect(t.euler).toBe(2);
      expect(t.volume).toBeGreaterThan(0);
    });
  }

  it("the sphere crosses leaf borders (cells with a corner in a neighbouring leaf), and stays watertight there", () => {
    let onBorder = 0;
    for (let i = 0; i < sphere.vertexCount; i++) {
      const p = idx(sphere, i);
      const r = p.map((x) => Math.floor(x) & 7);
      if (r.some((x) => x === 7)) onBorder++;
    }
    expect(onBorder).toBeGreaterThan(100);
    expect(topology(sphere).badEdges).toBe(0);
  });
});

describe("vdbLevelSetMesh: positions", () => {
  const m = vdbLevelSetMesh(SPHERE, { space: "index", normals: true });

  it("every vertex lies in a crossing cell, within 0.5 voxel of the trilinear zero set and of the analytic sphere", () => {
    let maxField = 0;
    let maxRadius = 0;
    let sumRadius = 0;
    for (let i = 0; i < m.vertexCount; i++) {
      const p = idx(m, i);
      const b = p.map(Math.floor) as V3;
      // The cell floor(p) .. floor(p) + 1 changes sign (a vertex on a cell face may belong to the neighbour: check both).
      const corners: number[] = [];
      for (let c = 0; c < 8; c++) corners.push(sampleTrilinearF32(SPHERE, [b[0] + (c & 1), b[1] + ((c >> 1) & 1), b[2] + ((c >> 2) & 1)]));
      expect(Math.min(...corners)).toBeLessThan(0);
      expect(Math.max(...corners)).toBeGreaterThanOrEqual(0);
      maxField = Math.max(maxField, Math.abs(sampleTrilinearF32(SPHERE, p)) / VOXEL);
      const dr = Math.abs(Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R);
      maxRadius = Math.max(maxRadius, dr);
      sumRadius += dr;
    }
    console.log("K3.7c sphere positions", { maxFieldVoxels: maxField, maxRadiusErrVoxels: maxRadius, meanRadiusErrVoxels: sumRadius / m.vertexCount });
    expect(maxField).toBeLessThan(0.5);
    expect(maxRadius).toBeLessThan(0.5);
  });

  it("trace twin: a ray along the normal toward each sampled vertex hits within 0.5 voxel of it", () => {
    let maxDist = 0;
    let checked = 0;
    for (let i = 0; i < m.vertexCount; i += 53) {
      const p = idx(m, i);
      const n: V3 = [m.normals![3 * i]!, m.normals![3 * i + 1]!, m.normals![3 * i + 2]!];
      const o: V3 = [p[0] + 3 * n[0], p[1] + 3 * n[1], p[2] + 3 * n[2]];
      const h = levelSetHit(SPHERE, o, [-n[0], -n[1], -n[2]], [0, 1e30], { sdfToIndex: 1 / VOXEL });
      expect(h.hit).toBe(true);
      maxDist = Math.max(maxDist, Math.abs(h.t - 3));
      checked++;
    }
    console.log("K3.7c trace cross-check", { checked, maxDistVoxels: maxDist });
    expect(checked).toBeGreaterThan(50);
    expect(maxDist).toBeLessThan(0.5);
  });

  it("normals are unit, radial within 3 degrees on the sphere, and point out (toward positive values)", () => {
    let maxAngle = 0;
    for (let i = 0; i < m.vertexCount; i++) {
      const p = idx(m, i);
      const n: V3 = [m.normals![3 * i]!, m.normals![3 * i + 1]!, m.normals![3 * i + 2]!];
      expect(Math.hypot(...n)).toBeCloseTo(1, 5);
      const r: V3 = [p[0] - C[0], p[1] - C[1], p[2] - C[2]];
      const cos = (n[0] * r[0] + n[1] * r[1] + n[2] * r[2]) / Math.hypot(...r);
      maxAngle = Math.max(maxAngle, (Math.acos(Math.min(1, cos)) * 180) / Math.PI);
    }
    console.log("K3.7c normals", { maxAngleDeg: maxAngle });
    expect(maxAngle).toBeLessThan(3);
  });

  it("triangle winding agrees with the normals (face normal . vertex normal > 0 on every triangle)", () => {
    for (let t = 0; t < m.triangleCount; t++) {
      const [a, b, c] = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
      const p = [idx(m, a), idx(m, b), idx(m, c)];
      const u = [0, 1, 2].map((k) => p[1]![k]! - p[0]![k]!);
      const w = [0, 1, 2].map((k) => p[2]![k]! - p[0]![k]!);
      const f = [u[1]! * w[2]! - u[2]! * w[1]!, u[2]! * w[0]! - u[0]! * w[2]!, u[0]! * w[1]! - u[1]! * w[0]!];
      const dot = [a, b, c].reduce((s, v) => s + f[0]! * m.normals![3 * v]! + f[1]! * m.normals![3 * v + 1]! + f[2]! * m.normals![3 * v + 2]!, 0);
      expect(dot).toBeGreaterThan(0);
    }
  });

  it("isoValue: iso = +0.5 voxel grows the sphere by 0.5 voxel on average", () => {
    const g = vdbLevelSetMesh(SPHERE, { space: "index", isoValue: 0.5 * VOXEL });
    let sum = 0;
    for (let i = 0; i < g.vertexCount; i++) {
      const p = idx(g, i);
      sum += Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R;
    }
    expect(sum / g.vertexCount).toBeGreaterThan(0.45);
    expect(sum / g.vertexCount).toBeLessThan(0.55);
    expect(topology(g).badEdges).toBe(0);
  });
});

/** A copy of `image` with a different index-to-world map (3x3 row-major linear part and translation). */
function withMap(image: Uint32Array, lin: number[], t: V3): Uint32Array {
  const out = new Uint32Array(image);
  const view = new DataView(out.buffer);
  const inv = invert3(lin);
  lin.forEach((x, i) => view.setFloat64(GRID_OFF_MAP + MAP_OFF_MATD + i * 8, x, true));
  inv.forEach((x, i) => view.setFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD + i * 8, x, true));
  t.forEach((x, i) => view.setFloat64(GRID_OFF_MAP + MAP_OFF_VECD + i * 8, x, true));
  return out;
}
function invert3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m as [number, number, number, number, number, number, number, number, number];
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const Cc = d * h - e * g;
  const det = a * A + b * B + c * Cc;
  return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), Cc, -(a * h - b * g), a * e - b * d].map((x) => x / det);
}

describe("vdbLevelSetMesh: the grid's affine", () => {
  // Rotation about (1, 2, 3)/sqrt(14) by 0.7 rad, then anisotropic scale (0.03, 0.05, 0.08), translation.
  const rot = (() => {
    const [x, y, z] = [1, 2, 3].map((v) => v / Math.sqrt(14)) as V3;
    const c = Math.cos(0.7);
    const s = Math.sin(0.7);
    const k = 1 - c;
    return [c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k];
  })();
  const scale = [0.03, 0.05, 0.08];
  const lin = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => rot[r * 3 + c]! * scale[c]!));
  const T: V3 = [10, -4, 2.5];
  const image = withMap(SPHERE, lin, T);

  it("world positions = the map applied to the index-space mesh (rotation + anisotropic scale)", () => {
    const a = vdbLevelSetMesh(image, { space: "index" });
    const w = vdbLevelSetMesh(image, { space: "world" });
    expect(w.vertexCount).toBe(a.vertexCount);
    expect(Array.from(w.indices)).toEqual(Array.from(a.indices));
    let maxErr = 0;
    for (let i = 0; i < a.vertexCount; i++) {
      const p = idx(a, i);
      for (let r = 0; r < 3; r++) {
        const expected = lin[r * 3]! * p[0] + lin[r * 3 + 1]! * p[1] + lin[r * 3 + 2]! * p[2] + T[r]!;
        maxErr = Math.max(maxErr, Math.abs(w.positions[3 * i + r]! - expected));
      }
    }
    expect(maxErr).toBeLessThan(1e-5);
    expect(topology(w).badEdges).toBe(0);
    expect(topology(w).volume).toBeGreaterThan(0);
  });

  it("world normals are W^T g: they follow an ellipsoid's normal (chain rule), not W g", () => {
    const w = vdbLevelSetMesh(image, { space: "world", normals: true });
    const a = vdbLevelSetMesh(image, { space: "index" });
    const Winv = invert3(lin);
    let maxAngle = 0;
    for (let i = 0; i < w.vertexCount; i += 7) {
      const p = idx(a, i);
      const g = [p[0] - C[0], p[1] - C[1], p[2] - C[2]]; // index-space radial = gradient direction
      const n = [0, 1, 2].map((c) => Winv[c]! * g[0]! + Winv[3 + c]! * g[1]! + Winv[6 + c]! * g[2]!);
      const got = [w.normals![3 * i]!, w.normals![3 * i + 1]!, w.normals![3 * i + 2]!];
      const cos = (n[0]! * got[0]! + n[1]! * got[1]! + n[2]! * got[2]!) / (Math.hypot(...n) * Math.hypot(...got));
      maxAngle = Math.max(maxAngle, (Math.acos(Math.min(1, cos)) * 180) / Math.PI);
    }
    expect(maxAngle).toBeLessThan(4);
  });

  it("a mirrored map (negative determinant) keeps the winding outward in world space", () => {
    const mirror = withMap(SPHERE, [-0.05, 0, 0, 0, 0.05, 0, 0, 0, 0.05], [1, 2, 3]);
    const w = vdbLevelSetMesh(mirror);
    const t = topology(w);
    expect(t.badEdges).toBe(0);
    expect(t.volume).toBeGreaterThan(0);
    expect(t.volume / ((4 / 3) * Math.PI * R ** 3 * VOXEL ** 3)).toBeGreaterThan(0.97);
  });
});

describe("vdbLevelSetMesh: options and errors", () => {
  it("bbox clips to whole cells: the mesh is open there, every vertex inside, and fewer triangles", () => {
    const full = vdbLevelSetMesh(SPHERE, { space: "index" });
    const half = vdbLevelSetMesh(SPHERE, { space: "index", bbox: { min: [-30, -30, -30], max: [3, 30, 30] } });
    expect(half.triangleCount).toBeGreaterThan(0);
    expect(half.triangleCount).toBeLessThan(full.triangleCount);
    for (let i = 0; i < half.vertexCount; i++) expect(idx(half, i)[0]).toBeLessThanOrEqual(3);
    const t = topology(half);
    expect(t.boundaryEdges).toBeGreaterThan(0);
    expect(t.nonManifoldEdges).toBe(0);
  });

  it("is deterministic and a pure function of the image", () => {
    const a = vdbLevelSetMesh(SPHERE);
    const b = vdbLevelSetMesh(new Uint32Array(SPHERE));
    expect(Array.from(b.indices)).toEqual(Array.from(a.indices));
    expect(Array.from(b.positions)).toEqual(Array.from(a.positions));
  });

  it("throws VDBToolsError with a code on bad input", () => {
    const code = (fn: () => unknown) => {
      try {
        fn();
      } catch (e) {
        expect(e).toBeInstanceOf(VDBToolsError);
        return (e as VDBToolsError).code;
      }
      return "no throw";
    };
    expect(code(() => vdbLevelSetMesh(new Float32Array(10) as never))).toBe("VDB_BAD_IMAGE");
    expect(code(() => vdbLevelSetMesh(new Uint32Array(64)))).toBe("VDB_BAD_IMAGE");
    expect(code(() => vdbLevelSetMesh(SPHERE, { isoValue: Number.NaN }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMesh(SPHERE, { isoValue: 1 }))).toBe("VDB_BAD_OPTION"); // outside the band
    expect(code(() => vdbLevelSetMesh(SPHERE, { space: "uv" as never }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMesh(SPHERE, { bbox: { min: [5, 0, 0], max: [1, 1, 1] } }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMesh(SPHERE, { bbox: { min: [0.5, 0, 0], max: [1, 1, 1] } }))).toBe("VDB_BAD_OPTION");
  });
});

const TEAPOT = new URL("../../../../fixtures/vdb-samples/utahteapot.vdb", import.meta.url);

describe.skipIf(!existsSync(TEAPOT))("vdbLevelSetMesh: utahteapot.vdb (asset)", () => {
  it("meshes the teapot: oriented, almost entirely 2-manifold, vertices on the zero set", () => {
    const b = readFileSync(TEAPOT);
    const grid = parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float")!;
    const image = buildFromVdb(grid);
    const m = vdbLevelSetMesh(image, { space: "index", normals: true });
    const t = topology(m);
    const bytes = m.positions.byteLength + m.indices.byteLength + m.normals!.byteLength;
    console.log("K3.7c teapot", { vertices: t.V, triangles: t.F, edges: t.E, euler: t.euler, boundaryEdges: t.boundaryEdges, nonManifoldEdges: t.nonManifoldEdges, degenerate: t.degenerate, bytes });
    const sdfToIndex = 1 / grid.transform.voxelSize[0];
    let maxField = 0;
    for (let i = 0; i < m.vertexCount; i += 11) maxField = Math.max(maxField, Math.abs(sampleTrilinearF32(image, idx(m, i))) * sdfToIndex);
    console.log("K3.7c teapot max |field| in voxels", maxField);
    expect(t.V).toBeGreaterThan(1000);
    expect(t.boundaryEdges).toBe(0);
    expect(t.nonManifoldEdges / t.E).toBeLessThan(0.001);
    expect(t.volume).toBeGreaterThan(0);
    expect(maxField).toBeLessThan(0.5);
  }, 400_000);
});
