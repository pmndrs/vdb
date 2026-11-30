/**
 * K3.7c-b2: the decimator's options (`creases`, `repair`, `bound: 'hard'`), its triangle cache and its counts.
 *
 * Oracles independent of the decimator (`mesh-measure.ts`): distances to the trilinear zero set on a lattice finer
 * than the decimator's, mesh-to-mesh distances, edge counts, connected components and Euler numbers of shapes whose
 * topology is known, and the bytes K3.7c-b's decimator made (digests taken from that code before this change).
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  buildFromVdb,
  parseVdb,
  vdbLevelSetMesh,
  vdbLevelSetMeshChunks,
  vdbLevelSetMeshDecimate,
  vdbLevelSetMeshDecimateStats,
  vdbLevelSetMeshHardBound,
  vdbQuantize,
  type VDBLevelSetMesh,
} from "../../src/tools/internal.js";
import { VDBToolsError } from "../../src/tools/errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD } from "../../src/tools/nanovdb/bytes.js";
import { boundaryEdgeKeys, buildLevelSet, fieldReader, indexPositions, meshError, pointsToMesh, surfaceDistance, topology, type V3 } from "./mesh-measure.js";

const SPHERE = buildLevelSet((p: V3) => Math.hypot(p[0] - 3.3, p[1] + 2.6, p[2] - 1.7) - 21.5, [-24, -30, -24], [30, 24, 30]);
const TORUS = buildLevelSet((p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - 16, p[1]) - 5.5, [-28, -12, -28], [28, 12, 28]);
const boxSdf = (p: V3, c: V3, h: V3): number => {
  const q = [Math.abs(p[0] - c[0]) - h[0], Math.abs(p[1] - c[1]) - h[1], Math.abs(p[2] - c[2]) - h[2]];
  return Math.hypot(Math.max(q[0]!, 0), Math.max(q[1]!, 0), Math.max(q[2]!, 0)) + Math.min(Math.max(q[0]!, q[1]!, q[2]!), 0);
};
const BOX = buildLevelSet((p) => boxSdf(p, [0, 0, 0], [12.3, 9.6, 14.4]), [-20, -16, -20], [20, 16, 20]);
const WIRE = buildLevelSet((p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - 5.2, p[1]) - 1.05, [-16, -8, -16], [16, 8, 16]);
const TEAPOT = new URL("../../../../fixtures/vdb-samples/utahteapot.vdb", import.meta.url);
const TEAPOT_CLIP = { min: [-480, -80, -48], max: [-420, 72, 48] } as const;
const loadTeapot = (): Uint32Array => {
  const b = readFileSync(TEAPOT);
  return buildFromVdb(parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float")!);
};

const EPS = 0.1;
/** Between the sample points of `bound: 'sampled'` (see mesh-decimate.test.ts). */
const SLACK = 1.06;

const bytes = (a: ArrayBufferView): Buffer => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
const sameMesh = (a: VDBLevelSetMesh, b: VDBLevelSetMesh): boolean =>
  bytes(a.positions).equals(bytes(b.positions)) && bytes(a.indices).equals(bytes(b.indices)) && (a.normals === undefined ? b.normals === undefined : bytes(a.normals).equals(bytes(b.normals!)));
const digest = (meshes: VDBLevelSetMesh[]): string => {
  const h = createHash("sha256");
  for (const m of meshes) {
    h.update(bytes(m.positions));
    h.update(bytes(m.indices));
    if (m.normals) h.update(bytes(m.normals));
  }
  return h.digest("hex").slice(0, 16);
};
/** Points on a lattice over every triangle (index space), for a mesh-to-mesh distance. */
function surfacePoints(P: Float64Array, m: VDBLevelSetMesh, spacing = 0.5): Float64Array {
  const out: number[] = [];
  for (let t = 0; t < m.triangleCount; t++) {
    const [a, b, c] = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
    const at = (v: number, k: number): number => P[3 * v + k]!;
    const longest = Math.max(
      Math.hypot(at(a, 0) - at(b, 0), at(a, 1) - at(b, 1), at(a, 2) - at(b, 2)),
      Math.hypot(at(a, 0) - at(c, 0), at(a, 1) - at(c, 1), at(a, 2) - at(c, 2)),
      Math.hypot(at(b, 0) - at(c, 0), at(b, 1) - at(c, 1), at(b, 2) - at(c, 2)),
    );
    const div = Math.max(1, Math.ceil(longest / spacing));
    for (let i = 0; i <= div; i++) {
      for (let j = 0; j <= div - i; j++) {
        const k = div - i - j;
        for (let x = 0; x < 3; x++) out.push((i * at(a, x) + j * at(b, x) + k * at(c, x)) / div);
      }
    }
  }
  return Float64Array.from(out);
}
/** How far two meshes are from each other, both ways (index space, voxels). */
function hausdorff(image: Uint32Array, a: VDBLevelSetMesh, b: VDBLevelSetMesh): number {
  const pa = indexPositions(image, a);
  const pb = indexPositions(image, b);
  return Math.max(pointsToMesh(surfacePoints(pa, a), b, pb).max, pointsToMesh(surfacePoints(pb, b), a, pa).max);
}
/** Connected components of the triangles (joined through shared vertex ids), and each one's Euler number. */
function components(m: VDBLevelSetMesh): number[] {
  const parent = Int32Array.from({ length: m.vertexCount }, (_, i) => i);
  const find = (i: number): number => {
    while (parent[i]! !== i) i = parent[i] = parent[parent[i]!]!;
    return i;
  };
  for (let t = 0; t < m.triangleCount; t++) {
    parent[find(m.indices[3 * t + 1]!)] = find(m.indices[3 * t]!);
    parent[find(m.indices[3 * t + 2]!)] = find(m.indices[3 * t]!);
  }
  const parts = new Map<number, { v: Set<number>; e: Set<string>; f: number }>();
  for (let t = 0; t < m.triangleCount; t++) {
    const root = find(m.indices[3 * t]!);
    let part = parts.get(root);
    if (!part) parts.set(root, (part = { v: new Set(), e: new Set(), f: 0 }));
    part.f++;
    for (let e = 0; e < 3; e++) {
      const x = m.indices[3 * t + e]!;
      const y = m.indices[3 * t + ((e + 1) % 3)]!;
      part.v.add(x);
      part.e.add(`${Math.min(x, y)},${Math.max(x, y)}`);
    }
  }
  return [...parts.values()].map((p) => p.v.size - p.e.size + p.f).sort((x, y) => x - y);
}
/** Every output position is an input position (as a set: `repair` may repeat one). */
function expectPositionsFromInput(out: VDBLevelSetMesh, input: VDBLevelSetMesh): void {
  const key = (m: VDBLevelSetMesh, i: number): string => bytes(m.positions.subarray(3 * i, 3 * i + 3)).toString("hex") + (m.normals ? bytes(m.normals.subarray(3 * i, 3 * i + 3)).toString("hex") : "");
  const have = new Set<string>();
  for (let i = 0; i < input.vertexCount; i++) have.add(key(input, i));
  for (let i = 0; i < out.vertexCount; i++) expect(have.has(key(out, i)), `vertex ${i}`).toBe(true);
}

describe("vdbLevelSetMeshDecimate: defaults are K3.7c-b's bytes; the cache is pure speed", () => {
  it("default options give the bytes K3.7c-b made (digests from that code)", () => {
    const fp8 = vdbQuantize(TORUS, "fp8");
    const got: Record<string, string> = {
      sphere: digest([vdbLevelSetMeshDecimate(SPHERE, vdbLevelSetMesh(SPHERE, { space: "index", normals: true }))]),
      sphereWorld05: digest([vdbLevelSetMeshDecimate(SPHERE, vdbLevelSetMesh(SPHERE), { error: 0.5 })]),
      sphereTarget: digest([vdbLevelSetMeshDecimate(SPHERE, vdbLevelSetMesh(SPHERE), { targetTriangles: 9000 })]),
      torus: digest([vdbLevelSetMeshDecimate(TORUS, vdbLevelSetMesh(TORUS, { space: "index" }))]),
      torusFp8: digest([vdbLevelSetMeshDecimate(fp8, vdbLevelSetMesh(fp8, { space: "index" }))]),
      box: digest([vdbLevelSetMeshDecimate(BOX, vdbLevelSetMesh(BOX, { space: "index", normals: true }))]),
      sphereChunks: digest([...vdbLevelSetMeshChunks(SPHERE, { normals: true, chunkSize: 21 })].map((c) => vdbLevelSetMeshDecimate(SPHERE, c))),
    };
    expect(got).toEqual({
      sphere: "dd7bbfb59673ee17",
      sphereWorld05: "5c347daec5e8e05e",
      sphereTarget: "bbb808480251bcdc",
      torus: "48168d2a8db8174e",
      torusFp8: "751c2e90904de0cb",
      box: "8c62453e75517233",
      sphereChunks: "7359a24ef6e858b0",
    });
    // Explicit defaults are the defaults.
    const input = vdbLevelSetMesh(BOX, { space: "index", normals: true });
    expect(digest([vdbLevelSetMeshDecimate(BOX, input, { creases: false, repair: false, bound: "sampled" })])).toBe("8c62453e75517233");
  }, 600_000);

  it.skipIf(!existsSync(TEAPOT))("the clipped teapot too (asset)", () => {
    const image = loadTeapot();
    expect(digest([vdbLevelSetMeshDecimate(image, vdbLevelSetMesh(image, { space: "index", normals: true, bbox: TEAPOT_CLIP }))])).toBe("554f640a9109e98d");
  }, 600_000);

  it("the triangle cache changes the counts, not the mesh; the counts add up", () => {
    const rows: Record<string, unknown>[] = [];
    for (const [name, image, options] of [
      ["sphere", SPHERE, {}],
      ["box", BOX, {}],
      ["box, creases", BOX, { creases: true }],
      ["wire, repair", WIRE, { repair: true }],
      ["torus, hard", TORUS, { bound: "hard" }],
    ] as const) {
      const input = vdbLevelSetMesh(image, { space: "index", normals: true });
      const off = vdbLevelSetMeshDecimateStats(image, input, { ...options, cache: false });
      const on = vdbLevelSetMeshDecimateStats(image, input, options);
      expect(sameMesh(on.mesh, off.mesh), name).toBe(true);
      expect(sameMesh(on.mesh, vdbLevelSetMeshDecimate(image, input, options)), name).toBe(true);
      for (const s of [on.stats, off.stats]) {
        expect(s.tried, name).toBe(s.accepted + s.rejectedTopology + s.rejectedShape + s.rejectedBound);
        expect(input.triangleCount - on.mesh.triangleCount, name).toBe(2 * s.accepted);
      }
      expect(on.stats.tried, name).toBe(off.stats.tried);
      expect(on.stats.accepted, name).toBe(off.stats.accepted);
      expect(off.stats.triangleCacheHits, name).toBe(0);
      expect(on.stats.triangleChecks + on.stats.triangleCacheHits, name).toBe(off.stats.triangleChecks);
      expect(on.stats.fieldSamples, name).toBeLessThanOrEqual(off.stats.fieldSamples);
      rows.push({ name, triangles: on.mesh.triangleCount, tried: on.stats.tried, accepted: on.stats.accepted, checks: [off.stats.triangleChecks, on.stats.triangleChecks], samples: [off.stats.fieldSamples, on.stats.fieldSamples] });
    }
    console.log("K3.7c-b2 cache", rows);
    // The box proposes the same crease triangles again and again: a real share of its checks come from the cache.
    const box = vdbLevelSetMeshDecimateStats(BOX, vdbLevelSetMesh(BOX, { space: "index" }));
    expect(box.stats.triangleCacheHits).toBeGreaterThan(0.2 * box.stats.triangleChecks);
    // The cost of the sphere, in field samples per collapse made (300 before the cache and the sample order).
    const sphere = vdbLevelSetMeshDecimateStats(SPHERE, vdbLevelSetMesh(SPHERE, { space: "index" }));
    expect(sphere.stats.fieldSamples / sphere.stats.accepted).toBeLessThan(240);
  }, 600_000);

  it("throws VDB_BAD_OPTION on a bad creases, repair or bound", () => {
    const input = vdbLevelSetMesh(SPHERE);
    for (const options of [{ creases: 1 }, { repair: "yes" }, { bound: "exact" }, { bound: true }]) {
      let code = "no throw";
      try {
        vdbLevelSetMeshDecimate(SPHERE, input, options as never);
      } catch (e) {
        expect(e).toBeInstanceOf(VDBToolsError);
        code = (e as VDBToolsError).code;
      }
      expect(code, JSON.stringify(options)).toBe("VDB_BAD_OPTION");
    }
  });
});

describe("vdbLevelSetMeshDecimate: creases", () => {
  it("box: rows along the sharp edges merge, and the surface stays where the input mesh was", () => {
    const input = vdbLevelSetMesh(BOX, { space: "index", normals: true });
    const plain = vdbLevelSetMeshDecimate(BOX, input, { error: EPS });
    const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(BOX, input, { error: EPS, creases: true });
    const e0 = meshError(BOX, input);
    const e = meshError(BOX, out);
    const t = topology(out);
    const moved = hausdorff(BOX, input, out);
    console.log("K3.7c-b2 box creases", { triangles: [input.triangleCount, plain.triangleCount, out.triangleCount], max: [e0.max, e.max], rms: [e0.rms, e.rms], moved, inPlane: stats.acceptedInPlane, accepted: stats.accepted });
    // 23 % without the option; 6.2 % with it.
    expect(plain.triangleCount).toBeGreaterThan(input.triangleCount * 0.2);
    expect(out.triangleCount).toBeLessThan(input.triangleCount * 0.08);
    expect(t.boundaryEdges + t.nonManifoldEdges + t.duplicateTriangles + t.degenerate).toBe(0);
    expect(t.euler).toBe(2);
    expect(e.folded).toBe(0);
    expect(e.foldedVsNormals).toBe(0);
    // The bound is not loosened: nothing is farther from the level set than before (the input's edge triangles
    // are the worst, and they are where they were), to within 1 % of the bound.
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS * SLACK, e0.max) + 0.01 * EPS);
    expect(Math.abs(t.volume / topology(input).volume - 1)).toBeLessThan(0.01);
    expect(stats.acceptedInPlane).toBeGreaterThan(0.9 * stats.accepted);
    expectPositionsFromInput(out, input);
    // The few collapses the field accepted (near the corners) may move the surface, within the bound.
    expect(stats.accepted - stats.acceptedInPlane).toBeLessThan(100);
    expect(moved).toBeLessThan(EPS);
  }, 600_000);

  it("a mesh off its level set moves by at most 1 % of the bound: flat faces merge, a curved surface does not", () => {
    // Against the wrong level every point is half a voxel off, so the field accepts nothing: only collapses that
    // keep the surface where it is may happen (the rule K3.7c-b tried, 'no worse than the triangles replaced',
    // let such a mesh collapse to 13 %, wherever it was).
    const isoValue = 0.5 * 0.05;
    for (const [name, image, most] of [
      ["sphere", SPHERE, 0.999],
      ["box", BOX, 0.2],
    ] as const) {
      const input = vdbLevelSetMesh(image, { space: "index", isoValue });
      const out = vdbLevelSetMeshDecimate(image, input, { error: EPS, creases: true });
      const moved = hausdorff(image, input, out);
      console.log(`K3.7c-b2 creases, wrong level, ${name}`, { triangles: [input.triangleCount, out.triangleCount], moved });
      expect(moved, name).toBeLessThanOrEqual(0.01 * EPS * 1.05);
      if (most < 0.5) expect(out.triangleCount, name).toBeLessThan(input.triangleCount * most);
      else expect(out.triangleCount, name).toBeGreaterThan(input.triangleCount * most);
      expect(topology(out).boundaryEdges + topology(out).nonManifoldEdges, name).toBe(0);
    }
  }, 600_000);

  it("the drift adds up from the input mesh, not from the last collapse (a nearly flat cap)", () => {
    // A sphere of radius 1500 voxels: a neighbour is ~0.0003 voxel off a triangle's plane, so a few collapses fit
    // in 1 % of the bound and no more. Decimated against the wrong level, so only that rule can accept.
    const cap = buildLevelSet((p: V3) => Math.hypot(p[0], p[1] + 1500, p[2]) - 1500, [-24, -8, -24], [24, 8, 24]);
    const isoValue = 0.5 * 0.05;
    // Clipped well inside the grid: at the grid's own border the field jumps to the background.
    const input = vdbLevelSetMesh(cap, { space: "index", isoValue, bbox: { min: [-16, -8, -16], max: [16, 8, 16] } });
    const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(cap, input, { error: EPS, creases: true, isoValue: 0 });
    const moved = hausdorff(cap, input, out);
    console.log("K3.7c-b2 creases, cap", { triangles: [input.triangleCount, out.triangleCount], moved, inPlane: stats.acceptedInPlane });
    expect(stats.acceptedInPlane).toBeGreaterThan(50);
    expect(stats.accepted).toBe(stats.acceptedInPlane);
    expect(moved).toBeLessThanOrEqual(0.01 * EPS * 1.05);
    expect(boundaryEdgeKeys(out)).toEqual(boundaryEdgeKeys(input));
  }, 600_000);

  it("smooth shapes: the same bound, about the same mesh", () => {
    for (const [name, image] of [
      ["sphere", SPHERE],
      ["torus", TORUS],
    ] as const) {
      const input = vdbLevelSetMesh(image, { space: "index" });
      const plain = vdbLevelSetMeshDecimate(image, input, { error: EPS });
      const out = vdbLevelSetMeshDecimate(image, input, { error: EPS, creases: true });
      const e = meshError(image, out);
      expect(e.max, name).toBeLessThanOrEqual(EPS * SLACK + 0.01 * EPS);
      expect(e.folded, name).toBe(0);
      expect(Math.abs(out.triangleCount / plain.triangleCount - 1), name).toBeLessThan(0.02);
      expect(topology(out).boundaryEdges + topology(out).nonManifoldEdges, name).toBe(0);
    }
  }, 600_000);
});

describe("vdbLevelSetMeshDecimate: repair", () => {
  /**
   * Two boxes that meet along an edge through the middle of a column of cells (x = y = 0.5), `gap` voxels apart
   * (negative: they overlap). Each cell of the column has two corners inside (one per box) and two outside, so the
   * mesher joins the boxes along the column whatever the gap: a saddle edge per cell face.
   */
  const twoBoxes = (gap: number): Uint32Array =>
    buildLevelSet((p: V3) => Math.min(boxSdf(p, [-4.5 - gap / 2, -4.5 - gap / 2, 0.5], [5, 5, 6.2]), boxSdf(p, [5.5 + gap / 2, 5.5 + gap / 2, 0.5], [5, 5, 6.2])), [-16, -16, -16], [16, 16, 16]);
  /** The same grid with x mirrored in its map (index-space triangles of a world mesh then face inward). */
  const mirrored = (image: Uint32Array): Uint32Array => {
    const out = image.slice();
    const view = new DataView(out.buffer);
    view.setFloat64(GRID_OFF_MAP + MAP_OFF_MATD, -view.getFloat64(GRID_OFF_MAP + MAP_OFF_MATD, true), true);
    view.setFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD, -view.getFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD, true), true);
    return out;
  };

  it("saddle edges are split by the field's side: two solids come apart, a bridge stays one solid", () => {
    for (const [name, gap, parts, space] of [
      ["apart by 0.4 voxel", 0.4, [2, 2], "index"],
      ["overlapping by 0.4 voxel", -0.4, [2], "index"],
      ["apart, world space with a mirrored map", 0.4, [2, 2], "mirrored"],
      ["overlapping, world space with a mirrored map", -0.4, [2], "mirrored"],
    ] as const) {
      const image = space === "mirrored" ? mirrored(twoBoxes(gap)) : twoBoxes(gap);
      const input = vdbLevelSetMesh(image, { space: space === "mirrored" ? "world" : "index", normals: true });
      const t0 = topology(input);
      // No collapses: only the split.
      const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(image, input, { repair: true, targetTriangles: input.triangleCount });
      const t = topology(out);
      console.log(`K3.7c-b2 repair, boxes ${name}`, { saddleEdges: t0.nonManifoldEdges, stats: { split: stats.saddleEdgesSplit, left: stats.saddleEdgesLeft, added: stats.verticesAdded }, components: [components(input), components(out)] });
      expect(t0.nonManifoldEdges, name).toBeGreaterThan(8);
      expect(components(input), name).toEqual([components(input)[0]!]);
      expect(stats.saddleEdgesSplit, name).toBe(t0.nonManifoldEdges);
      expect(stats.saddleEdgesLeft, name).toBe(0);
      expect(t.nonManifoldEdges, name).toBe(0);
      expect(t.boundaryEdges + t.duplicateTriangles + t.degenerate, name).toBe(0);
      // The shapes' own topology: two closed surfaces of genus 0, or one.
      expect(components(out), name).toEqual(parts);
      // Same triangles on the same positions, in the same order; the copies come after the input's vertices.
      expect(out.triangleCount, name).toBe(input.triangleCount);
      expect(out.vertexCount, name).toBe(input.vertexCount + stats.verticesAdded);
      expect(bytes(out.positions.subarray(0, 3 * input.vertexCount)).equals(bytes(input.positions)), name).toBe(true);
      for (let i = 0; i < out.indices.length; i++) {
        expect(bytes(out.positions.subarray(3 * out.indices[i]!, 3 * out.indices[i]! + 3)).equals(bytes(input.positions.subarray(3 * input.indices[i]!, 3 * input.indices[i]! + 3)))).toBe(true);
      }
      expectPositionsFromInput(out, input);
      // Without the option the edges stay (K3.7c-b).
      expect(topology(vdbLevelSetMeshDecimate(image, input, { targetTriangles: input.triangleCount })).nonManifoldEdges, name).toBe(t0.nonManifoldEdges);
    }
  }, 600_000);

  it("wire torus: 24 saddle edges and 48 triangles facing against the field go; still one closed torus within the bound", () => {
    const input = vdbLevelSetMesh(WIRE, { space: "index", normals: true });
    const t0 = topology(input);
    const e0 = meshError(WIRE, input);
    const plain = vdbLevelSetMeshDecimate(WIRE, input, { error: EPS });
    const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(WIRE, input, { error: EPS, repair: true });
    const t = topology(out);
    const e = meshError(WIRE, out);
    console.log("K3.7c-b2 repair, wire", { triangles: [input.triangleCount, plain.triangleCount, out.triangleCount], saddle: [t0.nonManifoldEdges, t.nonManifoldEdges], folded: [e0.folded, meshError(WIRE, plain).folded, e.folded], max: [e0.max, e.max], stats });
    expect(t0.nonManifoldEdges).toBe(24);
    expect(e0.folded).toBe(48);
    expect(stats.saddleEdgesSplit).toBe(24);
    expect(stats.foldedTriangles).toBe(48);
    expect(t.nonManifoldEdges).toBe(0);
    expect(t.boundaryEdges + t.duplicateTriangles + t.degenerate).toBe(0);
    expect(components(out)).toEqual([0]);
    expect(e.folded).toBe(0);
    expect(out.triangleCount).toBeLessThan(plain.triangleCount);
    // Nothing new leaves the bound (the input's own saddle triangles are 0.42 voxel off).
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS * SLACK, e0.max));
    expect(Math.sign(t.volume)).toBe(1);
    expectPositionsFromInput(out, input);
    // Two runs are the same bytes.
    expect(sameMesh(out, vdbLevelSetMeshDecimate(WIRE, input, { error: EPS, repair: true }))).toBe(true);
  }, 600_000);

  it("a mesh without saddle edges or folds is decimated as without the option", () => {
    const input = vdbLevelSetMesh(SPHERE, { space: "index", normals: true });
    const { mesh, stats } = vdbLevelSetMeshDecimateStats(SPHERE, input, { repair: true });
    expect(stats.saddleEdgesSplit + stats.saddleEdgesLeft + stats.verticesAdded + stats.foldedTriangles).toBe(0);
    expect(sameMesh(mesh, vdbLevelSetMeshDecimate(SPHERE, input))).toBe(true);
  }, 600_000);

  it.skipIf(!existsSync(TEAPOT))("clipped teapot (asset): the 11 saddle edges go, the clip boundary stays, fewer folds", () => {
    const image = loadTeapot();
    const input = vdbLevelSetMesh(image, { space: "index", normals: true, bbox: TEAPOT_CLIP });
    const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(image, input, { error: EPS, repair: true });
    const t = topology(out);
    const e0 = meshError(image, input, { spacing: 0.25 });
    const e = meshError(image, out, { spacing: 0.25 });
    console.log("K3.7c-b2 repair, teapot clip", { triangles: [input.triangleCount, out.triangleCount], folded: [e0.folded, e.folded], max: [e0.max, e.max], stats });
    expect(topology(input).nonManifoldEdges).toBe(11);
    expect(stats.saddleEdgesSplit).toBe(11);
    expect(t.nonManifoldEdges).toBe(0);
    expect(t.duplicateTriangles + t.degenerate).toBe(0);
    expect(boundaryEdgeKeys(out)).toEqual(boundaryEdgeKeys(input));
    expect(e0.folded).toBe(16);
    expect(e.folded).toBeLessThanOrEqual(4);
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS, e0.max) * SLACK);
    expectPositionsFromInput(out, input);
  }, 600_000);
});

/** The triangles of `out` that are not triangles of `input` (by the positions of their corners). */
function madeTriangles(out: VDBLevelSetMesh, input: VDBLevelSetMesh): VDBLevelSetMesh {
  const key = (m: VDBLevelSetMesh, t: number): string => [0, 1, 2].map((k) => bytes(m.positions.subarray(3 * m.indices[3 * t + k]!, 3 * m.indices[3 * t + k]! + 3)).toString("hex")).join();
  const have = new Set<string>();
  for (let t = 0; t < input.triangleCount; t++) have.add(key(input, t));
  const indices: number[] = [];
  for (let t = 0; t < out.triangleCount; t++) if (!have.has(key(out, t))) indices.push(out.indices[3 * t]!, out.indices[3 * t + 1]!, out.indices[3 * t + 2]!);
  return { ...out, indices: Uint32Array.from(indices), triangleCount: indices.length / 3 };
}

describe("vdbLevelSetMeshDecimate: bound 'hard'", () => {
  it("every point is within the bound: measured on a 0.05-voxel lattice, with no allowance", () => {
    const fp8 = vdbQuantize(TORUS, "fp8");
    const rows: Record<string, unknown>[] = [];
    for (const [name, image, error] of [
      ["sphere", SPHERE, 0.1],
      ["torus", TORUS, 0.1],
      ["torus Fp8", fp8, 0.1],
      ["torus, 0.3", TORUS, 0.3],
      ["torus Fp8, 0.05", fp8, 0.05],
      ["box", BOX, 0.1],
    ] as const) {
      const input = vdbLevelSetMesh(image, { space: "index" });
      const sampled = vdbLevelSetMeshDecimate(image, input, { error });
      const { mesh: out, stats } = vdbLevelSetMeshDecimateStats(image, input, { error, bound: "hard" });
      // The guarantee is about the triangles the decimation made (input triangles stay as they are).
      const e = meshError(image, madeTriangles(out, input), { spacing: 0.05 });
      const es = meshError(image, madeTriangles(sampled, input), { spacing: 0.05 });
      const t = topology(out);
      rows.push({ name, error, triangles: [input.triangleCount, sampled.triangleCount, out.triangleCount], max: [es.max, e.max], samples: stats.fieldSamples, cells: stats.cellBounds });
      expect(e.max, name).toBeLessThanOrEqual(error);
      expect(e.folded, name).toBe(0);
      expect(t.boundaryEdges + t.nonManifoldEdges + t.duplicateTriangles, name).toBe(0);
      expect(out.triangleCount, name).toBeLessThan(input.triangleCount * (error < 0.1 ? 0.95 : 0.6));
      // Conservative: never fewer triangles than the sampled bound leaves.
      expect(out.triangleCount, name).toBeGreaterThanOrEqual(sampled.triangleCount);
      expect(stats.cellBounds, name).toBeGreaterThan(0);
    }
    console.log("K3.7c-b2 hard bound", rows);
    // What the option is for: the sampled bound reads over its setting between samples on the Fp8 torus.
    const fp8Input = vdbLevelSetMesh(fp8, { space: "index" });
    const sampledFp8 = meshError(fp8, madeTriangles(vdbLevelSetMeshDecimate(fp8, fp8Input, { error: 0.1 }), fp8Input), { spacing: 0.05 });
    expect(sampledFp8.max).toBeGreaterThan(0.1);
    expect(sampledFp8.max).toBeLessThanOrEqual(0.1 * 1.08);
  }, 900_000);

  it("world-space chunks: the bound holds in voxels and the seams stay", () => {
    const image = SPHERE;
    const chunks = [...vdbLevelSetMeshChunks(image, { normals: true, chunkSize: 21 })];
    const out = chunks.map((c) => vdbLevelSetMeshDecimate(image, c, { error: EPS, bound: "hard" }));
    let before = 0;
    let after = 0;
    for (let i = 0; i < chunks.length; i++) {
      expect(boundaryEdgeKeys(out[i]!)).toEqual(boundaryEdgeKeys(chunks[i]!));
      expect(meshError(image, madeTriangles(out[i]!, chunks[i]!), { spacing: 0.1 }).max).toBeLessThanOrEqual(EPS);
      before += chunks[i]!.triangleCount;
      after += out[i]!.triangleCount;
    }
    expect(after).toBeLessThan(before * 0.5);
  }, 900_000);
});

describe("vdbLevelSetMeshDecimate: what bound 'hard' proves (vdbLevelSetMeshHardBound)", () => {
  // A plane (y = 0.3, a band of 12 voxels) with a 3 x 3 patch of voxels at y = 0 raised by half a voxel: under the
  // patch the surface drops to about y = -0.4.
  const raised = (p: V3): boolean => p[1] === 0 && Math.abs(p[0] - 5) <= 1 && Math.abs(p[2] - 1) <= 1;
  // And one voxel at (40, 0, 12) raised by 1.2 voxels: along the y edge above it the field falls.
  const lone = (p: V3): boolean => p[0] === 40 && p[1] === 0 && p[2] === 12;
  const PLANE = buildLevelSet((p: V3) => p[1] - 0.3 + (raised(p) ? 0.5 : 0) + (lone(p) ? 1.2 : 0), [-16, -16, -8], [1024, 16, 16], 0.05, 12);

  it("a bump between lattice points: the in-plane term and the covering radius carry it", () => {
    const read = fieldReader(PLANE);
    // A needle 1000 voxels long in the plane: its lattice (96 divisions) has points at x = 0 and x = 10.4, none
    // within reach of the patch at x = 4..6, so every sample reads exactly 0.
    const needle = [0, 0.3, 0, 0, 0.3, 4, 1000, 0.3, 0];
    const truth = surfaceDistance(read, [5, 0.3, 1]);
    const bound = vdbLevelSetMeshHardBound(PLANE, needle, { error: 0.5 });
    expect(truth).toBeGreaterThan(0.4);
    expect(bound).toBeGreaterThanOrEqual(truth);
    // The same needle away from the patch lies on the surface, and the bound says so.
    expect(vdbLevelSetMeshHardBound(PLANE, [20, 0.3, 0, 20, 0.3, 4, 1000, 0.3, 0], { error: 0.5 })).toBeLessThan(1e-6);
    // Flipped, its normal faces falling values: nothing is shown.
    expect(vdbLevelSetMeshHardBound(PLANE, [20, 0.3, 0, 1000, 0.3, 0, 20, 0.3, 4], { error: 0.5 })).toBe(Infinity);
  });

  it("a weaker gradient below the triangle's own cell: the reach of the gradient bound carries it", () => {
    const read = fieldReader(PLANE);
    // A small triangle 1.3 voxels above the plane, over the patch: its own cells (y in 1..2) are untouched by the
    // patch, where the field rises half as fast.
    const above = [4.8, 1.6, 0.8, 4.8, 1.6, 1.2, 5.2, 1.6, 0.8];
    const truth = surfaceDistance(read, [5, 1.6, 1]);
    const bound = vdbLevelSetMeshHardBound(PLANE, above, { error: 3 });
    expect(truth).toBeGreaterThan(1.6);
    expect(bound).toBeGreaterThanOrEqual(truth);
    expect(bound).toBeLessThan(3);
    // Away from the patch the same triangle is 1.3 voxels from the plane, and the bound is exact.
    const away = above.map((v, i) => (i % 3 === 0 ? v + 30 : v));
    expect(vdbLevelSetMeshHardBound(PLANE, away, { error: 3 })).toBeCloseTo(1.3, 6);
  });

  it("a cell's gradient range covers all four of its edges along an axis", () => {
    const read = fieldReader(PLANE);
    // A tiny triangle in the cell (39, 0, 11), whose edge along y at the raised voxel (its corner x + 1, z + 1)
    // falls while its other three rise: with a reach of 0.05 voxel only this cell is looked at.
    const tri = [39.78, 0.5, 11.78, 39.78, 0.5, 11.82, 39.82, 0.5, 11.78];
    const truth = surfaceDistance(read, [39.8, 0.5, 11.8]);
    const here = read([39.8, 0.5, 11.8]);
    const bound = vdbLevelSetMeshHardBound(PLANE, tri, { error: 0.05 });
    // What the plane's own gradient (one voxel size per voxel, as on the three rising edges) would give is below
    // the real distance.
    expect(truth).toBeGreaterThan((here.f / 0.05) * 1.2);
    expect(bound).toBeGreaterThanOrEqual(truth);
  });

  it("random triangles beside rough surfaces (an Fp8 torus, a torus with voxel noise): a shown bound is never below the measured distance", () => {
    // Noise of +-0.2 voxel per voxel: the four edges of a cell along one axis then differ, so a cell's gradient
    // range matters (on a smooth field any one edge would do).
    const hash = (p: V3): number => {
      const h = Math.sin(p[0] * 12.9898 + p[1] * 78.233 + p[2] * 37.719) * 43758.5453;
      return h - Math.floor(h);
    };
    const noisy = buildLevelSet((p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - 16, p[1]) - 5.5 + 0.4 * (hash(p) - 0.5), [-28, -12, -28], [28, 12, 28]);
    for (const [name, image, most] of [
      ["Fp8 torus", vdbQuantize(TORUS, "fp8"), 100],
      ["noisy torus", noisy, 20],
    ] as const) {
    const read = fieldReader(image);
    const mesh = vdbLevelSetMesh(image, { space: "index" });
    let seed = 12345;
    const random = (): number => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
    let shown = 0;
    let tightest = Infinity;
    for (let n = 0; n < 400; n++) {
      const t = Math.floor(random() * mesh.triangleCount);
      const corners = [0, 1, 2].map((k) => [0, 1, 2].map((a) => mesh.positions[3 * mesh.indices[3 * t + k]! + a]!));
      const centre = [0, 1, 2].map((a) => (corners[0]![a]! + corners[1]![a]! + corners[2]![a]!) / 3);
      const e1 = [0, 1, 2].map((a) => corners[1]![a]! - corners[0]![a]!);
      const e2 = [0, 1, 2].map((a) => corners[2]![a]! - corners[0]![a]!);
      const normal = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
      const nl = Math.hypot(normal[0]!, normal[1]!, normal[2]!);
      // The mesh triangle, scaled about its centre, tilted (each corner moved along the normal) and lifted.
      const scale = 0.5 + 3 * random();
      const lift = (random() - 0.5) * 0.3;
      const tri = corners.flatMap((c) => {
        const tilt = (random() - 0.5) * 0.4;
        return [0, 1, 2].map((a) => centre[a]! + (c[a]! - centre[a]!) * scale + ((lift + tilt) * normal[a]!) / nl);
      });
      const bound = vdbLevelSetMeshHardBound(image, tri, { error: 0.5 });
      if (!(bound <= 0.5)) continue;
      shown++;
      let measured = 0;
      const div = 24;
      for (let i = 0; i <= div; i++) {
        for (let j = 0; j <= div - i; j++) {
          const k = div - i - j;
          measured = Math.max(measured, surfaceDistance(read, [0, 1, 2].map((a) => (i * tri[a]! + j * tri[3 + a]! + k * tri[6 + a]!) / div) as V3));
        }
      }
      expect(measured, `${name}, triangle ${n}`).toBeLessThanOrEqual(bound + 1e-9);
      tightest = Math.min(tightest, bound / measured);
    }
    console.log(`K3.7c-b2 hard bound, random triangles, ${name}`, { shown, tightest });
    // Enough triangles were shown, and the bound is not vacuous (within 3x of the measured distance somewhere).
    expect(shown, name).toBeGreaterThan(most);
    expect(tightest, name).toBeLessThan(3);
    }
  }, 600_000);
});
