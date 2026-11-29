/**
 * K3.7c-b: `vdbLevelSetMeshDecimate`, quadric-ordered edge collapses bounded by the level set.
 *
 * Oracles independent of the decimator (`mesh-measure.ts`): the distance of points on the mesh to the trilinear
 * iso surface (Newton steps on a field rebuilt from eight voxel reads, on a finer lattice than the decimator
 * checks), edge counts over the triangle list, the analytic sphere and torus, and position-keyed chunk joins.
 */
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  buildFromVdb,
  parseVdb,
  vdbLevelSetMesh,
  vdbLevelSetMeshChunks,
  vdbLevelSetMeshDecimate,
  vdbQuantize,
  type VDBLevelSetMesh,
} from "../../src/tools/internal.js";
import { VDBToolsError } from "../../src/tools/errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../../src/tools/nanovdb/bytes.js";
import { boundaryEdgeKeys, boundaryVertexKeys, buildLevelSet, indexPositions, meshError, pointsToMesh, topology, weld, type V3 } from "./mesh-measure.js";

const C: V3 = [3.3, -2.6, 1.7];
const R = 21.5;
const sphereSdf = (p: V3) => Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R;
const SPHERE = buildLevelSet(sphereSdf, [-24, -30, -24], [30, 24, 30]);
const TOR_R = 16;
const TOR_r = 5.5;
const torusSdf = (p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - TOR_R, p[1]) - TOR_r;
const TORUS = buildLevelSet(torusSdf, [-28, -12, -28], [28, 12, 28]);
/** A box: flat faces (where a quadric collapse is free) and sharp edges and corners (where the bound must stop it). */
const BOX = buildLevelSet(
  (p) => {
    const q = [Math.abs(p[0]) - 12.3, Math.abs(p[1]) - 9.6, Math.abs(p[2]) - 14.4];
    return Math.hypot(Math.max(q[0]!, 0), Math.max(q[1]!, 0), Math.max(q[2]!, 0)) + Math.min(Math.max(q[0]!, q[1]!, q[2]!), 0);
  },
  [-20, -16, -20],
  [20, 16, 20],
);

const EPS = 0.1;
/**
 * The bound holds at the decimator's sample points; between them a finer lattice may read this much more (measured:
 * 1.02 on the float grids, 1.053 on the Fp8 torus, whose quantized field is rougher).
 */
const SLACK = 1.06;

const sameBytes = (a: ArrayBufferView, b: ArrayBufferView): boolean => Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));

/** Every output vertex is an input vertex, bit for bit and in the input's order (normals too). */
function expectSubset(out: VDBLevelSetMesh, input: VDBLevelSetMesh): void {
  let j = 0;
  for (let i = 0; i < out.vertexCount; i++) {
    for (; j < input.vertexCount; j++) {
      if (sameBytes(out.positions.subarray(3 * i, 3 * i + 3), input.positions.subarray(3 * j, 3 * j + 3))) break;
    }
    expect(j, `vertex ${i}`).toBeLessThan(input.vertexCount);
    if (input.normals) expect(sameBytes(out.normals!.subarray(3 * i, 3 * i + 3), input.normals.subarray(3 * j, 3 * j + 3))).toBe(true);
    j++;
  }
}

describe("vdbLevelSetMeshDecimate: bound and topology", () => {
  for (const [name, image, sdf, euler] of [
    ["sphere", SPHERE, sphereSdf, 2],
    ["torus", TORUS, torusSdf, 0],
  ] as const) {
    it(`${name}: far fewer triangles, still a closed oriented 2-manifold, every sampled point within the bound`, () => {
      const input = vdbLevelSetMesh(image, { space: "index", normals: true });
      const out = vdbLevelSetMeshDecimate(image, input, { error: EPS });
      const t0 = topology(input);
      const t = topology(out);
      const e0 = meshError(image, input);
      const e = meshError(image, out);
      // The other direction: the fine mesh's vertices (on the surface) against the decimated mesh.
      const back = pointsToMesh(indexPositions(image, input), out, indexPositions(image, out));
      let trueMax = 0;
      for (let i = 0; i < out.vertexCount; i++) trueMax = Math.max(trueMax, Math.abs(sdf([out.positions[3 * i]!, out.positions[3 * i + 1]!, out.positions[3 * i + 2]!])));
      console.log(`K3.7c-b ${name}`, { triangles: [t0.F, t.F], max: [e0.max, e.max], rms: [e0.rms, e.rms], back, minAngle: [e0.minAngle, e.minAngle], volume: [t0.volume, t.volume] });
      expect(t.F).toBeLessThan(t0.F * 0.5);
      expect(t.boundaryEdges).toBe(0);
      expect(t.nonManifoldEdges).toBe(0);
      expect(t.duplicateTriangles).toBe(0);
      expect(t.degenerate).toBe(0);
      expect(t.euler).toBe(euler);
      expect(t.V).toBe(out.vertexCount);
      expect(e.folded).toBe(0);
      expect(e.foldedVsNormals).toBe(0);
      // No needles (without the shape rule: 4.7 and 3.0 degrees).
      expect(e.minAngle).toBeGreaterThan(5);
      // Measured, not assumed: a finer lattice than the decimator's, Newton distances to the trilinear zero set.
      expect(e.max).toBeLessThanOrEqual(EPS * SLACK);
      expect(e.vertexMax).toBeLessThanOrEqual(e0.vertexMax);
      expect(back.max).toBeLessThan(2 * EPS);
      expect(trueMax).toBeLessThan(0.05);
      expect(Math.abs(t.volume / t0.volume - 1)).toBeLessThan(0.01);
      expectSubset(out, input);
    }, 300_000);
  }

  it("a tighter bound keeps more triangles; each bound holds when measured", () => {
    const input = vdbLevelSetMesh(SPHERE, { space: "index" });
    // The input's own edges cut the trilinear patches by up to this much: the floor of any bound.
    const e0 = meshError(SPHERE, input);
    let last = Infinity;
    const rows: Record<string, unknown>[] = [{ error: "input", triangles: input.triangleCount, max: e0.max, rms: e0.rms }];
    for (const error of [0.02, 0.1, 0.5]) {
      const out = vdbLevelSetMeshDecimate(SPHERE, input, { error });
      const e = meshError(SPHERE, out);
      rows.push({ error, triangles: out.triangleCount, max: e.max, rms: e.rms });
      expect(e.max).toBeLessThanOrEqual(Math.max(error, e0.max) * SLACK);
      expect(e.folded).toBe(0);
      expect(out.triangleCount).toBeLessThan(last);
      expect(topology(out).nonManifoldEdges + topology(out).boundaryEdges).toBe(0);
      last = out.triangleCount;
    }
    console.log("K3.7c-b sphere by bound", rows);
  }, 300_000);

  it("box: flat faces collapse, edges and corners keep the bound", () => {
    const input = vdbLevelSetMesh(BOX, { space: "index", normals: true });
    const out = vdbLevelSetMeshDecimate(BOX, input, { error: EPS });
    const e0 = meshError(BOX, input);
    const e = meshError(BOX, out);
    const t = topology(out);
    console.log("K3.7c-b box", { triangles: [input.triangleCount, out.triangleCount], max: [e0.max, e.max], rms: [e0.rms, e.rms] });
    expect(out.triangleCount).toBeLessThan(input.triangleCount * 0.25);
    expect(t.boundaryEdges + t.nonManifoldEdges + t.duplicateTriangles).toBe(0);
    expect(t.euler).toBe(2);
    expect(e.folded).toBe(0);
    // Input vertices on the rounded edges may already sit farther out than the bound; nothing new does.
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS, e0.max) * SLACK);
  }, 300_000);

  it("thin shapes under a loose bound: the topology rules keep them closed, with the edges they had", () => {
    // A bound of a voxel or more lets every collapse through that the topology rules allow.
    const small = buildLevelSet((p) => Math.hypot(p[0] - 0.3, p[1] + 0.2, p[2] - 0.1) - 2.4, [-8, -8, -8], [8, 8, 8]);
    const ring = buildLevelSet((p) => Math.hypot(Math.hypot(p[0], p[2]) - 6.3, p[1]) - 1.6, [-16, -8, -16], [16, 8, 16]);
    const blob = buildLevelSet((p) => Math.hypot(p[0] - 0.5, p[1] - 0.5, p[2] - 0.5) - 0.9, [-8, -8, -8], [8, 8, 8]);
    const wire = buildLevelSet((p) => Math.hypot(Math.hypot(p[0], p[2]) - 5.2, p[1]) - 1.05, [-16, -8, -16], [16, 8, 16]);
    const segment = (p: V3, a: number, b: number) => Math.hypot(p[0] - Math.min(b, Math.max(a, p[0])), p[1] - 0.4, p[2] + 0.3);
    const dumbbell = buildLevelSet((p) => Math.min(Math.hypot(p[0] + 6, p[1] - 0.4, p[2] + 0.3) - 3.2, Math.hypot(p[0] - 6, p[1] - 0.4, p[2] + 0.3) - 3.2, segment(p, -6, 6) - 0.95), [-16, -8, -8], [16, 8, 8]);
    for (const [name, image, euler] of [
      ["small sphere", small, 2],
      ["thin torus", ring, 0],
      ["one-voxel blob", blob, 2],
      ["wire torus", wire, 0],
      ["dumbbell with a thin neck", dumbbell, 2],
    ] as const) {
      const input = vdbLevelSetMesh(image, { space: "index" });
      const t0 = topology(input);
      // The wire is thin enough for the mesher's saddle faces (non-manifold edges): they must stay as they are.
      expect(t0.nonManifoldEdges, name).toBe(name === "wire torus" ? 24 : 0);
      for (const error of [1, 2.5]) {
        const out = vdbLevelSetMeshDecimate(image, input, { error });
        const t = topology(out);
        expect(out.triangleCount, name).toBeLessThan(input.triangleCount);
        expect(out.triangleCount, name).toBeGreaterThanOrEqual(4);
        expect(t.boundaryEdges + t.duplicateTriangles + t.degenerate, `${name} at ${error}`).toBe(0);
        expect(t.nonManifoldEdges, `${name} at ${error}`).toBe(t0.nonManifoldEdges);
        expect(t.euler, name).toBe(euler);
        expect(Math.sign(t.volume), name).toBe(1);
      }
    }
  }, 300_000);

  it("isoValue: the bound is against the level the mesh was made at", () => {
    const isoValue = 0.5 * 0.05;
    const input = vdbLevelSetMesh(SPHERE, { space: "index", isoValue });
    const out = vdbLevelSetMeshDecimate(SPHERE, input, { error: EPS, isoValue });
    expect(out.triangleCount).toBeLessThan(input.triangleCount * 0.5);
    expect(meshError(SPHERE, out, { iso: isoValue }).max).toBeLessThanOrEqual(EPS * SLACK);
    // Against the wrong level every point is half a voxel off: nothing may collapse.
    const wrong = vdbLevelSetMeshDecimate(SPHERE, input, { error: EPS });
    expect(wrong.triangleCount).toBe(input.triangleCount);
  }, 300_000);

  it("a quantized grid (Fp8) decimates against its own decoded field", () => {
    const fp8 = vdbQuantize(TORUS, "fp8");
    const input = vdbLevelSetMesh(fp8, { space: "index" });
    const out = vdbLevelSetMeshDecimate(fp8, input, { error: EPS });
    const e0 = meshError(fp8, input);
    const e = meshError(fp8, out);
    expect(out.triangleCount).toBeLessThan(input.triangleCount * 0.7);
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS, e0.max) * SLACK);
    expect(topology(out).euler).toBe(0);
  }, 300_000);
});

function withMap(image: Uint32Array, lin: number[], t: V3): Uint32Array {
  const out = image.slice();
  const view = new DataView(out.buffer);
  const det =
    lin[0]! * (lin[4]! * lin[8]! - lin[5]! * lin[7]!) - lin[1]! * (lin[3]! * lin[8]! - lin[5]! * lin[6]!) + lin[2]! * (lin[3]! * lin[7]! - lin[4]! * lin[6]!);
  const inv = [
    lin[4]! * lin[8]! - lin[5]! * lin[7]!, lin[2]! * lin[7]! - lin[1]! * lin[8]!, lin[1]! * lin[5]! - lin[2]! * lin[4]!,
    lin[5]! * lin[6]! - lin[3]! * lin[8]!, lin[0]! * lin[8]! - lin[2]! * lin[6]!, lin[2]! * lin[3]! - lin[0]! * lin[5]!,
    lin[3]! * lin[7]! - lin[4]! * lin[6]!, lin[1]! * lin[6]! - lin[0]! * lin[7]!, lin[0]! * lin[4]! - lin[1]! * lin[3]!,
  ].map((x) => x / det);
  for (let i = 0; i < 9; i++) {
    view.setFloat64(GRID_OFF_MAP + MAP_OFF_MATD + i * 8, lin[i]!, true);
    view.setFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD + i * 8, inv[i]!, true);
  }
  for (let i = 0; i < 3; i++) view.setFloat64(GRID_OFF_MAP + MAP_OFF_VECD + i * 8, t[i]!, true);
  return out;
}

describe("vdbLevelSetMeshDecimate: spaces, options, errors", () => {
  it("world space (rotation, anisotropic scale, and a mirrored map): the bound holds in voxels, winding stays outward", () => {
    const c = Math.cos(0.4);
    const s = Math.sin(0.4);
    for (const [name, lin] of [
      ["rotated", [0.05 * c, -0.07 * s, 0, 0.05 * s, 0.07 * c, 0, 0, 0, 0.03]],
      ["mirrored", [-0.05, 0, 0, 0, 0.05, 0, 0, 0, 0.05]],
    ] as const) {
      const image = withMap(SPHERE, [...lin], [1, -2, 3]);
      const input = vdbLevelSetMesh(image, { normals: true });
      const out = vdbLevelSetMeshDecimate(image, input, { error: EPS });
      const e = meshError(image, out, { mirrored: name === "mirrored" });
      const t = topology(out);
      expect(out.space, name).toBe("world");
      expect(out.triangleCount, name).toBeLessThan(input.triangleCount * 0.5);
      expect(e.max, name).toBeLessThanOrEqual(EPS * SLACK);
      expect(e.folded, name).toBe(0);
      expect(e.foldedVsNormals, name).toBe(0);
      expect(t.boundaryEdges + t.nonManifoldEdges, name).toBe(0);
      expect(t.volume, name).toBeGreaterThan(0);
      expectSubset(out, input);
    }
  }, 300_000);

  it("targetTriangles stops early; a target at or above the count returns the mesh byte for byte", () => {
    const input = vdbLevelSetMesh(SPHERE, { normals: true });
    const half = vdbLevelSetMeshDecimate(SPHERE, input, { error: EPS, targetTriangles: 9000 });
    expect(half.triangleCount).toBeLessThanOrEqual(9000);
    expect(half.triangleCount).toBeGreaterThanOrEqual(8998);
    for (const targetTriangles of [input.triangleCount, input.triangleCount + 5]) {
      const same = vdbLevelSetMeshDecimate(SPHERE, input, { targetTriangles });
      expect(sameBytes(same.positions, input.positions)).toBe(true);
      expect(sameBytes(same.indices, input.indices)).toBe(true);
      expect(sameBytes(same.normals!, input.normals!)).toBe(true);
      expect(same.positions).not.toBe(input.positions);
    }
  }, 300_000);

  it("is deterministic, leaves its input alone, and the mesher's output does not depend on it", () => {
    const input = vdbLevelSetMesh(SPHERE, { normals: true });
    const copy = { positions: input.positions.slice(), indices: input.indices.slice(), normals: input.normals!.slice() };
    const a = vdbLevelSetMeshDecimate(SPHERE, input);
    const b = vdbLevelSetMeshDecimate(SPHERE, input);
    expect(sameBytes(a.positions, b.positions) && sameBytes(a.indices, b.indices) && sameBytes(a.normals!, b.normals!)).toBe(true);
    expect(sameBytes(input.positions, copy.positions) && sameBytes(input.indices, copy.indices) && sameBytes(input.normals!, copy.normals)).toBe(true);
    const again = vdbLevelSetMesh(SPHERE, { normals: true });
    expect(sameBytes(again.positions, copy.positions) && sameBytes(again.indices, copy.indices)).toBe(true);
  }, 300_000);

  it("throws VDBToolsError with a code on bad input", () => {
    const input = vdbLevelSetMesh(SPHERE);
    const code = (fn: () => unknown): string => {
      try {
        fn();
      } catch (e) {
        expect(e).toBeInstanceOf(VDBToolsError);
        return (e as VDBToolsError).code;
      }
      return "no throw";
    };
    expect(code(() => vdbLevelSetMeshDecimate(new Float32Array(8) as unknown as Uint32Array, input))).toBe("VDB_BAD_IMAGE");
    expect(code(() => vdbLevelSetMeshDecimate(new Uint32Array(8), input))).toBe("VDB_BAD_IMAGE");
    for (const error of [0, -1, NaN, Infinity]) expect(code(() => vdbLevelSetMeshDecimate(SPHERE, input, { error }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMeshDecimate(SPHERE, input, { isoValue: NaN }))).toBe("VDB_BAD_OPTION");
    for (const targetTriangles of [-1, 1.5]) expect(code(() => vdbLevelSetMeshDecimate(SPHERE, input, { targetTriangles }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMeshDecimate(SPHERE, { ...input, vertexCount: input.vertexCount + 1 }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMeshDecimate(SPHERE, { ...input, indices: input.indices.map((i) => i + 1) }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMeshDecimate(SPHERE, { ...input, normals: new Float32Array(3) }))).toBe("VDB_BAD_OPTION");
    expect(code(() => vdbLevelSetMeshDecimate(SPHERE, null as unknown as VDBLevelSetMesh))).toBe("VDB_BAD_OPTION");
    const empty = vdbLevelSetMesh(SPHERE, { bbox: { min: [100, 100, 100], max: [120, 120, 120] } });
    expect(vdbLevelSetMeshDecimate(SPHERE, empty).triangleCount).toBe(0);
  });
});

describe("vdbLevelSetMeshDecimate: open boundaries and chunks", () => {
  it("a clipped mesh keeps its boundary: the same boundary edges, vertex for vertex", () => {
    const input = vdbLevelSetMesh(SPHERE, { space: "index", bbox: { min: [-30, -30, -30], max: [3, 30, 30] } });
    const out = vdbLevelSetMeshDecimate(SPHERE, input, { error: EPS });
    expect(out.triangleCount).toBeLessThan(input.triangleCount * 0.6);
    expect(boundaryEdgeKeys(out)).toEqual(boundaryEdgeKeys(input));
    expect(topology(out).nonManifoldEdges).toBe(0);
    expect(meshError(SPHERE, out).max).toBeLessThanOrEqual(EPS * SLACK);
  }, 300_000);

  for (const [name, image, options, chunkSize, euler] of [
    ["sphere, chunk 16", SPHERE, { space: "index", normals: true }, 16, 2],
    ["sphere world, chunk 21", SPHERE, { normals: true }, 21, 2],
    ["torus, relax 1 + project, chunk 24", TORUS, { space: "index", relax: 1, project: true }, 24, 0],
  ] as const) {
    it(`${name}: decimated chunks keep their seams and join into a closed manifold`, () => {
      const chunks = [...vdbLevelSetMeshChunks(image, { ...options, chunkSize })];
      const decimated = chunks.map((ch) => vdbLevelSetMeshDecimate(image, ch, { error: EPS }));
      expect(chunks.length).toBeGreaterThan(4);
      let before = 0;
      let after = 0;
      for (let i = 0; i < chunks.length; i++) {
        // The seam is untouched: the same boundary edges on the same positions; the chunk's box is carried over.
        expect(boundaryEdgeKeys(decimated[i]!)).toEqual(boundaryEdgeKeys(chunks[i]!));
        expect(decimated[i]!.bbox).toEqual(chunks[i]!.bbox);
        before += chunks[i]!.triangleCount;
        after += decimated[i]!.triangleCount;
      }
      const joined = weld(decimated);
      const t = topology(joined);
      const whole = topology(weld(chunks));
      console.log(`K3.7c-b chunks ${name}`, { chunks: chunks.length, triangles: [before, after], seamVertices: new Set(chunks.flatMap(boundaryVertexKeys)).size });
      expect(whole.boundaryEdges + whole.nonManifoldEdges).toBe(0);
      expect(t.boundaryEdges).toBe(0);
      expect(t.nonManifoldEdges).toBe(0);
      expect(t.duplicateTriangles).toBe(0);
      expect(t.euler).toBe(euler);
      expect(after).toBeLessThan(before);
      const e = meshError(image, { ...joined, space: decimated[0]!.space });
      expect(e.max).toBeLessThanOrEqual(Math.max(EPS * SLACK, meshError(image, { ...weld(chunks), space: chunks[0]!.space }).max));
      expect(e.folded).toBe(0);
    }, 300_000);
  }
});

const TEAPOT = new URL("../../../../fixtures/vdb-samples/utahteapot.vdb", import.meta.url);
/** The spout and handle roots: all 11 non-manifold (saddle) edges of the whole teapot lie in this box. */
const TEAPOT_CLIP = { min: [-480, -80, -48], max: [-420, 72, 48] } as const;

describe.skipIf(!existsSync(TEAPOT))("vdbLevelSetMeshDecimate: utahteapot.vdb (asset)", () => {
  const load = () => {
    const b = readFileSync(TEAPOT);
    const grid = parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float")!;
    return buildFromVdb(grid);
  };

  it("clipped teapot: the saddle edges and the clip boundary stay, nothing new leaves the bound or folds", () => {
    const image = load();
    const input = vdbLevelSetMesh(image, { space: "index", normals: true, bbox: TEAPOT_CLIP });
    const out = vdbLevelSetMeshDecimate(image, input, { error: EPS });
    const t0 = topology(input);
    const t = topology(out);
    const e0 = meshError(image, input, { spacing: 0.25 });
    const e = meshError(image, out, { spacing: 0.25 });
    console.log("K3.7c-b teapot clip", { triangles: [t0.F, t.F], max: [e0.max, e.max], rms: [e0.rms, e.rms], folded: [e0.folded, e.folded], foldedVsNormals: [e0.foldedVsNormals, e.foldedVsNormals] });
    expect(t0.nonManifoldEdges).toBe(11);
    expect(t.nonManifoldEdges).toBe(11);
    expect(t.duplicateTriangles).toBe(0);
    expect(t.degenerate).toBe(0);
    expect(boundaryEdgeKeys(out)).toEqual(boundaryEdgeKeys(input));
    expect(t.F).toBeLessThan(t0.F * 0.5);
    expect(e.max).toBeLessThanOrEqual(Math.max(EPS, e0.max) * SLACK);
    expect(e.folded).toBeLessThanOrEqual(e0.folded);
    expectSubset(out, input);
  }, 600_000);
});
