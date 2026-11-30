/**
 * K3.7c-b measurement runs (not gates; each prints a table and is skipped unless its variable is set):
 *
 * - `VDB_MESH_COMPARE=1`: our `vdbLevelSetMeshDecimate` against meshoptimizer's `simplify` (a devDependency used
 *   only here; "build both, then decide", issue #47) on the sphere, the torus and the clipped teapot at 0.1 voxel.
 *   With `VDB_MESH_FULL_TEAPOT=1` too: the whole teapot, in chunks of 128 (each chunk decimated on its own, then
 *   joined), which is how a mesh of that size would be made.
 * - `VDB_MESH_PROJECT_FOLDS=1`: folded triangles of whole level sets with `project` off and on (issue #48).
 *
 * K3.7c-b2 added to the first run: a box (sharp edges), rows for `creases`, `repair` and `bound: 'hard'`, the
 * measured maximum on a finer lattice (`maxFine`, 0.05 voxel; 0.1 on the teapot clip), and a table of operation
 * counts (collapses tried and made, field samples) with the triangle cache off and on.
 *
 * `VDB_MESH_OUT=<file>` also writes the rows as JSON.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildFromVdb, parseVdb, vdbLevelSetMesh, vdbLevelSetMeshChunks, vdbLevelSetMeshDecimate, vdbLevelSetMeshDecimateStats, type VDBLevelSetMesh } from "../../src/tools/internal.js";
import { boundaryEdgeKeys, buildLevelSet, fieldReader, foldCounts, indexPositions, meshError, pointsToMesh, topology, weld, type V3 } from "./mesh-measure.js";

const EPS = 0.1;
const fixture = (path: string) => new URL(`../../../../fixtures/${path}`, import.meta.url);
const loadVdb = (url: URL): Uint32Array => {
  const b = readFileSync(url);
  return buildFromVdb(parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float")!);
};
const TEAPOT = fixture("vdb-samples/utahteapot.vdb");
const TEAPOT_CLIP = { min: [-480, -80, -48], max: [-420, 72, 48] } as const;
const save = (name: string, rows: unknown): void => {
  if (process.env.VDB_MESH_OUT) writeFileSync(process.env.VDB_MESH_OUT.replace(/(\.json)?$/, `-${name}.json`), JSON.stringify(rows, null, 1));
};
const r4 = (x: number): number => Math.round(x * 1e4) / 1e4;

describe.skipIf(!process.env.VDB_MESH_COMPARE)("K3.7c-b: ours against meshoptimizer", () => {
  it("prints the comparison table", async () => {
    const { MeshoptSimplifier } = await import("meshoptimizer");
    await MeshoptSimplifier.ready;
    type Flag = "LockBorder" | "ErrorAbsolute";
    const meshopt = (m: VDBLevelSetMesh, targetTriangles: number, error: number, flags: Flag[]): { mesh: VDBLevelSetMesh; reported: number } => {
      const [indices, reported] = MeshoptSimplifier.simplify(m.indices, m.positions, 3, targetTriangles * 3, error, flags);
      return { mesh: { ...m, indices: Uint32Array.from(indices), triangleCount: indices.length / 3 }, reported };
    };

    const sphere = buildLevelSet((p: V3) => Math.hypot(p[0] - 3.3, p[1] + 2.6, p[2] - 1.7) - 21.5, [-24, -30, -24], [30, 24, 30]);
    const torus = buildLevelSet((p: V3) => Math.hypot(Math.hypot(p[0], p[2]) - 16, p[1]) - 5.5, [-28, -12, -28], [28, 12, 28]);
    const box = buildLevelSet(
      (p: V3) => {
        const q = [Math.abs(p[0]) - 12.3, Math.abs(p[1]) - 9.6, Math.abs(p[2]) - 14.4];
        return Math.hypot(Math.max(q[0]!, 0), Math.max(q[1]!, 0), Math.max(q[2]!, 0)) + Math.min(Math.max(q[0]!, q[1]!, q[2]!), 0);
      },
      [-20, -16, -20],
      [20, 16, 20],
    );
    const cases: { name: string; image: Uint32Array; bbox?: typeof TEAPOT_CLIP; chunkSize: number; spacing: number; fine: number; sweep: boolean }[] = [
      { name: "sphere", image: sphere, chunkSize: 16, spacing: 0.2, fine: 0.05, sweep: true },
      { name: "torus", image: torus, chunkSize: 24, spacing: 0.2, fine: 0.05, sweep: true },
      { name: "box", image: box, chunkSize: 16, spacing: 0.2, fine: 0.05, sweep: true },
    ];
    if (existsSync(TEAPOT)) {
      const teapot = loadVdb(TEAPOT);
      cases.push({ name: "teapot clip", image: teapot, bbox: TEAPOT_CLIP, chunkSize: 32, spacing: 0.25, fine: 0.1, sweep: true });
    }

    const rows: Record<string, unknown>[] = [];
    const seams: Record<string, unknown>[] = [];
    const ops: Record<string, unknown>[] = [];
    for (const c of cases) {
      const input = vdbLevelSetMesh(c.image, { space: "index", normals: true, ...(c.bbox ? { bbox: c.bbox } : {}) });
      const fine = indexPositions(c.image, input);
      const row = (method: string, m: VDBLevelSetMesh, extra: Record<string, unknown> = {}) => {
        const e = meshError(c.image, m, { spacing: c.spacing });
        const t = topology(m);
        const back = pointsToMesh(fine, m, indexPositions(c.image, m));
        const r = {
          mesh: c.name,
          method,
          triangles: m.triangleCount,
          kept: `${((100 * m.triangleCount) / input.triangleCount).toFixed(1)} %`,
          max: r4(e.max),
          rms: r4(e.rms),
          backMax: r4(back.max),
          backRms: r4(back.rms),
          folded: e.folded,
          nonManifold: t.nonManifoldEdges,
          boundary: t.boundaryEdges,
          duplicate: t.duplicateTriangles,
          minAngle: r4(e.minAngle),
          ...extra,
        };
        rows.push(r);
        console.log(JSON.stringify(r));
        return { e, t };
      };
      // A clipped mesh has an open boundary: both keep it (ours always does).
      const flags: Flag[] = c.bbox ? ["ErrorAbsolute", "LockBorder"] : ["ErrorAbsolute"];
      row("input", input);
      const ours = vdbLevelSetMeshDecimate(c.image, input, { error: EPS });
      row("ours, error 0.1", ours, { maxFine: r4(meshError(c.image, ours, { spacing: c.fine }).max) });
      // K3.7c-b2: the options, and what each run cost.
      const count = (method: string, options: Parameters<typeof vdbLevelSetMeshDecimateStats>[2]) => {
        const r = vdbLevelSetMeshDecimateStats(c.image, input, { error: EPS, ...options });
        const s = r.stats;
        const o = {
          mesh: c.name,
          method,
          triangles: r.mesh.triangleCount,
          tried: s.tried,
          made: s.accepted,
          inPlane: s.acceptedInPlane,
          rejected: `${s.rejectedTopology} / ${s.rejectedShape} / ${s.rejectedBound}`,
          triangleChecks: s.triangleChecks,
          cacheHits: s.triangleCacheHits,
          fieldSamples: s.fieldSamples,
          samplesPerMade: Math.round(s.fieldSamples / Math.max(1, s.accepted)),
          cellBounds: s.cellBounds,
          saddleSplit: s.saddleEdgesSplit,
        };
        ops.push(o);
        console.log(JSON.stringify(o));
        return r.mesh;
      };
      count("ours, cache off", { cache: false });
      count("ours", {});
      row("ours, creases", count("ours, creases", { creases: true }));
      row("ours, repair", count("ours, repair", { repair: true }));
      const hard = count("ours, bound 'hard'", { bound: "hard" });
      row("ours, bound 'hard'", hard, { maxFine: r4(meshError(c.image, hard, { spacing: c.fine }).max) });
      row("ours, creases + repair", count("ours, creases + repair", { creases: true, repair: true }));
      const a = meshopt(input, 0, EPS, flags);
      row("meshoptimizer, target_error 0.1", a.mesh, { reported: r4(a.reported) });
      const b = meshopt(input, ours.triangleCount, 1e6, flags);
      row("meshoptimizer, our triangle count", b.mesh, { reported: r4(b.reported) });
      if (c.sweep) {
        // The largest target_error whose measured error meets our bound.
        for (const error of [0.07, 0.05, 0.035, 0.025, 0.018, 0.0125, 0.009, 0.006, 0.004]) {
          const s = meshopt(input, 0, error, flags);
          const e = meshError(c.image, s.mesh, { spacing: c.spacing });
          if (e.max > Math.max(EPS * 1.1, meshError(c.image, input, { spacing: c.spacing }).max)) continue;
          row(`meshoptimizer, target_error ${error} (measured max within the bound)`, s.mesh, { reported: r4(s.reported) });
          break;
        }
      }

      // Seams: each chunk decimated on its own, then joined on equal positions.
      const chunks = [...vdbLevelSetMeshChunks(c.image, { space: "index", ...(c.bbox ? { bbox: c.bbox } : {}), chunkSize: c.chunkSize })];
      const whole = topology(weld(chunks));
      const seamRow = (method: string, decimated: VDBLevelSetMesh[]) => {
        const compact = decimated.map((m) => {
          // Drop unreferenced vertices so the join sees only what the triangles use.
          const used = new Set(m.indices);
          const map = new Map<number, number>();
          const positions: number[] = [];
          for (const v of [...used].sort((x, y) => x - y)) {
            map.set(v, map.size);
            positions.push(m.positions[3 * v]!, m.positions[3 * v + 1]!, m.positions[3 * v + 2]!);
          }
          return { positions: Float32Array.from(positions), indices: m.indices.map((i) => map.get(i)!), vertexCount: map.size, triangleCount: m.triangleCount, space: m.space } as VDBLevelSetMesh;
        });
        const t = topology(weld(compact));
        let seamsKept = 0;
        for (let i = 0; i < chunks.length; i++) if (JSON.stringify(boundaryEdgeKeys(compact[i]!)) === JSON.stringify(boundaryEdgeKeys(chunks[i]!))) seamsKept++;
        const r = {
          mesh: c.name,
          method,
          chunks: chunks.length,
          triangles: compact.reduce((s, m) => s + m.triangleCount, 0),
          chunksWithSeamIntact: seamsKept,
          joinedBoundary: `${t.boundaryEdges} (undecimated ${whole.boundaryEdges})`,
          joinedNonManifold: `${t.nonManifoldEdges} (undecimated ${whole.nonManifoldEdges})`,
        };
        seams.push(r);
        console.log(JSON.stringify(r));
      };
      seamRow("ours, error 0.1", chunks.map((ch) => vdbLevelSetMeshDecimate(c.image, ch, { error: EPS })));
      seamRow("meshoptimizer, target_error 0.1, LockBorder", chunks.map((ch) => meshopt(ch, 0, EPS, ["ErrorAbsolute", "LockBorder"]).mesh));
      seamRow("meshoptimizer, target_error 0.1, no lock", chunks.map((ch) => meshopt(ch, 0, EPS, ["ErrorAbsolute"]).mesh));
    }
    console.table(rows);
    console.table(seams);
    console.table(ops);
    save("compare", { rows, seams, ops });
    expect(rows.length).toBeGreaterThan(0);
  }, 7_200_000);
});

describe.skipIf(!process.env.VDB_MESH_COMPARE || !process.env.VDB_MESH_FULL_TEAPOT || !existsSync(TEAPOT))("K3.7c-b: the whole teapot in chunks", () => {
  it("prints the table", async () => {
    const { MeshoptSimplifier } = await import("meshoptimizer");
    await MeshoptSimplifier.ready;
    const image = loadVdb(TEAPOT);
    const chunks = [...vdbLevelSetMeshChunks(image, { space: "index", chunkSize: 128 })];
    // Every 5th vertex of the fine mesh, for the distance back to the decimated one.
    const fine: number[] = [];
    for (const ch of chunks) for (let i = 0; i < ch.vertexCount; i += 5) fine.push(ch.positions[3 * i]!, ch.positions[3 * i + 1]!, ch.positions[3 * i + 2]!);
    const finePoints = Float64Array.from(fine);
    const compact = (m: VDBLevelSetMesh): VDBLevelSetMesh => {
      const map = new Int32Array(m.vertexCount).fill(-1);
      for (const i of m.indices) map[i] = 0;
      let n = 0;
      for (let v = 0; v < m.vertexCount; v++) if (map[v] === 0) map[v] = n++;
      const positions = new Float32Array(3 * n);
      for (let v = 0; v < m.vertexCount; v++) if (map[v]! >= 0) positions.set(m.positions.subarray(3 * v, 3 * v + 3), 3 * map[v]!);
      return { positions, indices: m.indices.map((i) => map[i]!), vertexCount: n, triangleCount: m.triangleCount, space: m.space };
    };
    const rows: Record<string, unknown>[] = [];
    const row = (method: string, parts: VDBLevelSetMesh[], measure: boolean) => {
      const joined = weld(parts.map(compact));
      const t = topology(joined);
      const r: Record<string, unknown> = { mesh: "teapot, 100 chunks of 128", method, triangles: joined.triangleCount, vertices: joined.vertexCount, boundary: t.boundaryEdges, nonManifold: t.nonManifoldEdges, duplicate: t.duplicateTriangles };
      if (measure) {
        const e = meshError(image, joined, { spacing: 0.5 });
        const back = pointsToMesh(finePoints, joined, indexPositions(image, joined));
        Object.assign(r, { max: r4(e.max), rms: r4(e.rms), backMax: r4(back.max), backRms: r4(back.rms), folded: e.folded, minAngle: r4(e.minAngle) });
      }
      rows.push(r);
      console.log(JSON.stringify(r));
    };
    row("input", chunks, false);
    const ours = chunks.map((ch) => vdbLevelSetMeshDecimate(image, ch, { error: EPS }));
    row("ours, error 0.1", ours, true);
    const simplify = (m: VDBLevelSetMesh, targetTriangles: number, error: number): VDBLevelSetMesh => {
      const [indices] = MeshoptSimplifier.simplify(m.indices, m.positions, 3, targetTriangles * 3, error, ["ErrorAbsolute", "LockBorder"]);
      return { ...m, indices: Uint32Array.from(indices), triangleCount: indices.length / 3 };
    };
    row("ours, repair", chunks.map((ch) => vdbLevelSetMeshDecimate(image, ch, { error: EPS, repair: true })), true);
    row("ours, creases + repair", chunks.map((ch) => vdbLevelSetMeshDecimate(image, ch, { error: EPS, creases: true, repair: true })), true);
    if (process.env.VDB_MESH_FULL_TEAPOT === "ours") {
      console.table(rows);
      save("teapot", rows);
      return;
    }
    row("meshoptimizer, target_error 0.1, LockBorder", chunks.map((ch) => simplify(ch, 0, EPS)), true);
    row("meshoptimizer, our triangle count per chunk, LockBorder", chunks.map((ch, i) => simplify(ch, ours[i]!.triangleCount, 1e6)), true);
    row("meshoptimizer, target_error 0.025, LockBorder", chunks.map((ch) => simplify(ch, 0, 0.025)), true);
    console.table(rows);
    save("teapot", rows);
    expect(rows.length).toBe(7);
  }, 36_000_000);
});

describe.skipIf(!process.env.VDB_MESH_PROJECT_FOLDS)("K3.7c-a1 (#48): folded triangles with project off and on", () => {
  it("prints the table", () => {
    const sets: [string, URL][] = [
      ["icosahedron", fixture("vdb-samples/icosahedron.vdb")],
      ["sphere", fixture("vdb-samples/sphere.vdb")],
      ["cube", fixture("vdb-samples/cube.vdb")],
      ["bunny", fixture("vdb-samples/bunny.vdb")],
      ["teapot", fixture("vdb-samples/utahteapot.vdb")],
      ["venus", fixture("k3/venusstatue.vdb")],
    ];
    const only = process.env.VDB_MESH_PROJECT_FOLDS!.split(",");
    const rows: Record<string, unknown>[] = [];
    for (const [name, url] of sets) {
      if (!existsSync(url) || (only[0] !== "1" && !only.includes(name))) continue;
      const image = loadVdb(url);
      const read = fieldReader(image);
      for (const project of [false, true]) {
        let triangles = 0;
        let vsNormals = 0;
        let vsGradient = 0;
        // Chunks bound the memory; every triangle belongs to exactly one chunk.
        for (const chunk of vdbLevelSetMeshChunks(image, { space: "index", normals: true, project, chunkSize: 128 })) {
          const f = foldCounts(image, chunk, read);
          triangles += chunk.triangleCount;
          vsNormals += f.vsNormals;
          vsGradient += f.vsGradient;
        }
        const r = { grid: name, project, triangles, foldedVsNormals: vsNormals, foldedVsGradient: vsGradient, perMillion: r4((1e6 * vsNormals) / triangles) };
        rows.push(r);
        console.log(JSON.stringify(r));
      }
    }
    console.table(rows);
    save("project-folds", rows);
    expect(rows.length).toBeGreaterThan(0);
  }, 7_200_000);
});
