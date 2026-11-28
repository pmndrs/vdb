import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  bakeWvdb,
  vdbBuildFromDense,
  buildFromVdb,
  nvdbToWvdb,
  parseVdb,
  readWvdb,
  sampleWvdbDense,
  vdbToWvdb,
  wvdbChunks,
  wvdbDensityStats,
  wvdbFinestDimensions,
  wvdbSourceFromNvdb,
  vdbPointRenderData,
  wvdbPointLods,
  wvdbPointsFromVdbGrid,
  writeWvdb,
  WvdbStreamReader,
  type VdbPointDataGrid,
  type WvdbPointsGrid,
  type WvdbPointsLevel,
  type WvdbSampleSource,
  type WvdbVolumeGrid,
} from "../../src/tools/internal.js";
import { WVDB_FIXTURES, bytesEqual, headerWithoutOffsets, readBytes, vdbSample } from "./wvdb-helpers.js";

const identity = (b: Uint8Array) => b;

describe("bake geometry (§3.2.1)", () => {
  it("finest dims: `resolution` on the longest side, the rest rounded, cube when the box is empty", () => {
    // his Appendix A box
    expect(wvdbFinestDimensions([[-111.5, -114.5, -159.5], [109.5, 141.5, 122.5]], 128)).toEqual([100, 116, 128]);
    expect(wvdbFinestDimensions([[0, 0, 0], [10, 0.01, 1]], 64)).toEqual([64, 1, 6]);
    expect(wvdbFinestDimensions(null, 32)).toEqual([32, 32, 32]);
  });

  it("point-samples voxel centres with Math.round in index space; level sets follow §8", () => {
    const seen: number[][] = [];
    const src: WvdbSampleSource = {
      name: "ls",
      class: "level set",
      background: 1,
      bbox: [[0, 0, 0], [3, 1, 1]],
      sample(w) {
        seen.push([...w]);
        // inside the band at x < 1.5 (active); outside elsewhere (inactive), negative at x > 2
        if (w[0] < 1.5) return { value: w[0] < 0.6 ? 5 : -0.999, active: true };
        return { value: w[0] > 2 ? -0.4 : 0.4, active: false };
      },
    };
    const v = sampleWvdbDense(src, src.bbox, [3, 1, 1], 8);
    expect(seen.map((p) => p[0])).toEqual([0.5, 1.5, 2.5]);
    const a = 1 - 2 / 255;
    expect(v[0]).toBe(Math.fround(a)); // active, clamped to +a
    expect(v[1]).toBe(1); // inactive, positive -> +b
    expect(v[2]).toBe(-1); // inactive, negative -> -b
  });
});

describe("NanoVDB grid → .wvdb through the CPU oracle", () => {
  it("matches a direct dense source on a dense-built grid, and round-trips", () => {
    const dims: [number, number, number] = [20, 13, 9];
    const values = new Float32Array(dims[0] * dims[1] * dims[2]);
    // vdbBuildFromDense indexes x-major (x slowest); fill by coordinates
    const at = (x: number, y: number, z: number) => (x * dims[1] + y) * dims[2] + z;
    const f = (x: number, y: number, z: number) => (Math.hypot(x - 10, y - 6, z - 4) < 5 ? Math.fround(0.1 + (x + y + z) / 50) : 0);
    for (let x = 0; x < dims[0]; x++) for (let y = 0; y < dims[1]; y++) for (let z = 0; z < dims[2]; z++) values[at(x, y, z)] = f(x, y, z);
    const image = vdbBuildFromDense(values, dims, { voxelSize: 0.5, worldOrigin: [1, 2, 3], gridName: "density" });
    const src = wvdbSourceFromNvdb(image);
    expect(src.name).toBe("density");
    expect(src.class).toBe("fog volume");
    // active box -> world box (voxel centres): index (6..14, 2..10, 0..8) * 0.5 + origin
    expect(src.bbox).toEqual([[4, 3, 3], [8, 7, 7]]);
    const direct: WvdbSampleSource = {
      ...src,
      sample(w) {
        const ijk = [0, 1, 2].map((a) => Math.round((w[a]! - [1, 2, 3][a]!) * 2));
        const inside = ijk.every((c, a) => c >= 0 && c < dims[a]!);
        const value = inside ? f(ijk[0]!, ijk[1]!, ijk[2]!) : 0;
        return { value, active: value !== 0 };
      },
    };
    const a = nvdbToWvdb(image, { resolution: 24, compress: identity });
    const b = bakeWvdb([direct], { resolution: 24, compress: identity });
    expect(bytesEqual(a.bytes, b.bytes)).toBe(true);
    const file = readWvdb(nvdbToWvdb(image, { resolution: 24 }).bytes);
    const g = file.grids[0] as WvdbVolumeGrid;
    expect(g.levels[2]!.dimensions).toEqual(wvdbFinestDimensions(src.bbox, 24));
    expect(g.nonZeroVoxels).toBeGreaterThan(0);
  });
});

// smoke.vdb: our pinned openvdb.org sample (pnpm fixtures) or his checkout (MJURCZYK_OPENVDB_DIR).
const smokeVdb = vdbSample("smoke.vdb");

describe.skipIf(!smokeVdb)("smoke.vdb → .wvdb reproduces his committed smoke.wvdb", () => {
  const digest = JSON.parse(readFileSync(path.join(WVDB_FIXTURES, "smoke.wvdb.digest.json"), "utf8"));

  it("same source digest, box, dims, brick sets and order, and every inflated chunk (SHA-256)", () => {
    const bytes = readBytes(smokeVdb!);
    // His smoke.wvdb predates his cube-texel fix: it is resolution^3, so pass the dims.
    const ours = vdbToWvdb(bytes, { fileName: "smoke.vdb", dimensions: [128, 128, 128], compress: identity });
    const expected = digest.headerWithoutOffsets;
    const got = headerWithoutOffsets(ours.header) as typeof expected;
    // His header stats were recomputed later from his decoded data; ours come from the source values.
    const { meanDensity: _m, nonZeroVoxels: _n, ...ourGrid } = got.grids[0];
    const { meanDensity, nonZeroVoxels, ...hisGrid } = expected.grids[0];
    expect({ ...got, grids: [ourGrid] }).toEqual({ ...expected, grids: [hisGrid] });

    const dataStart = 12 + new DataView(ours.bytes.buffer).getUint32(8, true);
    const chunks = wvdbChunks(ours.header);
    expect(chunks.length).toBe(digest.chunks.length);
    chunks.forEach((c, i) => {
      const raw = ours.bytes.subarray(dataStart + c.offset, dataStart + c.offset + c.length);
      expect(raw.length).toBe(digest.chunks[i].inflatedBytes);
      expect(createHash("sha256").update(raw).digest("hex")).toBe(digest.chunks[i].inflatedSha256);
    });

    // ... and his stats are the stats of the decoded finest LOD
    const decoded = readWvdb(vdbToWvdb(bytes, { fileName: "smoke.vdb", dimensions: [128, 128, 128] }).bytes);
    const s = wvdbDensityStats((decoded.grids[0] as WvdbVolumeGrid).levels[2]!.values, 0, false);
    expect(s).toEqual({ meanDensity, nonZeroVoxels });
  });

  it("the NanoVDB path (buildFromVdb → CPU oracle) gives the same bytes as the .vdb path", () => {
    const bytes = readBytes(smokeVdb!);
    const file = parseVdb(bytes.slice().buffer);
    const a = vdbToWvdb(file, { compress: identity });
    const b = nvdbToWvdb(buildFromVdb(file.grids[0]!), { compress: identity });
    expect(bytesEqual(a.bytes, b.bytes)).toBe(true);
    // default (current) dims are cube texels: 128 on the longest side
    expect(a.header.grids[0]!.lods.at(-1)).toMatchObject({ dimensions: wvdbFinestDimensions(a.header.grids[0]!.bbox, 128) });
  });
});

// G14b: point data grids baked as .wvdb points grids (his encodePointGrid), read back in the stored order.
const spherePointsVdb = vdbSample("sphere_points.vdb");

describe.skipIf(!spherePointsVdb)("vdbToWvdb bakes point data grids (G14b)", () => {
  const vdbBytes = () => readBytes(spherePointsVdb!);

  const digest = JSON.parse(readFileSync(path.join(WVDB_FIXTURES, "sphere_points.wvdb.digest.json"), "utf8"));
  const chunkHashes = (r: { bytes: Uint8Array; header: Parameters<typeof wvdbChunks>[0] }) => {
    const dataStart = 12 + new DataView(r.bytes.buffer, r.bytes.byteOffset).getUint32(8, true);
    return wvdbChunks(r.header).map((c) => {
      const raw = r.bytes.subarray(dataStart + c.offset, dataStart + c.offset + c.length);
      return { inflatedBytes: raw.length, inflatedSha256: createHash("sha256").update(raw).digest("hex") };
    });
  };

  it("reproduces his sphere_points.wvdb: the header and every chunk but the one holding two code-boundary points", () => {
    // His .wvdb was baked from his copy of the .vdb (4 bytes larger, same points): take his source record.
    const ours = vdbToWvdb(vdbBytes(), { source: digest.headerWithoutOffsets.source, compress: identity });
    expect(headerWithoutOffsets(ours.header)).toEqual(digest.headerWithoutOffsets);
    const got = chunkHashes(ours);
    expect(got.map((c) => c.inflatedBytes)).toEqual(digest.chunks.map((c: { inflatedBytes: number }) => c.inflatedBytes));
    // Chunks: LOD 0 page, LOD 1 page, LOD 2 page. The two known points are in LOD 2 (V202).
    expect(got.slice(0, 2)).toEqual(digest.chunks.slice(0, 2));
    expect(got[2]!.inflatedSha256).not.toBe(digest.chunks[2].inflatedSha256);
    const level = (readWvdb(vdbToWvdb(vdbBytes()).bytes).grids[0] as WvdbPointsGrid).levels[2]!;
    const lod2 = wvdbPointLods(level.firstPoint + level.count, 3)[2]!;
    for (const k of digest.knownDifferences.points) expect(level.positions[lod2.indexOf(k.point) * 3 + k.axis]).toBe(k.ours);
  });

  it("with his two stored positions, the same pipeline writes his file chunk for chunk", () => {
    const grid = parseVdb(vdbBytes().slice().buffer).grids[0] as VdbPointDataGrid;
    const input = wvdbPointsFromVdbGrid(grid);
    for (const k of digest.knownDifferences.points) input.positions[k.point * 3 + k.axis] = k.his;
    const header = digest.headerWithoutOffsets;
    const ours = writeWvdb([input], { source: header.source, compress: identity });
    expect(headerWithoutOffsets(ours.header)).toEqual(header);
    expect(chunkHashes(ours)).toEqual(digest.chunks);
  });

  it("our reader reads the bake back in the stored order: LOD k holds the points that are multiples of 8^(lods-1-k)", () => {
    const file = parseVdb(vdbBytes().slice().buffer);
    const source = vdbPointRenderData(file.grids[0] as VdbPointDataGrid);
    for (const maxPoints of [undefined, 1000]) {
      const { bytes, header } = vdbToWvdb(vdbBytes(), { fileName: "sphere_points.vdb", ...(maxPoints ? { maxPoints } : {}) });
      expect(header.version).toBe(2);
      expect(header.bake.maxPoints).toBe(maxPoints ?? 4_000_000);
      const g = readWvdb(bytes).grids[0] as WvdbPointsGrid;
      const stride = maxPoints ? Math.ceil(source.count / maxPoints) : 1;
      const kept = Math.floor((source.count - 1) / stride) + 1;
      expect([g.kind, g.name, g.count, g.sourceCount]).toEqual(["points", "points", kept, source.count]);
      // His spacing: voxel size / cbrt(points per active voxel) * cbrt(stride).
      expect(g.spacing).toBeCloseTo(Math.fround(source.spacing * Math.cbrt(stride)), 6);
      const lods = wvdbPointLods(kept, 3);
      expect(g.levels.map((l) => l.count)).toEqual(lods.map((l) => l.length));
      let first = 0;
      g.levels.forEach((level, k) => {
        expect(level.firstPoint).toBe(first);
        first += level.count;
        // Positions are 16-bit codes over the points' box (~2 units): within one code step of the source.
        let worst = 0;
        lods[k]!.forEach((q, j) => {
          for (let a = 0; a < 3; a++) worst = Math.max(worst, Math.abs(level.positions[j * 3 + a]! - source.positions[q * stride * 3 + a]!));
        });
        expect(worst).toBeLessThan(2 / 65535);
      });
    }
  });

  it("volume and point grids together: file order, the volume box ignores the points, gridNames selects", () => {
    // A two-grid file: the parsed point grid after a float grid (a parsed .vdb file object).
    const points = parseVdb(vdbBytes().slice().buffer);
    const fog = parseVdb(readBytes(vdbSample("smoke.vdb") ?? spherePointsVdb!).slice().buffer);
    const floats = fog.grids.filter((g) => g.valueType === "float");
    if (floats.length === 0) return; // no smoke sample: covered by the single-grid tests
    const both = { ...points, grids: [floats[0]!, points.grids[0]!] } as typeof points;
    const { header } = vdbToWvdb(both, { resolution: 16 });
    expect(header.grids.map((g) => [g.name, g.type ?? "volume"])).toEqual([
      [floats[0]!.name, "volume"],
      ["points", "points"],
    ]);
    const alone = vdbToWvdb({ ...fog, grids: [floats[0]!] } as typeof fog, { resolution: 16 }).header.grids[0]!;
    expect(header.grids[0]!.bbox).toEqual(alone.bbox);
    const onlyPoints = vdbToWvdb(both, { gridNames: ["points"] }).header;
    expect(onlyPoints.grids.map((g) => g.name)).toEqual(["points"]);
  });
});

const boatPoints = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../fixtures/gallery/boat_points.wvdb");
describe.skipIf(!existsSync(boatPoints))("his boat_points.wvdb (fixtures/gallery): our readers", () => {
  it("readWvdb and the partial stream reader agree; LODs follow §3.5; every point inside the header box", { timeout: 120_000 }, () => {
    const bytes = readBytes(boatPoints);
    const whole = readWvdb(bytes);
    const g = whole.grids.find((x) => x.kind === "points") as WvdbPointsGrid;
    expect(g).toBeTruthy();
    expect(g.levels.map((l) => l.count)).toEqual(wvdbPointLods(g.count, g.levels.length).map((l) => l.length));
    const [lo, hi] = g.bbox!;
    let outside = 0;
    for (const l of g.levels) {
      for (let i = 0; i < l.count * 3; i++) {
        const a = i % 3;
        if (!(l.positions[i]! >= lo[a]! - 1e-4 && l.positions[i]! <= hi[a]! + 1e-4)) outside++;
      }
    }
    expect(outside).toBe(0);
    const reader = new WvdbStreamReader({ partialLods: true });
    const gi = whole.grids.indexOf(g);
    const seen = new Map<number, Float32Array>();
    for (let at = 0; at < bytes.length; at += 1 << 16) {
      for (const e of reader.push(bytes.subarray(at, at + (1 << 16)))) {
        const level = e.levels[gi] as WvdbPointsLevel;
        if (e.complete) seen.set(level.lod, level.positions.slice());
      }
    }
    reader.end();
    g.levels.forEach((l) => expect(bytesEqual(seen.get(l.lod)!, l.positions)).toBe(true));
  });
});
