/**
 * P1.17 (issue #70): `vdbBuildFromDense({ layout: 'x-fastest' })` reads an x-fastest array in place. The oracle is the
 * path every other test covers: the same field transposed to x-major by hand, built with the default layout. The two
 * images must be equal byte for byte (same leaves in the same order, same stats, same tiles).
 *
 * Fail-before (run by hand, P1.17 handoff): `zStride = nx * nz` in tree.ts `buildTree`, or the x-major `columnBase`
 * for both layouts, fails every "equals the transposed build" row below.
 *
 * Also `nvdbPoolType`: the `.nvdb` metadata's `gridType` spelling against the pool's type names.
 */
import { describe, expect, it } from "vitest";

import { VDB_GRID_TYPE_NAMES } from "../../src/core/types.js";
import { VDBToolsError } from "../../src/tools/errors.js";
import { NvdbFile, NVDB_SUPPORTED_GRID_TYPES, nvdbPoolType, vdbBuildFromDense, vdbBuildFromDenseDetailed, vdbQuantize, writeNvdb, type VDBBuildFromDenseOptions } from "../../src/tools/index.js";

type V3 = [number, number, number];

function splitmix32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x9e3779b9) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A field with a different value at every voxel (so any index mix-up changes bytes), sparse and with uniform runs. */
function field(dims: V3, seed: number, background: number): (x: number, y: number, z: number) => number {
  const rand = splitmix32(seed);
  const [nx, ny, nz] = dims;
  const cache = new Float32Array(nx * ny * nz);
  for (let i = 0; i < cache.length; i++) cache[i] = rand();
  return (x, y, z) => {
    const r = cache[(x * ny + y) * nz + z]!;
    if (x < Math.floor(nx / 4)) return background; // an empty slab: inactive leaves
    if (y >= ny - 9 && x >= 8 && nx > 8) return 0.5; // a uniform slab: tiles when collapsing
    return r < 0.3 ? background : r + x * 0.01 + y * 0.001;
  };
}

function bothLayouts(dims: V3, f: (x: number, y: number, z: number) => number) {
  const [nx, ny, nz] = dims;
  const xMajor = new Float32Array(nx * ny * nz);
  const xFastest = new Float32Array(nx * ny * nz);
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++) {
        const v = f(x, y, z);
        xMajor[(x * ny + y) * nz + z] = v;
        xFastest[x + nx * (y + ny * z)] = v;
      }
  return { xMajor, xFastest };
}

const same = (a: Uint32Array, b: Uint32Array): boolean =>
  a.length === b.length && Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength), Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;

describe("vdbBuildFromDense layout: 'x-fastest' (P1.17)", () => {
  const cases: [string, V3, VDBBuildFromDenseOptions][] = [
    ["non-cubic 37 x 21 x 50", [37, 21, 50], {}],
    ["every side different, negative origin, background 0.25", [19, 44, 26], { origin: [-13, 5, -40], background: 0.25 }],
    ["no collapse, anisotropic voxels", [33, 17, 24], { collapse: false, voxelSize: [0.1, 0.2, 0.05], gridName: "density" }],
    ["active threshold", [24, 40, 9], { activeThreshold: 0.4 }],
    ["one voxel thick in x", [1, 12, 30], {}],
    ["one voxel thick in z", [30, 12, 1], {}],
  ];
  for (const [name, dims, options] of cases) {
    it(`equals the transposed build byte for byte: ${name}`, () => {
      const { xMajor, xFastest } = bothLayouts(dims, field(dims, 17 + dims[0], options.background ?? 0));
      const before = xFastest.slice();
      const reference = vdbBuildFromDenseDetailed(xMajor, dims, options);
      const built = vdbBuildFromDenseDetailed(xFastest, dims, { ...options, layout: "x-fastest" });
      expect(same(built.image, reference.image)).toBe(true);
      expect({ ...built, image: null }).toEqual({ ...reference, image: null });
      expect(reference.voxelCount).toBeGreaterThan(0);
      expect(xFastest).toEqual(before); // read in place, not transposed in place
      // the explicit default is the default
      expect(same(vdbBuildFromDense(xMajor, dims, { ...options, layout: "x-major" }), reference.image)).toBe(true);
      // and the two layouts of one array are different fields (the option does something) unless a side makes them equal
      if (dims[0] > 1 && dims[2] > 1) expect(same(vdbBuildFromDense(xFastest, dims, options), reference.image)).toBe(false);
    });
  }

  it("rejects an unknown layout", () => {
    const call = () => vdbBuildFromDense(new Float32Array(8), [2, 2, 2], { layout: "z-major" as "x-major" });
    expect(call).toThrow(VDBToolsError);
    expect(call).toThrow(/unknown layout "z-major"/);
  });
});

describe("nvdbPoolType (P1.17)", () => {
  it("maps every supported .nvdb grid type to the pool's type name, in the pool's order", () => {
    expect(NVDB_SUPPORTED_GRID_TYPES.map((t) => nvdbPoolType(t))).toEqual([...VDB_GRID_TYPE_NAMES]);
  });

  it("takes a file's metadata, and returns null for types the pool does not hold", () => {
    const image = vdbBuildFromDense(Float32Array.from({ length: 512 }, (_, i) => (i % 7) / 7), [8, 8, 8], { gridName: "density" });
    const file = NvdbFile.fromArrayBuffer(writeNvdb([image, vdbQuantize(image, "fp8"), vdbQuantize(image, "half")]));
    expect(file.grids.map((g) => g.gridType)).toEqual(["Float", "Fp8", "Half"]);
    expect(file.grids.map((g) => nvdbPoolType(g))).toEqual(["float", "fp8", "half"]);
    expect(file.grids[0]!.name).toBe("density"); // the builders' `gridName`
    for (const other of ["Vec3f", "Double", "float", "Unknown(99)", ""]) expect(nvdbPoolType(other)).toBeNull();
  });
});
