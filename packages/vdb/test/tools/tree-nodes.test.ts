/**
 * `vdbTreeNodes` (EX1b, issue #58): the public walk over a scalar grid image's leaves, tiles and nodes.
 *
 * Oracles, none of which share the generator's loop:
 * - the values the synthetic `.vdb` spec put in (tiles at every level, active and inactive, two leaves);
 * - the internals `treeNodes` (nodes and active tiles), `forEachTreeRegion` (every leaf and tile in order),
 *   `leafVoxels` (active flags) and `nodeStats` (the root's range bounds every active tile);
 * - `vdbReadValueCpu`, a separate tree descent (`cpu/read-value.ts`), at each tile's corners;
 * - the committed sidecars of the native primitives (node counts, active voxel count), when the git-ignored
 *   `.nvdb` files are present.
 */
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import {
  buildFromVdb,
  forEachTreeRegion,
  leafVoxels,
  nodeStats,
  NvdbFile,
  parseVdb,
  treeNodes,
  VDBToolsError,
  vdbQuantize,
  vdbReadValueCpu,
  vdbTreeNodes,
  type VDBTreeNode,
} from "../../src/tools/internal.js";
import { writeSyntheticVdb, type SynthLeaf, type SynthSpec } from "./synthetic-vdb.js";

type Coord = [number, number, number];
type Tile = Extract<VDBTreeNode, { kind: "tile" }>;
type Leaf = Extract<VDBTreeNode, { kind: "leaf" }>;

function makeLeaf(origin: Coord, fill: (n: number) => number, active: (n: number) => boolean): SynthLeaf {
  const values = new Float32Array(512);
  const valueMask = new Uint32Array(16);
  for (let n = 0; n < 512; n++) {
    values[n] = fill(n);
    if (active(n)) valueMask[n >>> 5]! |= 1 << (n & 31);
  }
  return { origin, values, valueMask };
}

// Every value is exact in binary16, so the Half image stores the same tiles. Origins differ on every axis so a
// swapped or shifted axis in the walk shows.
const LEAF_A = makeLeaf([24, 40, 8], (n) => n / 512, (n) => n % 3 === 0);
const LEAF_B = makeLeaf([16, -8, 104], (n) => -n / 256, (n) => n % 5 === 0);
const LEAF_A_ACTIVE = 171;
const LEAF_B_ACTIVE = 103;

const SPEC: SynthSpec = {
  fileVersion: 222,
  background: 0,
  rootTiles: [
    { origin: [-4096, 4096, 0], value: 0.25, active: true },
    { origin: [8192, 0, -4096], value: 9, active: false },
  ],
  uppers: [
    {
      origin: [0, 0, 0],
      tiles: [
        { origin: [128, 256, 384], value: 0.5, active: true },
        { origin: [256, 0, 1280], value: 7, active: false },
      ],
      lowers: [
        {
          origin: [0, 0, 0],
          tiles: [
            { origin: [8, 16, 32], value: 0.75, active: true },
            { origin: [16, 0, 120], value: 3, active: false },
          ],
          leaves: [LEAF_A],
        },
      ],
    },
    {
      origin: [0, -4096, 0],
      tiles: [],
      lowers: [{ origin: [0, -128, 0], tiles: [{ origin: [8, -8, 64], value: -1.5, active: true }], leaves: [LEAF_B] }],
    },
  ],
};

/** What the spec holds, as the walk reports it. */
const SPEC_TILES: Omit<Tile, "kind">[] = [
  { level: 3, origin: [-4096, 4096, 0], size: 4096, value: 0.25, active: true },
  { level: 3, origin: [8192, 0, -4096], size: 4096, value: 9, active: false },
  { level: 2, origin: [128, 256, 384], size: 128, value: 0.5, active: true },
  { level: 2, origin: [256, 0, 1280], size: 128, value: 7, active: false },
  { level: 1, origin: [8, 16, 32], size: 8, value: 0.75, active: true },
  { level: 1, origin: [16, 0, 120], size: 8, value: 3, active: false },
  { level: 1, origin: [8, -8, 64], size: 8, value: -1.5, active: true },
];

const byOrigin = (a: { origin: number[]; size?: number }, b: { origin: number[]; size?: number }): number =>
  (a.size ?? 0) - (b.size ?? 0) || a.origin[0]! - b.origin[0]! || a.origin[1]! - b.origin[1]! || a.origin[2]! - b.origin[2]!;

const floatImage = buildFromVdb(parseVdb(writeSyntheticVdb(SPEC)).grids[0]!);
const SYNTHETIC: [string, Uint32Array][] = [
  ["Float", floatImage],
  ["Fp8", vdbQuantize(floatImage, "fp8")],
  ["FpN", vdbQuantize(floatImage, "fpn")],
  ["Half", vdbQuantize(floatImage, "half")],
];

/**
 * The first place two lists differ, or null. The lists here have ~33,000 entries per upper node (every table slot
 * under `tiles: 'all'`), so a failure prints one line, not a diff of the lists.
 */
function firstDifference(got: readonly unknown[], want: readonly unknown[]): string | null {
  const n = Math.min(got.length, want.length);
  for (let i = 0; i < n; i++) {
    const a = JSON.stringify(got[i]);
    const b = JSON.stringify(want[i]);
    if (a !== b) return `entry ${i}: got ${a}, want ${b}`;
  }
  return got.length === want.length ? null : `got ${got.length} entries, want ${want.length}; first extra ${JSON.stringify((got.length > n ? got : want)[n])}`;
}

/** The checks every image must pass against the internals and the independent reader. */
function checkAgainstInternals(image: Uint32Array): { leaves: Leaf[]; tiles: Tile[] } {
  const all = [...vdbTreeNodes(image, { tiles: "all" })];

  // forEachTreeRegion: the same leaves and tiles, in the same order.
  const regions: { level: number; origin: number[]; dim: number; leaf: number; value: number }[] = [];
  forEachTreeRegion(image, (r) => regions.push({ ...r, origin: [...r.origin] }));
  expect(all.length).toBe(regions.length);
  // Plain comparisons (a grid has ~33,000 table slots per upper node): the first mismatch is reported.
  const wrong: string[] = [];
  for (let i = 0; i < all.length && wrong.length === 0; i++) {
    const n = all[i]!;
    const r = regions[i]!;
    if (n.level !== r.level || n.size !== r.dim || n.origin.join() !== r.origin.join()) wrong.push(`entry ${i}: ${JSON.stringify(n)} vs ${JSON.stringify(r)}`);
    if (n.kind === "tile") {
      if (r.leaf !== 0 || !Object.is(n.value, r.value)) wrong.push(`tile ${i}: ${JSON.stringify(n)} vs ${JSON.stringify(r)}`);
    } else if (n.kind === "leaf") {
      // leafVoxels: the active count is the leaf's own mask.
      let active = 0;
      for (const a of leafVoxels(image, r.leaf).active) active += a;
      if (n.activeVoxelCount !== active) wrong.push(`leaf ${i}: ${n.activeVoxelCount} active, leafVoxels ${active}`);
    } else {
      wrong.push(`unexpected ${n.kind} without internalNodes`);
    }
  }
  expect(wrong).toEqual([]);

  // treeNodes: upper, lower and leaf nodes in the same depth-first order; active tiles as a set.
  const reference = treeNodes(image);
  const nodes = [...vdbTreeNodes(image, { tiles: "none", internalNodes: true })];
  expect(firstDifference(nodes.map((n) => [n.level, n.origin]), reference.filter((n) => n.level < 3).map((n) => [n.level, n.origin]))).toBeNull();
  expect(firstDifference(nodes.map((n) => n.kind), nodes.map((n) => (["leaf", "lower", "upper"] as const)[n.level as 0 | 1 | 2]))).toBeNull();
  expect(firstDifference(nodes.map((n) => n.size), nodes.map((n) => [8, 128, 4096][n.level]))).toBeNull();
  const activeTiles = [...vdbTreeNodes(image, { leaves: false })] as Tile[];
  expect(activeTiles.every((t) => t.kind === "tile" && t.active)).toBe(true);
  expect(
    firstDifference(
      activeTiles.map((t) => ({ origin: t.origin, size: t.size, value: t.value })).sort(byOrigin),
      reference.flatMap((n) => n.activeTiles.map((t) => ({ origin: t.origin, size: t.dim, value: t.value }))).sort(byOrigin),
    ),
  ).toBeNull();

  // The default is leaves plus active tiles; the options only filter.
  const defaults = [...vdbTreeNodes(image)];
  expect(firstDifference(defaults, all.filter((n) => n.kind !== "tile" || n.active))).toBeNull();
  expect(firstDifference([...vdbTreeNodes(image, { tiles: "none" })], all.filter((n) => n.kind === "leaf"))).toBeNull();
  expect(firstDifference([...vdbTreeNodes(image, { leaves: false, tiles: "all" })], all.filter((n) => n.kind === "tile"))).toBeNull();
  expect(firstDifference([...vdbTreeNodes(image, { tiles: "all", internalNodes: true })].filter((n) => n.kind === "leaf" || n.kind === "tile"), all)).toBeNull();

  // vdbReadValueCpu (its own descent): a tile's value and state at its two extreme voxels.
  const tiles = all.filter((n): n is Tile => n.kind === "tile");
  for (const t of tiles) {
    const far: Coord = [t.origin[0] + t.size - 1, t.origin[1] + t.size - 1, t.origin[2] + t.size - 1];
    for (const ijk of [t.origin, far]) {
      const read = vdbReadValueCpu(image, ijk);
      if (wrong.length === 0 && (!Object.is(read.value, t.value) || read.active !== t.active)) wrong.push(`tile ${JSON.stringify(t)} reads ${JSON.stringify(read)} at ${ijk}`);
    }
  }
  expect(wrong).toEqual([]);

  // Every entry is its own object.
  const origins = new Set(all.map((n) => n.origin));
  expect(origins.size).toBe(all.length);
  // 'all' is every table slot without a child: beside the tiles a builder stored, inactive ones that hold the
  // background (0 on every grid here). Return the stored ones.
  const stored = tiles.filter((t) => t.active || t.value !== 0);
  expect(tiles.length - stored.length).toBeGreaterThan(0);
  return { leaves: all.filter((n): n is Leaf => n.kind === "leaf"), tiles: stored };
}

describe("vdbTreeNodes: a synthetic grid with tiles at every level", () => {
  it.each(SYNTHETIC)("%s: the tiles and leaves the spec put in", (_name, image) => {
    const { leaves, tiles } = checkAgainstInternals(image);
    const key = ({ level, origin, size, value, active }: Omit<Tile, "kind">) => ({ level, origin, size, value, active });
    expect(firstDifference(tiles.sort(byOrigin).map(key), [...SPEC_TILES].sort(byOrigin).map(key))).toBeNull();
    expect(leaves.sort(byOrigin)).toEqual([
      { kind: "leaf", level: 0, origin: [16, -8, 104], size: 8, activeVoxelCount: LEAF_B_ACTIVE },
      { kind: "leaf", level: 0, origin: [24, 40, 8], size: 8, activeVoxelCount: LEAF_A_ACTIVE },
    ]);
  });

  it.each(SYNTHETIC)("%s: nodes come before what they hold, in signed origin order", (_name, image) => {
    const kinds = [...vdbTreeNodes(image, { tiles: "all", internalNodes: true })]
      .filter((n) => n.kind !== "tile" || n.active || n.value !== 0) // drop the empty slots (inactive, background)
      .map((n) => `${n.kind}${n.level}@${n.origin.join(",")}`);
    expect(kinds.length).toBe(13);
    expect(kinds).toEqual([
      "tile3@-4096,4096,0",
      "upper2@0,-4096,0",
      "lower1@0,-128,0",
      "tile1@8,-8,64",
      "leaf0@16,-8,104",
      "upper2@0,0,0",
      "lower1@0,0,0",
      "tile1@8,16,32",
      "tile1@16,0,120",
      "leaf0@24,40,8",
      "tile2@128,256,384",
      "tile2@256,0,1280",
      "tile3@8192,0,-4096",
    ]);
  });

  it("stops early without walking the rest", () => {
    const walk = vdbTreeNodes(floatImage, { tiles: "all" });
    expect(walk.next().value).toEqual({ kind: "tile", level: 3, origin: [-4096, 4096, 0], size: 4096, value: 0.25, active: true });
    expect(walk.return().done).toBe(true);
    expect(walk.next().done).toBe(true);
  });
});

describe("vdbTreeNodes: bad input", () => {
  const code = (run: () => unknown): string => {
    try {
      run();
    } catch (error) {
      expect(error).toBeInstanceOf(VDBToolsError);
      return (error as VDBToolsError).code;
    }
    return "no error";
  };

  it("throws VDBToolsError at the first entry", () => {
    const walk = vdbTreeNodes(new Uint32Array(1024));
    expect(code(() => walk.next())).toBe("VDB_BAD_IMAGE");
    expect(code(() => [...vdbTreeNodes(floatImage, { tiles: "some" as "all" })])).toBe("VDB_BAD_OPTION");
    const vec3 = floatImage.slice();
    new DataView(vec3.buffer).setUint32(636, 6, true); // GridType Vec3f
    expect(code(() => [...vdbTreeNodes(vec3)])).toBe("VDB_UNSUPPORTED_GRID_TYPE");
  });
});

const PRIMITIVES = ["sphere_fog_float", "sphere_fog_fp8", "sphere_fog_fpn", "box_fog_float"] as const;
const fixtureUrl = (name: string, ext: string): URL => new URL(`../../../../fixtures/primitives/${name}.${ext}`, import.meta.url);
const present = PRIMITIVES.every((n) => existsSync(fixtureUrl(n, "nvdb")));

describe("vdbTreeNodes: native primitives", () => {
  it.skipIf(!present).each(PRIMITIVES)("%s: the sidecar's counts, the internals and the reader", (name) => {
    const bytes = readFileSync(fixtureUrl(name, "nvdb"));
    const image = NvdbFile.fromArrayBuffer(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer).gridImage(0);
    const sidecar = JSON.parse(readFileSync(fixtureUrl(name, "sidecar.json"), "utf8")) as {
      grid: { activeVoxelCount: number; nodeCounts: { leaf: number; lower: number; upper: number } };
    };
    const { leaves, tiles } = checkAgainstInternals(image);

    const counts = { leaf: 0, lower: 0, upper: 0, tile: 0 };
    for (const n of vdbTreeNodes(image, { internalNodes: true })) counts[n.kind]++;
    expect({ leaf: counts.leaf, lower: counts.lower, upper: counts.upper }).toEqual(sidecar.grid.nodeCounts);

    let active = 0;
    for (const l of leaves) active += l.activeVoxelCount;
    for (const t of tiles) if (t.active) active += t.size ** 3;
    expect(active).toBe(sidecar.grid.activeVoxelCount);

    // The root's stats cover every active tile (nodeStats decodes them per grid type).
    const root = nodeStats(image, 3, treeNodes(image)[0]!.address);
    for (const t of tiles) if (t.active) expect(t.value >= root.min && t.value <= root.max, `tile ${t.value} in [${root.min}, ${root.max}]`).toBe(true);
    if (name.startsWith("box")) expect(tiles.some((t) => t.active && t.level === 1), "the box's interior is lower-node tiles").toBe(true);
  });
});
