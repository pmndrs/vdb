/**
 * P1.12, the optional "B" path of the pathtracer integration: a NanoVDB grid to pmndrs/pathtracer's V3.2 sparse
 * brick atlas + indirection (`volumes.gridLayout: 'atlas'`, its `buildBrickAtlas(resolution, dense)` in
 * `packages/pathtracer/src/volume/volume.ts`, MIT, read at main `06488fa`), straight from the tree's leaves and tiles,
 * without a dense copy of the grid. Its kernels then read the atlas as they do today; the `.nvdb` is only the
 * delivery format.
 *
 * The layout is its own (bit for bit on the same field): bricks of 8³ cells, brick `c` holding the voxels
 * `[8c - 1, 8c + 7]` (its trilinear support, `ATLAS_CELL = 9` texels per side), a brick occupied when its majorant is
 * above 0 (`vdbBrickMajorant(image, { align: 'pathtracer' })`, equal to its `brickMajorants`, P1.2), occupied bricks
 * packed in x-fastest cell order into a near-cubic block of `ceil(cbrt(occupied))²` bricks per layer, and an `r32uint`
 * indirection `bx | by << 10 | bz << 20` (`0xffffffff` for an empty brick). The field is the P1.1 contract's: the grid
 * inside its index bbox, 0 outside it and outside `[0, resolution)`.
 */
import { VDBToolsError } from "../errors.js";
import type { VDBVec3 } from "../vdb/types.js";
import { brickMajorantLayout, vdbBrickMajorant } from "./majorant.js";
import { forEachTreeRegion, indexBBox, leafVoxels, type Vec3 } from "./march.js";

/** Brick edge in voxels (its `BRICK`). */
const BRICK = 8;
/** Atlas texels per brick side (its `ATLAS_CELL`: the brick plus a one-voxel apron on the low side). */
const CELL = BRICK + 1;
/** Indirection value of an empty brick (its `ATLAS_EMPTY`). */
const EMPTY = 0xffffffff;

/** pmndrs/pathtracer's V3.2 sparse brick atlas (its `BrickAtlas`), built by {@link vdbBrickAtlas}. */
export interface VDBBrickAtlas {
  /** The dense grid's voxel counts (`[0, resolution)` in index space). */
  resolution: VDBVec3;
  /** Bricks per axis over the grid: `floor((resolution + 8) / 8)` (its `brickDims`). */
  cells: VDBVec3;
  /** Atlas size in bricks. */
  bricks: VDBVec3;
  /** Atlas size in texels (`bricks * 9`). */
  dims: VDBVec3;
  /** The atlas texels, x fastest; voxels outside the grid (and empty texels) are 0. */
  data: Float32Array;
  /** One texel per brick of `cells`, x fastest: `0xffffffff` (empty) or `bx | by << 10 | bz << 20` (atlas brick). */
  indirection: Uint32Array;
  /** Occupied bricks. */
  occupied: number;
}

/** Options of {@link vdbBrickAtlas}. */
export interface VDBBrickAtlasOptions {
  /** The dense grid's voxel counts. Default `indexBBoxMax + 1` (the grid's bbox must lie in `[0, resolution - 1]`). */
  resolution?: VDBVec3;
}

/**
 * Builds pmndrs/pathtracer's V3.2 brick atlas and indirection (`volumes.gridLayout: 'atlas'`) from a NanoVDB grid image
 * (P1.12): the arrays its `buildBrickAtlas(resolution, dense)` gives for the dense grid of the same field, without
 * making that dense grid. Values come from the tree (leaf voxels active or not, tiles, the background), 0 outside the
 * index bbox and outside `[0, resolution)` (the P1.1 contract: for a `vdbBuildFromDense` image of its array, the
 * same array). Works on every scalar grid type (Fp values as decoded by the readers).
 *
 * @param image The grid image (little-endian u32 words, `GridData` at word 0).
 * @param options The dense grid's resolution.
 * @throws VDBToolsError `VDB_BAD_OPTION` for a bad resolution, a bbox outside it, or more occupied bricks than its
 *   10-bit atlas coordinates hold.
 */
export function vdbBrickAtlas(image: Uint32Array, options: VDBBrickAtlasOptions = {}): VDBBrickAtlas {
  const { min, max } = indexBBox(image);
  const resolution = options.resolution;
  let layout: ReturnType<typeof brickMajorantLayout>;
  try {
    layout = brickMajorantLayout(min, max, { align: "pathtracer", ...(resolution !== undefined ? { resolution } : {}) });
  } catch (e) {
    if (e instanceof VDBToolsError) throw new VDBToolsError("VDB_BAD_OPTION", `vdbBrickAtlas: ${e.message.replace(/^.*?vdbBrickMajorant: /, "")}`);
    throw e;
  }
  const n = layout.resolution;
  const cells = layout.dims;
  const total = cells[0] * cells[1] * cells[2];
  // A brick is occupied when its majorant (over the 9³ voxels its lookups read) is above 0: its `brickMajorants(..) > 0`.
  const mj = vdbBrickMajorant(image, { align: "pathtracer", resolution: n }).data;
  let occupied = 0;
  for (let i = 0; i < total; i++) if (mj[i]! > 0) occupied++;
  const ax = Math.max(1, Math.ceil(Math.cbrt(occupied)));
  const ay = ax;
  const az = Math.max(1, Math.ceil(occupied / (ax * ay)));
  if (ax > 1023 || az > 1023) throw new VDBToolsError("VDB_BAD_OPTION", `vdbBrickAtlas: ${occupied} bricks do not fit the atlas's 10-bit brick coordinates.`);
  const dims: Vec3 = [ax * CELL, ay * CELL, az * CELL];
  const data = new Float32Array(dims[0] * dims[1] * dims[2]);
  const indirection = new Uint32Array(total).fill(EMPTY);
  /** Atlas texel origin of each cell's brick (-1: empty). */
  const slot = new Int32Array(total).fill(-1);
  let k = 0;
  for (let i = 0; i < total; i++) {
    if (!(mj[i]! > 0)) continue;
    const bx = k % ax;
    const by = Math.floor(k / ax) % ay;
    const bz = Math.floor(k / (ax * ay));
    k++;
    indirection[i] = (bx | (by << 10) | (bz << 20)) >>> 0;
    slot[i] = bx * CELL + dims[0] * (by * CELL + dims[1] * (bz * CELL));
  }

  // Where the field comes from the tree: the bbox inside [0, n).
  const domLo: Vec3 = [Math.max(min[0], 0), Math.max(min[1], 0), Math.max(min[2], 0)];
  const domHi: Vec3 = [Math.min(max[0], n[0] - 1), Math.min(max[1], n[1] - 1), Math.min(max[2], n[2] - 1)];
  if (domLo.some((v, a) => v > domHi[a]!)) return { resolution: [...n], cells: [...cells], bricks: [ax, ay, az], dims, data, indirection, occupied };
  /** Calls `fill(texel, x, y, z)` for every voxel of the box [a, b] (inclusive, clipped to the domain) in every occupied brick that holds it. */
  const each = (a: Vec3, b: Vec3, fill: (texel: number, x: number, y: number, z: number) => void) => {
    const lo = [0, 1, 2].map((q) => Math.max(a[q]!, domLo[q]!));
    const hi = [0, 1, 2].map((q) => Math.min(b[q]!, domHi[q]!));
    if (lo.some((v, q) => v > hi[q]!)) return;
    // Brick c holds [8c - 1, 8c + 7]: the bricks meeting [lo, hi] are ceil((lo - 7) / 8) .. floor((hi + 1) / 8).
    const c0 = lo.map((v, q) => Math.max(0, Math.ceil((v - 7) / BRICK)));
    const c1 = hi.map((v, q) => Math.min(cells[q]! - 1, Math.floor((v + 1) / BRICK)));
    for (let cz = c0[2]!; cz <= c1[2]!; cz++)
      for (let cy = c0[1]!; cy <= c1[1]!; cy++)
        for (let cx = c0[0]!; cx <= c1[0]!; cx++) {
          const base = slot[cx + cells[0] * (cy + cells[1] * cz)]!;
          if (base < 0) continue;
          const o = [cx * BRICK - 1, cy * BRICK - 1, cz * BRICK - 1];
          const x0 = Math.max(lo[0]!, o[0]!), x1 = Math.min(hi[0]!, o[0]! + BRICK);
          const y0 = Math.max(lo[1]!, o[1]!), y1 = Math.min(hi[1]!, o[1]! + BRICK);
          const z0 = Math.max(lo[2]!, o[2]!), z1 = Math.min(hi[2]!, o[2]! + BRICK);
          for (let z = z0; z <= z1; z++)
            for (let y = y0; y <= y1; y++) {
              const row = base + (x0 - o[0]!) + dims[0] * (y - o[1]! + dims[1] * (z - o[2]!));
              for (let x = x0; x <= x1; x++) fill(row + (x - x0), x, y, z);
            }
        }
  };
  // Space under no root tile reads the background: fill it first (a no-op for background 0), then the tree overwrites.
  const regions: { lo: Vec3; hi: Vec3; level: number; leaf: number; value: number }[] = [];
  const { background } = forEachTreeRegion(image, (r) => {
    regions.push({ lo: r.origin, hi: [r.origin[0] + r.dim - 1, r.origin[1] + r.dim - 1, r.origin[2] + r.dim - 1], level: r.level, leaf: r.leaf, value: r.value });
  });
  if (background !== 0) each(domLo, domHi, (t) => (data[t] = background));
  for (const r of regions) {
    if (r.level > 0) {
      const v = r.value;
      each(r.lo, r.hi, (t) => (data[t] = v));
      continue;
    }
    const { values } = leafVoxels(image, r.leaf);
    const [ox, oy, oz] = r.lo;
    each(r.lo, r.hi, (t, x, y, z) => (data[t] = values[((x - ox) << 6) | ((y - oy) << 3) | (z - oz)]!));
  }
  return { resolution: [...n], cells: [...cells], bricks: [ax, ay, az], dims, data, indirection, occupied };
}
