/**
 * K4.22a-c2: the synthetic grids of the partial-grid probe (`k4-partial.ts`) and of the twin's unit tests
 * (`packages/vdb/test/tools/partial-sample.test.ts` imports this file by path, Traps: a helper shared by a harness and
 * a vitest lives in the examples project).
 *
 * One world field F; the full grid samples it at voxel 0.5 (index origin [-8, 0, 4], so its index and world spaces
 * differ by a scale and an offset), the preview at voxel 1 and holds 2 + F (every preview read inside the blob is
 * >= 2, every full read <= 1.3, so a sample says which grid it came from). F is 0 on whole 8³ blocks of the full grid
 * (tiles next to leaves) and on the blob's outside.
 */
import { vdbBuildFromDense, vdbQuantize, treeNodes } from "../../../packages/vdb/src/tools/internal.js";

type Vec3 = [number, number, number];

/** The world field: a smooth blob, 0 outside radius 9 and in the octant x < -1, y > 12, z > 10 (block aligned). */
export function partialField(x: number, y: number, z: number): number {
  if (x < -1 && y >= 12 && z >= 10) return 0;
  const r = Math.hypot(x - 4, y - 10, z - 12);
  if (r >= 9) return 0;
  return (1 - r / 9) * (1 + 0.3 * Math.sin(1.7 * x + 0.9 * y - 1.3 * z));
}

function build(dims: Vec3, origin: Vec3, voxel: number, value: (w: Vec3) => number): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++) {
    for (let y = 0; y < dims[1]; y++) {
      for (let z = 0; z < dims[2]; z++) values[(x * dims[1] + y) * dims[2] + z] = value([(origin[0] + x) * voxel, (origin[1] + y) * voxel, (origin[2] + z) * voxel]);
    }
  }
  return vdbBuildFromDense(values, dims, { origin, voxelSize: voxel });
}

export interface PartialGrids {
  /** The full grid (FLOAT, voxel 0.5). */
  full: Uint32Array;
  /** The full grid as FpN (variable leaf sizes). */
  fullFpN: Uint32Array;
  /** The preview (FLOAT, voxel 1, values 2 + F inside the blob). */
  preview: Uint32Array;
}

export function partialGrids(): PartialGrids {
  const full = build([48, 40, 32], [-8, 0, 4], 0.5, (w) => partialField(...w));
  const preview = build([24, 20, 16], [-4, 0, 2], 1, (w) => {
    const v = partialField(...w);
    return v > 0 ? 2 + v : 0;
  });
  return { full, fullFpN: vdbQuantize(full, "fpn"), preview };
}

/** Byte addresses of a grid's leaves, ascending (an independent walk: `treeNodes`). */
export function leafStarts(image: Uint32Array): number[] {
  return treeNodes(image)
    .filter((n) => n.level === 0)
    .map((n) => n.address)
    .sort((a, b) => a - b);
}

/** Leaves in address order with their origins. */
export function leafList(image: Uint32Array): { address: number; origin: Vec3 }[] {
  return treeNodes(image)
    .filter((n) => n.level === 0)
    .map((n) => ({ address: n.address, origin: [...n.origin] as Vec3 }))
    .sort((a, b) => a.address - b.address);
}

/** Leaf address by leaf origin key (for an oracle that does not use the twin's tree walk). */
export function leafByOrigin(image: Uint32Array): Map<string, number> {
  const m = new Map<string, number>();
  for (const n of treeNodes(image)) if (n.level === 0) m.set(n.origin.join(","), n.address);
  return m;
}
