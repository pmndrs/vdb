/**
 * leaf-walk.ts — the LEAF node origins (index space) of a scalar grid image, for demo 06 (explorer)'s
 * "node-bbox wireframe" panel.
 *
 * Public API only (EX1b): `vdbTreeNodes` from `@pmndrs/vdb/tools` walks the image's tree (root entries in
 * table order, then each node's table by slot) and yields every leaf with its origin. It takes the scalar grid
 * types this page draws (Float, Half, Fp4, Fp8, Fp16, FpN).
 *
 * Tiles (a constant block an encoder stored in a node's table in place of a leaf, e.g. the solid interior of
 * `box_fog_float`) are not leaves and are left out of this panel on purpose: it shows "leaf-level bboxes".
 * `vdbTreeNodes(image, { leaves: false })` would give their boxes (origin, size, value).
 */
import { vdbTreeNodes } from "@pmndrs/vdb/tools";

export type IndexCoord = readonly [number, number, number];

export interface LeafWalkResult {
  /** Index-space min corner of each enumerated LEAF (a real 8^3 node), capped at `cap`. */
  origins: IndexCoord[];
  /** True total LEAF count in the tree (may exceed `origins.length` when capped). */
  total: number;
}

/** Enumerates real LEAF node origins (index space), capped at `cap` entries. */
export function walkLeafOrigins(image: Uint32Array, cap: number): LeafWalkResult {
  const origins: IndexCoord[] = [];
  let total = 0;
  for (const node of vdbTreeNodes(image, { tiles: "none" })) {
    total++;
    if (origins.length < cap) origins.push(node.origin);
  }
  return { origins, total };
}
