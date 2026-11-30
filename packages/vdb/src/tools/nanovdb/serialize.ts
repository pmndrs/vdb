/**
 * serialize.ts — lays a {@link BuiltTree} out into a complete, valid NanoVDB
 * FLOAT grid image (a flat little-endian u32 array), and the public
 * `vdbBuildFromDense` entry point.
 *
 * ## Memory layout (32-byte aligned throughout)
 *
 *   [GridData 672][TreeData 64][RootData 64 + tiles*32][uppers][lowers][leaves]
 *
 * Every block size is a multiple of 32 (GridData 672, TreeData 64, RootData
 * 64 + 32/tile, upper 270400, lower 33856, leaf 2144), so concatenating from a
 * 32-aligned base keeps every block 32-aligned with no interior padding — this
 * matches the layout native `nanovdb_convert` emits (verified against
 * `sphere_fog_float.nvdb`: tree@672, root@736 (offset 64 from tree), uppers
 * after the root table, etc.).
 *
 * ## Build order
 *
 *   1. buildTree() — voxels -> leaves (value mask + values) -> lower nodes
 *      (child leaves + background tiles) -> upper nodes -> root tiles; stats and
 *      per-node bbox aggregated bottom-up in that pass.
 *   2. Compute block offsets, allocate the image.
 *   3. Write nodes leaf-first is unnecessary — offsets are known up front, so we
 *      write GridData, TreeData, RootData+tiles, uppers, lowers, leaves, patching
 *      child offsets (relative to the containing node) as we go.
 *
 * ## nanovdb_convert byte-parity (DEFERRED — needs native tools)
 *
 * This wave's correctness bar is *value* parity through the repo's proven CPU
 * (`read-value.ts`) and WGSL readers, plus structural conformance, NOT byte
 * identity with `nanovdb_convert`. Three things differ from a native encode and
 * are intentionally out of scope here: (a) tile topology: `vdbBuildFromDense`
 * collapses uniform regions into tiles (K4.6, `collapse`), and the leaf path
 * keeps the source's tiles as they are (K4.1), (b) the real Full/Partial CRC checksum (we write the
 * "disabled" sentinel — see bytes.ts), and (c) native's trailing grid padding.
 * All three are tracked for the byte-parity follow-up; none affects any value a
 * reader returns.
 */

import { VDBToolsError } from "../errors.js";
import {
  CHECKSUM_DISABLED,
  GRID_CLASS_FOG_VOLUME,
  GRID_CLASS_LEVEL_SET,
  GRID_CLASS_STAGGERED,
  GRID_FLAGS_STATS_BBOX_BREADTH_FIRST,
  GRID_TYPE_HALF,
  GRID_NAME_MAX,
  GRID_OFF_BLIND_METADATA_COUNT,
  GRID_OFF_BLIND_METADATA_OFFSET,
  GRID_OFF_CHECKSUM,
  GRID_OFF_DATA0,
  GRID_OFF_DATA1,
  GRID_OFF_DATA2,
  GRID_OFF_FLAGS,
  GRID_OFF_GRID_CLASS,
  GRID_OFF_GRID_COUNT,
  GRID_OFF_GRID_INDEX,
  GRID_OFF_GRID_NAME,
  GRID_OFF_GRID_SIZE,
  GRID_OFF_GRID_TYPE,
  GRID_OFF_MAGIC,
  GRID_OFF_MAP,
  GRID_OFF_VERSION,
  GRID_OFF_VOXEL_SIZE,
  GRID_OFF_WORLD_BBOX,
  GRID_SIZE,
  GridImageWriter,
  LOWER_OFF_CHILD_MASK,
  LOWER_TABLE_COUNT,
  MAGIC_GRID,
  MAP_OFF_INVMATD,
  MAP_OFF_INVMATF,
  MAP_OFF_MATD,
  MAP_OFF_MATF,
  MAP_OFF_TAPERD,
  MAP_OFF_TAPERF,
  MAP_OFF_VECD,
  MAP_OFF_VECF,
  NODE_FLAG_STATS,
  NODE_OFF_BBOX_MAX,
  NODE_OFF_BBOX_MIN,
  NODE_OFF_FLAGS,
  NODE_OFF_VALUE_MASK,
  ROOT_OFF_BBOX_MAX,
  ROOT_OFF_BBOX_MIN,
  ROOT_OFF_TABLE_SIZE,
  ROOT_TILE_OFF_CHILD,
  ROOT_TILE_OFF_KEY,
  ROOT_TILE_OFF_STATE,
  TREE_OFF_NODE_COUNT_LEAF,
  TREE_OFF_NODE_COUNT_LOWER,
  TREE_OFF_NODE_COUNT_UPPER,
  TREE_OFF_NODE_OFFSET_LEAF,
  TREE_OFF_NODE_OFFSET_LOWER,
  TREE_OFF_NODE_OFFSET_ROOT,
  TREE_OFF_NODE_OFFSET_UPPER,
  TREE_OFF_TILE_COUNT_LOWER,
  TREE_OFF_TILE_COUNT_ROOT,
  TREE_OFF_TILE_COUNT_UPPER,
  TREE_OFF_VOXEL_COUNT,
  TREE_SIZE,
  UPPER_OFF_CHILD_MASK,
  UPPER_TABLE_COUNT,
  VERSION_PACKED,
} from "./bytes.js";
import { VDB_FLOAT_LEAF_CODEC, type VDBLeafCodec, writeVec3StatsBlock } from "./leaf-codec.js";
import { STATS_FLOAT_MAX, STATS_HALF_MAX, StatsAccumulator } from "./stats.js";
import {
  buildTree,
  buildTreeFromLeaves,
  type BuiltTree,
  type LeafInput,
  type LowerNode,
  type TileInput,
  type TileValue,
  type UpperNode,
  type VDBDenseLayout,
} from "./tree.js";

/** Options of {@link vdbBuildFromDense}. */
export interface VDBBuildFromDenseOptions {
  /** Index-space min corner of the dense block. Default [0,0,0]. */
  origin?: [number, number, number];
  /**
   * Voxel size in world units: a number (uniform), or `[x, y, z]` for an
   * anisotropic, axis-aligned Map (diagonal scale, as `vdbResampleGrid`
   * writes). Default 1.
   */
  voxelSize?: number | [number, number, number];
  /** World-space position of index coord `origin`. Default `origin * voxelSize` (per axis). */
  worldOrigin?: [number, number, number];
  /** Background (inactive) value. Default 0. */
  background?: number;
  /**
   * Active predicate. Omitted: active iff `value !== background` (exact).
   * Given: active iff `|value - background| > activeThreshold`.
   */
  activeThreshold?: number;
  /** Grid name (<256 bytes incl. NUL). Default "dense". */
  gridName?: string;
  /** Grid class. Default "FogVolume". */
  gridClass?: GridClassName;
  /**
   * Collapse uniform regions into tiles, as OpenVDB `tools::prune` at
   * tolerance 0 (K4.6): a leaf whose voxels are all active (or all inactive)
   * with one value becomes a lower-node tile, a lower node made only of equal
   * tiles an upper-node tile, and so on. Values read back identically.
   * Default true: a dense build has no native topology to keep.
   */
  collapse?: boolean;
  /**
   * How `values` is laid out (P1.17). `'x-major'` (default): `idx = (x * ny + y) * nz + z`, z fastest.
   * `'x-fastest'`: `idx = x + nx * (y + ny * z)`, the order of a 3D texture and of most simulation arrays; the
   * array is read in place (no transposed copy) and the image equals the one built from the transposed array, byte
   * for byte.
   */
  layout?: VDBDenseLayout;
}

/** Grid classes the serializer writes (NanoVDB `GridClass`). */
export type GridClassName = "FogVolume" | "LevelSet" | "Staggered" | "Unknown";

/** Result of a build, exposing metadata alongside the raw image. */
export interface VDBBuiltGrid {
  /** The grid image (little-endian u32 words, `GridData` at word 0). */
  image: Uint32Array;
  /** The grid's name. */
  gridName: string;
  /** Active voxel count. */
  voxelCount: number;
  /** Inclusive index-space box of the active voxels. */
  indexBBox: { min: [number, number, number]; max: [number, number, number] };
  /** World-space box (its max is one voxel beyond the max voxel's centre). */
  worldBBox: { min: [number, number, number]; max: [number, number, number] };
  /** Voxel size along x: the voxel size of a uniform grid. See {@link VDBBuiltGrid.voxelSizeXYZ} for all three. */
  voxelSize: number;
  /** Voxel size per axis (equal for a uniform grid; an anisotropic grid has a diagonal, non-uniform Map). */
  voxelSizeXYZ: [number, number, number];
  /** Number of nodes per level. */
  nodeCounts: { leaf: number; lower: number; upper: number };
  /** Active tiles per level (all 0 unless the source had active tiles). */
  tileCounts: { lower: number; upper: number; root: number };
}

const GRID_CLASS_ID: Record<GridClassName, number> = {
  FogVolume: GRID_CLASS_FOG_VOLUME,
  LevelSet: GRID_CLASS_LEVEL_SET,
  Staggered: GRID_CLASS_STAGGERED,
  Unknown: 0,
};

/**
 * Builds a complete FLOAT NanoVDB grid image from a dense array of shape
 * `[nx,ny,nz]` (x-major: idx = (x*ny + y)*nz + z; `layout: 'x-fastest'` reads
 * idx = x + nx*(y + ny*z) instead). With `collapse` (the default) an 8^3 block
 * of one value becomes a tile of its lower node, not a leaf.
 *
 * @param values The dense values, `nx * ny * nz` of them.
 * @param dims Voxels per axis `[nx, ny, nz]`.
 * @param opts Origin, voxel size, background, activity rule, name, class, collapsing and the array layout.
 */
export function vdbBuildFromDense(
  values: Float32Array,
  dims: [number, number, number],
  opts: VDBBuildFromDenseOptions = {},
): Uint32Array {
  return vdbBuildFromDenseDetailed(values, dims, opts).image;
}

/**
 * As `vdbBuildFromDense`, but also returns computed metadata (used by writeNvdb).
 *
 * @param values The dense values, `nx * ny * nz` of them.
 * @param dims Voxels per axis `[nx, ny, nz]`.
 * @param opts Origin, voxel size, background, activity rule, name, class and collapsing.
 */
export function vdbBuildFromDenseDetailed(
  values: Float32Array,
  dims: [number, number, number],
  opts: VDBBuildFromDenseOptions = {},
): VDBBuiltGrid {
  const [nx, ny, nz] = dims;
  if (nx < 0 || ny < 0 || nz < 0 || !Number.isInteger(nx) || !Number.isInteger(ny) || !Number.isInteger(nz)) {
    throw new VDBToolsError("VDB_BAD_OPTION", `vdbBuildFromDense: dims must be non-negative integers, got [${nx},${ny},${nz}]`);
  }
  if (values.length !== nx * ny * nz) {
    throw new VDBToolsError("VDB_BAD_OPTION", 
      `vdbBuildFromDense: values.length ${values.length} !== nx*ny*nz (${nx}*${ny}*${nz} = ${nx * ny * nz})`,
    );
  }

  const layout = opts.layout ?? "x-major";
  if (layout !== "x-major" && layout !== "x-fastest") {
    throw new VDBToolsError("VDB_BAD_OPTION", `vdbBuildFromDense: unknown layout "${String(layout)}" (expected "x-major" or "x-fastest")`);
  }
  const origin = opts.origin ?? [0, 0, 0];
  const voxelSizeXYZ = voxelSizeVec3(opts.voxelSize, "vdbBuildFromDense");
  const background = opts.background ?? 0;
  const gridName = opts.gridName ?? "dense";
  const gridClassId = GRID_CLASS_ID[opts.gridClass ?? "FogVolume"];
  const worldOrigin: [number, number, number] =
    opts.worldOrigin ?? [origin[0] * voxelSizeXYZ[0], origin[1] * voxelSizeXYZ[1], origin[2] * voxelSizeXYZ[2]];

  const nameBytes = new TextEncoder().encode(gridName);
  if (nameBytes.length + 1 > GRID_NAME_MAX) {
    throw new VDBToolsError("VDB_BAD_OPTION", 
      `vdbBuildFromDense: gridName is ${nameBytes.length} bytes; must be < ${GRID_NAME_MAX} (incl. NUL). ` +
        `Long grid names (HasLongGridName + blind metadata) are not supported in v1.`,
    );
  }

  const codec = VDB_FLOAT_LEAF_CODEC;
  const tree = buildTree(values, dims, {
    origin,
    background,
    activeThreshold: opts.activeThreshold,
    collapse: opts.collapse ?? true,
    layout,
  });

  const image = layoutGrid(tree, codec, {
    gridName,
    nameBytes,
    gridClassId,
    voxelSize: voxelSizeXYZ,
    worldOrigin,
    origin,
    background,
  });

  const indexBBox = bboxOrEmpty(tree.root);
  const worldBBox = worldBBoxFromIndex(indexBBox, voxelSizeXYZ, worldOrigin, origin);

  return {
    image,
    gridName,
    voxelCount: tree.activeVoxelCount,
    indexBBox,
    worldBBox,
    voxelSize: voxelSizeXYZ[0],
    voxelSizeXYZ,
    nodeCounts: { leaf: tree.leaves.length, lower: tree.lowers.length, upper: tree.uppers.length },
    tileCounts: { ...tree.tileCounts },
  };
}

/** A `voxelSize` option (number or `[x, y, z]`, default 1) as a validated per-axis vector. */
function voxelSizeVec3(vs: number | readonly number[] | undefined, fn: string): [number, number, number] {
  const v = vs ?? 1;
  const xyz: [number, number, number] = typeof v === "number" ? [v, v, v] : [v[0]!, v[1]!, v[2]!];
  if ((typeof v !== "number" && v.length !== 3) || !xyz.every((c) => Number.isFinite(c) && c > 0)) {
    throw new VDBToolsError("VDB_BAD_OPTION", `${fn}: voxelSize must be positive and finite (a number or [x, y, z]), got ${JSON.stringify(vs)}`);
  }
  return xyz;
}

/** Options of {@link vdbBuildFromLeavesDetailed}. */
export interface VDBBuildFromLeavesOptions {
  /**
   * Voxel size in world units: a number (uniform), or `[x, y, z]` for an
   * anisotropic, axis-aligned Map (diagonal scale). Default 1.
   */
  voxelSize?: number | [number, number, number];
  /** World-space translation (the NanoVDB Map's vec / index-origin world pos). Default [0,0,0]. */
  worldOrigin?: [number, number, number];
  /** Background (inactive) value: a number, or `[x, y, z]` for a Vec3f codec. Default 0. */
  background?: TileValue;
  /** Grid name (<256 bytes incl. NUL). Default "grid". */
  gridName?: string;
  /** Grid class. Default "FogVolume". */
  gridClass?: GridClassName;
  /**
   * Active tiles above leaf level (8^3 lower-node, 128^3 upper-node and 4096^3
   * root tiles), written as NanoVDB tiles rather than expanded into leaves. A
   * tile may not share a slot with a leaf or child node. Default: none.
   */
  tiles?: Iterable<TileInput>;
  /**
   * Collapse uniform leaves and nodes into tiles (OpenVDB `prune`, tolerance 0;
   * K4.6). Default false: this is the re-encoding path (`quantize`,
   * `buildFromVdb`), which keeps the source's topology so an image of a native
   * input keeps native's node counts and sizes.
   */
  collapse?: boolean;
}

/**
 * Builds a complete NanoVDB grid image from an iterator of already-materialised
 * leaves (each carrying its 8-aligned origin, all 512 values and a 512-bit value
 * mask), using the given {@link VDBLeafCodec}. This is the memory-frugal path —
 * leaves stream in, no dense array is ever allocated — that backs `buildFromVdb`
 * (parser leaves -> FLOAT) and `quantize` (an existing grid's leaves -> Fp8/FpN).
 *
 * @param leaves The leaves, in any order.
 * @param codec Encodes the leaves and constants (e.g. `VDB_FP8_LEAF_CODEC`).
 * @param opts Voxel size, origin, background, name, class, tiles and collapsing.
 */
export function vdbBuildFromLeavesDetailed(
  leaves: Iterable<LeafInput>,
  codec: VDBLeafCodec,
  opts: VDBBuildFromLeavesOptions = {},
): VDBBuiltGrid {
  const voxelSizeXYZ = voxelSizeVec3(opts.voxelSize, "buildFromLeaves");
  const components = codec.components ?? 1;
  const background: TileValue = opts.background ?? (components === 3 ? [0, 0, 0] : 0);
  if ((typeof background === "number") !== (components === 1)) {
    throw new VDBToolsError("VDB_BAD_OPTION", `buildFromLeaves: background must have ${components} component(s) for this codec`);
  }
  const gridName = opts.gridName ?? "grid";
  const gridClassId = GRID_CLASS_ID[opts.gridClass ?? "FogVolume"];
  const worldOrigin = opts.worldOrigin ?? [0, 0, 0];

  const nameBytes = new TextEncoder().encode(gridName);
  if (nameBytes.length + 1 > GRID_NAME_MAX) {
    throw new VDBToolsError("VDB_BAD_OPTION", 
      `buildFromLeaves: gridName is ${nameBytes.length} bytes; must be < ${GRID_NAME_MAX} (incl. NUL). ` +
        `Long grid names (HasLongGridName + blind metadata) are not supported in v1.`,
    );
  }

  const round = components === 1 ? codec.roundValue : undefined;
  const tree = round
    ? buildTreeFromLeaves(roundLeaves(leaves, round), roundTiles(opts.tiles, round), components, {
        collapse: opts.collapse === true,
        background: round(background as number),
      })
    : buildTreeFromLeaves(leaves, opts.tiles, components, { collapse: opts.collapse === true, background });
  const image = layoutGrid(tree, codec, {
    gridName,
    nameBytes,
    gridClassId,
    voxelSize: voxelSizeXYZ,
    worldOrigin,
    origin: [0, 0, 0],
    background,
  });

  const indexBBox = bboxOrEmpty(tree.root);
  const worldBBox = worldBBoxFromIndex(indexBBox, voxelSizeXYZ, worldOrigin, [0, 0, 0]);

  return {
    image,
    gridName,
    voxelCount: tree.activeVoxelCount,
    indexBBox,
    worldBBox,
    voxelSize: voxelSizeXYZ[0],
    voxelSizeXYZ,
    nodeCounts: { leaf: tree.leaves.length, lower: tree.lowers.length, upper: tree.uppers.length },
    tileCounts: { ...tree.tileCounts },
  };
}

/** Leaves with every value passed through the codec's `roundValue` (a copy; the input is not touched). */
function* roundLeaves(leaves: Iterable<LeafInput>, round: (v: number) => number): Iterable<LeafInput> {
  for (const leaf of leaves) {
    const values = new Float32Array(leaf.values.length);
    for (let n = 0; n < values.length; n++) values[n] = round(leaf.values[n]!);
    yield { ...leaf, values };
  }
}

function roundTiles(tiles: Iterable<TileInput> | undefined, round: (v: number) => number): TileInput[] | undefined {
  if (tiles === undefined) return undefined;
  return [...tiles].map((t) => ({ ...t, value: typeof t.value === "number" ? round(t.value) : t.value }));
}

interface LayoutParams {
  gridName: string;
  nameBytes: Uint8Array;
  gridClassId: number;
  voxelSize: [number, number, number];
  worldOrigin: [number, number, number];
  origin: [number, number, number];
  background: TileValue;
}

function layoutGrid(tree: BuiltTree, codec: VDBLeafCodec, p: LayoutParams): Uint32Array {
  const L = codec.layout;
  const nTiles = tree.rootTiles.length;
  const nUpper = tree.uppers.length;
  const nLower = tree.lowers.length;
  const nLeaf = tree.leaves.length;

  // Block base offsets (all multiples of 32).
  const treeOff = GRID_SIZE; // 672
  const rootOff = treeOff + TREE_SIZE; // 736
  const rootBlockSize = L.rootSize + nTiles * L.rootTileSize;
  const upperOff = rootOff + rootBlockSize;
  const lowerOff = upperOff + nUpper * L.upperSize;
  const leafOff = lowerOff + nLower * L.lowerSize;

  // Per-leaf plans + cumulative offsets. FLOAT/Fp8 leaves are fixed-size; FpN
  // leaves vary (96 + bitWidth*64), so the block is not a uniform stride.
  const leafPlans = tree.leaves.map((leaf) => codec.planLeaf(leaf.values));
  const leafByteOffset = new Array<number>(nLeaf);
  let leafAcc = 0;
  for (let i = 0; i < nLeaf; i++) {
    leafByteOffset[i] = leafAcc;
    leafAcc += leafPlans[i]!.byteSize;
  }
  const total = leafOff + leafAcc;

  const w = new GridImageWriter(total);

  const upperAbs = (i: number): number => upperOff + i * L.upperSize;
  const lowerAbs = (i: number): number => lowerOff + i * L.lowerSize;
  const leafAbs = (i: number): number => leafOff + leafByteOffset[i]!;

  // ---- GridData ----------------------------------------------------------
  writeGridData(w, tree, codec, p, total);

  // ---- TreeData ----------------------------------------------------------
  w.setU64(treeOff + TREE_OFF_NODE_OFFSET_LEAF, BigInt(leafOff - treeOff));
  w.setU64(treeOff + TREE_OFF_NODE_OFFSET_LOWER, BigInt(lowerOff - treeOff));
  w.setU64(treeOff + TREE_OFF_NODE_OFFSET_UPPER, BigInt(upperOff - treeOff));
  w.setU64(treeOff + TREE_OFF_NODE_OFFSET_ROOT, BigInt(rootOff - treeOff));
  w.setU32(treeOff + TREE_OFF_NODE_COUNT_LEAF, nLeaf);
  w.setU32(treeOff + TREE_OFF_NODE_COUNT_LOWER, nLower);
  w.setU32(treeOff + TREE_OFF_NODE_COUNT_UPPER, nUpper);
  // Active tiles exist only when the leaf-path source supplied them (K4.1).
  w.setU32(treeOff + TREE_OFF_TILE_COUNT_LOWER, tree.tileCounts.lower);
  w.setU32(treeOff + TREE_OFF_TILE_COUNT_UPPER, tree.tileCounts.upper);
  w.setU32(treeOff + TREE_OFF_TILE_COUNT_ROOT, tree.tileCounts.root);
  w.setU64(treeOff + TREE_OFF_VOXEL_COUNT, BigInt(tree.activeVoxelCount));

  // ---- RootData + tiles --------------------------------------------------
  const ibox = bboxOrEmpty(tree.root);
  writeCoord(w, rootOff + ROOT_OFF_BBOX_MIN, ibox.min);
  writeCoord(w, rootOff + ROOT_OFF_BBOX_MAX, ibox.max);
  w.setU32(rootOff + ROOT_OFF_TABLE_SIZE, nTiles);
  codec.writeConstant(w, rootOff + L.rootOffBackground, p.background);
  writeStats(w, codec, rootOff, L.rootOffMin, L.rootOffMax, L.rootOffAve, L.rootOffStdDev, tree.root);

  tree.rootTiles.forEach((tile, i) => {
    const tileOff = rootOff + L.rootSize + i * L.rootTileSize;
    w.setU64(tileOff + ROOT_TILE_OFF_KEY, tile.key);
    if (tile.child) {
      w.setI64(tileOff + ROOT_TILE_OFF_CHILD, BigInt(upperAbs(tile.child.memIndex) - rootOff));
      w.setU32(tileOff + ROOT_TILE_OFF_STATE, 0);
      // Child slot: the value field stays zero (the image is zero-filled).
    } else {
      // Root tile: no child (offset 0), state on (active) or off (inactive), the tile's value.
      w.setI64(tileOff + ROOT_TILE_OFF_CHILD, 0n);
      w.setU32(tileOff + ROOT_TILE_OFF_STATE, tile.active ? 1 : 0);
      codec.writeConstant(w, tileOff + L.rootTileOffValue, tile.value);
    }
  });

  // ---- Upper nodes -------------------------------------------------------
  for (const upper of tree.uppers) {
    writeInternalNode(w, upperAbs(upper.memIndex), upper, {
      tableCount: UPPER_TABLE_COUNT,
      childMaskOff: UPPER_OFF_CHILD_MASK,
      tableOff: L.upperOffTable,
      tableStride: L.tableStride,
      offMin: L.upperOffMin,
      offMax: L.upperOffMax,
      offAve: L.upperOffAve,
      offStdDev: L.upperOffStdDev,
      background: p.background,
      codec,
      childAbs: lowerAbs,
    });
  }

  // ---- Lower nodes -------------------------------------------------------
  for (const lower of tree.lowers) {
    writeInternalNode(w, lowerAbs(lower.memIndex), lower, {
      tableCount: LOWER_TABLE_COUNT,
      childMaskOff: LOWER_OFF_CHILD_MASK,
      tableOff: L.lowerOffTable,
      tableStride: L.tableStride,
      offMin: L.lowerOffMin,
      offMax: L.lowerOffMax,
      offAve: L.lowerOffAve,
      offStdDev: L.lowerOffStdDev,
      background: p.background,
      codec,
      childAbs: leafAbs,
    });
  }

  // ---- Leaf nodes --------------------------------------------------------
  for (const leaf of tree.leaves) {
    codec.encodeLeaf(w, leafAbs(leaf.memIndex), leaf, leafPlans[leaf.memIndex]!);
  }

  return w.u32;
}

interface InternalNodeWriteParams {
  tableCount: number;
  childMaskOff: number;
  tableOff: number;
  tableStride: number;
  offMin: number;
  offMax: number;
  offAve: number;
  offStdDev: number;
  background: TileValue;
  codec: VDBLeafCodec;
  /** Absolute byte offset of child with the given memIndex. */
  childAbs: (memIndex: number) => number;
}

function writeInternalNode(
  w: GridImageWriter,
  nodeOff: number,
  node: UpperNode | LowerNode,
  p: InternalNodeWriteParams,
): void {
  const s = node.stats;
  const bmin = s.isEmpty ? node.origin : s.bboxMin;
  const bmax = s.isEmpty ? node.origin : s.bboxMax;
  writeCoord(w, nodeOff + NODE_OFF_BBOX_MIN, bmin);
  writeCoord(w, nodeOff + NODE_OFF_BBOX_MAX, bmax);
  w.setU64(nodeOff + NODE_OFF_FLAGS, BigInt(NODE_FLAG_STATS));
  writeStats(w, p.codec, nodeOff, p.offMin, p.offMax, p.offAve, p.offStdDev, s);

  // Table: child slots hold an i64 offset (relative to this node); active
  // tiles set their value-mask bit and hold the tile value; every other slot
  // is an inactive background tile carrying the background value.
  const childSlots = node.children;
  const tiles = node.tiles;
  const inactiveTiles = node.inactiveTiles;
  const backgroundIsZero =
    typeof p.background === "number" ? p.background === 0 : p.background.every((c) => c === 0);
  for (let n = 0; n < p.tableCount; n++) {
    const slotOff = nodeOff + p.tableOff + n * p.tableStride;
    const child = childSlots.get(n);
    const tileValue = tiles.size > 0 ? tiles.get(n) : undefined;
    if (child !== undefined) {
      w.setMaskBit(nodeOff + p.childMaskOff, n);
      w.setI64(slotOff, BigInt(p.childAbs(child.memIndex) - nodeOff));
    } else if (tileValue !== undefined) {
      w.setMaskBit(nodeOff + NODE_OFF_VALUE_MASK, n);
      p.codec.writeConstant(w, slotOff, tileValue);
    } else if (inactiveTiles.size > 0 && inactiveTiles.has(n)) {
      p.codec.writeConstant(w, slotOff, inactiveTiles.get(n)!);
    } else if (!backgroundIsZero) {
      // Skip when background is 0: the buffer is already zero-filled.
      p.codec.writeConstant(w, slotOff, p.background);
    }
  }
}

function writeStats(
  w: GridImageWriter,
  codec: VDBLeafCodec,
  base: number,
  offMin: number,
  offMax: number,
  offAve: number,
  offStdDev: number,
  s: StatsAccumulator,
): void {
  if (codec.components === 3) {
    writeVec3StatsBlock(w, base, offMin, offMax, offAve, offStdDev, s);
    return;
  }
  // Min/max have the grid's value type (f32, or binary16 for Half); ave/stddev are f32.
  // Extrema's start value (the type's largest finite) stays when a node holds only +-inf (K7.H1).
  const finiteMax = codec.layout.gridType === GRID_TYPE_HALF ? STATS_HALF_MAX : STATS_FLOAT_MAX;
  codec.writeConstant(w, base + offMin, s.storedMin(finiteMax));
  codec.writeConstant(w, base + offMax, s.storedMax(finiteMax));
  w.setF32(base + offAve, s.average);
  w.setF32(base + offStdDev, s.stdDev);
}

function writeGridData(
  w: GridImageWriter,
  tree: BuiltTree,
  codec: VDBLeafCodec,
  p: LayoutParams,
  total: number,
): void {
  w.setU64(GRID_OFF_MAGIC, MAGIC_GRID);
  w.setU64(GRID_OFF_CHECKSUM, CHECKSUM_DISABLED);
  w.setU32(GRID_OFF_VERSION, VERSION_PACKED);
  w.setU32(GRID_OFF_FLAGS, GRID_FLAGS_STATS_BBOX_BREADTH_FIRST);
  w.setU32(GRID_OFF_GRID_INDEX, 0);
  w.setU32(GRID_OFF_GRID_COUNT, 1);
  w.setU64(GRID_OFF_GRID_SIZE, BigInt(total));
  // Grid name: C string in the fixed 256-byte inline field.
  w.setBytes(GRID_OFF_GRID_NAME, p.nameBytes); // NUL terminator already zero
  writeMap(w, p);
  writeWorldBBox(w, tree, p);
  const vs = p.voxelSize;
  w.setF64(GRID_OFF_VOXEL_SIZE, vs[0]);
  w.setF64(GRID_OFF_VOXEL_SIZE + 8, vs[1]);
  w.setF64(GRID_OFF_VOXEL_SIZE + 16, vs[2]);
  w.setU32(GRID_OFF_GRID_CLASS, p.gridClassId);
  w.setU32(GRID_OFF_GRID_TYPE, codec.layout.gridType);
  // No blind metadata: offset points at end-of-grid, count 0 (native
  // convention, verified on sphere_fog_float.nvdb).
  w.setU64(GRID_OFF_BLIND_METADATA_OFFSET, BigInt(total));
  w.setU32(GRID_OFF_BLIND_METADATA_COUNT, 0);
  w.setU32(GRID_OFF_DATA0, 0);
  w.setU64(GRID_OFF_DATA1, 0n);
  w.setU64(GRID_OFF_DATA2, 0n);
}

function writeMap(w: GridImageWriter, p: LayoutParams): void {
  const s = p.voxelSize;
  const t: [number, number, number] = [
    p.worldOrigin[0] - p.origin[0] * s[0],
    p.worldOrigin[1] - p.origin[1] * s[1],
    p.worldOrigin[2] - p.origin[2] * s[2],
  ];
  const mat = [s[0], 0, 0, 0, s[1], 0, 0, 0, s[2]];
  const invMat = [1 / s[0], 0, 0, 0, 1 / s[1], 0, 0, 0, 1 / s[2]];
  const mapBase = GRID_OFF_MAP;
  for (let i = 0; i < 9; i++) {
    w.setF32(mapBase + MAP_OFF_MATF + i * 4, mat[i]!);
    w.setF32(mapBase + MAP_OFF_INVMATF + i * 4, invMat[i]!);
    w.setF64(mapBase + MAP_OFF_MATD + i * 8, mat[i]!);
    w.setF64(mapBase + MAP_OFF_INVMATD + i * 8, invMat[i]!);
  }
  for (let i = 0; i < 3; i++) {
    w.setF32(mapBase + MAP_OFF_VECF + i * 4, t[i]!);
    w.setF64(mapBase + MAP_OFF_VECD + i * 8, t[i]!);
  }
  w.setF32(mapBase + MAP_OFF_TAPERF, 1);
  w.setF64(mapBase + MAP_OFF_TAPERD, 1);
}

function writeWorldBBox(w: GridImageWriter, tree: BuiltTree, p: LayoutParams): void {
  const ibox = bboxOrEmpty(tree.root);
  const wb = worldBBoxFromIndex(ibox, p.voxelSize, p.worldOrigin, p.origin);
  for (let a = 0; a < 3; a++) w.setF64(GRID_OFF_WORLD_BBOX + a * 8, wb.min[a]!);
  for (let a = 0; a < 3; a++) w.setF64(GRID_OFF_WORLD_BBOX + 24 + a * 8, wb.max[a]!);
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function writeCoord(w: GridImageWriter, off: number, c: readonly [number, number, number]): void {
  w.setI32(off, c[0]);
  w.setI32(off + 4, c[1]);
  w.setI32(off + 8, c[2]);
}

function bboxOrEmpty(s: StatsAccumulator): {
  min: [number, number, number];
  max: [number, number, number];
} {
  if (s.isEmpty) return { min: [0, 0, 0], max: [-1, -1, -1] };
  return { min: [...s.bboxMin], max: [...s.bboxMax] };
}

function worldBBoxFromIndex(
  ibox: { min: [number, number, number]; max: [number, number, number] },
  voxelSize: [number, number, number],
  worldOrigin: [number, number, number],
  origin: [number, number, number],
): { min: [number, number, number]; max: [number, number, number] } {
  const t = [
    worldOrigin[0] - origin[0] * voxelSize[0],
    worldOrigin[1] - origin[1] * voxelSize[1],
    worldOrigin[2] - origin[2] * voxelSize[2],
  ];
  const min: [number, number, number] = [0, 0, 0];
  const max: [number, number, number] = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    min[a] = ibox.min[a]! * voxelSize[a]! + t[a]!;
    // "+ one voxel" convention: world max corner is (indexMax + 1) * voxelSize.
    max[a] = (ibox.max[a]! + 1) * voxelSize[a]! + t[a]!;
  }
  return { min, max };
}
