/**
 * Partial NanoVDB grids (K4.22a-c1, docs/archive/handoffs/K4-22a.md (c) step 1).
 *
 * A grid image is GridData, TreeData, the root and its tiles, every upper node,
 * every lower node, then every leaf (breadth-first). Streamed in that order
 * (codec NONE, or HTTP compression), the image is a complete tree whose leaf
 * array is filled up to some byte. {@link NvdbPartialFiller} turns such a
 * buffer into an image every reader can already sample: each leaf that has not
 * fully arrived is replaced by a stand-in leaf that holds its lower node's
 * average in every voxel, the lower node's min / max / ave / stddev as its
 * stats, and no active voxel. Leaves that arrived read exactly as in the full
 * grid; tiles and the root read as in the full grid.
 *
 * The real bytes of the one leaf that straddles the arrived offset are kept
 * aside (`stash`) and put back before the next bytes are written, so the
 * buffer ends as the exact image.
 *
 * Grid types: FLOAT only in this slice (fixed-size leaves with f32 stats).
 * Others report `supported: false` and get no partial events.
 */

import { NvdbFormatError } from "./errors.js";
import { defineNumber, gridTypeConstantsFor, gridTypeIds, type GridTypeConstants } from "./cpu/stride-tables.js";

const GRID_SIZE = defineNumber("PNANOVDB_GRID_SIZE");
const TREE_SIZE = defineNumber("PNANOVDB_TREE_SIZE");
const TREE_OFF_LEAF = defineNumber("PNANOVDB_TREE_OFF_NODE_OFFSET_LEAF");
const TREE_OFF_LOWER = defineNumber("PNANOVDB_TREE_OFF_NODE_OFFSET_LOWER");
const TREE_OFF_COUNT_LEAF = defineNumber("PNANOVDB_TREE_OFF_NODE_COUNT_LEAF");
const TREE_OFF_COUNT_LOWER = defineNumber("PNANOVDB_TREE_OFF_NODE_COUNT_LOWER");
const LOWER_OFF_BBOX_MIN = defineNumber("PNANOVDB_LOWER_OFF_BBOX_MIN");
const LOWER_OFF_CHILD_MASK = defineNumber("PNANOVDB_LOWER_OFF_CHILD_MASK");
const LOWER_TABLE_COUNT = defineNumber("PNANOVDB_LOWER_TABLE_COUNT");
const LEAF_OFF_BBOX_MIN = defineNumber("PNANOVDB_LEAF_OFF_BBOX_MIN");
const LEAF_OFF_DIF_FLAGS = defineNumber("PNANOVDB_LEAF_OFF_BBOX_DIF_AND_FLAGS");
const LEAF_OFF_VALUE_MASK = defineNumber("PNANOVDB_LEAF_OFF_VALUE_MASK");
const LEAF_TABLE_COUNT = defineNumber("PNANOVDB_LEAF_TABLE_COUNT");

/** Bytes of a grid image that must be in before the leaves can be located (up to the first leaf). */
export function nvdbPartialHeaderBytes(): number {
  return GRID_SIZE + TREE_SIZE;
}

interface LeafSlot {
  /** Byte address of the leaf in the image. */
  addr: number;
  /** Leaf origin (index space). */
  origin: [number, number, number];
  /** Byte address of its lower node (stats source). */
  lower: number;
}

/**
 * Fills the missing leaves of one grid buffer being streamed in order. Create it
 * once `filled >= leafStart` (see {@link NvdbPartialFiller.tryCreate}).
 */
export class NvdbPartialFiller {
  readonly leafStart: number;
  readonly leafCount: number;
  readonly #grid: Uint8Array;
  readonly #view: DataView;
  readonly #c: GridTypeConstants;
  readonly #leaves: LeafSlot[];
  /** Index of the first leaf that has not fully arrived. */
  #first = 0;
  /** True once the first fill wrote every missing leaf's stand-in. */
  #started = false;
  #stash: { at: number; bytes: Uint8Array } | null = null;

  private constructor(grid: Uint8Array, c: GridTypeConstants, leafStart: number, leaves: LeafSlot[]) {
    this.#grid = grid;
    this.#view = new DataView(grid.buffer, grid.byteOffset, grid.byteLength);
    this.#c = c;
    this.leafStart = leafStart;
    this.#leaves = leaves;
    this.leafCount = leaves.length;
  }

  /**
   * The filler for `grid` (a buffer of the grid's full size, `filled` bytes in),
   * or null when the internal nodes are not all in yet, the grid has no leaves,
   * or its type has no stand-in leaf in this slice (anything but FLOAT).
   *
   * @param grid The grid's full-size buffer.
   * @param filled Bytes of it that have arrived (a prefix).
   * @param gridTypeId The grid type id from the FileMetaData.
   * @param label Names the grid in errors.
   */
  static tryCreate(grid: Uint8Array, filled: number, gridTypeId: number, label: string): NvdbPartialFiller | null {
    if (gridTypeId !== gridTypeIds.FLOAT) return null;
    if (filled < GRID_SIZE + TREE_SIZE) return null;
    const view = new DataView(grid.buffer, grid.byteOffset, grid.byteLength);
    const tree = GRID_SIZE;
    const off = (o: number) => {
      const v = view.getBigUint64(tree + o, true);
      if (v > BigInt(grid.byteLength)) throw new NvdbFormatError(`${label}: TreeData node offset ${v} past the ${grid.byteLength}-byte grid.`);
      return tree + Number(v);
    };
    const leafCount = view.getUint32(tree + TREE_OFF_COUNT_LEAF, true);
    const lowerCount = view.getUint32(tree + TREE_OFF_COUNT_LOWER, true);
    if (leafCount === 0 || lowerCount === 0) return null;
    const leafStart = off(TREE_OFF_LEAF);
    const lowerStart = off(TREE_OFF_LOWER);
    if (filled < leafStart) return null;
    const c = gridTypeConstantsFor("FLOAT");
    if (lowerStart + lowerCount * c.lower_size > leafStart || leafStart + leafCount * c.leaf_size > grid.byteLength) {
      throw new NvdbFormatError(`${label}: the TreeData's lower nodes or leaves do not fit the grid (${grid.byteLength} bytes).`);
    }
    const leaves: LeafSlot[] = [];
    for (let i = 0; i < lowerCount; i++) {
      const lower = lowerStart + i * c.lower_size;
      const ox = view.getInt32(lower + LOWER_OFF_BBOX_MIN, true) & ~127;
      const oy = view.getInt32(lower + LOWER_OFF_BBOX_MIN + 4, true) & ~127;
      const oz = view.getInt32(lower + LOWER_OFF_BBOX_MIN + 8, true) & ~127;
      for (let w = 0; w < LOWER_TABLE_COUNT / 32; w++) {
        let bits = view.getUint32(lower + LOWER_OFF_CHILD_MASK + w * 4, true);
        while (bits !== 0) {
          const b = 31 - Math.clz32(bits & -bits);
          bits &= bits - 1;
          const n = w * 32 + b;
          const rel = view.getBigInt64(lower + c.lower_off_table + n * c.table_stride, true);
          const addr = lower + Number(rel);
          if (addr < leafStart || addr + c.leaf_size > grid.byteLength || (addr - leafStart) % c.leaf_size !== 0) {
            throw new NvdbFormatError(`${label}: lower node ${i} slot ${n} points at byte ${addr}, not a leaf.`);
          }
          leaves.push({ addr, origin: [ox + ((n >> 8) & 15) * 8, oy + ((n >> 4) & 15) * 8, oz + (n & 15) * 8], lower });
        }
      }
    }
    if (leaves.length !== leafCount) {
      throw new NvdbFormatError(`${label}: the lower nodes point at ${leaves.length} leaves, the TreeData counts ${leafCount}.`);
    }
    leaves.sort((a, b) => a.addr - b.addr);
    for (let i = 1; i < leaves.length; i++) {
      if (leaves[i]!.addr === leaves[i - 1]!.addr) throw new NvdbFormatError(`${label}: two lower-node slots point at leaf byte ${leaves[i]!.addr}.`);
    }
    return new NvdbPartialFiller(grid, c, leafStart, leaves);
  }

  /** Puts back the real bytes of the straddling leaf; call before writing more bytes into the grid. */
  restore(): void {
    if (this.#stash) {
      this.#grid.set(this.#stash.bytes, this.#stash.at);
      this.#stash = null;
    }
  }

  /**
   * Makes the buffer a samplable image for `filled` bytes in: every leaf not
   * fully in becomes a stand-in. Returns the byte address of the first missing
   * leaf (the grid's size when every leaf is in) and the count of leaves in.
   */
  fill(filled: number): { arrived: number; leavesArrived: number } {
    const leaves = this.#leaves;
    const size = this.#c.leaf_size;
    let first = this.#first;
    while (first < leaves.length && leaves[first]!.addr + size <= filled) first++;
    this.#first = first;
    if (first === leaves.length) return { arrived: this.#grid.byteLength, leavesArrived: first };
    const straddle = leaves[first]!;
    if (straddle.addr < filled) this.#stash = { at: straddle.addr, bytes: this.#grid.slice(straddle.addr, filled) };
    if (!this.#started) {
      // First call: every missing leaf is still zeros.
      for (let i = first; i < leaves.length; i++) this.#standIn(leaves[i]!);
      this.#started = true;
    } else if (straddle.addr < filled) {
      // Real bytes reached into this leaf since the last fill; the leaves after it are still stand-ins.
      this.#standIn(straddle);
    }
    return { arrived: straddle.addr, leavesArrived: first };
  }

  #standIn(leaf: LeafSlot): void {
    const v = this.#view;
    const c = this.#c;
    const a = leaf.addr;
    this.#grid.fill(0, a, a + c.leaf_size);
    v.setInt32(a + LEAF_OFF_BBOX_MIN, leaf.origin[0], true);
    v.setInt32(a + LEAF_OFF_BBOX_MIN + 4, leaf.origin[1], true);
    v.setInt32(a + LEAF_OFF_BBOX_MIN + 8, leaf.origin[2], true);
    v.setUint32(a + LEAF_OFF_DIF_FLAGS, 0, true);
    for (let w = 0; w < LEAF_TABLE_COUNT / 32; w++) v.setUint32(a + LEAF_OFF_VALUE_MASK + w * 4, 0, true);
    const lo = leaf.lower;
    const ave = v.getFloat32(lo + c.lower_off_ave, true);
    v.setFloat32(a + c.leaf_off_min, v.getFloat32(lo + c.lower_off_min, true), true);
    v.setFloat32(a + c.leaf_off_max, v.getFloat32(lo + c.lower_off_max, true), true);
    v.setFloat32(a + c.leaf_off_ave, ave, true);
    v.setFloat32(a + c.leaf_off_stddev, v.getFloat32(lo + c.lower_off_stddev, true), true);
    for (let n = 0; n < LEAF_TABLE_COUNT; n++) v.setFloat32(a + c.leaf_off_table + n * 4, ave, true);
  }
}
