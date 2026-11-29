/**
 * `vdbLevelSetMesh` (K3.7c): a triangle mesh of a level set's zero surface, for collision, export and
 * picking. The display path is the GPU trace (`VDBLevelSetMaterial`); this is the CPU mesh that replaces
 * mjurczyk/openvdb's `LevelSetMesh`.
 *
 * Method: "naive surface nets" after S. F. Gibson, "Constrained elastic surface nets: generating smooth
 * surfaces from binary segmented data" (MICCAI 1998). One vertex per cell (the 2x2x2 voxel corners) whose
 * corner values change sign across `isoValue`, placed at the mean of that cell's edge zero crossings
 * (linear interpolation on each sign-changing edge); one quad per sign-changing lattice edge joins the four
 * cells around the edge. There is no 256-case table (DIVERGES V58: Paul Bourke's marching-cubes tables have no
 * stated licence), and no code was ported: the method is the paper's, the code is ours.
 *
 * Sparse walk: the image's leaves are visited and every cell with a corner in a leaf is tested; a level set's
 * tiles and background are +-background, so a cell with no corner in a leaf never straddles `isoValue`
 * (`|isoValue|` must stay inside the band). Corners that fall in a neighbouring leaf, a tile or the background
 * are read from that block, so every grid type the CPU readers decode works (Float, Half, Fp4, Fp8, Fp16, FpN).
 * The mesh is a pure function of the image and the options.
 *
 * K3.7c-a options (each off by default; the default mesh is byte-identical to K3.7c's):
 * - `tiles`: also visit the shell of every tile on the far side of `isoValue` from the background, so grids whose
 *   tiles hold other values (fog volumes, unclamped distance grids) mesh where tiles meet tiles or the background.
 * - `relax`: Gibson's constrained relaxation (each vertex to the mean of its linked neighbours, clamped to its own
 *   cell), Jacobi iterations with the neighbours summed in a fixed direction order.
 * - `project`: Newton steps on the cell's trilinear field put each vertex on the iso surface (within its cell).
 * - `vdbLevelSetMeshChunks`: the same mesh in index-space chunks (bounded memory); a chunk owns the quads of the
 *   lattice edges that start in its box, and a seam vertex is computed from the same eight corner values in both
 *   chunks, so seams match bit for bit and the chunks joined are the one-shot mesh.
 */
import { VDBToolsError } from "../errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../nanovdb/bytes.js";
import { forEachTreeRegion, indexBBox, leafVoxels, vdbReadValueF32Cpu, type Vec3 } from "./march.js";

/** Options of {@link vdbLevelSetMesh}. */
export interface VDBLevelSetMeshOptions {
  /**
   * The level to mesh, in the grid's value units. Default 0. Without `tiles` it must lie inside the narrow band
   * (`|isoValue| < background`) of a grid with a positive background.
   */
  isoValue?: number;
  /** `'world'` (default): positions through the grid's affine. `'index'`: index (voxel) coordinates. */
  space?: "world" | "index";
  /**
   * Also return per-vertex unit normals pointing toward positive values (out of the solid): the gradient of the
   * trilinear field at the vertex, through `W^T` (W = world-to-index) in world space. Default false.
   */
  normals?: boolean;
  /**
   * Clip to an inclusive index-space voxel box. A cell is meshed when all eight of its corner voxels lie inside, so
   * the mesh is open where the box cuts the surface. Default: the whole grid.
   */
  bbox?: { min: readonly [number, number, number]; max: readonly [number, number, number] };
  /**
   * Also mesh cells whose corners lie only in tiles and the background (no leaf), as fog volumes and unclamped
   * distance grids need where a tile meets the background or another tile. The shell of every tile on the far side
   * of `isoValue` from the background is visited (a 4096³ root tile's shell is 1.5 M blocks). Any `isoValue` is
   * then allowed, except on a clamped narrow band (every tile and the background ±background): there is no surface
   * at `|isoValue| >= background` to find. Default false (leaves only).
   */
  tiles?: boolean;
  /**
   * Iterations of Gibson's constrained relaxation: each vertex moves to the mean of the vertices it shares a quad
   * edge with, clamped to its own cell. Smooths the faceting of binary-like data; on a distance field it pulls
   * vertices off the iso surface unless `project` is set. Default 0.
   */
  relax?: number;
  /**
   * Move each vertex onto the trilinear iso surface of its cell (Newton steps along the gradient, clamped to the
   * cell), after any relaxation. Default false (the mean of the cell's edge crossings).
   */
  project?: boolean;
}

/** Options of {@link vdbLevelSetMeshChunks}. */
export interface VDBLevelSetMeshChunkOptions extends VDBLevelSetMeshOptions {
  /** Chunk edge in cells (index voxels), an integer of at least 8; chunks are aligned to multiples of it. Default 256. */
  chunkSize?: number;
}

/** Result of {@link vdbLevelSetMesh}. */
export interface VDBLevelSetMesh {
  /** `vertexCount * 3` floats (x, y, z per vertex), in `space`. */
  positions: Float32Array;
  /** `triangleCount * 3` vertex indices, wound counter-clockwise seen from outside (normals point to positive values). */
  indices: Uint32Array;
  /** `vertexCount * 3` unit normals when `normals` was set. */
  normals?: Float32Array;
  vertexCount: number;
  triangleCount: number;
  /** The space of `positions`. */
  space: "world" | "index";
}

/** One chunk of {@link vdbLevelSetMeshChunks}: a mesh with only the vertices its triangles use. */
export interface VDBLevelSetMeshChunk extends VDBLevelSetMesh {
  /**
   * The cells this chunk owns: those whose min corner voxel lies in this inclusive index box. A chunk holds the
   * triangles of the lattice edges that start at those voxels, so its vertices reach one cell below `min`.
   */
  bbox: { min: [number, number, number]; max: [number, number, number] };
}

/** The 12 cell edges as corner pairs (corner bit 0 = +x, 1 = +y, 2 = +z). */
const EDGES: readonly (readonly [number, number])[] = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

/** The relaxation's neighbour directions, in summation order: -x, +x, -y, +y, -z, +z. */
const DIRS: readonly Vec3[] = [
  [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
];

interface Block {
  values: Float32Array | null;
  constant: number;
}

interface Box {
  min: Vec3;
  max: Vec3;
}

/** Everything a mesh pass needs, validated once. */
interface Prepared {
  image: Uint32Array;
  iso: number;
  space: "world" | "index";
  wantNormals: boolean;
  clipMin: Vec3;
  clipMax: Vec3;
  relax: number;
  project: boolean;
  mat: number[];
  inv: number[];
  vec: number[];
  mirrored: boolean;
  /** Block (8³) origins to visit: the leaves, then (with `tiles`) the tile shell blocks next to a crossing. */
  blocks: Vec3[];
  cellKey: (x: number, y: number, z: number) => number;
  getBlock: (bx: number, by: number, bz: number) => Block;
}

const emptyMesh = (space: "world" | "index", wantNormals: boolean): VDBLevelSetMesh => ({
  positions: new Float32Array(0),
  indices: new Uint32Array(0),
  ...(wantNormals ? { normals: new Float32Array(0) } : {}),
  vertexCount: 0,
  triangleCount: 0,
  space,
});

/** Validates the options and indexes the image; `space` and `wantNormals` come back for an empty result. */
function prepare(image: Uint32Array, options: VDBLevelSetMeshOptions, name: string): Prepared | { empty: true; space: "world" | "index"; wantNormals: boolean } {
  const bad = (message: string): never => {
    throw new VDBToolsError("VDB_BAD_OPTION", `${name}: ${message}`);
  };
  if (!(image instanceof Uint32Array)) throw new VDBToolsError("VDB_BAD_IMAGE", `${name}: image must be a Uint32Array grid image`);
  const iso = options.isoValue ?? 0;
  if (!Number.isFinite(iso)) bad(`isoValue ${iso} is not finite`);
  const space = options.space ?? "world";
  if (space !== "world" && space !== "index") bad(`space must be 'world' or 'index', got ${String(space)}`);
  const wantNormals = options.normals ?? false;
  let clipMin: Vec3 = [-Infinity, -Infinity, -Infinity];
  let clipMax: Vec3 = [Infinity, Infinity, Infinity];
  if (options.bbox) {
    const { min, max } = options.bbox;
    for (let a = 0; a < 3; a++) {
      if (!Number.isInteger(min[a]) || !Number.isInteger(max[a])) bad("bbox corners must be integers (index voxels)");
      if (min[a]! > max[a]!) bad(`bbox min ${min[a]} exceeds max ${max[a]} on axis ${a}`);
    }
    clipMin = [min[0], min[1], min[2]];
    clipMax = [max[0], max[1], max[2]];
  }
  const relax = options.relax ?? 0;
  if (!Number.isInteger(relax) || relax < 0) bad(`relax must be a non-negative integer, got ${String(relax)}`);
  const project = options.project ?? false;
  if (typeof project !== "boolean") bad(`project must be a boolean, got ${String(project)}`);
  const tiles = options.tiles ?? false;
  if (typeof tiles !== "boolean") bad(`tiles must be a boolean, got ${String(tiles)}`);

  indexBBox(image); // validates the image (VDB_BAD_IMAGE / VDB_UNSUPPORTED_GRID_TYPE)

  // The grid's affine, f64.
  const view = new DataView(image.buffer, image.byteOffset, image.byteLength);
  const mat = Array.from({ length: 9 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_MATD + i * 8, true));
  const inv = Array.from({ length: 9 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD + i * 8, true));
  const vec = Array.from({ length: 3 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_VECD + i * 8, true));
  const det =
    mat[0]! * (mat[4]! * mat[8]! - mat[5]! * mat[7]!) -
    mat[1]! * (mat[3]! * mat[8]! - mat[5]! * mat[6]!) +
    mat[2]! * (mat[3]! * mat[7]! - mat[4]! * mat[6]!);
  const mirrored = space === "world" && det < 0;

  // The leaves.
  const origins: Vec3[] = [];
  const addresses: number[] = [];
  const { background } = forEachTreeRegion(image, (r) => {
    if (r.level === 0) {
      origins.push(r.origin);
      addresses.push(r.leaf);
    }
  });
  // The tiles on the far side of the iso value from the background (a second walk: the background is known now).
  const farTiles: { origin: Vec3; dim: number }[] = [];
  if (tiles) {
    const bgInside = background < iso;
    let clamped = background !== 0;
    forEachTreeRegion(image, (r) => {
      if (r.level === 0) return;
      if (Math.abs(r.value) !== Math.abs(background)) clamped = false;
      if (r.value < iso !== bgInside) farTiles.push({ origin: r.origin, dim: r.dim });
    });
    if (clamped && !(Math.abs(iso) < Math.abs(background))) {
      bad(
        `isoValue ${iso} is outside the narrow band (|isoValue| < background ${Math.abs(background)}), and every tile and the background hold ±background (a clamped band): there is no surface there to mesh`,
      );
    }
  } else if (background > 0 && !(Math.abs(iso) < background)) {
    bad(
      `isoValue ${iso} is outside the narrow band (|isoValue| < background ${background}): tiles could straddle it, and only leaves are meshed (tiles: true meshes tiles too, for a grid whose tiles hold other values)`,
    );
  }
  if (origins.length === 0 && farTiles.length === 0) return { empty: true, space, wantNormals };

  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  const extend = (o: Vec3, d: number) => {
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a]!, o[a]!);
      hi[a] = Math.max(hi[a]!, o[a]! + d - 8);
    }
  };
  for (const o of origins) extend(o, 8);
  for (const t of farTiles) extend(t.origin, t.dim);
  // Block (8^3) keys, relative to the leaf extent, padded by one block each side.
  const bn: Vec3 = [(hi[0] - lo[0]) / 8 + 3, (hi[1] - lo[1]) / 8 + 3, (hi[2] - lo[2]) / 8 + 3];
  const blockKey = (bx: number, by: number, bz: number): number =>
    ((bx - lo[0] / 8 + 1) * bn[1] + (by - lo[1] / 8 + 1)) * bn[2] + (bz - lo[2] / 8 + 1);
  const leafAt = new Map<number, number>();
  for (let i = 0; i < origins.length; i++) {
    const o = origins[i]!;
    leafAt.set(blockKey(o[0] / 8, o[1] / 8, o[2] / 8), addresses[i]!);
  }
  // Cell keys, relative to the leaf extent padded by 2 voxels.
  const cn: Vec3 = [hi[0] - lo[0] + 12, hi[1] - lo[1] + 12, hi[2] - lo[2] + 12];
  const cellKey = (x: number, y: number, z: number): number => ((x - lo[0] + 2) * cn[1] + (y - lo[1] + 2)) * cn[2] + (z - lo[2] + 2);
  if (cn[0] * cn[1] * cn[2] > Number.MAX_SAFE_INTEGER) throw new VDBToolsError("VDB_BAD_IMAGE", `${name}: the grid's extent is too large to key`);

  // Decoded leaf blocks (a bounded cache); a block with no leaf is one tile or the background: one value.
  const blocks = new Map<number, Block>();
  const getBlock = (bx: number, by: number, bz: number): Block => {
    const key = blockKey(bx, by, bz);
    let b = blocks.get(key);
    if (b) {
      // Least recently used goes first: a hit moves the block to the back.
      blocks.delete(key);
      blocks.set(key, b);
      return b;
    }
    const addr = leafAt.get(key);
    b = addr !== undefined ? { values: leafVoxels(image, addr).values, constant: 0 } : { values: null, constant: vdbReadValueF32Cpu(image, [bx * 8, by * 8, bz * 8]) };
    if (blocks.size >= 4096) blocks.delete(blocks.keys().next().value as number);
    blocks.set(key, b);
    return b;
  };

  // The tile shell blocks with a constant neighbour block (outside the tile) on the other side of the iso value.
  const visit: Vec3[] = origins.slice();
  for (const t of farTiles) {
    const n = t.dim / 8;
    const t0: Vec3 = [t.origin[0] / 8, t.origin[1] / 8, t.origin[2] / 8];
    const tileInside = getBlock(t0[0], t0[1], t0[2]).constant < iso;
    for (let i = 0; i < n; i++) {
      const edgeI = i === 0 || i === n - 1;
      for (let j = 0; j < n; j++) {
        const edgeJ = edgeI || j === 0 || j === n - 1;
        // Interior rows: only the two z faces.
        const step = edgeJ ? 1 : Math.max(1, n - 1);
        for (let k = 0; k < n; k += step) {
          const b: Vec3 = [t0[0] + i, t0[1] + j, t0[2] + k];
          let crossing = false;
          for (let d = 0; d < 27 && !crossing; d++) {
            if (d === 13) continue;
            const nx = b[0] + ((d / 9) | 0) - 1;
            const ny = b[1] + (((d / 3) | 0) % 3) - 1;
            const nz = b[2] + (d % 3) - 1;
            if (nx >= t0[0] && nx < t0[0] + n && ny >= t0[1] && ny < t0[1] + n && nz >= t0[2] && nz < t0[2] + n) continue;
            const nb = getBlock(nx, ny, nz);
            if (nb.values === null && nb.constant < iso !== tileInside) crossing = true;
          }
          if (crossing) visit.push([b[0] * 8, b[1] * 8, b[2] * 8]);
        }
      }
    }
  }

  return { image, iso, space, wantNormals, clipMin, clipMax, relax, project, mat, inv, vec, mirrored, blocks: visit, cellKey, getBlock };
}

/** The gradient of the trilinear field of corners `v` at local `(u, w, s)`, into `out`. */
function cellGradient(v: ArrayLike<number>, u: number, w: number, s: number, out: number[]): void {
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  const dxs = (y: number, z: number) => v[1 + 2 * y + 4 * z]! - v[2 * y + 4 * z]!;
  const dys = (x: number, z: number) => v[x + 2 + 4 * z]! - v[x + 4 * z]!;
  const dzs = (x: number, y: number) => v[x + 2 * y + 4]! - v[x + 2 * y]!;
  out.push(
    lerp(lerp(dxs(0, 0), dxs(1, 0), w), lerp(dxs(0, 1), dxs(1, 1), w), s),
    lerp(lerp(dys(0, 0), dys(1, 0), u), lerp(dys(0, 1), dys(1, 1), u), s),
    lerp(lerp(dzs(0, 0), dzs(1, 0), u), lerp(dzs(0, 1), dzs(1, 1), u), w),
  );
}

/** The trilinear field of corners `v` at local `(u, w, s)`. */
function cellValue(v: ArrayLike<number>, u: number, w: number, s: number): number {
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  return lerp(lerp(lerp(v[0]!, v[1]!, u), lerp(v[2]!, v[3]!, u), w), lerp(lerp(v[4]!, v[5]!, u), lerp(v[6]!, v[7]!, u), w), s);
}

const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);

/**
 * Meshes the cells with a corner in `blockList` (block origins). `region` limits the cells (their min corners,
 * inclusive) that get a vertex; `owned` limits the quads that become triangles to those whose lattice edge starts in
 * it, and drops the vertices no triangle uses (chunk mode). Both null: the one-shot mesh.
 */
function meshBlocks(P: Prepared, blockList: readonly Vec3[], region: Box | null, owned: Box | null): VDBLevelSetMesh {
  const { iso, cellKey, getBlock, space, wantNormals, mat, inv, vec, mirrored } = P;
  const moving = P.relax > 0 || P.project;
  const cellLo: Vec3 = [0, 1, 2].map((a) => Math.max(P.clipMin[a]!, region ? region.min[a]! : -Infinity)) as Vec3;
  const cellHi: Vec3 = [0, 1, 2].map((a) => Math.min(P.clipMax[a]! - 1, region ? region.max[a]! : Infinity)) as Vec3;

  // Pass 1: a vertex per crossing cell.
  const vertexOf = new Map<number, number>();
  const cellXYZ: number[] = [];
  const flags: number[] = [];
  const pos: number[] = []; // index space, f64
  const grad: number[] = [];
  const corners: number[] = []; // 8 per vertex when vertices move
  const vals = new Float32Array(1000); // the block's corner block: index -1..8 per axis
  const v = new Float64Array(8);
  const nb: Block[] = new Array<Block>(27);
  for (const o of blockList) {
    // The block's cells have min corners o - 1 .. o + 7: skip a block the clip box or the region leaves no cell of.
    if (o[0] + 7 < cellLo[0] || o[0] - 1 > cellHi[0] || o[1] + 7 < cellLo[1] || o[1] - 1 > cellHi[1] || o[2] + 7 < cellLo[2] || o[2] - 1 > cellHi[2]) continue;
    for (let i = -1; i <= 1; i++) {
      for (let j = -1; j <= 1; j++) {
        for (let k = -1; k <= 1; k++) nb[(i + 1) * 9 + (j + 1) * 3 + (k + 1)] = getBlock(o[0] / 8 + i, o[1] / 8 + j, o[2] / 8 + k);
      }
    }
    for (let i = 0; i < 10; i++) {
      const bi = i === 0 ? 0 : i === 9 ? 2 : 1;
      const lx = (i + 7) & 7;
      for (let j = 0; j < 10; j++) {
        const bj = j === 0 ? 0 : j === 9 ? 2 : 1;
        const ly = (j + 7) & 7;
        for (let k = 0; k < 10; k++) {
          const bk = k === 0 ? 0 : k === 9 ? 2 : 1;
          const b = nb[bi * 9 + bj * 3 + bk]!;
          vals[(i * 10 + j) * 10 + k] = b.values ? b.values[(lx << 6) | (ly << 3) | ((k + 7) & 7)]! : b.constant;
        }
      }
    }
    for (let ci = 0; ci < 9; ci++) {
      const cx = o[0] + ci - 1;
      if (cx < cellLo[0] || cx > cellHi[0]) continue;
      for (let cj = 0; cj < 9; cj++) {
        const cy = o[1] + cj - 1;
        if (cy < cellLo[1] || cy > cellHi[1]) continue;
        for (let ck = 0; ck < 9; ck++) {
          const cz = o[2] + ck - 1;
          if (cz < cellLo[2] || cz > cellHi[2]) continue;
          const base = (ci * 10 + cj) * 10 + ck;
          let mask = 0;
          for (let c = 0; c < 8; c++) {
            const x = vals[base + (c & 1) * 100 + ((c >> 1) & 1) * 10 + ((c >> 2) & 1)]!;
            v[c] = x;
            if (x < iso) mask |= 1 << c;
          }
          if (mask === 0 || mask === 255) continue;
          const key = cellKey(cx, cy, cz);
          if (vertexOf.has(key)) continue;
          let sx = 0;
          let sy = 0;
          let sz = 0;
          let n = 0;
          for (const [a, b] of EDGES) {
            if (((mask >> a) & 1) === ((mask >> b) & 1)) continue;
            const t = (iso - v[a]!) / (v[b]! - v[a]!);
            sx += (a & 1) + t * ((b & 1) - (a & 1));
            sy += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1));
            sz += ((a >> 2) & 1) + t * (((b >> 2) & 1) - ((a >> 2) & 1));
            n++;
          }
          const u = sx / n;
          const w = sy / n;
          const s = sz / n;
          vertexOf.set(key, cellXYZ.length / 3);
          cellXYZ.push(cx, cy, cz);
          pos.push(cx + u, cy + w, cz + s);
          flags.push(
            (((mask ^ (mask >> 1)) & 1) | (((mask ^ (mask >> 2)) & 1) << 1) | (((mask ^ (mask >> 4)) & 1) << 2)) | ((mask & 1) << 3),
          );
          if (moving) for (let c = 0; c < 8; c++) corners.push(v[c]!);
          else if (wantNormals) cellGradient(v, u, w, s, grad);
        }
      }
    }
  }

  // Pass 2: a quad per sign-changing lattice edge starting at a crossing cell's min corner.
  const vertexCount = cellXYZ.length / 3;
  const quads: number[] = []; // 4 per quad, counter-clockwise seen from outside
  const quadOwned: boolean[] = [];
  const at = new Int32Array(3);
  for (let vi = 0; vi < vertexCount; vi++) {
    const f = flags[vi]!;
    at[0] = cellXYZ[3 * vi]!;
    at[1] = cellXYZ[3 * vi + 1]!;
    at[2] = cellXYZ[3 * vi + 2]!;
    const isOwned =
      !owned ||
      (at[0]! >= owned.min[0] && at[0]! <= owned.max[0] && at[1]! >= owned.min[1] && at[1]! <= owned.max[1] && at[2]! >= owned.min[2] && at[2]! <= owned.max[2]);
    // In chunk mode, quads outside the owned box matter only as relaxation links.
    if (!isOwned && P.relax === 0) continue;
    for (let a = 0; a < 3; a++) {
      if (!((f >> a) & 1)) continue;
      const b = (a + 1) % 3;
      const c = (a + 2) % 3;
      // The four cells around the edge, counter-clockwise seen from +a.
      const q = [vi, 0, 0, 0];
      let ok = true;
      for (let m = 1; m < 4; m++) {
        const xyz: Vec3 = [at[0]!, at[1]!, at[2]!];
        if (m === 1 || m === 2) xyz[b]!--;
        if (m === 2 || m === 3) xyz[c]!--;
        const id = vertexOf.get(cellKey(xyz[0], xyz[1], xyz[2]));
        if (id === undefined) {
          ok = false; // cut by the clip box (or the chunk's region)
          break;
        }
        q[m] = id;
      }
      if (!ok) continue;
      // The corner at the edge's start is inside: the outward direction is +a, and q is counter-clockwise seen from it.
      const forward = ((f >> 3) & 1) === 1;
      if (forward !== mirrored) quads.push(q[0]!, q[1]!, q[2]!, q[3]!);
      else quads.push(q[0]!, q[3]!, q[2]!, q[1]!);
      quadOwned.push(isOwned);
    }
  }

  if (moving) moveVertices(P, pos, cellXYZ, corners, quads, vertexOf, grad);

  // Triangles: each quad split on its shorter diagonal.
  const tri: number[] = [];
  const dist2 = (p: number, q: number): number =>
    (pos[3 * p]! - pos[3 * q]!) ** 2 + (pos[3 * p + 1]! - pos[3 * q + 1]!) ** 2 + (pos[3 * p + 2]! - pos[3 * q + 2]!) ** 2;
  for (let qi = 0; qi < quadOwned.length; qi++) {
    if (!quadOwned[qi]) continue;
    const q0 = quads[4 * qi]!;
    const q1 = quads[4 * qi + 1]!;
    const q2 = quads[4 * qi + 2]!;
    const q3 = quads[4 * qi + 3]!;
    if (dist2(q0, q2) <= dist2(q1, q3)) tri.push(q0, q1, q2, q0, q2, q3);
    else tri.push(q1, q2, q3, q1, q3, q0);
  }

  // Chunk mode keeps only the vertices its triangles use (in vertex order).
  let outVertices = vertexCount;
  let source: Int32Array | null = null;
  if (owned) {
    const remap = new Int32Array(vertexCount).fill(-1);
    for (const t of tri) remap[t] = 0;
    source = new Int32Array(vertexCount);
    outVertices = 0;
    for (let i = 0; i < vertexCount; i++) {
      if (remap[i] === -1) continue;
      remap[i] = outVertices;
      source[outVertices++] = i;
    }
    for (let i = 0; i < tri.length; i++) tri[i] = remap[tri[i]!]!;
  }

  // Output.
  const positions = new Float32Array(outVertices * 3);
  for (let o = 0; o < outVertices; o++) {
    const i = source ? source[o]! : o;
    const p = [pos[3 * i]!, pos[3 * i + 1]!, pos[3 * i + 2]!];
    if (space === "world") {
      for (let r = 0; r < 3; r++) positions[3 * o + r] = mat[r * 3]! * p[0]! + mat[r * 3 + 1]! * p[1]! + mat[r * 3 + 2]! * p[2]! + vec[r]!;
    } else {
      positions[3 * o] = p[0]!;
      positions[3 * o + 1] = p[1]!;
      positions[3 * o + 2] = p[2]!;
    }
  }
  const out: VDBLevelSetMesh = { positions, indices: Uint32Array.from(tri), vertexCount: outVertices, triangleCount: tri.length / 3, space };
  if (wantNormals) {
    const normals = new Float32Array(outVertices * 3);
    for (let o = 0; o < outVertices; o++) {
      const i = source ? source[o]! : o;
      const g = [grad[3 * i]!, grad[3 * i + 1]!, grad[3 * i + 2]!];
      // The gradient is covariant: the world normal is W^T g (W = world-to-index).
      const n = space === "world" ? [0, 1, 2].map((cc) => inv[cc]! * g[0]! + inv[3 + cc]! * g[1]! + inv[6 + cc]! * g[2]!) : g;
      const l = Math.hypot(n[0]!, n[1]!, n[2]!);
      if (l > 0) {
        normals[3 * o] = n[0]! / l;
        normals[3 * o + 1] = n[1]! / l;
        normals[3 * o + 2] = n[2]! / l;
      } else normals[3 * o + 1] = 1;
    }
    out.normals = normals;
  }
  return out;
}

/**
 * `relax` and `project`: moves `pos` (index space) in place and, with normals, fills `grad` at the final positions.
 * Every vertex reads only its own corners and (relaxation) its linked neighbours in the fixed `DIRS` order, so a
 * vertex computed in two chunks comes out bit-identical when both chunks hold its neighbourhood.
 */
function moveVertices(P: Prepared, pos: number[], cellXYZ: number[], corners: number[], quads: number[], vertexOf: Map<number, number>, grad: number[]): void {
  const vertexCount = cellXYZ.length / 3;
  if (P.relax > 0) {
    // Links: the quads' sides join face-adjacent cells.
    const links = new Uint8Array(vertexCount);
    for (let qi = 0; qi < quads.length; qi += 4) {
      for (let e = 0; e < 4; e++) {
        const a = quads[qi + e]!;
        const b = quads[qi + ((e + 1) & 3)]!;
        for (let ax = 0; ax < 3; ax++) {
          const d = cellXYZ[3 * b + ax]! - cellXYZ[3 * a + ax]!;
          if (d === 0) continue;
          links[a]! |= 1 << (2 * ax + (d > 0 ? 1 : 0));
          links[b]! |= 1 << (2 * ax + (d > 0 ? 0 : 1));
        }
      }
    }
    const nbr = new Int32Array(vertexCount * 6).fill(-1);
    for (let i = 0; i < vertexCount; i++) {
      for (let d = 0; d < 6; d++) {
        if (!((links[i]! >> d) & 1)) continue;
        const D = DIRS[d]!;
        nbr[6 * i + d] = vertexOf.get(P.cellKey(cellXYZ[3 * i]! + D[0], cellXYZ[3 * i + 1]! + D[1], cellXYZ[3 * i + 2]! + D[2]))!;
      }
    }
    let cur = Float64Array.from(pos);
    let next = new Float64Array(cur.length);
    for (let it = 0; it < P.relax; it++) {
      for (let i = 0; i < vertexCount; i++) {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        let n = 0;
        for (let d = 0; d < 6; d++) {
          const j = nbr[6 * i + d]!;
          if (j < 0) continue;
          sx += cur[3 * j]!;
          sy += cur[3 * j + 1]!;
          sz += cur[3 * j + 2]!;
          n++;
        }
        if (n === 0) {
          next[3 * i] = cur[3 * i]!;
          next[3 * i + 1] = cur[3 * i + 1]!;
          next[3 * i + 2] = cur[3 * i + 2]!;
          continue;
        }
        // Gibson's constraint: the vertex stays in its cell.
        for (let a = 0; a < 3; a++) {
          const c = cellXYZ[3 * i + a]!;
          const m = [sx, sy, sz][a]! / n;
          next[3 * i + a] = m < c ? c : m > c + 1 ? c + 1 : m;
        }
      }
      [cur, next] = [next, cur];
    }
    for (let i = 0; i < pos.length; i++) pos[i] = cur[i]!;
  }
  const g: number[] = [];
  for (let i = 0; i < vertexCount; i++) {
    const v = corners.slice(8 * i, 8 * i + 8);
    let u = pos[3 * i]! - cellXYZ[3 * i]!;
    let w = pos[3 * i + 1]! - cellXYZ[3 * i + 1]!;
    let s = pos[3 * i + 2]! - cellXYZ[3 * i + 2]!;
    if (P.project) {
      for (let it = 0; it < 8; it++) {
        const f = cellValue(v, u, w, s) - P.iso;
        g.length = 0;
        cellGradient(v, u, w, s, g);
        const gg = g[0]! * g[0]! + g[1]! * g[1]! + g[2]! * g[2]!;
        if (!(gg > 0) || f === 0) break;
        const k = f / gg;
        const nu = clamp01(u - k * g[0]!);
        const nw = clamp01(w - k * g[1]!);
        const ns = clamp01(s - k * g[2]!);
        const moved = Math.max(Math.abs(nu - u), Math.abs(nw - w), Math.abs(ns - s));
        u = nu;
        w = nw;
        s = ns;
        if (moved < 1e-12) break;
      }
      pos[3 * i] = cellXYZ[3 * i]! + u;
      pos[3 * i + 1] = cellXYZ[3 * i + 1]! + w;
      pos[3 * i + 2] = cellXYZ[3 * i + 2]! + s;
    }
    if (P.wantNormals) cellGradient(v, u, w, s, grad);
  }
}

/**
 * Triangle mesh of a level set's iso surface. See the file header for the method.
 *
 * @param image A level-set grid image (Float, Half, Fp4, Fp8, Fp16 or FpN), the `Uint32Array` the pool takes.
 * @param options See {@link VDBLevelSetMeshOptions}.
 * @throws {VDBToolsError} `VDB_BAD_IMAGE` / `VDB_UNSUPPORTED_GRID_TYPE` for an image the CPU readers can't
 *   decode, `VDB_BAD_OPTION` for a bad option or an `isoValue` outside the narrow band.
 */
export function vdbLevelSetMesh(image: Uint32Array, options: VDBLevelSetMeshOptions = {}): VDBLevelSetMesh {
  const P = prepare(image, options, "vdbLevelSetMesh");
  if ("empty" in P) return emptyMesh(P.space, P.wantNormals);
  return meshBlocks(P, P.blocks, null, null);
}

/**
 * {@link vdbLevelSetMesh} in index-space chunks of `chunkSize`³ cells, for grids whose whole mesh would not fit in
 * memory: each chunk is meshed (and released) as the iterator reaches it, so memory holds one chunk's mesh, the leaf
 * list and a bounded block cache. A chunk owns the quads of the lattice edges that start in its box; a vertex on a
 * seam is computed from the same corner values in both chunks (with `relax`, a chunk meshes `relax + 1` cells around
 * its box so the shared vertices see the same neighbours), so seam positions and normals are bit-identical and the
 * chunks joined (welded on equal positions) are the one-shot mesh. Chunks without triangles are skipped; the order is
 * x, then y, then z of the chunk index. Options are validated when this is called, not when the iteration starts.
 */
export function vdbLevelSetMeshChunks(image: Uint32Array, options: VDBLevelSetMeshChunkOptions = {}): IterableIterator<VDBLevelSetMeshChunk> {
  const size = options.chunkSize ?? 256;
  if (!Number.isInteger(size) || size < 8) {
    throw new VDBToolsError("VDB_BAD_OPTION", `vdbLevelSetMeshChunks: chunkSize must be an integer of at least 8, got ${String(size)}`);
  }
  const P = prepare(image, options, "vdbLevelSetMeshChunks");
  return chunkIterator(P, size);
}

function* chunkIterator(P: Prepared | { empty: true }, size: number): IterableIterator<VDBLevelSetMeshChunk> {
  if ("empty" in P) return;
  const halo = P.relax + 1;
  // Each block's cells (min corners o - 1 .. o + 7), grown by the halo, into the chunks they touch.
  const buckets = new Map<string, { c: Vec3; blocks: Vec3[] }>();
  for (const o of P.blocks) {
    const c0 = [0, 1, 2].map((a) => Math.floor((o[a]! - 1 - halo) / size));
    const c1 = [0, 1, 2].map((a) => Math.floor((o[a]! + 7 + halo) / size));
    for (let x = c0[0]!; x <= c1[0]!; x++) {
      for (let y = c0[1]!; y <= c1[1]!; y++) {
        for (let z = c0[2]!; z <= c1[2]!; z++) {
          const key = `${x},${y},${z}`;
          let b = buckets.get(key);
          if (!b) buckets.set(key, (b = { c: [x, y, z], blocks: [] }));
          b.blocks.push(o);
        }
      }
    }
  }
  const order = [...buckets.values()].sort((a, b) => a.c[0] - b.c[0] || a.c[1] - b.c[1] || a.c[2] - b.c[2]);
  for (const { c, blocks } of order) {
    const min: Vec3 = [c[0] * size, c[1] * size, c[2] * size];
    const max: Vec3 = [min[0] + size - 1, min[1] + size - 1, min[2] + size - 1];
    const region: Box = { min: [min[0] - halo, min[1] - halo, min[2] - halo], max: [max[0] + halo, max[1] + halo, max[2] + halo] };
    const mesh = meshBlocks(P, blocks, region, { min, max });
    buckets.delete(`${c[0]},${c[1]},${c[2]}`);
    if (mesh.triangleCount > 0) yield { ...mesh, bbox: { min, max } };
  }
}
