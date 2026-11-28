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
 */
import { VDBToolsError } from "../errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../nanovdb/bytes.js";
import { forEachTreeRegion, indexBBox, leafVoxels, vdbReadValueF32Cpu, type Vec3 } from "./march.js";

/** Options of {@link vdbLevelSetMesh}. */
export interface VDBLevelSetMeshOptions {
  /** The level to mesh, in the grid's value units. Must lie inside the narrow band (`|isoValue| < background`). Default 0. */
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

const bad = (message: string): never => {
  throw new VDBToolsError("VDB_BAD_OPTION", `vdbLevelSetMesh: ${message}`);
};

/** The 12 cell edges as corner pairs (corner bit 0 = +x, 1 = +y, 2 = +z). */
const EDGES: readonly (readonly [number, number])[] = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

interface Block {
  values: Float32Array | null;
  constant: number;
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
  if (!(image instanceof Uint32Array)) throw new VDBToolsError("VDB_BAD_IMAGE", "vdbLevelSetMesh: image must be a Uint32Array grid image");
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
  const leafAt = new Map<number, number>();
  const origins: Vec3[] = [];
  const addresses: number[] = [];
  const { background } = forEachTreeRegion(image, (r) => {
    if (r.level === 0) {
      origins.push(r.origin);
      addresses.push(r.leaf);
    }
  });
  if (background > 0 && !(Math.abs(iso) < background)) {
    bad(`isoValue ${iso} is outside the narrow band (|isoValue| < background ${background}): tiles could straddle it, and only leaves are meshed`);
  }
  const empty = (): VDBLevelSetMesh => ({
    positions: new Float32Array(0),
    indices: new Uint32Array(0),
    ...(wantNormals ? { normals: new Float32Array(0) } : {}),
    vertexCount: 0,
    triangleCount: 0,
    space,
  });
  if (origins.length === 0) return empty();

  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const o of origins) {
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a]!, o[a]!);
      hi[a] = Math.max(hi[a]!, o[a]!);
    }
  }
  // Block (8^3) keys, relative to the leaf extent, padded by one block each side.
  const bn: Vec3 = [(hi[0] - lo[0]) / 8 + 3, (hi[1] - lo[1]) / 8 + 3, (hi[2] - lo[2]) / 8 + 3];
  const blockKey = (bx: number, by: number, bz: number): number =>
    ((bx - lo[0] / 8 + 1) * bn[1] + (by - lo[1] / 8 + 1)) * bn[2] + (bz - lo[2] / 8 + 1);
  for (let i = 0; i < origins.length; i++) {
    const o = origins[i]!;
    leafAt.set(blockKey(o[0] / 8, o[1] / 8, o[2] / 8), addresses[i]!);
  }
  // Cell keys, relative to the leaf extent padded by 2 voxels.
  const cn: Vec3 = [hi[0] - lo[0] + 12, hi[1] - lo[1] + 12, hi[2] - lo[2] + 12];
  const cellKey = (x: number, y: number, z: number): number => ((x - lo[0] + 2) * cn[1] + (y - lo[1] + 2)) * cn[2] + (z - lo[2] + 2);
  if (cn[0] * cn[1] * cn[2] > Number.MAX_SAFE_INTEGER) throw new VDBToolsError("VDB_BAD_IMAGE", "vdbLevelSetMesh: the grid's extent is too large to key");

  // Decoded leaf blocks (a bounded cache); a block with no leaf is one tile or the background: one value.
  const blocks = new Map<number, Block>();
  const getBlock = (bx: number, by: number, bz: number): Block => {
    const key = blockKey(bx, by, bz);
    let b = blocks.get(key);
    if (b) return b;
    const addr = leafAt.get(key);
    b = addr !== undefined ? { values: leafVoxels(image, addr).values, constant: 0 } : { values: null, constant: vdbReadValueF32Cpu(image, [bx * 8, by * 8, bz * 8]) };
    if (blocks.size >= 4096) blocks.delete(blocks.keys().next().value as number);
    blocks.set(key, b);
    return b;
  };

  // Pass 1: a vertex per crossing cell.
  const vertexOf = new Map<number, number>();
  const cellXYZ: number[] = [];
  const flags: number[] = [];
  const pos: number[] = []; // index space, f64
  const grad: number[] = [];
  const vals = new Float32Array(1000); // the leaf's corner block: index -1..8 per axis
  const v = new Float64Array(8);
  const nb: Block[] = new Array<Block>(27);
  for (const o of origins) {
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
      if (cx < clipMin[0] || cx + 1 > clipMax[0]) continue;
      for (let cj = 0; cj < 9; cj++) {
        const cy = o[1] + cj - 1;
        if (cy < clipMin[1] || cy + 1 > clipMax[1]) continue;
        for (let ck = 0; ck < 9; ck++) {
          const cz = o[2] + ck - 1;
          if (cz < clipMin[2] || cz + 1 > clipMax[2]) continue;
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
          if (wantNormals) {
            const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
            const dxs = (y: number, z: number) => v[1 + 2 * y + 4 * z]! - v[2 * y + 4 * z]!;
            const dys = (x: number, z: number) => v[x + 2 + 4 * z]! - v[x + 4 * z]!;
            const dzs = (x: number, y: number) => v[x + 2 * y + 4]! - v[x + 2 * y]!;
            grad.push(
              lerp(lerp(dxs(0, 0), dxs(1, 0), w), lerp(dxs(0, 1), dxs(1, 1), w), s),
              lerp(lerp(dys(0, 0), dys(1, 0), u), lerp(dys(0, 1), dys(1, 1), u), s),
              lerp(lerp(dzs(0, 0), dzs(1, 0), u), lerp(dzs(0, 1), dzs(1, 1), u), w),
            );
          }
        }
      }
    }
  }

  // Pass 2: a quad per sign-changing lattice edge starting at a crossing cell's min corner.
  const vertexCount = cellXYZ.length / 3;
  const tri: number[] = [];
  const dist2 = (p: number, q: number): number =>
    (pos[3 * p]! - pos[3 * q]!) ** 2 + (pos[3 * p + 1]! - pos[3 * q + 1]!) ** 2 + (pos[3 * p + 2]! - pos[3 * q + 2]!) ** 2;
  const at = new Int32Array(3);
  for (let vi = 0; vi < vertexCount; vi++) {
    const f = flags[vi]!;
    for (let a = 0; a < 3; a++) {
      if (!((f >> a) & 1)) continue;
      const b = (a + 1) % 3;
      const c = (a + 2) % 3;
      at[0] = cellXYZ[3 * vi]!;
      at[1] = cellXYZ[3 * vi + 1]!;
      at[2] = cellXYZ[3 * vi + 2]!;
      // The four cells around the edge, counter-clockwise seen from +a.
      const q = [vi, 0, 0, 0];
      let ok = true;
      for (let m = 1; m < 4; m++) {
        const xyz: Vec3 = [at[0]!, at[1]!, at[2]!];
        if (m === 1 || m === 2) xyz[b]!--;
        if (m === 2 || m === 3) xyz[c]!--;
        const id = vertexOf.get(cellKey(xyz[0], xyz[1], xyz[2]));
        if (id === undefined) {
          ok = false; // cut by the clip box
          break;
        }
        q[m] = id;
      }
      if (!ok) continue;
      // The corner at the edge's start is inside: the outward direction is +a, and q is counter-clockwise seen from it.
      const forward = ((f >> 3) & 1) === 1;
      const [q0, q1, q2, q3] = forward !== mirrored ? q : [q[0]!, q[3]!, q[2]!, q[1]!];
      if (dist2(q0!, q2!) <= dist2(q1!, q3!)) tri.push(q0!, q1!, q2!, q0!, q2!, q3!);
      else tri.push(q1!, q2!, q3!, q1!, q3!, q0!);
    }
  }

  // Output.
  const positions = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    const p = [pos[3 * i]!, pos[3 * i + 1]!, pos[3 * i + 2]!];
    if (space === "world") {
      for (let r = 0; r < 3; r++) positions[3 * i + r] = mat[r * 3]! * p[0]! + mat[r * 3 + 1]! * p[1]! + mat[r * 3 + 2]! * p[2]! + vec[r]!;
    } else {
      positions[3 * i] = p[0]!;
      positions[3 * i + 1] = p[1]!;
      positions[3 * i + 2] = p[2]!;
    }
  }
  const out: VDBLevelSetMesh = { positions, indices: Uint32Array.from(tri), vertexCount, triangleCount: tri.length / 3, space };
  if (wantNormals) {
    const normals = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertexCount; i++) {
      const g = [grad[3 * i]!, grad[3 * i + 1]!, grad[3 * i + 2]!];
      // The gradient is covariant: the world normal is W^T g (W = world-to-index).
      const n = space === "world" ? [0, 1, 2].map((cc) => inv[cc]! * g[0]! + inv[3 + cc]! * g[1]! + inv[6 + cc]! * g[2]!) : g;
      const l = Math.hypot(n[0]!, n[1]!, n[2]!);
      if (l > 0) {
        normals[3 * i] = n[0]! / l;
        normals[3 * i + 1] = n[1]! / l;
        normals[3 * i + 2] = n[2]! / l;
      } else normals[3 * i + 1] = 1;
    }
    out.normals = normals;
  }
  return out;
}
