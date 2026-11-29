/**
 * `vdbLevelSetMeshDecimate` (K3.7c-b): fewer triangles for a `vdbLevelSetMesh` mesh, for collision and export,
 * with the error bounded by the level set itself.
 *
 * Method: edge collapses ordered by the quadric error metric of M. Garland and P. Heckbert, "Surface
 * simplification using quadric error metrics" (SIGGRAPH 1997). The method is the paper's, the code is ours; no code
 * was ported. Where we depart from the paper (DIVERGES V290):
 * - a collapse moves a vertex onto its neighbour (the paper solves for a new position), so the output's vertices
 *   are a subset of the input's and keep their positions and normals bit for bit;
 * - only edges are collapsed (no pair contraction of unconnected vertices), and only where the surface stays a
 *   2-manifold (the link condition), so the topology of the input is kept;
 * - the quadric only orders the collapses. What accepts or rejects one is the grid: every sample point of the
 *   triangles a collapse changes must lie within `error` voxels of the trilinear iso surface (first-order
 *   distance `|f - iso| / |grad f|` in index space, plus the rest after one Newton step near the bound), and each such triangle must keep its side (its normal agrees
 *   with the field gradient and with the triangle it replaces) and must not be a needle;
 * - boundary vertices never move or go away, so a chunk of `vdbLevelSetMeshChunks` keeps its seams and the
 *   decimated chunks still join on equal positions.
 */
import { VDBToolsError } from "../errors.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_MATD, MAP_OFF_VECD } from "../nanovdb/bytes.js";
import { forEachTreeRegion, indexBBox, leafVoxels, vdbReadValueF32Cpu } from "./march.js";
import type { VDBLevelSetMesh } from "./surface-nets.js";

/** Options of {@link vdbLevelSetMeshDecimate}. */
export interface VDBLevelSetMeshDecimateOptions {
  /**
   * The bound, in voxels, on the distance from each triangle the decimation makes to the iso surface of the grid's
   * trilinear field. Default 0.1.
   *
   * It is checked at sample points on each changed triangle (a lattice of at most 0.25 voxel, vertices included),
   * not everywhere: between them up to about 5 % more was measured (2 % on float grids, 5.3 % on an Fp8 torus). It
   * is not a hard guarantee; pass a smaller value when you need a margin.
   *
   * Input triangles that already lie farther away are left as they are (the mesher's triangles across a sharp
   * crease can be 0.2 voxel off), so the result's distance to the surface is at most the larger of `error` and the
   * input mesh's own.
   */
  error?: number;
  /** The level the mesh was made at (`vdbLevelSetMesh`'s `isoValue`). Default 0. */
  isoValue?: number;
  /** Stop when this many triangles are left. Default 0: collapse until the bound allows no more. */
  targetTriangles?: number;
}

/** Sample spacing on a changed triangle, in voxels, and the most subdivisions of its longest edge. */
const SAMPLE_SPACING = 0.25;
const SAMPLE_MAX_DIVISIONS = 48;
/** A changed triangle may turn at most this far from the one it replaces (cosine). */
const MIN_TURN_COSINE = 0.2;
/**
 * A changed triangle thinner than this (twice its area over its longest edge squared: about the smallest angle in
 * radians for a needle) is refused unless the one it replaces was thinner still.
 */
const MIN_SHAPE = 0.1;
/** Tie-break of the collapse order: this times the squared edge length (voxels²) is added to the quadric error. */
const LENGTH_WEIGHT = 1e-4;
/** Decoded leaf blocks kept by the field sampler (512 floats each). */
const BLOCK_CACHE = 32768;

/**
 * The trilinear field in index space, from a leaf-block cache: `sample(x, y, z, out)` writes the value and the
 * gradient (per voxel) into `out[0..3]`.
 */
function fieldSampler(image: Uint32Array): (x: number, y: number, z: number, out: Float64Array) => void {
  const OFF = 65536;
  const inRange = (b: number): boolean => b >= -OFF && b < OFF;
  const key = (bx: number, by: number, bz: number): number => ((bx + OFF) * 131072 + (by + OFF)) * 131072 + (bz + OFF);
  const leafAt = new Map<number, number>();
  forEachTreeRegion(image, (r) => {
    if (r.level !== 0) return;
    const bx = r.origin[0] >> 3;
    const by = r.origin[1] >> 3;
    const bz = r.origin[2] >> 3;
    if (inRange(bx) && inRange(by) && inRange(bz)) leafAt.set(key(bx, by, bz), r.leaf);
  });
  const cache = new Map<number, Float32Array | number>();
  let lx = NaN;
  let ly = NaN;
  let lz = NaN;
  let last: Float32Array | number = 0;
  const voxel = (x: number, y: number, z: number): number => {
    const bx = x >> 3;
    const by = y >> 3;
    const bz = z >> 3;
    if (bx !== lx || by !== ly || bz !== lz) {
      if (!inRange(bx) || !inRange(by) || !inRange(bz)) return vdbReadValueF32Cpu(image, [x, y, z]);
      const k = key(bx, by, bz);
      let b = cache.get(k);
      if (b === undefined) {
        const leaf = leafAt.get(k);
        // A block with no leaf lies in one tile or the background: one value.
        b = leaf !== undefined ? leafVoxels(image, leaf).values : vdbReadValueF32Cpu(image, [bx * 8, by * 8, bz * 8]);
        if (cache.size >= BLOCK_CACHE) cache.delete(cache.keys().next().value as number);
        cache.set(k, b);
      }
      lx = bx;
      ly = by;
      lz = bz;
      last = b;
    }
    return typeof last === "number" ? last : last[((x & 7) << 6) | ((y & 7) << 3) | (z & 7)]!;
  };
  return (x, y, z, out) => {
    const i = Math.floor(x);
    const j = Math.floor(y);
    const k = Math.floor(z);
    const u = x - i;
    const w = y - j;
    const s = z - k;
    const v000 = voxel(i, j, k);
    const v001 = voxel(i, j, k + 1);
    const v010 = voxel(i, j + 1, k);
    const v011 = voxel(i, j + 1, k + 1);
    const v100 = voxel(i + 1, j, k);
    const v101 = voxel(i + 1, j, k + 1);
    const v110 = voxel(i + 1, j + 1, k);
    const v111 = voxel(i + 1, j + 1, k + 1);
    // Along z, then y, then x.
    const a00 = v000 + (v001 - v000) * s;
    const a01 = v010 + (v011 - v010) * s;
    const a10 = v100 + (v101 - v100) * s;
    const a11 = v110 + (v111 - v110) * s;
    const b0 = a00 + (a01 - a00) * w;
    const b1 = a10 + (a11 - a10) * w;
    out[0] = b0 + (b1 - b0) * u;
    out[1] = b1 - b0;
    out[2] = a01 - a00 + (a11 - a10 - (a01 - a00)) * u;
    const dz0 = v001 - v000 + (v011 - v010 - (v001 - v000)) * w;
    const dz1 = v101 - v100 + (v111 - v110 - (v101 - v100)) * w;
    out[3] = dz0 + (dz1 - dz0) * u;
  };
}

/** A binary min-heap of collapse candidates, ordered by (cost, from, to). */
class CollapseHeap {
  private cost: number[] = [];
  private from: number[] = [];
  private to: number[] = [];
  private stamp: number[] = [];
  get size(): number {
    return this.cost.length;
  }
  private less(i: number, j: number): boolean {
    if (this.cost[i]! !== this.cost[j]!) return this.cost[i]! < this.cost[j]!;
    if (this.from[i]! !== this.from[j]!) return this.from[i]! < this.from[j]!;
    return this.to[i]! < this.to[j]!;
  }
  private swap(i: number, j: number): void {
    for (const a of [this.cost, this.from, this.to, this.stamp]) {
      const t = a[i]!;
      a[i] = a[j]!;
      a[j] = t;
    }
  }
  push(cost: number, from: number, to: number, stamp: number): void {
    let i = this.cost.length;
    this.cost.push(cost);
    this.from.push(from);
    this.to.push(to);
    this.stamp.push(stamp);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.less(i, p)) break;
      this.swap(i, p);
      i = p;
    }
  }
  /** Removes the smallest candidate into `out` (cost, from, to, stamp). */
  pop(out: number[]): void {
    out[0] = this.cost[0]!;
    out[1] = this.from[0]!;
    out[2] = this.to[0]!;
    out[3] = this.stamp[0]!;
    const n = this.cost.length - 1;
    this.swap(0, n);
    this.cost.pop();
    this.from.pop();
    this.to.pop();
    this.stamp.pop();
    for (let i = 0; ; ) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < n && this.less(l, m)) m = l;
      if (r < n && this.less(r, m)) m = r;
      if (m === i) break;
      this.swap(i, m);
      i = m;
    }
  }
}

/**
 * Decimates a mesh of a level set's iso surface (`vdbLevelSetMesh` or one chunk of `vdbLevelSetMeshChunks`) against
 * the grid it came from: edge collapses in quadric-error order (Garland and Heckbert 1997), each accepted only while
 * the triangles it changes stay within `error` voxels of the iso surface, keep their side and are not needles. See
 * the file header for the method.
 *
 * The bound is checked at sample points on each changed triangle; between them up to about 5 % more was measured
 * (see {@link VDBLevelSetMeshDecimateOptions.error}).
 *
 * The result has a subset of the input's vertices (positions and normals copied bit for bit, in the input's order)
 * and the surviving triangles in the input's order. Vertices on an open boundary (a clip box or a chunk seam) and on
 * non-manifold edges are kept, so decimated chunks still join on equal positions. The result is a pure function of
 * the image, the mesh and the options.
 *
 * @param image The grid image the mesh was made from.
 * @param mesh A mesh in `'world'` or `'index'` space (its `space` field says which). Extra fields (a chunk's `bbox`)
 *   are carried over.
 * @throws {VDBToolsError} `VDB_BAD_IMAGE` / `VDB_UNSUPPORTED_GRID_TYPE` for an image the CPU readers can't decode,
 *   `VDB_BAD_OPTION` for a bad option or a mesh whose arrays disagree with its counts.
 */
export function vdbLevelSetMeshDecimate<M extends VDBLevelSetMesh>(image: Uint32Array, mesh: M, options: VDBLevelSetMeshDecimateOptions = {}): M {
  const bad = (message: string): never => {
    throw new VDBToolsError("VDB_BAD_OPTION", `vdbLevelSetMeshDecimate: ${message}`);
  };
  if (!(image instanceof Uint32Array)) throw new VDBToolsError("VDB_BAD_IMAGE", "vdbLevelSetMeshDecimate: image must be a Uint32Array grid image");
  const eps = options.error ?? 0.1;
  if (!(Number.isFinite(eps) && eps > 0)) bad(`error must be a positive number of voxels, got ${String(eps)}`);
  const iso = options.isoValue ?? 0;
  if (!Number.isFinite(iso)) bad(`isoValue ${String(iso)} is not finite`);
  const target = options.targetTriangles ?? 0;
  if (!Number.isInteger(target) || target < 0) bad(`targetTriangles must be a non-negative integer, got ${String(target)}`);
  if (mesh === null || typeof mesh !== "object" || !(mesh.positions instanceof Float32Array) || !(mesh.indices instanceof Uint32Array)) {
    bad("mesh must be a vdbLevelSetMesh result (positions: Float32Array, indices: Uint32Array)");
  }
  const nV = mesh.vertexCount;
  const nT = mesh.triangleCount;
  if (!Number.isInteger(nV) || !Number.isInteger(nT) || mesh.positions.length !== nV * 3 || mesh.indices.length !== nT * 3) {
    bad("mesh.positions / mesh.indices do not match vertexCount / triangleCount");
  }
  if (mesh.normals !== undefined && (!(mesh.normals instanceof Float32Array) || mesh.normals.length !== nV * 3)) bad("mesh.normals does not match vertexCount");
  if (mesh.space !== "world" && mesh.space !== "index") bad(`mesh.space must be 'world' or 'index', got ${String(mesh.space)}`);
  for (let i = 0; i < mesh.indices.length; i++) if (mesh.indices[i]! >= nV) bad(`mesh.indices[${i}] = ${mesh.indices[i]} is not a vertex`);
  indexBBox(image); // validates the image (VDB_BAD_IMAGE / VDB_UNSUPPORTED_GRID_TYPE)

  const unchanged = (): M => ({
    ...mesh,
    positions: mesh.positions.slice(),
    indices: mesh.indices.slice(),
    ...(mesh.normals ? { normals: mesh.normals.slice() } : {}),
  });
  if (nT === 0 || target >= nT) return unchanged();

  // Index-space positions (f64), and the side of a triangle's index-space normal that faces positive values.
  const P = new Float64Array(nV * 3);
  let side = 1;
  if (mesh.space === "world") {
    const view = new DataView(image.buffer, image.byteOffset, image.byteLength);
    const mat = Array.from({ length: 9 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_MATD + i * 8, true));
    const inv = Array.from({ length: 9 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD + i * 8, true));
    const vec = Array.from({ length: 3 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_VECD + i * 8, true));
    const det =
      mat[0]! * (mat[4]! * mat[8]! - mat[5]! * mat[7]!) -
      mat[1]! * (mat[3]! * mat[8]! - mat[5]! * mat[6]!) +
      mat[2]! * (mat[3]! * mat[7]! - mat[4]! * mat[6]!);
    // The mesher winds a mirrored grid's triangles outward in world space: in index space they face inward.
    if (det < 0) side = -1;
    for (let i = 0; i < nV; i++) {
      const x = mesh.positions[3 * i]! - vec[0]!;
      const y = mesh.positions[3 * i + 1]! - vec[1]!;
      const z = mesh.positions[3 * i + 2]! - vec[2]!;
      for (let r = 0; r < 3; r++) P[3 * i + r] = inv[r * 3]! * x + inv[r * 3 + 1]! * y + inv[r * 3 + 2]! * z;
    }
  } else {
    for (let i = 0; i < P.length; i++) P[i] = mesh.positions[i]!;
  }

  const tri = Int32Array.from(mesh.indices);
  const triAlive = new Uint8Array(nT).fill(1);
  // Degenerate input triangles (a repeated vertex) are dropped at once.
  let aliveTriangles = nT;
  for (let t = 0; t < nT; t++) {
    if (tri[3 * t] === tri[3 * t + 1] || tri[3 * t + 1] === tri[3 * t + 2] || tri[3 * t] === tri[3 * t + 2]) {
      triAlive[t] = 0;
      aliveTriangles--;
    }
  }

  // Vertex kinds: 0 free, 1 on a boundary edge (kept; a free vertex may collapse onto it), 2 on a non-manifold or
  // misoriented edge or with more than one triangle fan (kept, and nothing collapses onto it).
  const kind = new Uint8Array(nV);
  {
    // One key per directed edge: 2 * (min * nV + max) + direction; sorted, an undirected edge's uses are adjacent.
    const keys = new Float64Array(3 * aliveTriangles);
    let n = 0;
    for (let t = 0; t < nT; t++) {
      if (!triAlive[t]) continue;
      for (let e = 0; e < 3; e++) {
        const a = tri[3 * t + e]!;
        const b = tri[3 * t + ((e + 1) % 3)]!;
        keys[n++] = 2 * (Math.min(a, b) * nV + Math.max(a, b)) + (a < b ? 0 : 1);
      }
    }
    keys.sort();
    for (let k = 0; k < n; ) {
      const und = Math.floor(keys[k]! / 2);
      let fwd = 0;
      let bwd = 0;
      for (; k < n && Math.floor(keys[k]! / 2) === und; k++) {
        if (keys[k]! % 2 === 0) fwd++;
        else bwd++;
      }
      if (fwd === 1 && bwd === 1) continue;
      const a = Math.floor(und / nV);
      const b = und - a * nV;
      const what = fwd + bwd === 1 ? 1 : 2;
      kind[a] = Math.max(kind[a]!, what);
      kind[b] = Math.max(kind[b]!, what);
    }
  }

  // The triangles of each vertex (alive ones only, kept up to date).
  const vt: number[][] = Array.from({ length: nV }, () => []);
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    vt[tri[3 * t]!]!.push(t);
    vt[tri[3 * t + 1]!]!.push(t);
    vt[tri[3 * t + 2]!]!.push(t);
  }
  /** The corner of triangle `t` that holds vertex `v`. */
  const cornerOf = (t: number, v: number): number => (tri[3 * t] === v ? 0 : tri[3 * t + 1] === v ? 1 : 2);
  // A free vertex must have one closed fan of triangles (two cones meeting at a point are not a manifold vertex).
  for (let v = 0; v < nV; v++) {
    const T = vt[v]!;
    if (T.length === 0) {
      kind[v] = 2; // unreferenced: nothing to do with it
      continue;
    }
    if (kind[v] !== 0) continue;
    let t = T[0]!;
    let steps = 0;
    do {
      const prev = tri[3 * t + ((cornerOf(t, v) + 2) % 3)]!;
      let found = -1;
      for (const o of T) {
        if (tri[3 * o + ((cornerOf(o, v) + 1) % 3)] === prev) {
          found = o;
          break;
        }
      }
      steps++;
      if (found < 0) {
        steps = -1;
        break;
      }
      t = found;
    } while (t !== T[0] && steps <= T.length);
    if (steps !== T.length) kind[v] = 2;
  }

  // Quadrics: the area-weighted plane quadrics of each vertex's triangles (Garland and Heckbert, section 5).
  const Q = new Float64Array(nV * 10);
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    const a = tri[3 * t]!;
    const b = tri[3 * t + 1]!;
    const c = tri[3 * t + 2]!;
    const ux = P[3 * b]! - P[3 * a]!;
    const uy = P[3 * b + 1]! - P[3 * a + 1]!;
    const uz = P[3 * b + 2]! - P[3 * a + 2]!;
    const wx = P[3 * c]! - P[3 * a]!;
    const wy = P[3 * c + 1]! - P[3 * a + 1]!;
    const wz = P[3 * c + 2]! - P[3 * a + 2]!;
    let nx = uy * wz - uz * wy;
    let ny = uz * wx - ux * wz;
    let nz = ux * wy - uy * wx;
    const l = Math.hypot(nx, ny, nz);
    if (!(l > 0)) continue;
    nx /= l;
    ny /= l;
    nz /= l;
    const d = -(nx * P[3 * a]! + ny * P[3 * a + 1]! + nz * P[3 * a + 2]!);
    const area = 0.5 * l;
    const k = [nx * nx, nx * ny, nx * nz, nx * d, ny * ny, ny * nz, ny * d, nz * nz, nz * d, d * d];
    for (const v of [a, b, c]) for (let i = 0; i < 10; i++) Q[10 * v + i]! += area * k[i]!;
  }
  /** The collapse cost of `from` onto `to`: the summed quadric at `to`, plus the length tie-break. */
  const costOf = (from: number, to: number): number => {
    const x = P[3 * to]!;
    const y = P[3 * to + 1]!;
    const z = P[3 * to + 2]!;
    const q = (i: number): number => Q[10 * from + i]! + Q[10 * to + i]!;
    const e =
      q(0) * x * x + 2 * q(1) * x * y + 2 * q(2) * x * z + 2 * q(3) * x + q(4) * y * y + 2 * q(5) * y * z + 2 * q(6) * y + q(7) * z * z + 2 * q(8) * z + q(9);
    const len2 = (x - P[3 * from]!) ** 2 + (y - P[3 * from + 1]!) ** 2 + (z - P[3 * from + 2]!) ** 2;
    return Math.max(0, e) + LENGTH_WEIGHT * len2;
  };

  const scratch: number[] = [];
  /** The neighbours of `v` (each once), into `scratch`. */
  const neighbours = (v: number): number[] => {
    scratch.length = 0;
    for (const t of vt[v]!) {
      for (let e = 0; e < 3; e++) {
        const o = tri[3 * t + e]!;
        if (o !== v && !scratch.includes(o)) scratch.push(o);
      }
    }
    return scratch;
  };

  const heap = new CollapseHeap();
  const stamp = new Int32Array(nV);
  /** Queues the cheapest collapse of `from` that comes after (`afterCost`, `afterTo`) in (cost, to) order. */
  const queue = (from: number, afterCost: number, afterTo: number): void => {
    let best = Infinity;
    let bestTo = -1;
    for (const to of neighbours(from)) {
      const c = costOf(from, to);
      if (c < afterCost || (c === afterCost && to <= afterTo)) continue;
      if (c < best || (c === best && to < bestTo)) {
        best = c;
        bestTo = to;
      }
    }
    if (bestTo >= 0) heap.push(best, from, bestTo, stamp[from]!);
  };

  const sample = fieldSampler(image);
  const f = new Float64Array(4);
  const mark = new Int32Array(nV);
  let epoch = 0;
  /** Is the point within `eps` voxels of the iso surface, with the field rising on the `n` side? */
  const pointOk = (x: number, y: number, z: number, nx: number, ny: number, nz: number): boolean => {
    sample(x, y, z, f);
    const g2 = f[1]! * f[1]! + f[2]! * f[2]! + f[3]! * f[3]!;
    const d = f[0]! - iso;
    // First-order distance |f - iso| / |grad f|; a flat field (outside the band) has no surface nearby.
    if (!(d * d <= eps * eps * g2)) return false;
    if (!(side * (nx * f[1]! + ny * f[2]! + nz * f[3]!) > 0)) return false;
    if (d * d <= 0.25 * eps * eps * g2) return true;
    // Near the bound, take the Newton step and add what is left there: the path to the surface, not its first leg.
    const first = Math.abs(d) / Math.sqrt(g2);
    const k = d / g2;
    sample(x - k * f[1]!, y - k * f[2]!, z - k * f[3]!, f);
    const h2 = f[1]! * f[1]! + f[2]! * f[2]! + f[3]! * f[3]!;
    return first + Math.abs(f[0]! - iso) / Math.sqrt(h2) <= eps;
  };

  /** May `from` collapse onto `to`? */
  const valid = (from: number, to: number): boolean => {
    if (kind[from] !== 0 || kind[to] === 2) return false;
    const T = vt[from]!;
    // The link condition: the edge has two triangles, and the two vertices share no other neighbour.
    let shared = 0;
    let oppA = -1;
    let oppB = -1;
    for (const t of T) {
      const c = cornerOf(t, from);
      const p = tri[3 * t + ((c + 1) % 3)]!;
      const q = tri[3 * t + ((c + 2) % 3)]!;
      if (p !== to && q !== to) continue;
      shared++;
      const o = p === to ? q : p;
      if (shared === 1) oppA = o;
      else oppB = o;
    }
    if (shared !== 2 || oppA === oppB) return false;
    epoch++;
    for (const n of neighbours(to)) mark[n] = epoch;
    let common = 0;
    for (const n of neighbours(from)) if (mark[n] === epoch) common++;
    if (common !== 2) return false;
    // The changed triangles.
    const tx = P[3 * to]!;
    const ty = P[3 * to + 1]!;
    const tz = P[3 * to + 2]!;
    for (const t of T) {
      const c = cornerOf(t, from);
      const p = tri[3 * t + ((c + 1) % 3)]!;
      const q = tri[3 * t + ((c + 2) % 3)]!;
      if (p === to || q === to) continue;
      // A triangle on both opposite vertices would land on the one `to` already has there (a closed pocket).
      if ((p === oppA && q === oppB) || (p === oppB && q === oppA)) {
        for (const o of vt[to]!) {
          const k = cornerOf(o, to);
          const a = tri[3 * o + ((k + 1) % 3)]!;
          const b = tri[3 * o + ((k + 2) % 3)]!;
          if ((a === oppA && b === oppB) || (a === oppB && b === oppA)) return false;
        }
      }
      const px = P[3 * p]!;
      const py = P[3 * p + 1]!;
      const pz = P[3 * p + 2]!;
      const qx = P[3 * q]!;
      const qy = P[3 * q + 1]!;
      const qz = P[3 * q + 2]!;
      const ax = px - tx;
      const ay = py - ty;
      const az = pz - tz;
      const bx = qx - tx;
      const by = qy - ty;
      const bz = qz - tz;
      const nx = ay * bz - az * by;
      const ny = az * bx - ax * bz;
      const nz = ax * by - ay * bx;
      const n2 = nx * nx + ny * ny + nz * nz;
      const longest = Math.max(ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz, (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2);
      // No sliver of (near) zero area.
      if (!(n2 > 1e-12 * longest * longest)) return false;
      // No fold: the triangle keeps facing the way the one it replaces did.
      const ox = px - P[3 * from]!;
      const oy = py - P[3 * from + 1]!;
      const oz = pz - P[3 * from + 2]!;
      const rx = qx - P[3 * from]!;
      const ry = qy - P[3 * from + 1]!;
      const rz = qz - P[3 * from + 2]!;
      const mx = oy * rz - oz * ry;
      const my = oz * rx - ox * rz;
      const mz = ox * ry - oy * rx;
      const dot = nx * mx + ny * my + nz * mz;
      if (!(dot > 0 && dot * dot >= MIN_TURN_COSINE * MIN_TURN_COSINE * n2 * (mx * mx + my * my + mz * mz))) return false;
      // No new needle: collision and export want triangles with some area for their length.
      const shape = n2 / (longest * longest);
      if (shape < MIN_SHAPE * MIN_SHAPE) {
        const was = Math.max(ox * ox + oy * oy + oz * oz, rx * rx + ry * ry + rz * rz, (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2);
        if (shape < (mx * mx + my * my + mz * mz) / (was * was)) return false;
      }
      // The bound: a barycentric lattice over the triangle (its corners are input vertices and stay as they are).
      const div = Math.min(SAMPLE_MAX_DIVISIONS, Math.max(1, Math.ceil(Math.sqrt(longest) / SAMPLE_SPACING)));
      if (div < 3 && !pointOk((tx + px + qx) / 3, (ty + py + qy) / 3, (tz + pz + qz) / 3, nx, ny, nz)) return false;
      for (let i = 0; i <= div; i++) {
        for (let j = 0; j <= div - i; j++) {
          const k = div - i - j;
          if (i === div || j === div || k === div) continue;
          const wi = i / div;
          const wj = j / div;
          const wk = k / div;
          if (!pointOk(wi * tx + wj * px + wk * qx, wi * ty + wj * py + wk * qy, wi * tz + wj * pz + wk * qz, nx, ny, nz)) return false;
        }
      }
    }
    return true;
  };

  const alive = new Uint8Array(nV).fill(1);
  for (let v = 0; v < nV; v++) if (kind[v] === 0) queue(v, -Infinity, -1);
  const top = [0, 0, 0, 0];
  const touched: number[] = [];
  while (heap.size > 0 && aliveTriangles > target) {
    heap.pop(top);
    const cost = top[0]!;
    const from = top[1]!;
    const to = top[2]!;
    if (!alive[from] || stamp[from] !== top[3]) continue;
    if (!valid(from, to)) {
      queue(from, cost, to);
      continue;
    }
    // Collapse: the edge's two triangles go, the others move their corner to `to`.
    for (const t of vt[from]!) {
      const c = cornerOf(t, from);
      const p = tri[3 * t + ((c + 1) % 3)]!;
      const q = tri[3 * t + ((c + 2) % 3)]!;
      if (p === to || q === to) {
        triAlive[t] = 0;
        aliveTriangles--;
        const other = p === to ? q : p;
        vt[other] = vt[other]!.filter((o) => o !== t);
        vt[to] = vt[to]!.filter((o) => o !== t);
      } else {
        tri[3 * t + c] = to;
        vt[to]!.push(t);
      }
    }
    vt[from] = [];
    alive[from] = 0;
    for (let i = 0; i < 10; i++) Q[10 * to + i]! += Q[10 * from + i]!;
    // Costs and validity changed for `to` and everything next to it.
    touched.length = 0;
    touched.push(to, ...neighbours(to));
    for (const v of touched) {
      stamp[v]!++;
      if (kind[v] === 0) queue(v, -Infinity, -1);
    }
  }

  // Output: the vertices the surviving triangles use, in the input's order.
  const remap = new Int32Array(nV).fill(-1);
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    remap[tri[3 * t]!] = 0;
    remap[tri[3 * t + 1]!] = 0;
    remap[tri[3 * t + 2]!] = 0;
  }
  let outV = 0;
  for (let v = 0; v < nV; v++) if (remap[v] === 0) remap[v] = outV++;
  const positions = new Float32Array(outV * 3);
  const normals = mesh.normals ? new Float32Array(outV * 3) : undefined;
  for (let v = 0; v < nV; v++) {
    const o = remap[v]!;
    if (o < 0) continue;
    positions.set(mesh.positions.subarray(3 * v, 3 * v + 3), 3 * o);
    if (normals) normals.set(mesh.normals!.subarray(3 * v, 3 * v + 3), 3 * o);
  }
  const indices = new Uint32Array(aliveTriangles * 3);
  let n = 0;
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    indices[n++] = remap[tri[3 * t]!]!;
    indices[n++] = remap[tri[3 * t + 1]!]!;
    indices[n++] = remap[tri[3 * t + 2]!]!;
  }
  return { ...mesh, positions, indices, ...(normals ? { normals } : {}), vertexCount: outV, triangleCount: aliveTriangles };
}
