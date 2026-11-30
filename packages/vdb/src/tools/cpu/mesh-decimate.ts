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
 *
 * K3.7c-b2 added, each off by default (the default output is byte for byte what K3.7c-b made):
 * - `creases`: a collapse that leaves the surface where it is (every changed triangle lies in the plane of the one
 *   it replaces: a merge inside a flat face or along a straight crease) passes without the field, so rows of
 *   vertices along a sharp edge merge although the mesher's triangles there are already past the bound;
 * - `repair`: the mesher's saddle edges (four triangles on one edge) are split into two sheets first, and a
 *   triangle that faces against the field may be replaced by one that does not;
 * - `bound: 'hard'`: the bound holds at every point of a changed triangle, not only at sample points (a Lipschitz
 *   bound from per-cell gradient intervals of the trilinear field; see `hardBound`).
 * It also caches the field check of a triangle (the same triangle is proposed again whenever a neighbour changes)
 * and runs the cheap shape checks of a collapse before any field sample: pure speed, same result.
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
   * not everywhere: between them up to 9 % more was measured on a 0.05-voxel lattice (1 % on a sphere, 3 % on a
   * torus, 7 % on an Fp8 torus, 9 % beside a box's edges). It is not a hard guarantee; pass a smaller value when
   * you need a margin, or `bound: 'hard'`.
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
  /**
   * Also accept a collapse that leaves the surface where it is: every triangle it changes lies in the plane of the
   * triangle it replaces (within 1 % of `error`, counted from the input mesh, not from the last collapse). That is
   * a merge inside a flat face or along a straight crease. Such a collapse needs no field check, so vertices along
   * a sharp edge merge although the mesher's triangles there are already farther from the surface than `error`
   * (see {@link VDBLevelSetMeshDecimateOptions.error}). The result's distance to the surface is then at most the
   * larger of `error` and the input mesh's own, plus that 1 %. Default `false`.
   */
  creases?: boolean;
  /**
   * Clean up two defects of the mesher before and while decimating. Default `false`.
   *
   * - Saddle edges (an edge with four triangles, where two sheets of the surface pass through one pair of cells):
   *   the four triangles are paired into two sheets (by the field's side at the edge) and the edge's vertices are
   *   duplicated, one copy per sheet, so the result has no such edge and the sheets can be decimated. The copies
   *   have the same position and normal and come after the input's vertices in the result. An edge whose sheets
   *   cannot be told apart at either end is left as it is.
   * - Triangles that face against the field's gradient: the rule that a changed triangle keeps the side of the one
   *   it replaces is dropped for them, so a collapse may replace one by a triangle that faces the right way.
   *
   * With `repair` the result's vertices are no longer a subset of the input's in the strict sense (it has the
   * copies), and its connectivity differs from the input's at the split edges.
   */
  repair?: boolean;
  /**
   * How the bound is checked. `'sampled'` (default): at sample points on each changed triangle (see `error`).
   * `'hard'`: at every point of each changed triangle. Around each sample point the field's change inside the
   * triangle is bounded by the largest in-plane gradient of the cells nearby, and the surface is shown to lie
   * within `error` along the triangle's normal by the smallest gradient along it. It is conservative: at 0.1 voxel
   * it left 7 % more triangles than `'sampled'` on a sphere of radius 21 voxels and 63 % more on a torus with a
   * tube radius of 5.5, for about three times the field samples, and it refuses collapses where the gradient
   * turns sharply (creases, saddles, the edge of the narrow band). Collapses that `creases` accepts are not
   * checked against the field at all, in either mode.
   */
  bound?: "sampled" | "hard";
}

/**
 * Operation counts of one {@link vdbLevelSetMeshDecimateStats} run (tools internal): what a run cost, in units that
 * do not depend on the machine.
 */
export interface VDBLevelSetMeshDecimateStats {
  /** Collapses proposed (a live candidate taken from the queue) and the ones made. */
  tried: number;
  accepted: number;
  /** Of the accepted: collapses that passed as surface-preserving (`creases`), without a field check. */
  acceptedInPlane: number;
  /** Rejections by cause: topology (kept vertex, link condition), shape (sliver, turn, needle), the field. */
  rejectedTopology: number;
  rejectedShape: number;
  rejectedBound: number;
  /** Trilinear field evaluations (eight voxel reads each). */
  fieldSamples: number;
  /** Field checks of a changed triangle that ran, and the ones answered from the cache. */
  triangleChecks: number;
  triangleCacheHits: number;
  /** Per-cell gradient intervals computed (`bound: 'hard'`; eight voxel reads each). */
  cellBounds: number;
  /** `repair`: saddle edges split, vertices added, saddle edges left, triangles facing against the field at the start. */
  saddleEdgesSplit: number;
  verticesAdded: number;
  saddleEdgesLeft: number;
  foldedTriangles: number;
}

/** Sample spacing on a changed triangle, in voxels, and the most subdivisions of its longest edge. */
const SAMPLE_SPACING = 0.25;
const SAMPLE_MAX_DIVISIONS = 48;
/** The same for `bound: 'hard'`: a finer lattice leaves less to the in-plane gradient bound. */
const HARD_SPACING = 0.125;
const HARD_MAX_DIVISIONS = 96;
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
/** `creases`: how far a surface-preserving collapse may move the surface off the input mesh, as a share of `error`. */
const CREASE_TOLERANCE = 0.01;
/** Cached triangle checks kept per vertex before that vertex's cache is dropped. */
const TRIANGLE_CACHE = 4096;
/** Per-cell gradient intervals kept (`bound: 'hard'`). */
const CELL_CACHE = 1 << 20;

/**
 * The trilinear field in index space, from a leaf-block cache: `sample(x, y, z, out)` writes the value and the
 * gradient (per voxel) into `out[0..3]`.
 */
function fieldSampler(image: Uint32Array): {
  sample: (x: number, y: number, z: number, out: Float64Array) => void;
  voxel: (x: number, y: number, z: number) => number;
  count: () => number;
} {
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
  let calls = 0;
  const sample = (x: number, y: number, z: number, out: Float64Array): void => {
    calls++;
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
  return { sample, voxel, count: () => calls };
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
 * Calls `each(a, b, forward, backward)` for every undirected edge `a < b` that is not used exactly once in each
 * direction (a boundary edge is used once; a non-manifold or misoriented edge otherwise).
 */
function irregularEdges(tri: Int32Array, triAlive: Uint8Array, nT: number, nV: number, each: (a: number, b: number, forward: number, backward: number) => void): void {
  // One key per directed edge: 2 * (min * nV + max) + direction; sorted, an undirected edge's uses are adjacent.
  let alive = 0;
  for (let t = 0; t < nT; t++) if (triAlive[t]) alive++;
  const keys = new Float64Array(3 * alive);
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
    each(a, und - a * nV, fwd, bwd);
  }
}

/**
 * `repair`: splits the mesher's saddle edges. A saddle edge has four triangles (two in each direction): two sheets
 * of the surface that the mesher joined because both pass through the same pair of cells. Around the edge the four
 * triangles bound four wedges, alternately inside and outside; the field at the edge's midpoint says which pair of
 * wedges is joined through the edge, and so which two triangles belong to one sheet (those bounding the same wedge
 * of the other kind). Each end vertex whose triangles then fall into more than one fan is duplicated, one copy per
 * fan. Rewrites `tri` in place and returns the source vertex of each added vertex (ids `nV`, `nV + 1`, ...).
 */
function splitSaddleEdges(
  tri: Int32Array,
  triAlive: Uint8Array,
  nT: number,
  nV: number,
  P: Float64Array,
  side: number,
  above: (x: number, y: number, z: number) => boolean,
): { added: number[]; split: number; left: number } {
  const saddles = new Map<number, { a: number; b: number; tris: number[]; pairs: [number, number][] | null }>();
  irregularEdges(tri, triAlive, nT, nV, (a, b, fwd, bwd) => {
    if (fwd === 2 && bwd === 2) saddles.set(a * nV + b, { a, b, tris: [], pairs: null });
  });
  if (saddles.size === 0) return { added: [], split: 0, left: 0 };
  const ends = new Map<number, number[]>();
  for (const s of saddles.values()) {
    ends.set(s.a, []);
    ends.set(s.b, []);
  }
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    for (let e = 0; e < 3; e++) {
      const a = tri[3 * t + e]!;
      const b = tri[3 * t + ((e + 1) % 3)]!;
      saddles.get(Math.min(a, b) * nV + Math.max(a, b))?.tris.push(t);
      ends.get(a)?.push(t);
    }
  }
  // The two sheets of each saddle edge.
  for (const s of saddles.values()) {
    const ax = P[3 * s.a]!;
    const ay = P[3 * s.a + 1]!;
    const az = P[3 * s.a + 2]!;
    let ux = P[3 * s.b]! - ax;
    let uy = P[3 * s.b + 1]! - ay;
    let uz = P[3 * s.b + 2]! - az;
    const ul = Math.hypot(ux, uy, uz);
    if (!(ul > 0) || s.tris.length !== 4) continue;
    ux /= ul;
    uy /= ul;
    uz /= ul;
    let e1x = 0;
    let e1y = 0;
    let e1z = 0;
    const around: { t: number; forward: boolean; angle: number }[] = [];
    let ok = true;
    for (const t of s.tris) {
      const k = tri[3 * t] === s.a ? 0 : tri[3 * t + 1] === s.a ? 1 : 2;
      const forward = tri[3 * t + ((k + 1) % 3)] === s.b;
      const c = forward ? tri[3 * t + ((k + 2) % 3)]! : tri[3 * t + ((k + 1) % 3)]!;
      // The third vertex, perpendicular to the edge.
      let rx = P[3 * c]! - ax;
      let ry = P[3 * c + 1]! - ay;
      let rz = P[3 * c + 2]! - az;
      const along = rx * ux + ry * uy + rz * uz;
      rx -= along * ux;
      ry -= along * uy;
      rz -= along * uz;
      const rl = Math.hypot(rx, ry, rz);
      if (!(rl > 0)) {
        ok = false;
        break;
      }
      if (around.length === 0) {
        e1x = rx / rl;
        e1y = ry / rl;
        e1z = rz / rl;
      }
      const e2x = uy * e1z - uz * e1y;
      const e2y = uz * e1x - ux * e1z;
      const e2z = ux * e1y - uy * e1x;
      around.push({ t, forward, angle: Math.atan2(rx * e2x + ry * e2y + rz * e2z, rx * e1x + ry * e1y + rz * e1z) });
    }
    if (!ok) continue;
    around.sort((x, y) => x.angle - y.angle || x.t - y.t);
    // An oriented surface alternates directions around the edge.
    if (around[0]!.forward === around[1]!.forward || around[1]!.forward === around[2]!.forward || around[2]!.forward === around[3]!.forward) continue;
    // A forward triangle's normal points toward increasing angle: the wedge after it is on its positive side
    // (the outside; the inside for a mirrored map, whose index-space triangles face inward).
    const outsideAfter0 = around[0]!.forward === (side === 1);
    const midOutside = above((ax + P[3 * s.b]!) / 2, (ay + P[3 * s.b + 1]!) / 2, (az + P[3 * s.b + 2]!) / 2);
    // Outside at the edge: the outside wedges are joined through it, so each sheet wraps an inside wedge.
    const pairAfter0 = midOutside ? !outsideAfter0 : outsideAfter0;
    s.pairs = pairAfter0
      ? [
          [around[0]!.t, around[1]!.t],
          [around[2]!.t, around[3]!.t],
        ]
      : [
          [around[1]!.t, around[2]!.t],
          [around[3]!.t, around[0]!.t],
        ];
  }
  // The fans of each end vertex: triangles joined across its edges (a saddle edge joins only within a sheet).
  const rewrites: number[] = [];
  const added: number[] = [];
  const sortedEnds = [...ends.keys()].sort((x, y) => x - y);
  for (const v of sortedEnds) {
    const T = ends.get(v)!;
    const parent = T.map((_, i) => i);
    const find = (i: number): number => {
      while (parent[i]! !== i) i = parent[i] = parent[parent[i]!]!;
      return i;
    };
    const slot = new Map<number, number>();
    T.forEach((t, i) => slot.set(t, i));
    const byNeighbour = new Map<number, number[]>();
    T.forEach((t, i) => {
      for (let e = 0; e < 3; e++) {
        const w = tri[3 * t + e]!;
        if (w === v) continue;
        let list = byNeighbour.get(w);
        if (!list) byNeighbour.set(w, (list = []));
        list.push(i);
      }
    });
    for (const [w, list] of byNeighbour) {
      const s = saddles.get(Math.min(v, w) * nV + Math.max(v, w));
      if (s?.pairs) {
        for (const [x, y] of s.pairs) parent[find(slot.get(x)!)] = find(slot.get(y)!);
      } else {
        for (let i = 1; i < list.length; i++) parent[find(list[i]!)] = find(list[0]!);
      }
    }
    // The fan with the lowest triangle keeps the vertex; the others get copies, in triangle order.
    const copy = new Map<number, number>();
    copy.set(find(0), v);
    T.forEach((t, i) => {
      const root = find(i);
      let id = copy.get(root);
      if (id === undefined) {
        id = nV + added.length;
        added.push(v);
        copy.set(root, id);
      }
      if (id !== v) rewrites.push(t, v, id);
    });
  }
  // Which saddle edges came apart (computed on the original ids, before rewriting).
  const idAfter = new Map<number, number>();
  for (let i = 0; i < rewrites.length; i += 3) idAfter.set(rewrites[i]! * nV + rewrites[i + 1]!, rewrites[i + 2]!);
  let split = 0;
  for (const s of saddles.values()) {
    if (!s.pairs) continue;
    const id = (t: number, v: number): number => idAfter.get(t * nV + v) ?? v;
    const [x, y] = [s.pairs[0]![0], s.pairs[1]![0]];
    if (id(x, s.a) !== id(y, s.a) || id(x, s.b) !== id(y, s.b)) split++;
  }
  for (let i = 0; i < rewrites.length; i += 3) {
    const t = rewrites[i]!;
    const k = tri[3 * t] === rewrites[i + 1] ? 0 : tri[3 * t + 1] === rewrites[i + 1] ? 1 : 2;
    tri[3 * t + k] = rewrites[i + 2]!;
  }
  return { added, split, left: saddles.size - split };
}

/**
 * `bound: 'hard'`: a bound on the distance to the iso surface that holds at every point of a triangle.
 *
 * At a lattice point x of the triangle, with `u` its unit normal toward rising values and `rho` the lattice's
 * covering radius (no point of the triangle is farther than `rho` from a lattice point):
 * - inside the triangle's plane the field changes by at most `rho * T` from its value at x, with `T` the largest
 *   in-plane gradient over the cells within `rho`. The field is trilinear in each cell, so its gradient there lies
 *   in the box of the cell's edge differences (the derivative along x is bilinear in (y, z): between the smallest
 *   and largest of the cell's four x edges), and the squared in-plane part is convex: its largest value over a box
 *   is at a corner;
 * - along `u` the field rises at least `m` per voxel over the cells within `rho + eps` (the smallest `u . g` over
 *   the same boxes);
 * - so from every point within `rho` of x the field reaches the iso value within (|f(x) - iso| + rho * T) / m
 *   voxels along the normal, as long as that is at most `eps` (the reach of `m`).
 *
 * `lo` / `hi` are the box (index space) the cell cache is laid over; cells outside it are computed each time.
 */
function hardBound(
  field: ReturnType<typeof fieldSampler>,
  iso: number,
  eps: number,
  lo: readonly number[],
  hi: readonly number[],
  onCell: () => void,
): {
  /** Is every point of the triangle (t, p, q) within `eps`? `side` is 1, or -1 when its normal faces falling values. */
  triangleOk: (tx: number, ty: number, tz: number, px: number, py: number, pz: number, qx: number, qy: number, qz: number, side: number) => boolean;
  /** The bound itself: the largest (|f - iso| + rho * T) / m over the lattice (Infinity where m <= 0). A bound only when at most `eps`. */
  triangleBound: (tx: number, ty: number, tz: number, px: number, py: number, pz: number, qx: number, qy: number, qz: number, side: number) => number;
} {
  const cellCache = new Map<number, Float64Array>();
  const pad = Math.ceil(eps) + 3;
  const cellLo = [0, 1, 2].map((k) => Math.floor(lo[k]!) - pad);
  const cellDims = [0, 1, 2].map((k) => Math.floor(hi[k]!) + pad - cellLo[k]! + 1);
  const cellKeyed = cellDims[0]! * cellDims[1]! * cellDims[2]! < 2 ** 52;
  const cellGradient = (cx: number, cy: number, cz: number): Float64Array => {
    const kx = cx - cellLo[0]!;
    const ky = cy - cellLo[1]!;
    const kz = cz - cellLo[2]!;
    const key = cellKeyed && kx >= 0 && ky >= 0 && kz >= 0 && kx < cellDims[0]! && ky < cellDims[1]! && kz < cellDims[2]! ? (kx * cellDims[1]! + ky) * cellDims[2]! + kz : -1;
    if (key >= 0) {
      const hit = cellCache.get(key);
      if (hit) return hit;
    }
    onCell();
    const v = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let c = 0; c < 8; c++) v[c] = field.voxel(cx + (c >> 2), cy + ((c >> 1) & 1), cz + (c & 1));
    const out = new Float64Array(6);
    // Edges along x join corners c and c + 4, along y c and c + 2, along z c and c + 1.
    for (let axis = 0; axis < 3; axis++) {
      const step = 4 >> axis;
      let least = Infinity;
      let most = -Infinity;
      for (let c = 0; c < 8; c++) {
        if (c & step) continue;
        const d = v[c + step]! - v[c]!;
        least = Math.min(least, d);
        most = Math.max(most, d);
      }
      out[2 * axis] = least;
      out[2 * axis + 1] = most;
    }
    if (key >= 0) {
      if (cellCache.size >= CELL_CACHE) cellCache.clear();
      cellCache.set(key, out);
    }
    return out;
  };
  const f = new Float64Array(4);
  const box = new Float64Array(12);
  /** At the last point: `terms[0]` = |f - iso| + rho * T, `terms[1]` = m. */
  const terms = [0, 0];
  const point = (x: number, y: number, z: number, ux: number, uy: number, uz: number, rho: number): void => {
    field.sample(x, y, z, f);
    const d = Math.abs(f[0]! - iso);
    const r = rho + eps;
    for (let k = 0; k < 6; k++) {
      box[2 * k] = Infinity;
      box[2 * k + 1] = -Infinity;
    }
    const ix0 = Math.floor(x - rho);
    const ix1 = Math.floor(x + rho);
    const iy0 = Math.floor(y - rho);
    const iy1 = Math.floor(y + rho);
    const iz0 = Math.floor(z - rho);
    const iz1 = Math.floor(z + rho);
    for (let cx = Math.floor(x - r); cx <= Math.floor(x + r); cx++) {
      for (let cy = Math.floor(y - r); cy <= Math.floor(y + r); cy++) {
        for (let cz = Math.floor(z - r); cz <= Math.floor(z + r); cz++) {
          const c = cellGradient(cx, cy, cz);
          const near = cx >= ix0 && cx <= ix1 && cy >= iy0 && cy <= iy1 && cz >= iz0 && cz <= iz1;
          for (let k = 0; k < 3; k++) {
            if (c[2 * k]! < box[2 * k]!) box[2 * k] = c[2 * k]!;
            if (c[2 * k + 1]! > box[2 * k + 1]!) box[2 * k + 1] = c[2 * k + 1]!;
            if (near) {
              if (c[2 * k]! < box[6 + 2 * k]!) box[6 + 2 * k] = c[2 * k]!;
              if (c[2 * k + 1]! > box[7 + 2 * k]!) box[7 + 2 * k] = c[2 * k + 1]!;
            }
          }
        }
      }
    }
    terms[1] = Math.min(ux * box[0]!, ux * box[1]!) + Math.min(uy * box[2]!, uy * box[3]!) + Math.min(uz * box[4]!, uz * box[5]!);
    let t2 = 0;
    for (let c = 0; c < 8; c++) {
      const gx = box[6 + (c & 1)]!;
      const gy = box[8 + ((c >> 1) & 1)]!;
      const gz = box[10 + ((c >> 2) & 1)]!;
      const along = gx * ux + gy * uy + gz * uz;
      t2 = Math.max(t2, gx * gx + gy * gy + gz * gz - along * along);
    }
    terms[0] = d + rho * Math.sqrt(t2);
  };
  /** Runs `each` after `point` at every lattice point of the triangle, until it returns false. */
  const lattice = (tx: number, ty: number, tz: number, px: number, py: number, pz: number, qx: number, qy: number, qz: number, side: number, each: () => boolean): void => {
    const ax = px - tx;
    const ay = py - ty;
    const az = pz - tz;
    const bx = qx - tx;
    const by = qy - ty;
    const bz = qz - tz;
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    const longest = Math.max(ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz, (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2);
    // Every point of the triangle is within `rho` of a lattice point (corners included): the lattice cuts it into
    // triangles of its own shape with longest edge `longest / hd`, and no point of a triangle is farther than
    // its longest edge / sqrt(3) from the nearest corner.
    const hd = Math.min(HARD_MAX_DIVISIONS, Math.max(1, Math.ceil(Math.sqrt(longest) / HARD_SPACING)));
    const rho = Math.sqrt(longest) / hd / Math.sqrt(3);
    const nl = side / Math.sqrt(nx * nx + ny * ny + nz * nz);
    for (let i = 0; i <= hd; i++) {
      for (let j = 0; j <= hd - i; j++) {
        const wi = i / hd;
        const wj = j / hd;
        const wk = (hd - i - j) / hd;
        point(wi * tx + wj * px + wk * qx, wi * ty + wj * py + wk * qy, wi * tz + wj * pz + wk * qz, nx * nl, ny * nl, nz * nl, rho);
        if (!each()) return;
      }
    }
  };
  return {
    triangleOk: (tx, ty, tz, px, py, pz, qx, qy, qz, side) => {
      let ok = true;
      lattice(tx, ty, tz, px, py, pz, qx, qy, qz, side, () => (ok = terms[1]! > 0 && terms[0]! <= eps * terms[1]!));
      return ok;
    },
    triangleBound: (tx, ty, tz, px, py, pz, qx, qy, qz, side) => {
      let worst = 0;
      lattice(tx, ty, tz, px, py, pz, qx, qy, qz, side, () => {
        worst = Math.max(worst, terms[1]! > 0 ? terms[0]! / terms[1]! : Infinity);
        return worst < Infinity;
      });
      return worst;
    },
  };
}

/**
 * The bound `bound: 'hard'` proves for one triangle (tools internal, for tests): nine index-space coordinates, wound
 * so that its normal faces rising values. The result bounds the distance of every point of the triangle to the iso
 * surface when it is at most `error`; a larger value (or Infinity) means "not shown".
 */
export function vdbLevelSetMeshHardBound(image: Uint32Array, triangle: ArrayLike<number>, options: { error?: number; isoValue?: number } = {}): number {
  const lo = [0, 1, 2].map((k) => Math.min(triangle[k]!, triangle[3 + k]!, triangle[6 + k]!));
  const hi = [0, 1, 2].map((k) => Math.max(triangle[k]!, triangle[3 + k]!, triangle[6 + k]!));
  const check = hardBound(fieldSampler(image), options.isoValue ?? 0, options.error ?? 0.1, lo, hi, () => {});
  return check.triangleBound(triangle[0]!, triangle[1]!, triangle[2]!, triangle[3]!, triangle[4]!, triangle[5]!, triangle[6]!, triangle[7]!, triangle[8]!, 1);
}

/**
 * Decimates a mesh of a level set's iso surface (`vdbLevelSetMesh` or one chunk of `vdbLevelSetMeshChunks`) against
 * the grid it came from: edge collapses in quadric-error order (Garland and Heckbert 1997), each accepted only while
 * the triangles it changes stay within `error` voxels of the iso surface, keep their side and are not needles. See
 * the file header for the method.
 *
 * The bound is checked at sample points on each changed triangle; between them up to 9 % more was measured
 * (see {@link VDBLevelSetMeshDecimateOptions.error}). `bound: 'hard'` checks every point instead.
 *
 * The result has a subset of the input's vertices (positions and normals copied bit for bit, in the input's order)
 * and the surviving triangles in the input's order. Vertices on an open boundary (a clip box or a chunk seam) and on
 * non-manifold edges are kept, so decimated chunks still join on equal positions. The result is a pure function of
 * the image, the mesh and the options. (`repair` adds copies of some vertices after the input's: see the option.)
 *
 * @param image The grid image the mesh was made from.
 * @param mesh A mesh in `'world'` or `'index'` space (its `space` field says which). Extra fields (a chunk's `bbox`)
 *   are carried over.
 * @throws {VDBToolsError} `VDB_BAD_IMAGE` / `VDB_UNSUPPORTED_GRID_TYPE` for an image the CPU readers can't decode,
 *   `VDB_BAD_OPTION` for a bad option or a mesh whose arrays disagree with its counts.
 */
export function vdbLevelSetMeshDecimate<M extends VDBLevelSetMesh>(image: Uint32Array, mesh: M, options: VDBLevelSetMeshDecimateOptions = {}): M {
  return vdbLevelSetMeshDecimateStats(image, mesh, options).mesh;
}

/**
 * {@link vdbLevelSetMeshDecimate} with its operation counts (tools internal). `cache: false` turns the triangle
 * cache off, for the before / after counts; the mesh is the same either way.
 */
export function vdbLevelSetMeshDecimateStats<M extends VDBLevelSetMesh>(
  image: Uint32Array,
  mesh: M,
  options: VDBLevelSetMeshDecimateOptions & { cache?: boolean } = {},
): { mesh: M; stats: VDBLevelSetMeshDecimateStats } {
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
  const creases = options.creases ?? false;
  if (typeof creases !== "boolean") bad(`creases must be a boolean, got ${String(creases)}`);
  const repair = options.repair ?? false;
  if (typeof repair !== "boolean") bad(`repair must be a boolean, got ${String(repair)}`);
  const boundMode = options.bound ?? "sampled";
  if (boundMode !== "sampled" && boundMode !== "hard") bad(`bound must be 'sampled' or 'hard', got ${String(boundMode)}`);
  const hard = boundMode === "hard";
  const useCache = options.cache ?? true;
  if (mesh === null || typeof mesh !== "object" || !(mesh.positions instanceof Float32Array) || !(mesh.indices instanceof Uint32Array)) {
    bad("mesh must be a vdbLevelSetMesh result (positions: Float32Array, indices: Uint32Array)");
  }
  const nV0 = mesh.vertexCount;
  const nT = mesh.triangleCount;
  if (!Number.isInteger(nV0) || !Number.isInteger(nT) || mesh.positions.length !== nV0 * 3 || mesh.indices.length !== nT * 3) {
    bad("mesh.positions / mesh.indices do not match vertexCount / triangleCount");
  }
  if (mesh.normals !== undefined && (!(mesh.normals instanceof Float32Array) || mesh.normals.length !== nV0 * 3)) bad("mesh.normals does not match vertexCount");
  if (mesh.space !== "world" && mesh.space !== "index") bad(`mesh.space must be 'world' or 'index', got ${String(mesh.space)}`);
  for (let i = 0; i < mesh.indices.length; i++) if (mesh.indices[i]! >= nV0) bad(`mesh.indices[${i}] = ${mesh.indices[i]} is not a vertex`);
  indexBBox(image); // validates the image (VDB_BAD_IMAGE / VDB_UNSUPPORTED_GRID_TYPE)

  const stats: VDBLevelSetMeshDecimateStats = {
    tried: 0,
    accepted: 0,
    acceptedInPlane: 0,
    rejectedTopology: 0,
    rejectedShape: 0,
    rejectedBound: 0,
    fieldSamples: 0,
    triangleChecks: 0,
    triangleCacheHits: 0,
    cellBounds: 0,
    saddleEdgesSplit: 0,
    verticesAdded: 0,
    saddleEdgesLeft: 0,
    foldedTriangles: 0,
  };
  const unchanged = (): M => ({
    ...mesh,
    positions: mesh.positions.slice(),
    indices: mesh.indices.slice(),
    ...(mesh.normals ? { normals: mesh.normals.slice() } : {}),
  });
  if (nT === 0 || (target >= nT && !repair)) return { mesh: unchanged(), stats };

  // Index-space positions (f64), and the side of a triangle's index-space normal that faces positive values.
  let P = new Float64Array(nV0 * 3);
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
    for (let i = 0; i < nV0; i++) {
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

  const field = fieldSampler(image);
  const sample = field.sample;
  const f = new Float64Array(4);

  // `repair`: split the saddle edges. `origin[v]` is the input vertex of `v` (added vertices are copies).
  let nV = nV0;
  let origin: Int32Array | undefined;
  if (repair) {
    const r = splitSaddleEdges(tri, triAlive, nT, nV0, P, side, (x, y, z) => {
      sample(x, y, z, f);
      return f[0]! > iso;
    });
    stats.saddleEdgesSplit = r.split;
    stats.saddleEdgesLeft = r.left;
    stats.verticesAdded = r.added.length;
    if (r.added.length > 0) {
      nV = nV0 + r.added.length;
      origin = new Int32Array(nV);
      const grown = new Float64Array(nV * 3);
      grown.set(P);
      for (let v = 0; v < nV; v++) {
        const o = v < nV0 ? v : r.added[v - nV0]!;
        origin[v] = o;
        if (v >= nV0) for (let k = 0; k < 3; k++) grown[3 * v + k] = P[3 * o + k]!;
      }
      P = grown;
    }
  }

  // Vertex kinds: 0 free, 1 on a boundary edge (kept; a free vertex may collapse onto it), 2 on a non-manifold or
  // misoriented edge or with more than one triangle fan (kept, and nothing collapses onto it).
  const kind = new Uint8Array(nV);
  irregularEdges(tri, triAlive, nT, nV, (a, b, fwd, bwd) => {
    const what = fwd + bwd === 1 ? 1 : 2;
    kind[a] = Math.max(kind[a]!, what);
    kind[b] = Math.max(kind[b]!, what);
  });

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

  // `bound: 'hard'`: the checker, with its cell cache laid over the mesh's box.
  let hardCheck: ReturnType<typeof hardBound> | undefined;
  if (hard) {
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < nV; v++) {
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k]!, P[3 * v + k]!);
        hi[k] = Math.max(hi[k]!, P[3 * v + k]!);
      }
    }
    hardCheck = hardBound(field, iso, eps, lo, hi, () => {
      stats.cellBounds++;
    });
  }

  /**
   * The field check of the triangle (to, p, q): the bound and the side at its sample points. A pure function of the
   * three vertices (positions never change), so its result is cached under them.
   */
  const triangleOk = (to: number, p: number, q: number): boolean => {
    const tx = P[3 * to]!;
    const ty = P[3 * to + 1]!;
    const tz = P[3 * to + 2]!;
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
    const longest = Math.max(ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz, (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2);
    if (hardCheck) return hardCheck.triangleOk(tx, ty, tz, px, py, pz, qx, qy, qz, side);
    // Sampled: a barycentric lattice over the triangle; the corners are input vertices and stay as they are.
    const div = Math.min(SAMPLE_MAX_DIVISIONS, Math.max(1, Math.ceil(Math.sqrt(longest) / SAMPLE_SPACING)));
    if (div < 3 && !pointOk((tx + px + qx) / 3, (ty + py + qy) / 3, (tz + pz + qz) / 3, nx, ny, nz)) return false;
    // From the middle outward (the points whose smallest barycentric index is `ring`): a triangle that fails
    // usually fails far from its corners, and the order does not change the answer.
    for (let ring = Math.floor(div / 3); ring >= 0; ring--) {
      for (let i = ring; i <= div - 2 * ring; i++) {
        for (let j = ring; j <= div - i - ring; j++) {
          const k = div - i - j;
          if ((i !== ring && j !== ring && k !== ring) || i === div || j === div || k === div) continue;
          const wi = i / div;
          const wj = j / div;
          const wk = k / div;
          if (!pointOk(wi * tx + wj * px + wk * qx, wi * ty + wj * py + wk * qy, wi * tz + wj * pz + wk * qz, nx, ny, nz)) return false;
        }
      }
    }
    return true;
  };
  const triangleCache: (Map<number, boolean> | undefined)[] = [];
  const triangleOkCached = (to: number, p: number, q: number): boolean => {
    if (!useCache) {
      stats.triangleChecks++;
      return triangleOk(to, p, q);
    }
    let map = triangleCache[to];
    if (!map) triangleCache[to] = map = new Map();
    const key = p * nV + q;
    const hit = map.get(key);
    if (hit !== undefined) {
      stats.triangleCacheHits++;
      return hit;
    }
    stats.triangleChecks++;
    const ok = triangleOk(to, p, q);
    if (map.size >= TRIANGLE_CACHE) map.clear();
    map.set(key, ok);
    return ok;
  };

  // `repair`: the triangles that face against the field's gradient at their centroid.
  let folded: Uint8Array | undefined;
  /** Does the triangle (a, b, c) face against the field at its centroid? */
  const facesAgainst = (a: number, b: number, c: number): boolean => {
    const ux = P[3 * b]! - P[3 * a]!;
    const uy = P[3 * b + 1]! - P[3 * a + 1]!;
    const uz = P[3 * b + 2]! - P[3 * a + 2]!;
    const wx = P[3 * c]! - P[3 * a]!;
    const wy = P[3 * c + 1]! - P[3 * a + 1]!;
    const wz = P[3 * c + 2]! - P[3 * a + 2]!;
    sample((P[3 * a]! + P[3 * b]! + P[3 * c]!) / 3, (P[3 * a + 1]! + P[3 * b + 1]! + P[3 * c + 1]!) / 3, (P[3 * a + 2]! + P[3 * b + 2]! + P[3 * c + 2]!) / 3, f);
    return !(side * ((uy * wz - uz * wy) * f[1]! + (uz * wx - ux * wz) * f[2]! + (ux * wy - uy * wx) * f[3]!) > 0);
  };
  if (repair) {
    folded = new Uint8Array(nT);
    for (let t = 0; t < nT; t++) {
      if (triAlive[t] && facesAgainst(tri[3 * t]!, tri[3 * t + 1]!, tri[3 * t + 2]!)) {
        folded[t] = 1;
        stats.foldedTriangles++;
      }
    }
  }

  // `creases`: how far each triangle may already be from the input surface it replaced (surface-preserving
  // collapses add up; a triangle that passed the field check starts again at 0).
  const drift = creases ? new Float64Array(nT) : undefined;
  const driftLimit = CREASE_TOLERANCE * eps;
  /** Set by `valid`: the drift of the triangles the accepted collapse changes, or -1 when it passed the field. */
  let acceptedDrift = -1;

  /** May `from` collapse onto `to`? */
  const valid = (from: number, to: number): boolean => {
    if (kind[from] !== 0 || kind[to] === 2) {
      stats.rejectedTopology++;
      return false;
    }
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
    if (shared !== 2 || oppA === oppB) {
      stats.rejectedTopology++;
      return false;
    }
    epoch++;
    for (const n of neighbours(to)) mark[n] = epoch;
    let common = 0;
    for (const n of neighbours(from)) if (mark[n] === epoch) common++;
    if (common !== 2) {
      stats.rejectedTopology++;
      return false;
    }
    // The changed triangles: first what needs no field sample.
    const tx = P[3 * to]!;
    const ty = P[3 * to + 1]!;
    const tz = P[3 * to + 2]!;
    const fx = P[3 * from]!;
    const fy = P[3 * from + 1]!;
    const fz = P[3 * from + 2]!;
    // `creases`: the largest distance of `to` from the plane of a triangle it would take over; Infinity when one
    // of them faces against the field (that one needs the field check).
    let offPlane = 0;
    let before = 0;
    for (const t of T) {
      if (drift && drift[t]! > before) before = drift[t]!;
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
          if ((a === oppA && b === oppB) || (a === oppB && b === oppA)) {
            stats.rejectedTopology++;
            return false;
          }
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
      if (!(n2 > 1e-12 * longest * longest)) {
        stats.rejectedShape++;
        return false;
      }
      const ox = px - fx;
      const oy = py - fy;
      const oz = pz - fz;
      const rx = qx - fx;
      const ry = qy - fy;
      const rz = qz - fz;
      const mx = oy * rz - oz * ry;
      const my = oz * rx - ox * rz;
      const mz = ox * ry - oy * rx;
      const m2 = mx * mx + my * my + mz * mz;
      if (folded && folded[t]) {
        // `repair`: nothing to keep of a triangle that faces the wrong way; the field decides.
        offPlane = Infinity;
      } else {
        // No fold: the triangle keeps facing the way the one it replaces did.
        const dot = nx * mx + ny * my + nz * mz;
        if (!(dot > 0 && dot * dot >= MIN_TURN_COSINE * MIN_TURN_COSINE * n2 * m2)) {
          stats.rejectedShape++;
          return false;
        }
        if (drift) offPlane = Math.max(offPlane, Math.abs(mx * (tx - fx) + my * (ty - fy) + mz * (tz - fz)) / Math.sqrt(m2));
      }
      // No new needle: collision and export want triangles with some area for their length.
      const shape = n2 / (longest * longest);
      if (shape < MIN_SHAPE * MIN_SHAPE) {
        const was = Math.max(ox * ox + oy * oy + oz * oz, rx * rx + ry * ry + rz * rz, (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2);
        if (shape < m2 / (was * was)) {
          stats.rejectedShape++;
          return false;
        }
      }
    }
    // `creases`: every changed triangle stays in the plane of the one it replaces, so the surface stays where it
    // is (the fan around `from` is one flat piece, or two that meet along the line through `from` and `to`).
    if (drift && before + offPlane <= driftLimit) {
      acceptedDrift = before + offPlane;
      return true;
    }
    // The bound, on each changed triangle.
    for (const t of T) {
      const c = cornerOf(t, from);
      const p = tri[3 * t + ((c + 1) % 3)]!;
      const q = tri[3 * t + ((c + 2) % 3)]!;
      if (p === to || q === to) continue;
      if (!triangleOkCached(to, p, q) || (folded && folded[t] && facesAgainst(to, p, q))) {
        stats.rejectedBound++;
        return false;
      }
    }
    acceptedDrift = -1;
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
    stats.tried++;
    if (!valid(from, to)) {
      queue(from, cost, to);
      continue;
    }
    stats.accepted++;
    if (acceptedDrift >= 0) stats.acceptedInPlane++;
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
        if (drift) drift[t] = Math.max(0, acceptedDrift);
        if (folded) folded[t] = 0;
      }
    }
    vt[from] = [];
    alive[from] = 0;
    triangleCache[from] = undefined;
    for (let i = 0; i < 10; i++) Q[10 * to + i]! += Q[10 * from + i]!;
    // Costs and validity changed for `to` and everything next to it.
    touched.length = 0;
    touched.push(to, ...neighbours(to));
    for (const v of touched) {
      stamp[v]!++;
      if (kind[v] === 0) queue(v, -Infinity, -1);
    }
  }
  stats.fieldSamples = field.count();

  // Output: the vertices the surviving triangles use, in the input's order (`repair`'s copies after them).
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
    const src = origin ? origin[v]! : v;
    positions.set(mesh.positions.subarray(3 * src, 3 * src + 3), 3 * o);
    if (normals) normals.set(mesh.normals!.subarray(3 * src, 3 * src + 3), 3 * o);
  }
  const indices = new Uint32Array(aliveTriangles * 3);
  let n = 0;
  for (let t = 0; t < nT; t++) {
    if (!triAlive[t]) continue;
    indices[n++] = remap[tri[3 * t]!]!;
    indices[n++] = remap[tri[3 * t + 1]!]!;
    indices[n++] = remap[tri[3 * t + 2]!]!;
  }
  return { mesh: { ...mesh, positions, indices, ...(normals ? { normals } : {}), vertexCount: outV, triangleCount: aliveTriangles }, stats };
}
