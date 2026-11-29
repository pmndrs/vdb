/**
 * Measurements of a triangle mesh against the level set it came from (K3.7c-b), shared by the decimation tests
 * and the comparison runs. None of this shares code with the mesher or the decimator beyond the value reader
 * (`vdbReadValueF32Cpu`): the field and its gradient are rebuilt here from eight voxel reads.
 */
import { vdbBuildFromLeavesDetailed, vdbReadValueF32Cpu, VDB_FLOAT_LEAF_CODEC, type VDBLevelSetMesh } from "../../src/tools/internal.js";
import { GRID_OFF_MAP, MAP_OFF_INVMATD, MAP_OFF_VECD } from "../../src/tools/nanovdb/bytes.js";

export type V3 = [number, number, number];

/** A narrow-band level set of `sdf` (index units in; values clamp(sdf * voxelSize, -bg, bg), interior tiles -bg). */
export function buildLevelSet(sdf: (p: V3) => number, lo: V3, hi: V3, voxelSize = 0.05, band = 3): Uint32Array {
  const bg = band * voxelSize;
  const leaves = [];
  const tiles = [];
  const a = lo.map((v) => Math.floor(v / 8) * 8) as V3;
  const b = hi.map((v) => Math.ceil(v / 8) * 8) as V3;
  for (let x = a[0]; x < b[0]; x += 8) {
    for (let y = a[1]; y < b[1]; y += 8) {
      for (let z = a[2]; z < b[2]; z += 8) {
        const values = new Float32Array(512);
        const valueMask = new Uint32Array(16);
        let active = 0;
        let inside = 0;
        for (let n = 0; n < 512; n++) {
          const d = sdf([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)]) * voxelSize;
          values[n] = Math.min(bg, Math.max(-bg, d));
          if (Math.abs(d) < bg) {
            valueMask[n >> 5]! |= 1 << (n & 31);
            active++;
          } else if (d < 0) inside++;
        }
        if (active > 0) leaves.push({ origin: [x, y, z] as V3, values, valueMask });
        else if (inside === 512) tiles.push({ origin: [x, y, z] as V3, dim: 8, value: -bg, active: false });
      }
    }
  }
  return vdbBuildFromLeavesDetailed(leaves, VDB_FLOAT_LEAF_CODEC, { voxelSize, background: bg, gridClass: "LevelSet", tiles }).image;
}

/** The mesh's positions in index space (f64): a world-space mesh goes back through the grid's inverse map. */
export function indexPositions(image: Uint32Array, m: VDBLevelSetMesh): Float64Array {
  const P = Float64Array.from(m.positions);
  if (m.space === "index") return P;
  const view = new DataView(image.buffer, image.byteOffset, image.byteLength);
  const inv = Array.from({ length: 9 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_INVMATD + i * 8, true));
  const vec = Array.from({ length: 3 }, (_, i) => view.getFloat64(GRID_OFF_MAP + MAP_OFF_VECD + i * 8, true));
  for (let i = 0; i < m.vertexCount; i++) {
    const d = [0, 1, 2].map((a) => m.positions[3 * i + a]! - vec[a]!);
    for (let r = 0; r < 3; r++) P[3 * i + r] = inv[r * 3]! * d[0]! + inv[r * 3 + 1]! * d[1]! + inv[r * 3 + 2]! * d[2]!;
  }
  return P;
}

/** The trilinear field and its gradient at an index-space point, from eight voxel reads (a small cell memo). */
export function fieldReader(image: Uint32Array): (p: V3) => { f: number; g: V3 } {
  const memo = new Map<string, Float64Array>();
  return (p) => {
    const c = p.map(Math.floor) as V3;
    const key = c.join(",");
    let v = memo.get(key);
    if (!v) {
      v = new Float64Array(8);
      for (let n = 0; n < 8; n++) v[n] = vdbReadValueF32Cpu(image, [c[0] + (n & 1), c[1] + ((n >> 1) & 1), c[2] + ((n >> 2) & 1)]);
      if (memo.size > 200_000) memo.clear();
      memo.set(key, v);
    }
    const [u, w, s] = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const L = (a: number, b: number, t: number) => a + (b - a) * t;
    const f = L(L(L(v[0]!, v[1]!, u), L(v[2]!, v[3]!, u), w), L(L(v[4]!, v[5]!, u), L(v[6]!, v[7]!, u), w), s);
    const gx = L(L(v[1]! - v[0]!, v[3]! - v[2]!, w), L(v[5]! - v[4]!, v[7]! - v[6]!, w), s);
    const gy = L(L(v[2]! - v[0]!, v[3]! - v[1]!, u), L(v[6]! - v[4]!, v[7]! - v[5]!, u), s);
    const gz = L(L(v[4]! - v[0]!, v[5]! - v[1]!, u), L(v[6]! - v[2]!, v[7]! - v[3]!, u), w);
    return { f, g: [gx, gy, gz] };
  };
}

/**
 * Distance in voxels from an index-space point to the trilinear iso surface: Newton steps along the gradient until
 * the point is on the surface, then the length of the path's chord. Infinity when no surface is found (a flat
 * field: outside the narrow band).
 */
export function surfaceDistance(read: (p: V3) => { f: number; g: V3 }, p0: V3, iso = 0): number {
  const p: V3 = [p0[0], p0[1], p0[2]];
  for (let it = 0; it < 20; it++) {
    const { f, g } = read(p);
    const g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if (!(g2 > 0)) return Infinity;
    const d = f - iso;
    if (Math.abs(d) <= 1e-7 * Math.sqrt(g2)) return Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]);
    const k = d / g2;
    p[0] -= k * g[0];
    p[1] -= k * g[1];
    p[2] -= k * g[2];
    if (Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) > 4) return Infinity;
  }
  return Infinity;
}

export interface MeshError {
  /** Distance to the trilinear iso surface over the vertices, in voxels. */
  vertexMax: number;
  /** The same over a lattice of points on every triangle (spacing at most `spacing` voxels), vertices included. */
  max: number;
  rms: number;
  samples: number;
  /** Triangles whose index-space normal does not agree with the field gradient at the centroid. */
  folded: number;
  /** Triangles whose normal does not agree with the sum of their vertex normals (needs `normals`). */
  foldedVsNormals: number;
  /** The smallest triangle angle, degrees. */
  minAngle: number;
}

/** Errors of a mesh against the grid. `mirrored`: the mesh is wound for a negative-determinant map (world space). */
export function meshError(image: Uint32Array, m: VDBLevelSetMesh, options: { iso?: number; spacing?: number; mirrored?: boolean } = {}): MeshError {
  const iso = options.iso ?? 0;
  const spacing = options.spacing ?? 0.2;
  const side = options.mirrored ? -1 : 1;
  const P = indexPositions(image, m);
  const read = fieldReader(image);
  const at = (i: number): V3 => [P[3 * i]!, P[3 * i + 1]!, P[3 * i + 2]!];
  let vertexMax = 0;
  for (let i = 0; i < m.vertexCount; i++) vertexMax = Math.max(vertexMax, surfaceDistance(read, at(i), iso));
  let max = 0;
  let sum2 = 0;
  let samples = 0;
  let folded = 0;
  let foldedVsNormals = 0;
  let minAngle = 180;
  for (let t = 0; t < m.triangleCount; t++) {
    const ids = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
    const [a, b, c] = ids.map(at) as [V3, V3, V3];
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const n = [u[1]! * w[2]! - u[2]! * w[1]!, u[2]! * w[0]! - u[0]! * w[2]!, u[0]! * w[1]! - u[1]! * w[0]!];
    const centroid: V3 = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3];
    const g = read(centroid).g;
    if (!(side * (n[0]! * g[0] + n[1]! * g[1] + n[2]! * g[2]) > 0)) folded++;
    if (m.normals) {
      // Vertex normals are in the mesh's own space; so is this face normal.
      const q = ids.map((i) => [m.positions[3 * i]!, m.positions[3 * i + 1]!, m.positions[3 * i + 2]!]);
      const e1 = [0, 1, 2].map((k) => q[1]![k]! - q[0]![k]!);
      const e2 = [0, 1, 2].map((k) => q[2]![k]! - q[0]![k]!);
      const fn = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
      const dot = ids.reduce((s, i) => s + fn[0]! * m.normals![3 * i]! + fn[1]! * m.normals![3 * i + 1]! + fn[2]! * m.normals![3 * i + 2]!, 0);
      if (!(dot > 0)) foldedVsNormals++;
    }
    const pts = [a, b, c];
    let longest = 0;
    for (let e = 0; e < 3; e++) {
      const p = pts[e]!;
      const q1 = pts[(e + 1) % 3]!;
      const q2 = pts[(e + 2) % 3]!;
      const e1 = [q1[0] - p[0], q1[1] - p[1], q1[2] - p[2]];
      const e2 = [q2[0] - p[0], q2[1] - p[1], q2[2] - p[2]];
      longest = Math.max(longest, Math.hypot(...e1));
      const cos = (e1[0]! * e2[0]! + e1[1]! * e2[1]! + e1[2]! * e2[2]!) / (Math.hypot(...e1) * Math.hypot(...e2));
      minAngle = Math.min(minAngle, (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI);
    }
    const div = Math.min(200, Math.max(2, Math.ceil(longest / spacing)));
    for (let i = 0; i <= div; i++) {
      for (let j = 0; j <= div - i; j++) {
        const k = div - i - j;
        const d = surfaceDistance(
          read,
          [(i * a[0] + j * b[0] + k * c[0]) / div, (i * a[1] + j * b[1] + k * c[1]) / div, (i * a[2] + j * b[2] + k * c[2]) / div],
          iso,
        );
        max = Math.max(max, d);
        sum2 += d * d;
        samples++;
      }
    }
  }
  return { vertexMax, max, rms: Math.sqrt(sum2 / Math.max(1, samples)), samples, folded, foldedVsNormals, minAngle };
}

export interface Topology {
  V: number;
  E: number;
  F: number;
  boundaryEdges: number;
  /** Edges in more than two triangles, or in two of the same direction. */
  nonManifoldEdges: number;
  euler: number;
  /** Divergence-theorem volume, in the units of the positions given. */
  volume: number;
  /** Triangles of area below 1e-9. */
  degenerate: number;
  /** Triangles that repeat another's vertex set. */
  duplicateTriangles: number;
}

/** Edge counts over a triangle list. `positions` defaults to the mesh's own. */
export function topology(m: { indices: Uint32Array; vertexCount: number; triangleCount: number; positions: ArrayLike<number> }, positions: ArrayLike<number> = m.positions): Topology {
  const n = m.vertexCount;
  let volume = 0;
  let degenerate = 0;
  const P = positions;
  const keys = new Float64Array(3 * m.triangleCount);
  const triKeys = new Set<string>();
  let duplicateTriangles = 0;
  const used = new Uint8Array(n);
  for (let t = 0; t < m.triangleCount; t++) {
    const i = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
    for (const v of i) used[v] = 1;
    const tk = [...i].sort((x, y) => x - y).join(",");
    if (triKeys.has(tk)) duplicateTriangles++;
    triKeys.add(tk);
    for (let e = 0; e < 3; e++) {
      const a = i[e]!;
      const b = i[(e + 1) % 3]!;
      keys[3 * t + e] = 2 * (Math.min(a, b) * n + Math.max(a, b)) + (a < b ? 0 : 1);
    }
    const p = i.map((k) => [P[3 * k]!, P[3 * k + 1]!, P[3 * k + 2]!]);
    const u = [p[1]![0]! - p[0]![0]!, p[1]![1]! - p[0]![1]!, p[1]![2]! - p[0]![2]!];
    const w = [p[2]![0]! - p[0]![0]!, p[2]![1]! - p[0]![1]!, p[2]![2]! - p[0]![2]!];
    const c = [u[1]! * w[2]! - u[2]! * w[1]!, u[2]! * w[0]! - u[0]! * w[2]!, u[0]! * w[1]! - u[1]! * w[0]!];
    if (0.5 * Math.hypot(c[0]!, c[1]!, c[2]!) < 1e-9) degenerate++;
    volume += (p[0]![0]! * c[0]! + p[0]![1]! * c[1]! + p[0]![2]! * c[2]!) / 6;
  }
  keys.sort();
  let edges = 0;
  let boundary = 0;
  let nonManifold = 0;
  for (let k = 0; k < keys.length; ) {
    const und = Math.floor(keys[k]! / 2);
    let fwd = 0;
    let bwd = 0;
    for (; k < keys.length && Math.floor(keys[k]! / 2) === und; k++) {
      if (keys[k]! % 2 === 0) fwd++;
      else bwd++;
    }
    edges++;
    if (fwd === 1 && bwd === 1) continue;
    if (fwd + bwd === 1) boundary++;
    else nonManifold++;
  }
  const V = used.reduce((s, x) => s + x, 0);
  return { V, E: edges, F: m.triangleCount, boundaryEdges: boundary, nonManifoldEdges: nonManifold, euler: V - edges + m.triangleCount, volume, degenerate, duplicateTriangles };
}

const posKey = (m: VDBLevelSetMesh, i: number): string => `${m.positions[3 * i]},${m.positions[3 * i + 1]},${m.positions[3 * i + 2]}`;

/** Several meshes welded on equal positions into one (the chunk join). */
export function weld(meshes: readonly VDBLevelSetMesh[]): VDBLevelSetMesh {
  const ids = new Map<string, number>();
  const positions: number[] = [];
  const indices: number[] = [];
  for (const m of meshes) {
    const local = new Int32Array(m.vertexCount);
    for (let i = 0; i < m.vertexCount; i++) {
      const k = posKey(m, i);
      let id = ids.get(k);
      if (id === undefined) {
        id = ids.size;
        ids.set(k, id);
        positions.push(m.positions[3 * i]!, m.positions[3 * i + 1]!, m.positions[3 * i + 2]!);
      }
      local[i] = id;
    }
    for (const i of m.indices) indices.push(local[i]!);
  }
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices), vertexCount: ids.size, triangleCount: indices.length / 3, space: meshes[0]?.space ?? "index" };
}

/** The position keys of the vertices on a mesh's boundary edges (edges in one triangle), sorted. */
export function boundaryVertexKeys(m: VDBLevelSetMesh): string[] {
  const count = new Map<number, number>();
  const n = m.vertexCount;
  for (let t = 0; t < m.triangleCount; t++) {
    for (let e = 0; e < 3; e++) {
      const a = m.indices[3 * t + e]!;
      const b = m.indices[3 * t + ((e + 1) % 3)]!;
      const k = Math.min(a, b) * n + Math.max(a, b);
      count.set(k, (count.get(k) ?? 0) + 1);
    }
  }
  const out = new Set<string>();
  for (const [k, c] of count) {
    if (c !== 1) continue;
    out.add(posKey(m, Math.floor(k / n)));
    out.add(posKey(m, k % n));
  }
  return [...out].sort();
}

/** The boundary edges of a mesh as sorted pairs of position keys, sorted. */
export function boundaryEdgeKeys(m: VDBLevelSetMesh): string[] {
  const count = new Map<number, number>();
  const n = m.vertexCount;
  for (let t = 0; t < m.triangleCount; t++) {
    for (let e = 0; e < 3; e++) {
      const a = m.indices[3 * t + e]!;
      const b = m.indices[3 * t + ((e + 1) % 3)]!;
      const k = Math.min(a, b) * n + Math.max(a, b);
      count.set(k, (count.get(k) ?? 0) + 1);
    }
  }
  const out: string[] = [];
  for (const [k, c] of count) if (c === 1) out.push([posKey(m, Math.floor(k / n)), posKey(m, k % n)].sort().join("|"));
  return out.sort();
}

/** Squared distance from point `p` to triangle `abc` (Ericson, Real-Time Collision Detection, 5.1.5). */
function pointTriangle2(p: V3, a: V3, b: V3, c: V3): number {
  const sub = (x: V3, y: V3): V3 => [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
  const dot = (x: V3, y: V3) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const ab = sub(b, a);
  const ac = sub(c, a);
  const ap = sub(p, a);
  const d1 = dot(ab, ap);
  const d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return dot(ap, ap);
  const bp = sub(p, b);
  const d3 = dot(ab, bp);
  const d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return dot(bp, bp);
  const vc = d1 * d4 - d3 * d2;
  const at = (q: V3) => dot(sub(p, q), sub(p, q));
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return at([a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]);
  }
  const cp = sub(p, c);
  const d5 = dot(ab, cp);
  const d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return dot(cp, cp);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return at([a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]);
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return at([b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]);
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  return at([a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]);
}

/**
 * The other direction: distance from points (the fine mesh's vertices, which lie on the surface) to a mesh, in the
 * units of `positions` (index space: voxels). A uniform grid of triangle boxes; rings grow until the best hit is sure.
 */
export function pointsToMesh(points: Float64Array, m: { indices: Uint32Array; triangleCount: number }, positions: Float64Array, cell = 2): { max: number; rms: number } {
  const grid = new Map<string, number[]>();
  const at = (i: number): V3 => [positions[3 * i]!, positions[3 * i + 1]!, positions[3 * i + 2]!];
  for (let t = 0; t < m.triangleCount; t++) {
    const p = [at(m.indices[3 * t]!), at(m.indices[3 * t + 1]!), at(m.indices[3 * t + 2]!)];
    const lo = [0, 1, 2].map((a) => Math.floor(Math.min(p[0]![a]!, p[1]![a]!, p[2]![a]!) / cell));
    const hi = [0, 1, 2].map((a) => Math.floor(Math.max(p[0]![a]!, p[1]![a]!, p[2]![a]!) / cell));
    for (let x = lo[0]!; x <= hi[0]!; x++) {
      for (let y = lo[1]!; y <= hi[1]!; y++) {
        for (let z = lo[2]!; z <= hi[2]!; z++) {
          const k = `${x},${y},${z}`;
          let l = grid.get(k);
          if (!l) grid.set(k, (l = []));
          l.push(t);
        }
      }
    }
  }
  let max = 0;
  let sum2 = 0;
  const n = points.length / 3;
  for (let i = 0; i < n; i++) {
    const p: V3 = [points[3 * i]!, points[3 * i + 1]!, points[3 * i + 2]!];
    const c = p.map((x) => Math.floor(x / cell));
    let best = Infinity;
    for (let ring = 0; ring < 64; ring++) {
      for (let x = c[0]! - ring; x <= c[0]! + ring; x++) {
        for (let y = c[1]! - ring; y <= c[1]! + ring; y++) {
          for (let z = c[2]! - ring; z <= c[2]! + ring; z++) {
            if (Math.max(Math.abs(x - c[0]!), Math.abs(y - c[1]!), Math.abs(z - c[2]!)) !== ring) continue;
            const l = grid.get(`${x},${y},${z}`);
            if (!l) continue;
            for (const t of l) best = Math.min(best, pointTriangle2(p, at(m.indices[3 * t]!), at(m.indices[3 * t + 1]!), at(m.indices[3 * t + 2]!)));
          }
        }
      }
      // Everything within `ring * cell` of the point has been seen.
      if (best <= (ring * cell) ** 2) break;
    }
    max = Math.max(max, Math.sqrt(best));
    sum2 += best;
  }
  return { max, rms: Math.sqrt(sum2 / Math.max(1, n)) };
}

/**
 * Folded triangles of an index-space mesh with normals: those whose winding disagrees with the sum of their vertex
 * normals, and those whose winding disagrees with the field gradient at the centroid.
 */
export function foldCounts(image: Uint32Array, m: VDBLevelSetMesh, read = fieldReader(image)): { vsNormals: number; vsGradient: number } {
  let vsNormals = 0;
  let vsGradient = 0;
  const P = m.positions;
  for (let t = 0; t < m.triangleCount; t++) {
    const a = m.indices[3 * t]!;
    const b = m.indices[3 * t + 1]!;
    const c = m.indices[3 * t + 2]!;
    const ux = P[3 * b]! - P[3 * a]!;
    const uy = P[3 * b + 1]! - P[3 * a + 1]!;
    const uz = P[3 * b + 2]! - P[3 * a + 2]!;
    const wx = P[3 * c]! - P[3 * a]!;
    const wy = P[3 * c + 1]! - P[3 * a + 1]!;
    const wz = P[3 * c + 2]! - P[3 * a + 2]!;
    const nx = uy * wz - uz * wy;
    const ny = uz * wx - ux * wz;
    const nz = ux * wy - uy * wx;
    if (m.normals) {
      const N = m.normals;
      const dot = nx * (N[3 * a]! + N[3 * b]! + N[3 * c]!) + ny * (N[3 * a + 1]! + N[3 * b + 1]! + N[3 * c + 1]!) + nz * (N[3 * a + 2]! + N[3 * b + 2]! + N[3 * c + 2]!);
      if (!(dot > 0)) vsNormals++;
    }
    const g = read([(P[3 * a]! + P[3 * b]! + P[3 * c]!) / 3, (P[3 * a + 1]! + P[3 * b + 1]! + P[3 * c + 1]!) / 3, (P[3 * a + 2]! + P[3 * b + 2]! + P[3 * c + 2]!) / 3]).g;
    if (!(nx * g[0] + ny * g[1] + nz * g[2] > 0)) vsGradient++;
  }
  return { vsNormals, vsGradient };
}
