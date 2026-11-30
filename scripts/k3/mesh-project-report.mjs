/**
 * K3.7c-a1 (issue #48): what `vdbLevelSetMesh({ project: true })` costs and what it buys. CPU only, no GPU.
 *
 *     pnpm build && node scripts/k3/mesh-project-report.mjs [--rounds=10] [--out=<dir>] [--no-timing] [--no-whole]
 *
 * Writes `48-project-*.png` and `48-project.json` into `--out` (default `~/.cache/pmndrs-vdb-decisions`):
 * - counts: vertices, triangles, Newton iterations per vertex (a replica of the mesher's loop, checked against the
 *   mesher's own output), extra grid reads (none: the projection reuses the 8 corner values the cell already read);
 * - time of `vdbLevelSetMesh` off / on as paired ABBA rounds (off, on, on, off), wall and process CPU time: only the
 *   ratio is meaningful (D25: absolute ms are provisional, the machine is named with its load);
 * - figures: each vertex's distance to the analytic surface (sphere, torus) off / on at one colour scale, a silhouette
 *   zoom at the vertex the projection moves most, and the folded triangles of the clipped teapot off / on.
 *
 * The teapot rows need `fixtures/vdb-samples/utahteapot.vdb` (`pnpm fixtures:vdb-samples`); without it they are skipped.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  buildFromVdb,
  parseVdb,
  VDB_FLOAT_LEAF_CODEC,
  vdbBuildFromLeavesDetailed,
  vdbLevelSetMesh,
  vdbLevelSetMeshChunks,
  vdbReadValueF32Cpu,
} from "../../packages/vdb/dist/tools/internal.js";
import { encodePng } from "./png.mjs";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const arg = (name, fallback) => {
  const a = process.argv.find((s) => s.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : fallback;
};
const flag = (name) => process.argv.includes(`--${name}`);
const OUT = path.resolve(arg("out", path.join(os.homedir(), ".cache", "pmndrs-vdb-decisions")));
const ROUNDS = Number(arg("rounds", 10));
mkdirSync(OUT, { recursive: true });

// ---------------------------------------------------------------- grids (as packages/vdb/test/tools/surface-nets.test.ts)
const VOXEL = 0.05;
function buildLevelSet(sdf, lo, hi, band = 3) {
  const bg = band * VOXEL;
  const leaves = [];
  const tiles = [];
  const a = lo.map((v) => Math.floor(v / 8) * 8);
  const b = hi.map((v) => Math.ceil(v / 8) * 8);
  for (let x = a[0]; x < b[0]; x += 8)
    for (let y = a[1]; y < b[1]; y += 8)
      for (let z = a[2]; z < b[2]; z += 8) {
        const values = new Float32Array(512);
        const valueMask = new Uint32Array(16);
        let active = 0;
        let inside = 0;
        for (let n = 0; n < 512; n++) {
          const d = sdf([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)]) * VOXEL;
          values[n] = Math.min(bg, Math.max(-bg, d));
          if (Math.abs(d) < bg) {
            valueMask[n >> 5] |= 1 << (n & 31);
            active++;
          } else if (d < 0) inside++;
        }
        if (active > 0) leaves.push({ origin: [x, y, z], values, valueMask });
        else if (inside === 512) tiles.push({ origin: [x, y, z], dim: 8, value: -bg, active: false });
      }
  return vdbBuildFromLeavesDetailed(leaves, VDB_FLOAT_LEAF_CODEC, { voxelSize: VOXEL, background: bg, gridClass: "LevelSet", tiles }).image;
}
const C = [3.3, -2.6, 1.7];
const R = 21.5;
const sphereSdf = (p) => Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) - R;
const TOR_R = 16;
const TOR_r = 5.5;
const torusSdf = (p) => Math.hypot(Math.hypot(p[0], p[2]) - TOR_R, p[1]) - TOR_r;
const SPHERE = buildLevelSet(sphereSdf, [-24, -30, -24], [30, 24, 30]);
const TORUS = buildLevelSet(torusSdf, [-28, -12, -28], [28, 12, 28]);
const TEAPOT_PATH = path.join(ROOT, "fixtures/vdb-samples/utahteapot.vdb");
const TEAPOT_CLIP = { min: [-480, -80, -48], max: [-420, 72, 48] };
let TEAPOT = null;
if (existsSync(TEAPOT_PATH)) {
  const b = readFileSync(TEAPOT_PATH);
  const grid = parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float");
  TEAPOT = buildFromVdb(grid);
} else console.log("no fixtures/vdb-samples/utahteapot.vdb: teapot rows skipped");

// ---------------------------------------------------------------- measures
const r4 = (x) => Number(x.toPrecision(4));
function trueError(m, sdf) {
  const d = new Float32Array(m.vertexCount);
  let sum2 = 0;
  let max = 0;
  for (let i = 0; i < m.vertexCount; i++) {
    const e = Math.abs(sdf([m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]]));
    d[i] = e;
    sum2 += e * e;
    max = Math.max(max, e);
  }
  return { d, rms: Math.sqrt(sum2 / m.vertexCount), max };
}

/** Triangles whose winding disagrees with the sum of their vertex normals (K3.7c-b's count); their indices. */
function folds(m) {
  const P = m.positions;
  const N = m.normals;
  const list = [];
  for (let t = 0; t < m.triangleCount; t++) {
    const a = m.indices[3 * t];
    const b = m.indices[3 * t + 1];
    const c = m.indices[3 * t + 2];
    const ux = P[3 * b] - P[3 * a];
    const uy = P[3 * b + 1] - P[3 * a + 1];
    const uz = P[3 * b + 2] - P[3 * a + 2];
    const wx = P[3 * c] - P[3 * a];
    const wy = P[3 * c + 1] - P[3 * a + 1];
    const wz = P[3 * c + 2] - P[3 * a + 2];
    const nx = uy * wz - uz * wy;
    const ny = uz * wx - ux * wz;
    const nz = ux * wy - uy * wx;
    const dot = nx * (N[3 * a] + N[3 * b] + N[3 * c]) + ny * (N[3 * a + 1] + N[3 * b + 1] + N[3 * c + 1]) + nz * (N[3 * a + 2] + N[3 * b + 2] + N[3 * c + 2]);
    if (!(dot > 0)) list.push(t);
  }
  return list;
}

const lerp = (a, b, t) => a + (b - a) * t;
const cellValue = (v, u, w, s) => lerp(lerp(lerp(v[0], v[1], u), lerp(v[2], v[3], u), w), lerp(lerp(v[4], v[5], u), lerp(v[6], v[7], u), w), s);
function cellGradient(v, u, w, s) {
  const dxs = (y, z) => v[1 + 2 * y + 4 * z] - v[2 * y + 4 * z];
  const dys = (x, z) => v[x + 2 + 4 * z] - v[x + 4 * z];
  const dzs = (x, y) => v[x + 2 * y + 4] - v[x + 2 * y];
  return [
    lerp(lerp(dxs(0, 0), dxs(1, 0), w), lerp(dxs(0, 1), dxs(1, 1), w), s),
    lerp(lerp(dys(0, 0), dys(1, 0), u), lerp(dys(0, 1), dys(1, 1), u), s),
    lerp(lerp(dzs(0, 0), dzs(1, 0), u), lerp(dzs(0, 1), dzs(1, 1), u), w),
  ];
}
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

/**
 * Newton iterations per vertex: the mesher's loop (surface-nets.ts `moveVertices`) run again here from the default
 * mesh's vertices (index space, iso 0). `maxDelta` is the largest distance between its result and the mesher's own
 * `project: true` vertex, which shows the replica walks the same path (the start is the f32 output, hence ~1e-6).
 */
function newtonCounts(image, off, on) {
  const hist = new Array(9).fill(0);
  let total = 0;
  let maxDelta = 0;
  let unmatched = 0;
  for (let i = 0; i < off.vertexCount; i++) {
    const p = [off.positions[3 * i], off.positions[3 * i + 1], off.positions[3 * i + 2]];
    // the vertex's cell: floor, or the neighbour below when the vertex sits on a cell face and that cell crosses
    let cell = null;
    let v = null;
    const options = p.map((x) => (Number.isInteger(x) ? [x, x - 1] : [Math.floor(x)]));
    search: for (const x of options[0])
      for (const y of options[1])
        for (const z of options[2]) {
          const c = new Float64Array(8);
          let lo = Infinity;
          let hi = -Infinity;
          for (let n = 0; n < 8; n++) {
            c[n] = vdbReadValueF32Cpu(image, [x + (n & 1), y + ((n >> 1) & 1), z + ((n >> 2) & 1)]);
            lo = Math.min(lo, c[n]);
            hi = Math.max(hi, c[n]);
          }
          if (lo < 0 && hi >= 0) {
            cell = [x, y, z];
            v = c;
            break search;
          }
        }
    if (!cell) {
      unmatched++;
      continue;
    }
    let u = p[0] - cell[0];
    let w = p[1] - cell[1];
    let s = p[2] - cell[2];
    let its = 0;
    for (let it = 0; it < 8; it++) {
      const f = cellValue(v, u, w, s);
      const g = cellGradient(v, u, w, s);
      const gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
      if (!(gg > 0) || f === 0) break;
      its++;
      const k = f / gg;
      const nu = clamp01(u - k * g[0]);
      const nw = clamp01(w - k * g[1]);
      const ns = clamp01(s - k * g[2]);
      const moved = Math.max(Math.abs(nu - u), Math.abs(nw - w), Math.abs(ns - s));
      u = nu;
      w = nw;
      s = ns;
      if (moved < 1e-12) break;
    }
    hist[its]++;
    total += its;
    maxDelta = Math.max(maxDelta, Math.hypot(cell[0] + u - on.positions[3 * i], cell[1] + w - on.positions[3 * i + 1], cell[2] + s - on.positions[3 * i + 2]));
  }
  const counted = off.vertexCount - unmatched;
  return { meanIterations: r4(total / counted), histogram: hist, atCap: hist[8], replicaMaxDeltaVoxel: r4(maxDelta), unmatched };
}

// ---------------------------------------------------------------- timing (paired, ABBA)
/** Wall ms and process CPU ms (user + system) of `reps` calls. CPU time is less sensitive to other jobs on the machine. */
function sample(fn, reps) {
  const c0 = process.cpuUsage();
  const t0 = performance.now();
  for (let i = 0; i < reps; i++) fn();
  const wall = performance.now() - t0;
  const c = process.cpuUsage(c0);
  return { wall: wall / reps, cpu: (c.user + c.system) / 1000 / reps };
}
const sorted = (a) => [...a].sort((x, y) => x - y);
const quantile = (a, q) => {
  const s = sorted(a);
  const x = q * (s.length - 1);
  const i = Math.floor(x);
  return s[i] + (s[Math.min(s.length - 1, i + 1)] - s[i]) * (x - i);
};
const spread = (a) => ({ median: r4(quantile(a, 0.5)), q1: r4(quantile(a, 0.25)), q3: r4(quantile(a, 0.75)), min: r4(Math.min(...a)), max: r4(Math.max(...a)) });
/**
 * `rounds` rounds of off, on, on, off. A sample repeats the call until it lasts about 250 ms (small meshes take a
 * few ms, where one garbage collection would decide the ratio). Ratio of a round = on / off of its two pairs.
 */
function abba(A, B, rounds) {
  A();
  B(); // warm-up, discarded
  const reps = Math.max(1, Math.ceil(250 / Math.max(0.01, sample(A, 1).wall)));
  const wall = [];
  const cpu = [];
  const a = [];
  const b = [];
  for (let r = 0; r < rounds; r++) {
    const a1 = sample(A, reps);
    const b1 = sample(B, reps);
    const b2 = sample(B, reps);
    const a2 = sample(A, reps);
    wall.push((b1.wall + b2.wall) / (a1.wall + a2.wall));
    cpu.push((b1.cpu + b2.cpu) / (a1.cpu + a2.cpu));
    a.push(a1.wall, a2.wall);
    b.push(b1.wall, b2.wall);
  }
  return { rounds, callsPerSample: reps, wallRatio: spread(wall), cpuRatio: spread(cpu), offMsMedianProvisional: r4(quantile(a, 0.5)), onMsMedianProvisional: r4(quantile(b, 0.5)) };
}

// ---------------------------------------------------------------- drawing
const INK = [34, 34, 34];
const MUTED = [110, 110, 110];
const BG = [255, 255, 255];
const FOLD = [200, 30, 30];
// one hue, light to dark (sequential: magnitude)
const RAMP = [
  [222, 235, 247],
  [158, 202, 225],
  [66, 146, 198],
  [8, 81, 156],
  [8, 48, 107],
];
function ramp(t) {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  return [0, 1, 2].map((c) => lerp(RAMP[i][c], RAMP[i + 1][c], x - i));
}
const GLYPHS = {
  A: "010101111101101", B: "110101110101110", C: "011100100100011", D: "110101101101110", E: "111100110100111", F: "111100110100100",
  G: "011100101101011", H: "101101111101101", I: "111010010010111", J: "001001001101010", K: "101101110101101", L: "100100100100111",
  M: "101111111101101", N: "110101101101101", O: "010101101101010", P: "110101110100100", Q: "010101101111011", R: "110101110101101",
  S: "011100010001110", T: "111010010010010", U: "101101101101111", V: "101101101101010", W: "101101111111101", X: "101101010101101",
  Y: "101101010010010", Z: "111001010100111", 0: "111101101101111", 1: "010110010010111", 2: "110001010100111", 3: "110001010001110",
  4: "101101111001001", 5: "111100110001110", 6: "011100111101111", 7: "111001010010010", 8: "111101111101111", 9: "111101111001110",
  ".": "000000000000010", ":": "000010000010000", "-": "000000111000000", ">": "100010001010100", "/": "001001010100100",
  "(": "010100100100010", ")": "010001001001010", "%": "101001010100101", ",": "000000000010100", "=": "000111000111000", "+": "000010111010000", "'": "010010000000000",
};
class Canvas {
  constructor(w, h) {
    this.w = w;
    this.h = h;
    this.data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) this.data.set([...BG, 255], 4 * i);
  }
  px(x, y, c) {
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
    const o = 4 * ((y | 0) * this.w + (x | 0));
    this.data[o] = c[0];
    this.data[o + 1] = c[1];
    this.data[o + 2] = c[2];
  }
  rect(x, y, w, h, c) {
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) this.px(x + i, y + j, c);
  }
  text(x, y, s, c = INK, k = 3) {
    let cx = x;
    for (const ch of s.toUpperCase()) {
      const g = GLYPHS[ch];
      if (g) for (let r = 0; r < 5; r++) for (let q = 0; q < 3; q++) if (g[3 * r + q] === "1") this.rect(cx + q * k, y + r * k, k, k, c);
      cx += 4 * k;
    }
  }
  ring(x, y, radius, c) {
    for (let a = 0; a < 360; a += 1) for (let t = 0; t < 3; t++) this.px(Math.round(x + (radius + t) * Math.cos((a * Math.PI) / 180)), Math.round(y + (radius + t) * Math.sin((a * Math.PI) / 180)), c);
  }
  save(name) {
    const file = path.join(OUT, name);
    writeFileSync(file, encodePng({ width: this.w, height: this.h, data: this.data }));
    console.log("wrote", file);
    return file;
  }
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** A view from direction `from` (toward the viewer) with `upHint` up. */
function lookFrom(from, centre, scale, upHint = [0, 1, 0]) {
  const fwd = norm(from);
  const right = norm(cross(upHint, fwd));
  return { centre, right, up: cross(fwd, right), scale };
}
const norm = (a) => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

/**
 * Orthographic z-buffered triangles into the panel (x0, y0, w, h) of `cv`. `view`: { centre, right, up, scale (px per
 * voxel) }. `colour(t, bary, shade)` gives rgb;
 * `shade` is the flat Lambert term of the triangle's own face normal against `light`. Returns project(p) → [x, y].
 */
function drawMesh(cv, m, panel, view, light, colour) {
  const fwd = norm(cross(view.right, view.up)); // toward the viewer
  const depth = new Float32Array(panel.w * panel.h).fill(-Infinity);
  const P = m.positions;
  const proj = (i) => {
    const q = [P[3 * i] - view.centre[0], P[3 * i + 1] - view.centre[1], P[3 * i + 2] - view.centre[2]];
    return [panel.w / 2 + dot(q, view.right) * view.scale, panel.h / 2 - dot(q, view.up) * view.scale, dot(q, fwd)];
  };
  for (let t = 0; t < m.triangleCount; t++) {
    const ia = m.indices[3 * t];
    const ib = m.indices[3 * t + 1];
    const ic = m.indices[3 * t + 2];
    const a = proj(ia);
    const b = proj(ib);
    const c = proj(ic);
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (area === 0) continue;
    const pa = [P[3 * ia], P[3 * ia + 1], P[3 * ia + 2]];
    const n = norm(cross([P[3 * ib] - pa[0], P[3 * ib + 1] - pa[1], P[3 * ib + 2] - pa[2]], [P[3 * ic] - pa[0], P[3 * ic + 1] - pa[1], P[3 * ic + 2] - pa[2]]));
    const shade = Math.max(0, dot(n, light));
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0])));
    const x1 = Math.min(panel.w - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1])));
    const y1 = Math.min(panel.h - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const py = y + 0.5;
        const w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area;
        const w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
        const w2 = 1 - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const z = w0 * a[2] + w1 * b[2] + w2 * c[2];
        if (z <= depth[y * panel.w + x]) continue;
        depth[y * panel.w + x] = z;
        cv.px(panel.x + x, panel.y + y, colour(t, [w0, w1, w2], shade, [ia, ib, ic]));
      }
  }
  return (p) => {
    const q = [p[0] - view.centre[0], p[1] - view.centre[1], p[2] - view.centre[2]];
    return [panel.x + panel.w / 2 + dot(q, view.right) * view.scale, panel.y + panel.h / 2 - dot(q, view.up) * view.scale];
  };
}

function colourBar(cv, x, y, w, max, label) {
  for (let i = 0; i < w; i++) cv.rect(x + i, y, 1, 14, ramp(i / (w - 1)));
  cv.text(x, y + 20, "0", MUTED, 2);
  const end = `${max} VOXEL`;
  cv.text(x + w - end.length * 8, y + 20, end, MUTED, 2);
  cv.text(x + w + 16, y + 2, label, MUTED, 2);
}

function errorFigure(name, title, off, on, sdf, view) {
  const eOff = trueError(off, sdf);
  const eOn = trueError(on, sdf);
  const scale = Number((Math.ceil(eOff.max * 200) / 200).toFixed(3)); // one scale for both panels: the larger (off) max
  const S = 560;
  const cv = new Canvas(2 * S + 60, S + 150);
  cv.text(20, 16, title, INK, 3);
  const light = norm([0.4, 0.7, 0.6]);
  [
    [off, eOff, "PROJECT OFF (DEFAULT)"],
    [on, eOn, "PROJECT ON"],
  ].forEach(([m, e, label], k) => {
    const panel = { x: 20 + k * (S + 20), y: 80, w: S, h: S };
    cv.text(panel.x, 48, `${label}   RMS ${e.rms.toFixed(4)}   MAX ${e.max.toFixed(4)} VOXEL`, INK, 2);
    drawMesh(cv, m, panel, view, light, (t, w, shade, ids) => {
      const d = w[0] * e.d[ids[0]] + w[1] * e.d[ids[1]] + w[2] * e.d[ids[2]];
      const c = ramp(d / scale);
      const k2 = 0.9 + 0.1 * shade;
      return [c[0] * k2, c[1] * k2, c[2] * k2];
    });
  });
  colourBar(cv, 20, S + 96, 420, scale, "DISTANCE OF THE MESH TO THE TRUE SURFACE (SAME SCALE, BOTH PANELS)");
  return { file: cv.save(name), off: { rms: r4(eOff.rms), max: r4(eOff.max) }, on: { rms: r4(eOn.rms), max: r4(eOn.max) }, colourScaleVoxel: scale };
}

/**
 * A zoom on the silhouette, where a vertex error shows as an outline error: flat shading, the analytic outline drawn
 * over it; off, on, |off - on| x 8. Centred on the silhouette vertex with the largest error in the default mesh.
 * `outline(p)` is the signed distance of a point of the view plane through `planePoint` to the true outline.
 */
function silhouetteFigure(name, title, off, on, sdf, from, upHint, pxPerVoxel) {
  const fwd = norm(from);
  let best = 0;
  let worst = -1;
  for (let i = 0; i < off.vertexCount; i++) {
    const n = [off.normals[3 * i], off.normals[3 * i + 1], off.normals[3 * i + 2]];
    if (Math.abs(dot(n, fwd)) > 0.15) continue;
    const e = Math.abs(sdf([off.positions[3 * i], off.positions[3 * i + 1], off.positions[3 * i + 2]]));
    if (e > worst) {
      worst = e;
      best = i;
    }
  }
  const centre = [off.positions[3 * best], off.positions[3 * best + 1], off.positions[3 * best + 2]];
  const view = lookFrom(from, centre, pxPerVoxel, upHint);
  const light = norm([0, 1, 2].map((a) => 0.7 * view.right[a] + 0.5 * view.up[a] + 0.35 * fwd[a]));
  const W = 420;
  const H = 300;
  const cv = new Canvas(3 * W + 80, H + 130);
  cv.text(20, 16, title, INK, 3);
  const grey = (t, w, shade) => {
    const g = 70 + 170 * shade;
    return [g, g, g];
  };
  const panels = [0, 1, 2].map((k) => ({ x: 20 + k * (W + 20), y: 80, w: W, h: H }));
  cv.text(panels[0].x, 52, "PROJECT OFF (DEFAULT)", INK, 2);
  cv.text(panels[1].x, 52, "PROJECT ON", INK, 2);
  cv.text(panels[2].x, 52, "DIFFERENCE X 8", INK, 2);
  drawMesh(cv, off, panels[0], view, light, grey);
  drawMesh(cv, on, panels[1], view, light, grey);
  let changed = 0;
  let maxDiff = 0;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const a = cv.data[4 * ((panels[0].y + y) * cv.w + panels[0].x + x)];
      const b = cv.data[4 * ((panels[1].y + y) * cv.w + panels[1].x + x)];
      const d = Math.abs(a - b);
      if (d > 8) changed++;
      maxDiff = Math.max(maxDiff, d);
      const g = 255 - Math.min(255, d * 8);
      cv.px(panels[2].x + x, panels[2].y + y, [g, g, g]);
    }
  // the true outline: the zero of the sdf in the view plane through the silhouette vertex (the outline of both test
  // shapes lies in that plane for these views)
  for (const panel of panels.slice(0, 2))
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const at = (dx, dy) => sdf([0, 1, 2].map((a) => centre[a] + ((x + dx - W / 2) / pxPerVoxel) * view.right[a] - ((y + dy - H / 2) / pxPerVoxel) * view.up[a]));
        const s0 = at(0, 0);
        if (s0 > 0 !== at(1, 0) > 0 || s0 > 0 !== at(0, 1) > 0) cv.px(panel.x + x, panel.y + y, FOLD);
      }
  let move = 0;
  for (let i = 0; i < off.vertexCount; i++) move = Math.max(move, Math.hypot(on.positions[3 * i] - off.positions[3 * i], on.positions[3 * i + 1] - off.positions[3 * i + 1], on.positions[3 * i + 2] - off.positions[3 * i + 2]));
  cv.text(20, H + 92, `RED LINE: THE TRUE OUTLINE. ZOOM: 1 VOXEL = ${pxPerVoxel} PIXELS. WORST SILHOUETTE VERTEX OFF: ${worst.toFixed(3)} VOXEL = ${(worst * pxPerVoxel).toFixed(1)} PIXELS`, MUTED, 2);
  cv.text(20, H + 110, `LARGEST VERTEX MOVE ANYWHERE: ${move.toFixed(3)} VOXEL = ${(move * pxPerVoxel).toFixed(1)} PIXELS AT THIS ZOOM`, MUTED, 2);
  return { file: cv.save(name), pxPerVoxel, worstSilhouetteErrorOffVoxel: r4(worst), largestMoveVoxel: r4(move), pixelsOver8Of255: changed, pixelShare: r4(changed / (W * H)), maxDifferenceOf255: maxDiff };
}

function foldFigure(name, off, on, whole) {
  const fOff = folds(off);
  const fOn = folds(on);
  const W = 480;
  const H = 760;
  const cv = new Canvas(2 * W + 60, H + 130);
  cv.text(20, 16, "TEAPOT (SPOUT AND HANDLE ROOTS): FOLDED TRIANGLES", INK, 3);
  // the folds sit on the flat sides (z = +-34) where they meet the curved wall: an oblique view shows both sides apart
  const view = lookFrom([-0.45, 0.15, 0.88], [-450, -4, 0], 4.4);
  const light = norm([-0.3, 0.6, 0.75]);
  [
    [off, fOff, "PROJECT OFF (DEFAULT)"],
    [on, fOn, "PROJECT ON"],
  ].forEach(([m, f, label], k) => {
    const panel = { x: 20 + k * (W + 20), y: 80, w: W, h: H };
    cv.text(panel.x, 52, `${label}: ${f.length} FOLDED OF ${m.triangleCount}`, INK, 2);
    const proj = drawMesh(cv, m, panel, view, light, (t, w, shade) => {
      const g = 150 + 90 * shade;
      return [g, g, g];
    });
    for (const t of f) {
      const c = [0, 1, 2].map((a) => (m.positions[3 * m.indices[3 * t] + a] + m.positions[3 * m.indices[3 * t + 1] + a] + m.positions[3 * m.indices[3 * t + 2] + a]) / 3);
      const [x, y] = proj(c);
      cv.rect(Math.round(x) - 2, Math.round(y) - 2, 5, 5, FOLD);
    }
  });
  cv.rect(24, H + 96, 9, 9, FOLD);
  cv.text(46, H + 94, "= ONE FOLDED TRIANGLE (WINDING AGAINST ITS VERTEX NORMALS), DRAWN THROUGH THE SURFACE", MUTED, 2);
  if (whole) cv.text(20, H + 114, `WHOLE TEAPOT: ${whole.off} -> ${whole.on} OF ${whole.triangles} TRIANGLES`, MUTED, 2);
  return { file: cv.save(name), clip: { triangles: off.triangleCount, foldedOff: fOff.length, foldedOn: fOn.length } };
}

// ---------------------------------------------------------------- run
const report = {
  issue: "https://github.com/pmndrs/vdb/issues/48",
  date: new Date().toISOString(),
  machine: { cpu: os.cpus()[0]?.model, cores: os.cpus().length, node: process.version, platform: `${os.platform()} ${os.release()}`, loadAvgStart: os.loadavg().map(r4) },
  note: "Timing: paired ABBA rounds (off, on, on, off); ratio = on / off per round, of wall time and of process CPU time (user + system). Absolute ms are provisional (D25: not a quiet machine, see loadAvg); only the ratio is meaningful, and its spread (q1, q3, min, max over the rounds) says how far to trust it.",
  extraGridReadsPerVertex: 0,
  cases: {},
  figures: {},
};

const cases = [
  ["sphere", SPHERE, {}, sphereSdf],
  ["torus", TORUS, {}, torusSdf],
  ...(TEAPOT ? [["teapot clip", TEAPOT, { bbox: TEAPOT_CLIP }, null]] : []),
];
const meshes = {};
for (const [name, image, extra, sdf] of cases) {
  const off = vdbLevelSetMesh(image, { ...extra, space: "index", normals: true });
  const on = vdbLevelSetMesh(image, { ...extra, space: "index", normals: true, project: true });
  meshes[name] = { off, on };
  const row = { vertices: off.vertexCount, triangles: off.triangleCount, newton: newtonCounts(image, off, on), folded: { off: folds(off).length, on: folds(on).length } };
  if (sdf) {
    const a = trueError(off, sdf);
    const b = trueError(on, sdf);
    row.trueErrorVoxel = { off: { rms: r4(a.rms), max: r4(a.max) }, on: { rms: r4(b.rms), max: r4(b.max) }, rmsChange: r4(b.rms / a.rms - 1), maxChange: r4(b.max / a.max - 1) };
  }
  if (!flag("no-timing")) {
    row.timing = {
      "project, normals on": abba(() => vdbLevelSetMesh(image, { ...extra, normals: true }), () => vdbLevelSetMesh(image, { ...extra, normals: true, project: true }), ROUNDS),
      "project, normals off": abba(() => vdbLevelSetMesh(image, { ...extra }), () => vdbLevelSetMesh(image, { ...extra, project: true }), ROUNDS),
      "relax 3 + project, normals on": abba(() => vdbLevelSetMesh(image, { ...extra, normals: true }), () => vdbLevelSetMesh(image, { ...extra, normals: true, relax: 3, project: true }), ROUNDS),
    };
  }
  report.cases[name] = row;
  console.log(name, JSON.stringify(row));
}

let whole = null;
if (TEAPOT && !flag("no-whole")) {
  const run = (options) => {
    let vertices = 0;
    let triangles = 0;
    let folded = 0;
    for (const chunk of vdbLevelSetMeshChunks(TEAPOT, { chunkSize: 128, normals: true, ...options })) {
      vertices += chunk.vertexCount;
      triangles += chunk.triangleCount;
      if (options.count) folded += folds(chunk).length;
    }
    return { vertices, triangles, folded };
  };
  const off = run({ space: "index", count: true });
  const on = run({ space: "index", count: true, project: true });
  whole = { off: off.folded, on: on.folded, triangles: off.triangles };
  const row = { chunkSize: 128, chunkVerticesSum: off.vertices, triangles: off.triangles, folded: { off: off.folded, on: on.folded } };
  if (!flag("no-timing")) row.timing = { "project, normals on": abba(() => run({}), () => run({ project: true }), ROUNDS) };
  report.cases["whole teapot (chunks of 128)"] = row;
  console.log("whole teapot", JSON.stringify(row));
}

report.figures.sphere = errorFigure("48-project-sphere-error.png", "SPHERE (43 VOXELS ACROSS): DISTANCE TO THE TRUE SURFACE", meshes.sphere.off, meshes.sphere.on, sphereSdf, lookFrom([0.35, 0.6, 0.7], C, 11.5));
report.figures.torus = errorFigure("48-project-torus-error.png", "TORUS (43 VOXELS ACROSS, TUBE 11): DISTANCE TO THE TRUE SURFACE", meshes.torus.off, meshes.torus.on, torusSdf, lookFrom([0, 0.75, 0.66], [0, 0, 0], 11.5));
report.figures.sphereSilhouette = silhouetteFigure("48-project-sphere-silhouette-zoom.png", "SPHERE SILHOUETTE, ZOOMED (FLAT SHADING)", meshes.sphere.off, meshes.sphere.on, sphereSdf, [0, 0, 1], [0, 1, 0], 40);
report.figures.torusSilhouette = silhouetteFigure("48-project-torus-silhouette-zoom.png", "TORUS SILHOUETTE FROM ABOVE, ZOOMED (FLAT SHADING)", meshes.torus.off, meshes.torus.on, torusSdf, [0, 1, 0], [0, 0, -1], 40);
if (TEAPOT) report.figures.folds = foldFigure("48-project-teapot-folds.png", meshes["teapot clip"].off, meshes["teapot clip"].on, whole);

report.machine.loadAvgEnd = os.loadavg().map(r4);
const jsonPath = path.join(OUT, "48-project.json");
writeFileSync(jsonPath, `${JSON.stringify(report, null, 2)}\n`);
console.log("wrote", jsonPath);
