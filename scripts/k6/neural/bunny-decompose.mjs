// K6.Nb2-b (issue #14), K6.Nb2-b-a (issue #49: any sun-only report scene of oracle-assets.mjs: his bunny, WDAS, smoke):
// RESEARCH ONLY. Splits the 'neural' frame bias of his absorbing bunny (fixtures/k3/bunny_cloud.wvdb,
// EVALUATION ONLY: nothing derived from it is trained on, shipped or committed beyond numbers in docs, D35 (2)) into the
// network's per-voxel fluence error and what the frame does with the fluence. Our code (MIT).
//
//   pnpm build && node scripts/k6/neural/bunny-decompose.mjs <command> [options]
//     dump     render the scene once through the core ('frame' lighting, 'neural', installed Chrome headless: Metal; hold the
//              GPU lock) with k6-scene `?dumpFeatures=1` and save the kernel's last cascade, feature mips, every cascade's
//              box and the sun slot's (direct, total) of the transmittance stack:
//              artifacts/k6-neural/decompose/<label>-dump.json
//              (--scene=bunny-absorbing --label=<name> --query=<extra k6-scene query, e.g. shadowResMax=256>
//               --port=5420, or --base=<a running Vite>)
//     targets  the voxels the frame reads: every stack voxel a trilinear lookup of the gather touches at the collision points
//              of dipole-oracle.mjs `--positions` (the same records), each traced in the FULL medium (dipole-oracle's
//              tracer): the scattered fluence averaged over the voxel's cell (start points ∝ σ, as scene-finetune.mjs
//              `targets`), at the voxel centre, with the training phase (HG 0.8) over the cell, and the direct
//              transmittance at the centre. Writes <label>-targets.json
//              (--label=<dump label> --oracle=<dir> --seed=1 --opaths=512 --paths=512 --workers=8;
//               K6.Nb2-b-a: --fast skips the centre-point targets, --tseed=<n> the targets' random stream, --tag=<suffix> a
//               second targets file of the same dump, e.g. another path count)
//     gridtargets  the trainer's own target at the same voxels (trace.mjs, ratio NEE): the scattered fluence in the dumped
//              last-cascade medium (the 64³ grid the network sees), with the scene phase and HG 0.8; adds them to
//              <label>-targets.json (--label --paths=256 --workers=8)
//     table    the decomposition (frame bias in the oracle's sense, Σ (ss + MS) / Σ (ss + αE) − 1 over the collisions)
//              and the per-voxel statistics of <label>-targets.json [--frame=<the report's 'neural' bias, %>]
//              K7.4d (issue #16): --net=<train.mjs --json network> runs that network on the dumped inputs (the CPU twin,
//              last cascade) in place of the kernel's read-back stack: a candidate's network term and, from the shipped
//              network's CPU column, the frame it would render, with no new dump or targets (--brief: one line;
//              --classes: the candidate per direct-depth class; --cubic: with the inputs of a cubic feature chain,
//              emulated by regridding the dumped medium; K7.4d-a --chain: with the core's cubic chain itself built on
//              the CPU from the dumped grid (`mlpFeatures: 'cubic'`: features.mjs buildCubicMips). A dump made with
//              `--query=mlpFeatures=cubic` holds that chain already (its `reduce`), and the table reads it as is.)
//
// The oracle's frame bias columns (all against the exact Σ (ss + α E) of dipole-oracle.mjs):
//   exit      ss exact + α F(x) / 4π                 the isotropic exit with a perfect fluence at x (dipole-oracle 'iso')
//   grid F    ss exact + α lerp(F_cell) / 4π          + the fluence held per stack voxel and interpolated (the frame's
//                                                    trilinear lookup, cascade pick and blend of vdbFrameSampleShadows)
//   network   ss exact + α lerp(total − direct) / 4π  + the kernel's own scattered light (the read-back stack)
//   direct    α p lerp(direct) + α lerp(S) / 4π       + the stack's direct (the march) in place of the exact single scattering
// The report's frame bias minus the last column is the residual (the froxel gather: its lit point, the view integration, f16).
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { buildCubicMips, buildMips, createNetwork, createRandom, getFeatures, marchShadow, neuralHidden, neuralInputs, readNetworkModule, runNetwork } from './features.mjs';
import { canonicalPhase, inputSpec } from './inputs.mjs';
import { loadAsset, sceneDef } from './oracle-assets.mjs';
import { createTraceScene, estimateScatteredFluence } from './trace.mjs';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
const OUT = path.join(ROOT, 'artifacts', 'k6-neural', 'decompose');
const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=').slice(1).join('=') ?? fallback;
const command = positional[0] ?? 'table';
const CELL = 8;
const MAX_BOUNCES = 4096;
const SUN = [100, 200, 100];
const TRAINING = { g1: 0.8, g2: 0.8, w: 0 }; // the shipped network's training phase (K6.N)
const REC = 17; // dipole-oracle.mjs record: pixel, D, F, Jx, Jy, Jz, E, rx, ry, rz, paths, F2, E2, Eu, m2, m3, m4
const norm = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};
const hg = (c, g) => (1 - g * g) / (4 * Math.PI * Math.pow(Math.max(1 + g * g - 2 * g * c, 1e-6), 1.5));
const phaseOf = (c, ph) => (ph.w > 0 ? (1 - ph.w) * hg(c, ph.g1) + ph.w * hg(c, ph.g2) : hg(c, ph.g1));
const meanCosine = (ph) => (1 - ph.w) * ph.g1 + ph.w * ph.g2;
const pairs = (b64) => {
  const bytes = Buffer.from(b64, 'base64');
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
};

// --- the medium and its tracer (dipole-oracle.mjs's, with a box entry for points outside the box) ---------------------

function buildMajorants({ dims, density }) {
  const cd = dims.map((d) => Math.ceil(d / CELL));
  const maj = new Float32Array(new SharedArrayBuffer(cd[0] * cd[1] * cd[2] * 4));
  const [nx, ny, nz] = dims;
  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        const v = density[x + nx * (y + ny * z)];
        if (!(v > 0)) continue;
        for (let dz = -1; dz <= 1; dz++)
          for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const c = [x + dx, y + dy, z + dz].map((q) => Math.floor(q / CELL));
              if (c.some((q, a) => q < 0 || q >= cd[a])) continue;
              const i = c[0] + cd[0] * (c[1] + cd[1] * c[2]);
              if (maj[i] < v) maj[i] = v;
            }
      }
  return { cd, maj };
}

function makeTracer({ dims, density, cd, maj, vs, sigma }) {
  const [nx, ny, nz] = dims;
  const inBox = (p) => p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] <= nx && p[1] <= ny && p[2] <= nz;
  const cl = (i, n) => (i < 0 ? 0 : i >= n ? n - 1 : i);
  const at = (x, y, z) => density[cl(x, nx) + nx * (cl(y, ny) + ny * cl(z, nz))];
  const sample = (p) => {
    const fx = p[0] - 0.5;
    const fy = p[1] - 0.5;
    const fz = p[2] - 0.5;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const z0 = Math.floor(fz);
    const tx = fx - x0;
    const ty = fy - y0;
    const tz = fz - z0;
    const c00 = at(x0, y0, z0) * (1 - tx) + at(x0 + 1, y0, z0) * tx;
    const c10 = at(x0, y0 + 1, z0) * (1 - tx) + at(x0 + 1, y0 + 1, z0) * tx;
    const c01 = at(x0, y0, z0 + 1) * (1 - tx) + at(x0 + 1, y0, z0 + 1) * tx;
    const c11 = at(x0, y0 + 1, z0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1, z0 + 1) * tx;
    const c0 = c00 * (1 - ty) + c10 * ty;
    const c1 = c01 * (1 - ty) + c11 * ty;
    return c0 * (1 - tz) + c1 * tz;
  };
  const toTexel = (w) => {
    const t = [w[0] / vs[0], w[1] / vs[1], w[2] / vs[2]];
    const l = Math.hypot(t[0], t[1], t[2]);
    return { d: [t[0] / l, t[1] / l, t[2] / l], k: sigma / l };
  };
  const cellOf = (p) => [0, 1, 2].map((a) => Math.min(Math.max(Math.floor(p[a] / CELL), 0), cd[a] - 1));
  const exitT = (p, d, c) => {
    let t = Infinity;
    for (let a = 0; a < 3; a++) {
      if (d[a] > 0) t = Math.min(t, ((c[a] + 1) * CELL - p[a]) / d[a]);
      else if (d[a] < 0) t = Math.min(t, (c[a] * CELL - p[a]) / d[a]);
    }
    return t;
  };
  // a point outside the box moves to the box entry along d (texel space); false when the ray misses the box
  const enter = (p, d) => {
    if (inBox(p)) return true;
    let t0 = 0;
    let t1 = Infinity;
    for (let a = 0; a < 3; a++) {
      const hi = dims[a];
      if (Math.abs(d[a]) < 1e-12) {
        if (p[a] < 0 || p[a] > hi) return false;
        continue;
      }
      const ta = (0 - p[a]) / d[a];
      const tb = (hi - p[a]) / d[a];
      t0 = Math.max(t0, Math.min(ta, tb));
      t1 = Math.min(t1, Math.max(ta, tb));
    }
    if (!(t1 > t0)) return false;
    for (let a = 0; a < 3; a++) p[a] += d[a] * (t0 + 1e-6 * (t1 - t0));
    return inBox(p);
  };
  const collide = (p, w, random) => {
    const { d, k } = toTexel(w);
    if (!enter(p, d)) return false;
    for (let guard = 0; guard < 1e7; guard++) {
      if (!inBox(p)) return false;
      const c = cellOf(p);
      const m = maj[c[0] + cd[0] * (c[1] + cd[1] * c[2])] * k;
      const exit = exitT(p, d, c) + 1e-6;
      if (!(m > 0)) {
        for (let a = 0; a < 3; a++) p[a] += d[a] * exit;
        continue;
      }
      const s = -Math.log(1 - random()) / m;
      if (s >= exit) {
        for (let a = 0; a < 3; a++) p[a] += d[a] * exit;
        continue;
      }
      for (let a = 0; a < 3; a++) p[a] += d[a] * s;
      if (!inBox(p)) return false;
      if (random() * m < sample(p) * k) return true;
    }
    return false;
  };
  const transmittance = (from, w, random) => {
    const { d, k } = toTexel(w);
    const p = [from[0], from[1], from[2]];
    if (!enter(p, d)) return 1;
    let T = 1;
    for (let guard = 0; guard < 1e7; guard++) {
      if (!inBox(p)) return T;
      const c = cellOf(p);
      const m = maj[c[0] + cd[0] * (c[1] + cd[1] * c[2])] * k;
      const exit = exitT(p, d, c) + 1e-6;
      const s = m > 0 ? -Math.log(1 - random()) / m : Infinity;
      if (s >= exit) {
        for (let a = 0; a < 3; a++) p[a] += d[a] * exit;
        continue;
      }
      for (let a = 0; a < 3; a++) p[a] += d[a] * s;
      if (!inBox(p)) return T;
      T *= 1 - (sample(p) * k) / m;
      if (T < 0.05) {
        if (random() >= 0.5) return 0;
        T *= 2;
      }
    }
    return T;
  };
  return { collide, transmittance, sample, inBox };
}

function samplePhaseAround(dir, ph, random, out) {
  const g = ph.w > 0 && random() < ph.w ? ph.g2 : ph.g1;
  const u = random();
  let c;
  if (Math.abs(g) < 1e-3) c = 1 - 2 * u;
  else {
    const s = (1 - g * g) / (1 - g + 2 * g * u);
    c = (1 + g * g - s * s) / (2 * g);
  }
  const st = Math.sqrt(Math.max(0, 1 - c * c));
  const phi = 2 * Math.PI * random();
  const [x, y, z] = dir;
  const sign = z >= 0 ? 1 : -1;
  const a = -1 / (sign + z);
  const b = x * y * a;
  const t = [1 + sign * x * x * a, sign * b, -sign * x];
  const bt = [b, sign + y * y * a, -y];
  for (let k = 0; k < 3; k++) out[k] = t[k] * Math.cos(phi) * st + bt[k] * Math.sin(phi) * st + dir[k] * c;
  const l = Math.hypot(out[0], out[1], out[2]);
  out[0] /= l;
  out[1] /= l;
  out[2] /= l;
  return out;
}

// --- worker: per voxel targets ------------------------------------------------------------------------------------------

if (!isMainThread && workerData.kind === 'grid') {
  // the trainer's target in the grid medium (voxel space of the dumped last cascade)
  const { grid, data, albedo, phase, jobs, paths, seed } = workerData;
  const trace = createTraceScene(grid, data, norm(SUN), albedo);
  const out = [];
  for (const job of jobs) {
    const random = createRandom(seed * 7919 + job.id * 104729 + 5);
    const p = job.ijk.map((x) => x + 0.5);
    const a = estimateScatteredFluence(trace, p, paths, random, phase, { nee: 'ratio' });
    const b = estimateScatteredFluence(trace, p, paths, random, TRAINING, { nee: 'ratio' });
    out.push({ id: job.id, gridMedium: a.mean, gridMediumTraining: b.mean });
  }
  parentPort.postMessage(out);
} else if (!isMainThread) {
  const { medium, majorants, jobs, paths, seed, sigma, scene, fast } = workerData;
  const vs = [0, 1, 2].map((a) => (medium.hi[a] - medium.lo[a]) / medium.dims[a]);
  const tr = makeTracer({ dims: medium.dims, density: medium.density, cd: majorants.cd, maj: majorants.maj, vs, sigma });
  const toLight = norm(SUN);
  const d = [0, 0, 0];
  const n = [0, 0, 0];
  // the scattered radiance (≥ 1 scattering) arriving at x from direction `dir` (dipole-oracle.mjs `radiance`)
  const radiance = (x, dir, ph, random) => {
    const p = [x[0], x[1], x[2]];
    d[0] = dir[0];
    d[1] = dir[1];
    d[2] = dir[2];
    let weight = 1;
    let L = 0;
    for (let bounce = 0; bounce < MAX_BOUNCES; bounce++) {
      if (!tr.collide(p, d, random)) break;
      weight *= scene.albedo;
      L += weight * phaseOf(toLight[0] * d[0] + toLight[1] * d[1] + toLight[2] * d[2], ph) * tr.transmittance(p, toLight, random);
      if (weight < 0.1) {
        if (random() > 0.5) break;
        weight *= 2;
      }
      samplePhaseAround(d, ph, random, n);
      d[0] = n[0];
      d[1] = n[1];
      d[2] = n[2];
    }
    return L;
  };
  const dir = [0, 0, 0];
  const fluence = (start, ph, count, random) => {
    let sum = 0;
    let sum2 = 0;
    for (let i = 0; i < count; i++) {
      const p = start(random);
      const z = 1 - 2 * random();
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const phi = 2 * Math.PI * random();
      dir[0] = r * Math.cos(phi);
      dir[1] = r * Math.sin(phi);
      dir[2] = z;
      const f = 4 * Math.PI * radiance(p, dir, ph, random);
      sum += f;
      sum2 += f * f;
    }
    const mean = sum / count;
    return { mean, se: Math.sqrt(Math.max(sum2 / count - mean * mean, 0) / count) };
  };
  const out = [];
  for (const job of jobs) {
    const random = createRandom(seed * 7919 + job.id * 104729 + 3);
    const centre = job.centre;
    const point = () => [centre[0], centre[1], centre[2]];
    // start points in the voxel's cell ∩ the box, ∝ σ (rejection against the cell's largest density); the centre when empty
    const cell = (rnd) => {
      for (let guard = 0; guard < 10000; guard++) {
        const p = [0, 1, 2].map((a) => job.cellLo[a] + rnd() * (job.cellHi[a] - job.cellLo[a]));
        if (rnd() * job.cellMax < tr.sample(p)) return p;
      }
      return point();
    };
    // --fast (K6.Nb2-b-a): no centre-point target (a side column of the table) where the cell has density
    const pt = fast && job.cellMax > 0 ? null : fluence(point, scene.phase, paths, random);
    const cl = job.cellMax > 0 ? fluence(cell, scene.phase, paths, random) : pt;
    const train = job.cellMax > 0 ? fluence(cell, TRAINING, paths, random) : fluence(point, TRAINING, paths, random);
    let D = 0;
    for (let i = 0; i < 32; i++) D += tr.transmittance(centre, toLight, random) / 32;
    out.push({ id: job.id, cell: cl.mean, cellSe: cl.se, point: (pt ?? cl).mean, pointSe: (pt ?? cl).se, training: train.mean, trainingSe: train.se, direct: D });
  }
  parentPort.postMessage(out);
}

// --- the stack lookups of the gather ------------------------------------------------------------------------------------

/** The dump's cascades: boxes and the sun slot's (direct, total) per voxel. */
function readDump(label) {
  const dump = JSON.parse(readFileSync(path.join(OUT, `${label}-dump.json`), 'utf8'));
  if (!dump.cascades) throw new Error(`${label}: the dump has no cascades (k6-scene ?dumpFeatures=1 of K6.Nb2-b)`);
  const r = dump.resolution;
  const cascades = dump.cascades.map((c) => {
    const dp = pairs(c.direct);
    const tp = pairs(c.total);
    const direct = new Float32Array(r * r * r);
    const total = new Float32Array(r * r * r);
    for (let i = 0; i < direct.length; i++) {
      direct[i] = dp[2 * i];
      total[i] = tp[2 * i];
    }
    return { min: c.min, size: c.size, voxel: c.voxel, direct, total };
  });
  return { dump, r, cascades };
}

const smoothstep = (a, b, x) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** The voxels and weights of vdbFrameSampleShadows at world p: the finest cascade with p half a voxel inside, its
 * trilinear lookup (edges clamped as vdbFrameSampleTiles), blended into the next cascade within 10 % of its side. */
function stencil(cascades, r, p) {
  const uvwOf = (c) => [0, 1, 2].map((a) => (p[a] - cascades[c].min[a]) / cascades[c].size[a]);
  const inside = (uvw) => Math.min(...uvw) >= 0.5 / r && Math.max(...uvw) <= 1 - 0.5 / r;
  const find = (first) => {
    for (let c = first; c < cascades.length; c++) if (inside(uvwOf(c))) return c;
    return -1;
  };
  const lookup = (c, uvw, scale, out) => {
    const f = uvw.map((u) => Math.min(Math.max(u * r, 0.5), r - 0.5) - 0.5);
    const i0 = f.map((x) => Math.min(Math.floor(x), r - 1));
    const b = f.map((x, a) => x - i0[a]);
    for (let k = 0; k < 8; k++) {
      const v = [0, 1, 2].map((a) => Math.min(i0[a] + ((k >> a) & 1), r - 1));
      const w = [0, 1, 2].reduce((s, a) => s * ((k >> a) & 1 ? b[a] : 1 - b[a]), scale);
      if (w > 0) out.push({ c, index: v[0] + r * (v[1] + r * v[2]), w });
    }
  };
  const c = find(0);
  if (c < 0) return null;
  const uvw = uvwOf(c);
  const side = Math.min(...uvw, ...uvw.map((u) => 1 - u));
  const blend = 1 - smoothstep(0, 0.1, side);
  const next = blend > 0 ? find(c + 1) : -1;
  const out = [];
  lookup(c, uvw, next >= 0 ? 1 - blend : 1, out);
  if (next >= 0) lookup(next, uvwOf(next), blend, out);
  return out;
}

const readOracle = (dir, scene, seed, opaths) => {
  const buf = readFileSync(path.join(dir, `${scene}-s${seed}-p${opaths}.bin`));
  const rec = new Float64Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  const pbuf = readFileSync(path.join(dir, `${scene}-s${seed}-p${opaths}.pos.bin`));
  const pos = new Float64Array(pbuf.buffer.slice(pbuf.byteOffset, pbuf.byteOffset + pbuf.length));
  if (pos.length / 3 !== rec.length / REC) throw new Error('records and positions differ in count');
  return { rec, pos, n: rec.length / REC };
};

// --- targets ------------------------------------------------------------------------------------------------------------

async function targets() {
  const label = option('label', 'bunny-absorbing-64');
  const oracleDir = option('oracle', path.join(ROOT, 'artifacts', 'k6-dipole-oracle'));
  const seed = Number(option('seed', 1));
  const opaths = Number(option('opaths', 512));
  const paths = Number(option('paths', 512));
  const tseed = Number(option('tseed', seed)); // the targets' own random stream (a second path count: another seed)
  const workers = Number(option('workers', 8));
  const { dump, r, cascades } = readDump(label);
  const sceneName = dump.scene;
  const scene = sceneDef(sceneName);
  const started = Date.now();
  const medium = await loadAsset(scene.asset);
  const majorants = buildMajorants(medium);
  const side = Math.max(...[0, 1, 2].map((a) => medium.hi[a] - medium.lo[a]));
  const sigma = scene.extinction / medium.mean / side;
  const vs = [0, 1, 2].map((a) => (medium.hi[a] - medium.lo[a]) / medium.dims[a]);
  const { pos, n } = readOracle(oracleDir, sceneName, seed, opaths);
  // the voxels read
  const voxels = new Map();
  let outside = 0;
  for (let i = 0; i < n; i++) {
    const s = stencil(cascades, r, [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]]);
    if (!s) {
      outside++;
      continue;
    }
    for (const { c, index, w } of s) {
      const key = `${c}:${index}`;
      const v = voxels.get(key) ?? { id: voxels.size, c, index, weight: 0 };
      v.weight += w;
      voxels.set(key, v);
    }
  }
  const list = [...voxels.values()];
  const perCascade = cascades.map((_, c) => list.filter((v) => v.c === c).length);
  console.log(`${label}: ${sceneName}, grid ${r}, ${cascades.length} cascade(s) (voxels ${cascades.map((c) => c.voxel.map((x) => x.toFixed(4)).join('×')).join(' | ')}); ${n} collisions (${outside} outside every cascade), ${list.length} voxels read (${perCascade.join(' + ')})`);
  const toTex = (w) => [0, 1, 2].map((a) => (w[a] - medium.lo[a]) / vs[a]);
  const jobs = list.map((v) => {
    const g = cascades[v.c];
    const ijk = [v.index % r, Math.floor(v.index / r) % r, Math.floor(v.index / (r * r))];
    const lo = toTex(ijk.map((x, a) => g.min[a] + x * g.voxel[a])).map((x, a) => Math.min(Math.max(x, 0), medium.dims[a]));
    const hi = toTex(ijk.map((x, a) => g.min[a] + (x + 1) * g.voxel[a])).map((x, a) => Math.min(Math.max(x, 0), medium.dims[a]));
    let cellMax = 0;
    if (hi.every((h, a) => h > lo[a]))
      for (let z = Math.floor(lo[2]); z < Math.min(Math.ceil(hi[2]), medium.dims[2]); z++)
        for (let y = Math.floor(lo[1]); y < Math.min(Math.ceil(hi[1]), medium.dims[1]); y++)
          for (let x = Math.floor(lo[0]); x < Math.min(Math.ceil(hi[0]), medium.dims[0]); x++) cellMax = Math.max(cellMax, medium.density[x + medium.dims[0] * (y + medium.dims[1] * z)]);
    v.ijk = ijk;
    v.cellMax = cellMax;
    return { id: v.id, centre: toTex(ijk.map((x, a) => g.min[a] + (x + 0.5) * g.voxel[a])), cellLo: lo, cellHi: hi, cellMax: cellMax * 1.0001 };
  });
  const results = new Map();
  await Promise.all(
    Array.from({ length: workers }, (_, w) =>
      new Promise((resolve, reject) => {
        const mine = jobs.filter((j) => j.id % workers === w);
        const worker = new Worker(fileURLToPath(import.meta.url), { workerData: { medium, majorants, jobs: mine, paths, seed: tseed, sigma, scene, fast: process.argv.includes('--fast') } });
        worker.once('message', (m) => {
          for (const x of m) results.set(x.id, x);
          worker.terminate().then(resolve);
        });
        worker.once('error', reject);
      }),
    ),
  );
  // the CPU network on the kernel's own inputs (the last cascade: its features are the dumped grid and mips)
  const net = readNetworkModule(readFileSync(path.join(ROOT, 'packages/vdb/src/tools/frame/neural-weights.ts'), 'utf8'));
  const last = cascades.length - 1;
  const grid = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit: Math.max(...dump.voxel) };
  const { march: levels, feature } = dumpLevels(dump, r);
  const reach = dump.reach && dump.reach.shift !== 0 ? dump.reach : null;
  const ms = 1 - meanCosine(scene.phase);
  const features = new Float32Array(neuralInputs);
  const depths = [0, 0, 0];
  const cache = { h1: new Float32Array(neuralHidden), h2: new Float32Array(neuralHidden) };
  const toLight = norm(SUN);
  for (const v of list) {
    Object.assign(v, results.get(v.id));
    const g = cascades[v.c];
    v.gpuDirect = g.direct[v.index];
    v.gpuTotal = g.total[v.index];
    if (v.c === last) {
      const world = v.ijk.map((x, a) => g.min[a] + (x + 0.5) * g.voxel[a]);
      marchShadow(grid, levels, world, toLight, ms, depths);
      getFeatures(grid, feature, world, toLight, depths, features, reach);
      v.cpuDirect = Math.exp(-depths[0]);
      v.cpuNetwork = Math.exp(Math.min(runNetwork(net, features, cache), 4));
    }
  }
  const file = path.join(OUT, `${label}${option('tag', '')}-targets.json`);
  writeFileSync(file, JSON.stringify({ label, scene: sceneName, oracle: { dir: oracleDir, seed, paths: opaths }, paths, resolution: r, cascades: cascades.map((c) => ({ min: c.min, size: c.size, voxel: c.voxel })), shadowGridResolution: dump.shadowGridResolution, reach: dump.reach, adapter: dump.adapter, voxels: list }));
  console.log(`-> ${file} (${((Date.now() - started) / 1000).toFixed(0)} s)`);
}

async function gridTargets() {
  const label = option('label', 'bunny-absorbing-64');
  const paths = Number(option('paths', 256));
  const workers = Number(option('workers', 8));
  const file = path.join(OUT, `${label}-targets.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  const { dump, r, cascades } = readDump(label);
  const scene = sceneDef(data.scene);
  const last = cascades.length - 1;
  const grid = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit: Math.max(...dump.voxel) };
  const gridData = pairs(dump.grid);
  const jobs = data.voxels.filter((v) => v.c === last).map((v) => ({ id: v.id, ijk: v.ijk }));
  const started = Date.now();
  const results = new Map();
  await Promise.all(
    Array.from({ length: workers }, (_, w) =>
      new Promise((resolve, reject) => {
        const mine = jobs.filter((j) => j.id % workers === w);
        const worker = new Worker(fileURLToPath(import.meta.url), { workerData: { kind: 'grid', grid, data: gridData, albedo: scene.albedo, phase: scene.phase, jobs: mine, paths, seed: 11 } });
        worker.once('message', (m) => {
          for (const x of m) results.set(x.id, x);
          worker.terminate().then(resolve);
        });
        worker.once('error', reject);
      }),
    ),
  );
  for (const v of data.voxels) if (results.has(v.id)) Object.assign(v, results.get(v.id));
  // the direct transmittance in the grid medium by trace.mjs's quadrature (quarter-voxel steps to the grid box exit)
  const depths = createTraceScene(grid, gridData, norm(SUN), scene.albedo).lightDepths;
  for (const v of data.voxels) if (v.c === last) v.gridDirect = Math.exp(-depths[v.index]);
  data.gridPaths = paths;
  writeFileSync(file, JSON.stringify(data));
  console.log(`${label}: ${jobs.length} voxels traced in the grid medium (${paths} paths, ${((Date.now() - started) / 1000).toFixed(0)} s) -> ${file}`);
}

// --- the table ----------------------------------------------------------------------------------------------------------

function table() {
  const label = option('label', 'bunny-absorbing-64');
  const frame = option('frame', null);
  const data = JSON.parse(readFileSync(path.join(OUT, `${label}${option('tag', '')}-targets.json`), 'utf8'));
  const { cascades: dumpCascades, r } = readDump(label);
  const scene = sceneDef(data.scene);
  const a = scene.albedo;
  const ph = scene.phase;
  const l = norm(SUN);
  const { rec, pos, n } = readOracle(data.oracle.dir, data.scene, data.oracle.seed, data.oracle.paths);
  const byKey = new Map(data.voxels.map((v) => [`${v.c}:${v.index}`, v]));
  const hasGrid = data.voxels.every((v) => v.gridMedium !== undefined);
  const netPath = option('net', null);
  if (netPath) candidateNetwork(netPath, label, data, scene);
  const k4 = a / (4 * Math.PI);
  // per collision: the exact and every column's in-scattered radiance (each × the same pixel weight 1)
  const cols = ['exact', 'ss', 'exit', 'gridF', 'gridFpoint', 'gridFtraining', 'network', 'networkCpu', 'direct', 'directExact', 'ssGrid', 'ssGridExact'];
  const rows = [];
  let missing = 0;
  for (let i = 0; i < n; i++) {
    const [, D, F, , , , E, rx, ry, rz] = rec.subarray(i * REC, i * REC + REC);
    const p = [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
    const s = stencil(dumpCascades, r, p);
    const cosLight = l[0] * rx + l[1] * ry + l[2] * rz;
    const ss = a * phaseOf(cosLight, ph) * D;
    const lerp = (pick) => (s ? s.reduce((sum, { c, index, w }) => sum + w * pick(byKey.get(`${c}:${index}`)), 0) : NaN);
    if (!s) missing++;
    const S = s ? lerp((v) => v.gpuTotal - v.gpuDirect) : 0;
    const Dg = s ? lerp((v) => v.gpuDirect) : 1;
    const De = s ? lerp((v) => v.direct) : D;
    const Scpu = s && s.every(({ c, index }) => byKey.get(`${c}:${index}`).cpuNetwork !== undefined) ? lerp((v) => v.cpuNetwork) : S;
    const Scand = netPath && s ? lerp((v) => v.candidate ?? v.gpuTotal - v.gpuDirect) : S;
    rows.push({
      exact: ss + a * E,
      ss,
      exit: ss + k4 * F,
      gridF: ss + k4 * (s ? lerp((v) => v.cell) : F),
      gridFpoint: ss + k4 * (s ? lerp((v) => v.point) : F),
      gridFtraining: ss + k4 * (s ? lerp((v) => v.training) : F),
      gridMedium: ss + k4 * (s && hasGrid ? lerp((v) => v.gridMedium) : NaN),
      gridMediumTraining: ss + k4 * (s && hasGrid ? lerp((v) => v.gridMediumTraining) : NaN),
      network: ss + k4 * S,
      networkCpu: ss + k4 * Scpu,
      candidate: ss + k4 * Scand,
      direct: a * phaseOf(cosLight, ph) * Dg + k4 * S,
      directExact: a * phaseOf(cosLight, ph) * De + k4 * S,
      ssGrid: a * phaseOf(cosLight, ph) * Dg,
      ssGridExact: a * phaseOf(cosLight, ph) * De,
      ssGridMedium: a * phaseOf(cosLight, ph) * (s && hasGrid ? lerp((v) => v.gridDirect) : NaN),
    });
  }
  const sum = (set, k) => set.reduce((x, row) => x + row[k], 0);
  const bias = (set, k) => sum(set, k) / sum(set, 'exact') - 1;
  const groups = 8;
  const spread = (k) => {
    const v = Array.from({ length: groups }, (_, g) => bias(rows.filter((_, i) => i % groups === g), k));
    const m = v.reduce((x, y) => x + y, 0) / groups;
    return Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / (groups - 1) / groups);
  };
  const pct = (v) => `${v >= 0 ? '+' : ''}${(100 * v).toFixed(1)}`;
  if (netPath) {
    // the candidate against the shipped network's CPU column (the same inputs, the same twin): the frame moves by the
    // difference, since every later column (direct, residual) adds the same terms
    const move = bias(rows, 'candidate') - bias(rows, 'networkCpu');
    const term = bias(rows, 'candidate') - bias(rows, 'gridF');
    const shipped = bias(rows, 'networkCpu') - bias(rows, 'gridF');
    const f = frame !== null ? Number(frame) / 100 : NaN;
    console.log(`${label} ${path.basename(netPath)}${process.argv.includes('--cubic') ? ' (cubic inputs)' : ''}: network term ${pct(term)} (shipped, CPU twin ${pct(shipped)}; kernel ${pct(bias(rows, 'network') - bias(rows, 'gridF'))}), frame ${frame !== null ? `${pct(f)} -> ${pct(f + move)}` : `moves ${pct(move)}`}, perfect fluence ${frame !== null ? pct(f - (bias(rows, 'network') - bias(rows, 'gridF'))) : 'n/a'}`);
    if (process.argv.includes('--classes') && hasGrid) {
      // the candidate per voxel class (read-weighted): against the full-medium cell target and against the trainer's own
      // target in the grid medium with the SCENE phase (the fit of a network trained for that phase)
      const tauOf = (v) => -Math.log(Math.max(v.direct, 1e-9));
      const sets = [['all', () => true], ['tau < 1', (v) => tauOf(v) < 1], ['1 <= tau < 3', (v) => tauOf(v) >= 1 && tauOf(v) < 3], ['3 <= tau < 6', (v) => tauOf(v) >= 3 && tauOf(v) < 6], ['tau >= 6', (v) => tauOf(v) >= 6], ['empty cell', (v) => !(v.cellMax > 0)]];
      const all = data.voxels.filter((v) => v.candidate !== undefined);
      const total = all.reduce((x, v) => x + v.weight, 0);
      console.log('| class | voxels | read share % | candidate vs full medium % | vs grid-medium target (scene phase: the fit) % | shipped vs grid-medium target % |');
      console.log('|---|---|---|---|---|---|');
      for (const [name, f] of sets) {
        const set = all.filter(f);
        if (!set.length) continue;
        const w = (k) => set.reduce((x, v) => x + v.weight * (typeof k === 'function' ? k(v) : v[k]), 0);
        console.log(`| ${name} | ${set.length} | ${(100 * w(() => 1) / total).toFixed(1)} | ${pct(w('candidate') / w('cell') - 1)} | ${pct(w('candidate') / w('gridMedium') - 1)} | ${pct(w((v) => v.gpuTotal - v.gpuDirect) / w('gridMedium') - 1)} |`);
      }
    }
    if (process.argv.includes('--brief')) return;
  }
  console.log(`## ${label} (${data.scene}; grid ${r}, ${data.cascades.length} cascade(s), voxel ${data.cascades.map((c) => c.voxel.map((x) => x.toFixed(4)).join(' × ')).join(' | ')}; ${n} collisions${missing ? `, ${missing} outside the grid` : ''}; ${data.voxels.length} voxels, ${data.paths} paths each; ${data.adapter})`);
  console.log(`single scattering share of the exact image: ${(100 * (sum(rows, 'ss') / sum(rows, 'exact'))).toFixed(1)} %`);
  console.log('');
  console.log('| column | frame bias % | step % |');
  console.log('|---|---|---|');
  const steps = hasGrid
    ? [
        ['exit', 'isotropic exit, perfect fluence at x (dipole-oracle iso)', null],
        ['gridF', '+ fluence per stack voxel (full-medium cell targets), the gather\'s lookup', 'exit'],
        ['gridMedium', '+ the trainer\'s target: the fluence in the grid medium the network sees (scene phase)', 'gridF'],
        ['gridMediumTraining', '+ the training phase (HG 0.8) in that target', 'gridMedium'],
        ['network', '+ the network\'s fit (the kernel\'s read-back total − direct)', 'gridMediumTraining'],
        ['direct', '+ the stack\'s direct (march) for the exact single scattering', 'network'],
      ]
    : [
        ['exit', 'isotropic exit, perfect fluence at x (dipole-oracle iso)', null],
        ['gridF', '+ fluence per stack voxel (cell targets), the gather\'s lookup', 'exit'],
        ['network', '+ the kernel\'s scattered light (read-back stack) for those targets', 'gridF'],
        ['direct', '+ the stack\'s direct (march) for the exact single scattering', 'network'],
      ];
  for (const [k, text, prev] of steps) console.log(`| ${text} | ${pct(bias(rows, k))} ±${(100 * spread(k)).toFixed(1)} | ${prev ? pct(bias(rows, k) - bias(rows, prev)) : pct(bias(rows, k))} |`);
  if (frame !== null) {
    const f = Number(frame) / 100;
    console.log(`| the report's frame ('neural') | ${pct(f)} | residual (gather) ${pct(f - bias(rows, 'direct'))} |`);
  }
  console.log('');
  console.log('Side columns:');
  console.log(`- grid F with centre-point targets: ${pct(bias(rows, 'gridFpoint'))} %; with the training phase (HG 0.8) cell targets: ${pct(bias(rows, 'gridFtraining'))} %`);
  console.log(`- network column with the CPU network on the dumped inputs (last cascade; GPU stack elsewhere): ${pct(bias(rows, 'networkCpu'))} %`);
  console.log(`- direct from the exact centre transmittance interpolated (no march): ${pct(bias(rows, 'directExact'))} %; single scattering alone: grid ${pct(sum(rows, 'ssGrid') / sum(rows, 'ss') - 1)} %, exact-centre lerp ${pct(sum(rows, 'ssGridExact') / sum(rows, 'ss') - 1)} %`);
  if (hasGrid) console.log(`- single scattering from the grid medium's direct (fine quadrature, no march limit) interpolated: ${pct(sum(rows, 'ssGridMedium') / sum(rows, 'ss') - 1)} %`);
  // per voxel: the kernel's scattered light vs the targets, weighted by the frame's reads
  const vox = data.voxels.map((v) => ({ ...v, S: v.gpuTotal - v.gpuDirect, tau: -Math.log(Math.max(v.direct, 1e-9)) }));
  const stats = (set, target) => {
    let w = 0;
    let t = 0;
    let s = 0;
    let e = 0;
    let noise = 0;
    const rel = [];
    for (const v of set) {
      const T = v[target];
      w += v.weight;
      t += v.weight * T;
      s += v.weight * v.S;
      e += v.weight * Math.abs(v.S - T);
      noise += v.weight * (target === 'cell' ? v.cellSe : target === 'point' ? v.pointSe : target === 'training' ? v.trainingSe : 0);
      if (T > 1e-4) rel.push(v.S / T - 1);
    }
    rel.sort((x, y) => x - y);
    const median = rel.length ? rel[Math.floor(rel.length / 2)] : NaN;
    return { n: set.length, share: w, bias: s / t - 1, error: e / t, median, noise: noise / t };
  };
  const classes = [
    ['all', () => true],
    ['τ < 1 (lit face)', (v) => v.tau < 1],
    ['1 ≤ τ < 3', (v) => v.tau >= 1 && v.tau < 3],
    ['3 ≤ τ < 6', (v) => v.tau >= 3 && v.tau < 6],
    ['τ ≥ 6 (the march limit)', (v) => v.tau >= 6],
    ['empty cell (no density)', (v) => !(v.cellMax > 0)],
  ];
  const total = vox.reduce((x, v) => x + v.weight, 0);
  console.log('');
  console.log('Per voxel, the kernel\'s scattered light (total − direct) vs the full-medium cell target (read-weighted; τ the exact direct depth at the centre):');
  console.log('');
  console.log('| class | voxels | read share % | bias % | rel. abs. error % | median rel. err % (unweighted) | target noise % | bias vs HG 0.8 target % | HG 0.8 target vs scene % | grid-medium target vs full % | bias vs grid-medium HG 0.8 target (the fit) % |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|');
  for (const [name, f] of classes) {
    const set = vox.filter(f);
    if (!set.length) continue;
    const st = stats(set, 'cell');
    const tr = stats(set, 'training');
    const wt = set.reduce((x, v) => x + v.weight, 0);
    const ht = set.reduce((x, v) => x + v.weight * (v.training - v.cell), 0) / set.reduce((x, v) => x + v.weight * v.cell, 0);
    const gm = hasGrid ? set.reduce((x, v) => x + v.weight * (v.gridMedium - v.cell), 0) / set.reduce((x, v) => x + v.weight * v.cell, 0) : NaN;
    const fit = hasGrid ? stats(set, 'gridMediumTraining') : { bias: NaN };
    console.log(`| ${name} | ${st.n} | ${(100 * wt / total).toFixed(1)} | ${pct(st.bias)} | ${(100 * st.error).toFixed(1)} | ${pct(st.median)} | ${(100 * st.noise).toFixed(1)} | ${pct(tr.bias)} | ${pct(ht)} | ${pct(gm)} | ${pct(fit.bias)} |`);
  }
  if (hasGrid) {
    console.log('');
    console.log('Per voxel, the direct transmittance vs the exact one at the centre (read-weighted mean ratio − 1):');
    console.log('');
    console.log('| class | grid medium, fine quadrature % | the kernel\'s march % |');
    console.log('|---|---|---|');
    for (const [name, f] of classes) {
      const set = vox.filter(f);
      if (!set.length) continue;
      const den = set.reduce((x, v) => x + v.weight * v.direct, 0);
      const gm = set.reduce((x, v) => x + v.weight * v.gridDirect, 0) / den - 1;
      const k = set.reduce((x, v) => x + v.weight * v.gpuDirect, 0) / den - 1;
      console.log(`| ${name} | ${pct(gm)} | ${pct(k)} |`);
    }
  }
  const lastC = data.cascades.length - 1;
  const cpu = vox.filter((v) => v.c === lastC && v.cpuNetwork !== undefined);
  const dw = cpu.reduce((x, v) => x + v.weight * Math.abs(v.cpuNetwork - v.S), 0) / cpu.reduce((x, v) => x + v.weight * v.S, 0);
  const dd = cpu.reduce((x, v) => x + v.weight * Math.abs(v.cpuDirect - v.gpuDirect), 0) / cpu.reduce((x, v) => x + v.weight * v.gpuDirect, 0);
  console.log('');
  console.log(`CPU twin on the dumped inputs vs the kernel (last cascade, ${cpu.length} voxels, read-weighted): scattered ${(100 * dw).toFixed(2)} % mean abs, direct ${(100 * dd).toFixed(2)} %`);
}

// K7.4d: a train.mjs --json network (eval.mjs's reader) on the dumped inputs of the last cascade, as `targets` runs the
// shipped one (cpuNetwork). Extra inputs: 'phase' (the scene phase's canonical lobes) and 'g' (its mean cosine).
function candidateNetwork(file, label, data, scene) {
  const json = JSON.parse(readFileSync(file, 'utf8'));
  const spec = inputSpec(json.spec.features, json.spec.extra);
  const net = createNetwork(spec.inputs, neuralHidden);
  let offset = 0;
  for (const key of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) {
    net[key].set(json.weights.slice(offset, offset + net[key].length));
    offset += net[key].length;
  }
  const { dump, r, cascades } = readDump(label);
  const last = cascades.length - 1;
  let grid = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit: Math.max(...dump.voxel) };
  let { march: levels, feature } = dumpLevels(dump, r);
  // --chain: the core's cubic feature chain (`mlpFeatures: 'cubic'`) built on the CPU from a dump of the voxel chain
  // (features.mjs buildCubicMips: the twin of the kernel's chain); the march keeps the dumped grid
  if (process.argv.includes('--chain')) feature = buildCubicMips(grid, levels[0].data);
  if (process.argv.includes('--cubic')) {
    // --cubic: the inputs a cubic feature chain would give (voxel-aspect-check.mjs): the dumped medium regridded to cubic
    // voxels of the largest side (box means from the same corner), CPU mips
    const f = dump.voxel.map((v) => Math.round(grid.unit / v));
    const from = levels[0].data;
    const data = new Float32Array(r * r * r * 2);
    for (let z = 0; z < r; z++)
      for (let y = 0; y < r; y++)
        for (let x = 0; x < r; x++)
          for (let c = 0; c < 2; c++) {
            let sum = 0;
            for (let dz = 0; dz < f[2]; dz++)
              for (let dy = 0; dy < f[1]; dy++)
                for (let dx = 0; dx < f[0]; dx++) {
                  const [sx, sy, sz] = [x * f[0] + dx, y * f[1] + dy, z * f[2] + dz];
                  if (sx < r && sy < r && sz < r) sum += from[(sx + (sy + sz * r) * r) * 2 + c];
                }
            data[(x + (y + z * r) * r) * 2 + c] = sum / (f[0] * f[1] * f[2]);
          }
    grid = { resolution: r, voxel: [grid.unit, grid.unit, grid.unit], min: dump.min, size: [grid.unit * r, grid.unit * r, grid.unit * r], unit: grid.unit };
    levels = buildMips(grid, data);
    feature = levels;
  }
  // 'world' features are what the kernel reads when the dump has a reach; a 'grid' network on a shifted reach (or the
  // reverse) is not what the renderer would run
  const reach = dump.reach && dump.reach.shift !== 0 ? dump.reach : null;
  const ms = 1 - meanCosine(scene.phase);
  const features = new Float32Array(spec.inputs);
  const extra = spec.extra === 'phase' ? canonicalPhase(scene.phase.g1, scene.phase.g2, scene.phase.w) : spec.extra === 'g' ? [meanCosine(scene.phase)] : spec.extra === 'none' ? [] : null;
  if (!extra) throw new Error(`--net: extra '${spec.extra}' is not supported here (none, g, phase)`);
  const depths = [0, 0, 0];
  const cache = { h1: new Float32Array(neuralHidden), h2: new Float32Array(neuralHidden) };
  const toLight = norm(SUN);
  for (const v of data.voxels) {
    if (v.c !== last) continue;
    const g = cascades[v.c];
    const world = v.ijk.map((x, a) => g.min[a] + (x + 0.5) * g.voxel[a]);
    marchShadow(grid, levels, world, toLight, ms, depths);
    getFeatures(grid, feature, world, toLight, depths, features, reach);
    extra.forEach((x, i) => (features[neuralInputs + i] = x));
    v.candidate = Math.exp(Math.min(runNetwork(net, features, cache), 4));
  }
}

// K7.4d-a: the levels of a dump. `march`: the dumped last cascade (and, for a dump of the K6.3 chain, its mips: mip j is
// level j + 1). `feature`: what the kernel's features read: the same levels, or for a dump of the cubic chain
// (`reduce` not 0, 0, 0: `?mlpFeatures=cubic` on non-cubic voxels) the mips alone (mip j is level j, its own texel
// count per axis).
function dumpLevels(dump, r) {
  const gridLevel = { resolution: r, data: pairs(dump.grid) };
  const mips = dump.mips.map((m) => ({ resolution: Math.max(...m.size), size: m.size, data: pairs(m.data) }));
  const cubic = (dump.reduce ?? [0, 0, 0]).some((e) => e > 0);

  return { march: [gridLevel, ...mips], feature: cubic ? mips : [gridLevel, ...mips] };
}

// --- dump ---------------------------------------------------------------------------------------------------------------

async function dump() {
  const port = Number(option('port', 5420));
  const sceneName = option('scene', 'bunny-absorbing');
  const label = option('label', `${sceneName}-64`);
  const extra = option('query', '');
  let base = option('base', '');
  let server = null;
  if (!base) {
    base = `http://127.0.0.1:${port}`;
    try {
      await fetch(base);
      throw new Error(`port ${port} already answers: pick another (--port) or pass --base`);
    } catch (e) {
      if (String(e.message).startsWith('port')) throw e;
    }
    server = spawn('pnpm', ['--filter', '@webvdb/examples', 'dev', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
    const deadline = Date.now() + 60_000;
    for (;;) {
      try {
        if ((await fetch(base)).ok) break;
      } catch {
        // not up yet
      }
      if (Date.now() > deadline) throw new Error(`Vite did not start on ${base}`);
      await new Promise((r) => setTimeout(r, 300));
    }
  }
  const { chromium } = await import('@playwright/test');
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
  try {
    const page = await browser.newPage();
    const url = `${base}/src/harness/k6-scene.html?scene=${sceneName}&lighting=frame&ms=neural&ao=1&w=320&h=180&dumpFeatures=1${extra ? `&${extra}` : ''}`;
    await page.goto(url);
    await page.waitForFunction(() => window.__VDB_K6_SCENE__?.done === true, null, { timeout: 1_800_000, polling: 1000 });
    const r = await page.evaluate(() => window.__VDB_K6_SCENE__);
    if (r.error || !r.features) throw new Error(`k6-scene: ${r.error ?? 'no features'}`);
    mkdirSync(OUT, { recursive: true });
    const file = path.join(OUT, `${label}-dump.json`);
    writeFileSync(file, JSON.stringify({ scene: sceneName, query: extra, adapter: r.adapter, shadowGridResolution: r.shadowGridResolution, ...r.features }));
    console.log(`-> ${file} (${r.adapter}; grid ${r.features.resolution}, ${r.features.cascades?.length ?? 0} cascade(s), voxel ${r.features.voxel.join(', ')}, ${r.features.mips.length} mips, reach ${JSON.stringify(r.features.reach)})`);
  } finally {
    await browser.close();
    server?.kill();
  }
}

if (isMainThread) {
  if (command === 'dump') await dump();
  else if (command === 'targets') await targets();
  else if (command === 'gridtargets') await gridTargets();
  else if (command === 'table') table();
  else throw new Error(`unknown command ${command}`);
}
