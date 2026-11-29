// K6.Nb (D38 (3), K6-Nc §5a Q2): RESEARCH ONLY. Per-scene fine-tuning of the 'neural' network on the CPU against the
// full-resolution medium of one asset (the WDAS cloud quarter, © Walt Disney Animation Studios, CC BY-SA 3.0; the
// reference report's `wdas` groups). The weights this writes are derived from that asset and are NEVER shipped or
// committed (D35 (2): our weights are procedural only); they go to artifacts/ and, for a reference-report row, to the
// git-ignored fixtures/ of a frozen copy (`?mlpUrl=`). Our code (MIT).
//
//   pnpm build && node --max-old-space-size=16000 scripts/k6/neural/scene-finetune.mjs <command> [options]
//     targets   trace the targets: per light direction (the sun + --lights random ones) --voxels grid voxels, each the
//               scattered fluence of the full-resolution medium averaged over the voxel's cell (start points ∝ σ),
//               --paths paths; and the same voxels traced in the 64³ grid medium (the trainer's target) for comparison
//     tune      fine-tune the shipped network on the targets of the non-sun lights (and with --with-sun the sun's train
//               voxels too), evaluate on held-out voxels (sun and others), write artifacts/k6-neural/<name>.{json,tza}
//   options: --workers=12 --lights=5 --voxels=400 --paths=96 --seed=1 --epochs=300 --rate=3e-4 --name=wdas-ft
//     dump      (K6.Nb2, K6.Nb-c) render the scene once through the core ('frame' lighting, 'neural', installed Chrome
//               headless: Metal; hold the GPU lock) with k6-scene `?dumpFeatures=1` and save the kernel's own last shadow grid
//               cascade and feature mips: artifacts/k6-neural/wdas-features-gpu.json (--port=5366, or --base=<running Vite>)
//     refeature (K6.Nb2) recompute every target's inputs from that dump (features.mjs on the read-back grid and mips, the
//               march at the scene phase's 1 − mean cosine as the kernel's) and report how far the CPU inputs were from
//               them: artifacts/k6-neural/wdas-targets-s<seed>-gpu.json; then `tune --gpu` fine-tunes on those
//
// The scene is k6-scenes.ts `wdas`: the quarter Fp8 grid in its own world box, extinction 40 normalised by the mean
// non-zero density and the box's largest side (vdbReferenceSigma), albedo 1, dual-lobe phase (0.8, -0.3, 0.2), his sun.
// The 64³ shadow grid is the core's for this box (fitGrid: the last cascade), its extinction read as the grid density
// pass does: one sample of a box pyramid at lod log2(voxel / box side × texels) (vdbFrameGridDensityVoxel).
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { buildMips, createRandom, fitGrid, getFeatures, marchShadow, neuralHidden, neuralInputs, readNetworkModule, runNetwork } from './features.mjs';
import { createTraceScene, estimateScatteredFluence } from './trace.mjs';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
const OUT = path.join(ROOT, 'artifacts', 'k6-neural');
const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=').slice(1).join('=') ?? fallback;
const command = positional[0] ?? 'targets';
const SCENE = { extinction: 40, albedo: 1, phase: [0.8, -0.3, 0.2], toLight: [100, 200, 100] };
const CELL = 8;
const MAX_BOUNCES = 1024;

// --- the medium ---------------------------------------------------------------------------------------------------

/** The WDAS quarter grid, dense (σ per voxel in voxel units) with its box, majorant cells and box pyramid. */
async function loadMedium() {
  const t = await import(path.join(ROOT, 'packages/vdb/dist/tools/internal.js'));
  const { readImageHeader } = await import(path.join(ROOT, 'packages/vdb/dist/core/pool/image-header.js'));
  const bytes = readFileSync(path.join(ROOT, 'fixtures/wdas/wdas_cloud_quarter_fp8.nvdb'));
  const image = t.NvdbFile.fromArrayBuffer(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length)).gridImage(0);
  const h = readImageHeader(image);
  const dims = [0, 1, 2].map((k) => h.indexBBoxMax[k] - h.indexBBoxMin[k] + 1);
  const vs = h.voxelSize[0];
  const lo = [0, 1, 2].map((k) => (h.indexBBoxMin[k] - 0.5) * vs + h.vecD[k]);
  const hi = [0, 1, 2].map((k) => (h.indexBBoxMax[k] + 0.5) * vs + h.vecD[k]);
  const stats = t.vdbSparseDensityStats(image, false);
  const dense = t.vdbResampleDense(image, { bbox: [lo, hi], dimensions: dims, filter: 'point' }).values;
  // vdbReferenceSigma: extinction / meanNonZero / the box's largest side (world), here × the voxel size (voxel units)
  const side = Math.max(...dims) * vs;
  const scale = (SCENE.extinction / stats.meanNonZero / side) * vs;
  const sigma = new Float32Array(new SharedArrayBuffer(dims[0] * dims[1] * dims[2] * 4));

  for (let i = 0; i < sigma.length; i++) sigma[i] = dense[i] * scale;

  return { dims, vs, lo, hi, side, sigma, stats };
}

/** Majorant of each CELL³ block of voxels, over the voxels its trilinear lookups read (one voxel of border). */
function buildMajorants(m) {
  const cd = m.dims.map((d) => Math.ceil(d / CELL));
  const maj = new Float32Array(new SharedArrayBuffer(cd[0] * cd[1] * cd[2] * 4));
  const [nx, ny, nz] = m.dims;

  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++) {
        const v = m.sigma[x + nx * (y + ny * z)];
        if (!(v > 0)) continue;
        // the voxel is read by lookups in the cells within one voxel of it
        for (let dz = -1; dz <= 1; dz++)
          for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const cx = Math.floor((x + dx) / CELL);
              const cy = Math.floor((y + dy) / CELL);
              const cz = Math.floor((z + dz) / CELL);
              if (cx < 0 || cy < 0 || cz < 0 || cx >= cd[0] || cy >= cd[1] || cz >= cd[2]) continue;
              const i = cx + cd[0] * (cy + cd[1] * cz);
              if (maj[i] < v) maj[i] = v;
            }
      }

  return { cd, maj };
}

/** Box pyramid of σ (level k: means of 2^k blocks, dims halved and rounded up) for the grid density read. */
function buildPyramid(m, levels) {
  const out = [{ dims: m.dims, data: m.sigma }];

  for (let k = 1; k < levels; k++) {
    const s = out[k - 1];
    const d = s.dims.map((v) => Math.max(1, Math.ceil(v / 2)));
    const data = new Float32Array(d[0] * d[1] * d[2]);

    for (let z = 0; z < d[2]; z++)
      for (let y = 0; y < d[1]; y++)
        for (let x = 0; x < d[0]; x++) {
          let sum = 0;
          for (let i = 0; i < 8; i++) {
            const sx = 2 * x + (i & 1);
            const sy = 2 * y + ((i >> 1) & 1);
            const sz = 2 * z + ((i >> 2) & 1);
            if (sx < s.dims[0] && sy < s.dims[1] && sz < s.dims[2]) sum += s.data[sx + s.dims[0] * (sy + s.dims[1] * sz)];
          }
          data[x + d[0] * (y + d[1] * z)] = sum / 8;
        }
    out.push({ dims: d, data });
  }

  return out;
}

/** Trilinear of a dense field at voxel-space g (centres at i + 0.5), 0 outside the box (background 0). */
function trilinear(data, dims, gx, gy, gz) {
  const fx = gx - 0.5;
  const fy = gy - 0.5;
  const fz = gz - 0.5;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const z0 = Math.floor(fz);
  const bx = fx - x0;
  const by = fy - y0;
  const bz = fz - z0;
  const [nx, ny, nz] = dims;
  let sum = 0;

  for (let i = 0; i < 8; i++) {
    const x = x0 + (i & 1);
    const y = y0 + ((i >> 1) & 1);
    const z = z0 + ((i >> 2) & 1);
    if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
    const w = (i & 1 ? bx : 1 - bx) * ((i >> 1) & 1 ? by : 1 - by) * ((i >> 2) & 1 ? bz : 1 - bz);
    sum += w * data[x + nx * (y + ny * z)];
  }

  return sum;
}

// --- the 64³ shadow grid (features) ---------------------------------------------------------------------------------

/** The core's last cascade for the box and its extinction (world units), as the grid density pass reads it. */
function buildShadowGrid(m, pyramid) {
  const grid = fitGrid(m.lo, m.hi, 64);
  const r = grid.resolution;
  const data = new Float32Array(r * r * r * 2);
  const maxTexels = Math.max(...m.dims);
  const lod = Math.max(0, Math.log2((grid.unit / m.side) * maxTexels));
  const k0 = Math.min(Math.floor(lod), pyramid.length - 1);
  const k1 = Math.min(k0 + 1, pyramid.length - 1);
  const f = lod - Math.floor(lod);
  const at = (k, g) => {
    const p = pyramid[k];
    const s = 2 ** k;
    return trilinear(p.data, p.dims, g[0] / s, g[1] / s, g[2] / s);
  };

  for (let z = 0; z < r; z++)
    for (let y = 0; y < r; y++)
      for (let x = 0; x < r; x++) {
        const world = [x, y, z].map((v, a) => grid.min[a] + (v + 0.5) * grid.voxel[a]);
        if (world.some((w, a) => w < m.lo[a] || w > m.hi[a])) continue;
        const g = world.map((w, a) => (w - m.lo[a]) / m.vs);
        // σ per voxel unit → per world unit
        data[(x + r * (y + r * z)) * 2] = ((1 - f) * at(k0, g) + f * at(k1, g)) / m.vs;
      }

  return { grid, data, lod };
}

// --- the full-resolution tracer -------------------------------------------------------------------------------------

const PHASE = SCENE.phase;
const hg = (c, g) => (1 - g * g) / (4 * Math.PI * Math.pow(Math.max(1 + g * g - 2 * g * c, 1e-6), 1.5));
const phase = (c) => (1 - PHASE[2]) * hg(c, PHASE[0]) + PHASE[2] * hg(c, PHASE[1]);

function sampleHg(dir, g, random, out) {
  const u = random();
  const s = (1 - g * g) / (1 - g + 2 * g * u);
  const c = Math.abs(g) < 1e-3 ? 1 - 2 * u : (1 + g * g - s * s) / (2 * g);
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

/** A tracer over the shared medium (voxel space, isotropic voxels). */
function makeTracer({ dims, sigma, cd, maj }) {
  const inBox = (p) => p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] <= dims[0] && p[1] <= dims[1] && p[2] <= dims[2];
  const exitT = (p, d, c) => {
    let t = Infinity;
    for (let a = 0; a < 3; a++) {
      if (d[a] > 0) t = Math.min(t, ((c[a] + 1) * CELL - p[a]) / d[a]);
      else if (d[a] < 0) t = Math.min(t, (c[a] * CELL - p[a]) / d[a]);
    }
    return t;
  };
  let lookups = 0;
  const cellOf = (p) => [0, 1, 2].map((a) => Math.min(Math.max(Math.floor(p[a] / CELL), 0), cd[a] - 1));

  // delta tracking from p along d; moves p to the collision and returns true, or false when it leaves the box
  const collide = (p, d, random) => {
    for (let guard = 0; guard < 1e7; guard++) {
      if (!inBox(p)) return false;
      const c = cellOf(p);
      const m = maj[c[0] + cd[0] * (c[1] + cd[1] * c[2])];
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
      lookups++;
      if (random() * m < trilinear(sigma, dims, p[0], p[1], p[2])) return true;
    }
    return false;
  };
  // ratio tracking toward the light from p (not moved)
  const transmittance = (from, d, random) => {
    const p = [from[0], from[1], from[2]];
    let T = 1;
    for (let guard = 0; guard < 1e7; guard++) {
      if (!inBox(p)) return T;
      const c = cellOf(p);
      const m = maj[c[0] + cd[0] * (c[1] + cd[1] * c[2])];
      const exit = exitT(p, d, c) + 1e-6;
      const s = m > 0 ? -Math.log(1 - random()) / m : Infinity;
      if (s >= exit) {
        for (let a = 0; a < 3; a++) p[a] += d[a] * exit;
        continue;
      }
      for (let a = 0; a < 3; a++) p[a] += d[a] * s;
      if (!inBox(p)) return T;
      lookups++;
      T *= 1 - trilinear(sigma, dims, p[0], p[1], p[2]) / m;
      if (T < 0.05) {
        if (random() >= 0.5) return 0;
        T *= 2;
      }
    }
    return T;
  };
  // scattered fluence (per unit irradiance) at p from `paths` uniform directions; albedo 1, the scene's phase
  const fluence = (start, toLight, paths, random) => {
    let sum = 0;
    let sum2 = 0;
    const d = [0, 0, 0];
    const n = [0, 0, 0];
    for (let i = 0; i < paths; i++) {
      const p = start(random);
      const z = 1 - 2 * random();
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const phi = 2 * Math.PI * random();
      d[0] = r * Math.cos(phi);
      d[1] = r * Math.sin(phi);
      d[2] = z;
      let L = 0;
      for (let bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        if (!collide(p, d, random)) break;
        L += SCENE.albedo ** (bounce + 1) * phase(toLight[0] * d[0] + toLight[1] * d[1] + toLight[2] * d[2]) * transmittance(p, toLight, random);
        sampleHg(d, random() < PHASE[2] ? PHASE[1] : PHASE[0], random, n);
        d[0] = n[0];
        d[1] = n[1];
        d[2] = n[2];
      }
      const f = 4 * Math.PI * L;
      sum += f;
      sum2 += f * f;
    }
    const mean = sum / paths;
    return { mean, variance: Math.max(sum2 / paths - mean * mean, 0) / paths };
  };

  return { fluence, collide, transmittance, work: () => lookups };
}

// --- targets ----------------------------------------------------------------------------------------------------------

const normalize = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};

function lightDirections(count, seed) {
  const random = createRandom(seed * 977 + 5);
  const sun = normalize(SCENE.toLight);
  const out = [sun];
  while (out.length < count + 1) {
    const z = 1 - 2 * random();
    const r = Math.sqrt(1 - z * z);
    const phi = 2 * Math.PI * random();
    const d = [r * Math.cos(phi), r * Math.sin(phi), z];
    // held-out sun: no training light within 30° of it
    if (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2] < Math.cos(Math.PI / 6)) out.push(d);
  }
  return out;
}

/** Occupied grid voxels, weighted to the surface as dataset.mjs (exp(−surface depth / 4) + 0.05). */
function pickVoxels(shadow, count, random) {
  const { grid, data } = shadow;
  const r = grid.resolution;
  const cand = [];
  const weights = [];
  // surface depth: the smallest optical depth to the box along ±x, ±y, ±z (in grid voxels)
  const depth = new Float32Array(r * r * r).fill(Infinity);
  for (let axis = 0; axis < 3; axis++) {
    const stride = axis === 0 ? 1 : axis === 1 ? r : r * r;
    for (let a = 0; a < r; a++)
      for (let b = 0; b < r; b++) {
        const base = axis === 0 ? (a + b * r) * r : axis === 1 ? a + b * r * r : a + b * r;
        let f = 0;
        for (let i = 0; i < r; i++) {
          const j = base + i * stride;
          const tau = data[j * 2] * grid.voxel[axis];
          depth[j] = Math.min(depth[j], f + tau / 2);
          f += tau;
        }
        f = 0;
        for (let i = r - 1; i >= 0; i--) {
          const j = base + i * stride;
          const tau = data[j * 2] * grid.voxel[axis];
          depth[j] = Math.min(depth[j], f + tau / 2);
          f += tau;
        }
      }
  }
  for (let i = 0; i < r * r * r; i++) {
    if (data[i * 2] > 0) {
      cand.push(i);
      weights.push(Math.exp(-depth[i] / 4) + 0.05);
    }
  }
  const total = weights.reduce((s, w) => s + w, 0);
  const picked = new Set();
  while (picked.size < Math.min(count, cand.length)) {
    let v = random() * total;
    let k = 0;
    while (k < weights.length - 1 && (v -= weights[k]) > 0) k++;
    picked.add(cand[k]);
  }
  return [...picked];
}

if (!isMainThread) {
  const { medium, majorants, jobs, paths, seed } = workerData;
  const tracer = makeTracer({ dims: medium.dims, sigma: medium.sigma, cd: majorants.cd, maj: majorants.maj });
  for (const job of jobs) {
    const random = createRandom(seed * 7919 + job.id * 104729 + 1);
    // start points in the grid voxel's cell, ∝ σ (rejection against the cell's largest σ)
    const lo = job.cellLo;
    const hi = job.cellHi;
    const start = (rnd) => {
      for (let guard = 0; guard < 10000; guard++) {
        const p = [0, 1, 2].map((a) => lo[a] + rnd() * (hi[a] - lo[a]));
        if (rnd() * job.cellMax < trilinear(medium.sigma, medium.dims, p[0], p[1], p[2])) return p;
      }
      return [0, 1, 2].map((a) => (lo[a] + hi[a]) / 2);
    };
    const r = tracer.fluence(start, job.toLight, paths, random);
    parentPort.postMessage({ id: job.id, mean: r.mean, variance: r.variance, work: tracer.work() });
  }
  parentPort.postMessage({ done: true });
}

async function traceTargets() {
  const workers = Number(option('workers', 12));
  const lightCount = Number(option('lights', 5));
  const voxelCount = Number(option('voxels', 400));
  const paths = Number(option('paths', 96));
  const seed = Number(option('seed', 1));
  const started = Date.now();
  const medium = await loadMedium();
  const majorants = buildMajorants(medium);
  const pyramid = buildPyramid(medium, 8);
  const shadow = buildShadowGrid(medium, pyramid);
  const levels = buildMips(shadow.grid, shadow.data);
  console.log(`medium ${medium.dims.join('×')} (σ max ${majorants.maj.reduce((a, b) => Math.max(a, b), 0).toFixed(3)} / voxel), grid voxel ${shadow.grid.voxel.join(', ')} (lod ${shadow.lod.toFixed(2)}), ${((Date.now() - started) / 1000).toFixed(0)} s`);
  const lights = lightDirections(lightCount, seed);
  const random = createRandom(seed * 31 + 3);
  const r = shadow.grid.resolution;
  const samples = [];
  const features = new Float32Array(neuralInputs);
  const depths = [0, 0, 0];
  // the trainer's target: the same voxels traced in the 64³ grid medium (trace.mjs, ratio tracking, HG g 0.8)
  const gridScenes = lights.map((l) => createTraceScene(shadow.grid, shadow.data, l, 1));

  lights.forEach((toLight, li) => {
    for (const index of pickVoxels(shadow, voxelCount, random)) {
      const v = [index % r, Math.floor(index / r) % r, Math.floor(index / (r * r))];
      const world = v.map((x, a) => shadow.grid.min[a] + (x + 0.5) * shadow.grid.voxel[a]);
      marchShadow(shadow.grid, levels, world, toLight, 0.2, depths);
      getFeatures(shadow.grid, levels, world, toLight, depths, features);
      const cellLo = v.map((x, a) => Math.max(0, (shadow.grid.min[a] + x * shadow.grid.voxel[a] - medium.lo[a]) / medium.vs));
      const cellHi = v.map((x, a) => Math.min(medium.dims[a], (shadow.grid.min[a] + (x + 1) * shadow.grid.voxel[a] - medium.lo[a]) / medium.vs));
      let cellMax = 0;
      for (let z = Math.floor(cellLo[2]); z < Math.ceil(cellHi[2]); z++)
        for (let y = Math.floor(cellLo[1]); y < Math.ceil(cellHi[1]); y++)
          for (let x = Math.floor(cellLo[0]); x < Math.ceil(cellHi[0]); x++) cellMax = Math.max(cellMax, medium.sigma[x + medium.dims[0] * (y + medium.dims[1] * z)]);
      if (!(cellMax > 0)) continue;
      const gridTarget = estimateScatteredFluence(gridScenes[li], v.map((x) => x + 0.5), 128, random, 0.8, { nee: 'ratio' });
      samples.push({ id: samples.length, light: li, voxel: v, features: Array.from(features), direct: Math.exp(-depths[0]), gridTarget: gridTarget.mean, cellLo, cellHi, cellMax, toLight });
    }
  });
  console.log(`${samples.length} voxels over ${lights.length} lights; tracing ${paths} paths each in the full medium on ${workers} workers`);
  const results = new Map();
  let work = 0;
  await Promise.all(
    Array.from({ length: workers }, (_, w) =>
      new Promise((resolve, reject) => {
        const jobs = samples.filter((s) => s.id % workers === w).map((s) => ({ id: s.id, toLight: s.toLight, cellLo: s.cellLo, cellHi: s.cellHi, cellMax: s.cellMax }));
        const worker = new Worker(fileURLToPath(import.meta.url), { workerData: { medium: { dims: medium.dims, sigma: medium.sigma }, majorants, jobs, paths, seed } });
        let last = 0;
        worker.on('message', (m) => {
          if (m.done) {
            work += last;
            worker.terminate().then(resolve);
            return;
          }
          last = m.work;
          results.set(m.id, m);
          if (results.size % 100 === 0) console.log(`  ${results.size} / ${samples.length}, ${((Date.now() - started) / 1000).toFixed(0)} s`);
        });
        worker.on('error', reject);
      }),
    ),
  );
  for (const s of samples) {
    const r2 = results.get(s.id);
    s.target = r2.mean;
    s.variance = r2.variance;
  }
  mkdirSync(OUT, { recursive: true });
  const file = path.join(OUT, `wdas-targets-s${seed}.json`);
  writeFileSync(file, JSON.stringify({ scene: SCENE, lights, paths, lookups: work, grid: { voxel: shadow.grid.voxel, min: shadow.grid.min, lod: shadow.lod }, samples }));
  console.log(`-> ${file} (${work} medium lookups)`);
}

// --- fine-tuning ------------------------------------------------------------------------------------------------------

function evaluate(net, rows) {
  const cache = { h1: new Float32Array(neuralHidden), h2: new Float32Array(neuralHidden) };
  let target = 0;
  let err = 0;
  let bias = 0;
  let grid = 0;
  let noise = 0;
  for (const s of rows) {
    const p = Math.exp(Math.min(runNetwork(net, s.features, cache), 4));
    target += s.target;
    err += Math.abs(p - s.target);
    bias += p - s.target;
    grid += s.gridTarget - s.target;
    noise += Math.sqrt(s.variance) * Math.sqrt(2 / Math.PI);
  }
  return { n: rows.length, error: err / target, bias: bias / target, gridTargetBias: grid / target, noise: noise / target };
}

async function tune() {
  const seed = Number(option('seed', 1));
  const epochs = Number(option('epochs', 300));
  const rate = Number(option('rate', 3e-4));
  const withSun = process.argv.includes('--with-sun');
  const name = option('name', `${withSun ? 'wdas-ft-sun' : 'wdas-ft'}${process.argv.includes('--gpu') ? '-gpu' : ''}`);
  // K6.Nb2 --gpu: the targets with the kernel's own inputs (`refeature`)
  const gpu = process.argv.includes('--gpu');
  const data = JSON.parse(readFileSync(path.join(OUT, `wdas-targets-s${seed}${gpu ? '-gpu' : ''}.json`), 'utf8'));
  const base = readNetworkModule(readFileSync(path.join(ROOT, 'packages/vdb/src/tools/frame/neural-weights.ts'), 'utf8'));
  // held out: every 5th voxel of each light (by id), and the sun's voxels unless --with-sun (then its 4 in 5 train)
  const held = (s) => s.id % 5 === 0;
  const train = data.samples.filter((s) => !held(s) && (withSun || s.light !== 0));
  const sets = {
    'sun, held-out voxels': data.samples.filter((s) => s.light === 0 && held(s)),
    'sun, all voxels': data.samples.filter((s) => s.light === 0),
    'other lights, held-out voxels': data.samples.filter((s) => s.light !== 0 && held(s)),
    train,
  };
  const report = (label, net) => {
    console.log(`${label}:`);
    const out = {};
    for (const [k, rows] of Object.entries(sets)) {
      const e = evaluate(net, rows);
      out[k] = e;
      console.log(`  ${k.padEnd(32)} n ${String(e.n).padStart(5)}  error ${(100 * e.error).toFixed(1).padStart(6)} %  bias ${(100 * e.bias).toFixed(1).padStart(6)} %  (target noise ${(100 * e.noise).toFixed(1)} %, grid-medium target vs full ${(100 * e.gridTargetBias).toFixed(1)} %)`);
    }
    return out;
  };
  const before = report('shipped network', base);
  // Adam on the folded weights (raw inputs), the trainer's relative loss, full batch per step
  const net = { ...base, w1: Float32Array.from(base.w1), b1: Float32Array.from(base.b1), w2: Float32Array.from(base.w2), b2: Float32Array.from(base.b2), w3: Float32Array.from(base.w3), b3: Float32Array.from(base.b3) };
  const keys = ['w1', 'b1', 'w2', 'b2', 'w3', 'b3'];
  const grad = Object.fromEntries(keys.map((k) => [k, new Float64Array(net[k].length)]));
  const m1 = Object.fromEntries(keys.map((k) => [k, new Float64Array(net[k].length)]));
  const m2 = Object.fromEntries(keys.map((k) => [k, new Float64Array(net[k].length)]));
  const H = neuralHidden;
  const N = neuralInputs;
  const cache = { h1: new Float32Array(H), h2: new Float32Array(H) };
  const d1 = new Float64Array(H);
  const d2 = new Float64Array(H);
  for (let step = 1; step <= epochs; step++) {
    let loss = 0;
    for (const s of train) {
      const o = runNetwork(net, s.features, cache);
      const p = Math.exp(Math.min(o, 4));
      const scale = p + 0.02;
      const e = (p - s.target) / scale;
      loss += e * e;
      const go = o < 4 ? ((2 * e) / scale) * p : 0;
      grad.b3[0] += go;
      for (let j = 0; j < H; j++) {
        grad.w3[j] += go * cache.h2[j];
        d2[j] = cache.h2[j] > 0 ? go * net.w3[j] : 0;
      }
      d1.fill(0);
      for (let j = 0; j < H; j++) {
        if (d2[j] === 0) continue;
        grad.b2[j] += d2[j];
        for (let i = 0; i < H; i++) {
          grad.w2[j * H + i] += d2[j] * cache.h1[i];
          d1[i] += d2[j] * net.w2[j * H + i];
        }
      }
      for (let j = 0; j < H; j++) {
        if (!(cache.h1[j] > 0) || d1[j] === 0) continue;
        grad.b1[j] += d1[j];
        for (let i = 0; i < N; i++) grad.w1[j * N + i] += d1[j] * s.features[i];
      }
    }
    for (const k of keys) {
      for (let i = 0; i < net[k].length; i++) {
        const g = grad[k][i] / train.length;
        m1[k][i] = 0.9 * m1[k][i] + 0.1 * g;
        m2[k][i] = 0.999 * m2[k][i] + 0.001 * g * g;
        net[k][i] -= (rate * (m1[k][i] / (1 - 0.9 ** step))) / (Math.sqrt(m2[k][i] / (1 - 0.999 ** step)) + 1e-8);
        grad[k][i] = 0;
      }
    }
    if (step % 50 === 0 || step === 1) console.log(`  step ${step}: loss ${(loss / train.length).toFixed(4)}`);
  }
  const after = report(`fine-tuned (${withSun ? 'sun voxels in training' : 'sun held out'}, ${epochs} steps, rate ${rate})`, net);
  const weights = [...net.w1, ...net.b1, ...net.w2, ...net.b2, ...net.w3, net.b3[0]];
  writeFileSync(path.join(OUT, `${name}.json`), JSON.stringify({ before, after, epochs, rate, withSun, weights }));
  // a .tza for the renderer (`?mlpUrl=`): the generic MLP layout (row-major W then biases per layer)
  const t = await import(path.join(ROOT, 'packages/vdb/dist/tools/internal.js'));
  const mlp = t.vdbFrameMlpFromNeural({ name, levels: 6, inputs: N, hidden: H, weights: new Float32Array([...weights, 0, 0, 0]) });
  writeFileSync(path.join(OUT, `${name}.tza`), t.vdbFrameMlpToTza(mlp));
  console.log(`-> ${path.join(OUT, name)}.{json,tza}`);
}

// --- K6.Nb2 (K6.Nb-c): the kernel's own inputs ----------------------------------------------------------------------

/** Renders k6-scene `wdas` once ('frame', 'neural') with `?dumpFeatures=1` and saves the read-back grid and mips. */
async function dumpFeatures() {
  const port = Number(option('port', 5366));
  let base = option('base', '');
  let server = null;
  if (!base) {
    base = `http://127.0.0.1:${port}`;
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
    // the report's wdas group at its default side (64), AO on (D35); a small frame: only the grid matters
    await page.goto(`${base}/src/harness/k6-scene.html?scene=wdas&lighting=frame&ms=neural&ao=1&w=320&h=180&dumpFeatures=1`);
    await page.waitForFunction(() => window.__VDB_K6_SCENE__?.done === true, null, { timeout: 1_800_000, polling: 1000 });
    const r = await page.evaluate(() => window.__VDB_K6_SCENE__);
    if (r.error || !r.features) throw new Error(`k6-scene: ${r.error ?? 'no features'}`);
    mkdirSync(OUT, { recursive: true });
    const file = path.join(OUT, 'wdas-features-gpu.json');
    writeFileSync(file, JSON.stringify({ adapter: r.adapter, shadowGridResolution: r.shadowGridResolution, ...r.features }));
    console.log(`-> ${file} (${r.adapter}; grid ${r.features.resolution}, voxel ${r.features.voxel.join(', ')}, ${r.features.mips.length} mips, reach ${JSON.stringify(r.features.reach)})`);
  } finally {
    await browser.close();
    server?.kill();
  }
}

const pairs = (b64) => {
  const bytes = Buffer.from(b64, 'base64');
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
};

/** The targets' inputs from the dumped grid and mips (features.mjs on the kernel's own textures). */
function refeature() {
  const seed = Number(option('seed', 1));
  const data = JSON.parse(readFileSync(path.join(OUT, `wdas-targets-s${seed}.json`), 'utf8'));
  const dump = JSON.parse(readFileSync(path.join(OUT, 'wdas-features-gpu.json'), 'utf8'));
  const r = dump.resolution;
  const grid = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit: Math.max(...dump.voxel) };
  // level 0 the last cascade, level k ≥ 1 mip k − 1 (the kernel's vdbFrameNeuralSample)
  const levels = [{ resolution: r, data: pairs(dump.grid) }, ...dump.mips.map((m) => ({ resolution: m.size[0], data: pairs(m.data) }))];
  const reach = dump.reach && dump.reach.shift !== 0 ? dump.reach : null;
  // the kernel's march: 1 − the phase's mean cosine (dual-lobe 0.8, −0.3, 0.2: 0.42)
  const [g1, g2, w] = SCENE.phase;
  const ms = 1 - ((1 - w) * g1 + w * g2);
  const features = new Float32Array(neuralInputs);
  const depths = [0, 0, 0];
  const diff = new Float64Array(neuralInputs);
  let moved = 0;
  for (const s of data.samples) {
    const world = s.voxel.map((x, a) => data.grid.min[a] + (x + 0.5) * data.grid.voxel[a]);
    marchShadow(grid, levels, world, s.toLight, ms, depths);
    getFeatures(grid, levels, world, s.toLight, depths, features, reach);
    features.forEach((v, i) => (diff[i] += Math.abs(v - s.features[i]) / data.samples.length));
    if (features.some((v, i) => Math.abs(v - s.features[i]) > 0.05)) moved++;
    s.cpuFeatures = s.features;
    s.features = Array.from(features);
    s.direct = Math.exp(-depths[0]);
  }
  const same = ['min', 'voxel'].every((k) => dump[k].every((v, a) => Math.abs(v - data.grid[k][a]) < 1e-6));
  console.log(`dump grid ${r}, voxel ${dump.voxel.join(', ')} (CPU grid ${same ? 'the same box' : `another box: ${JSON.stringify(data.grid)}`}), march ms ${ms.toFixed(2)}`);
  console.log(`mean |GPU − CPU| per input: local ${Array.from(diff.slice(0, 6), (v) => v.toFixed(3)).join(' ')} | toward ${Array.from(diff.slice(6, 12), (v) => v.toFixed(3)).join(' ')} | away ${Array.from(diff.slice(12, 18), (v) => v.toFixed(3)).join(' ')} | depth ${diff[18].toFixed(3)} albedo ${diff[19].toFixed(3)}`);
  console.log(`${moved} / ${data.samples.length} voxels with an input moved by > 0.05`);
  const file = path.join(OUT, `wdas-targets-s${seed}-gpu.json`);
  writeFileSync(file, JSON.stringify({ ...data, features: 'gpu', dump: { adapter: dump.adapter, resolution: r, voxel: dump.voxel, min: dump.min, reach: dump.reach }, inputDiff: Array.from(diff) }));
  console.log(`-> ${file}`);
}

if (isMainThread) {
  if (command === 'targets') await traceTargets();
  else if (command === 'tune') await tune();
  else if (command === 'dump') await dumpFeatures();
  else if (command === 'refeature') refeature();
  else throw new Error(`unknown command ${command}`);
}
