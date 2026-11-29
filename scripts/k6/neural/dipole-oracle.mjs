// K6.Nb2-d (issue #15): the ORACLE of a phase-weighted multiple-scattering term. RESEARCH ONLY: no network, no kernel.
// Our code (MIT). It reads his bunny (fixtures/k3/bunny_cloud.wvdb) and the WDAS cloud quarter for evaluation only, and
// procedural media (media.mjs); nothing it writes is shipped.
//
// The question: every multiple-scattering (MS) term of the frame adds its scattered light S (total − direct of a light's
// slot, a fluence) as isotropic radiance S / 4π. How much of a frame's bias would go if the MS term were PERFECT in its
// fluence and only its angular shape were wrong, and how much would a phase-weighted term remove that knows the scattered
// light's first moment (the flux vector J, or its component along the light)?
//
// Method: the report scene's camera (k6-scenes.ts: direction (0.9, 0.35, 1.1), 0.8 box diagonals, fov 60°, 16:9), his
// sun (toward (100, 200, 100), irradiance 1), the reference's medium (σ = extinction × density / mean non-zero / the box's
// largest side, density trilinear in the texels, 0 outside the box). Each pixel ray is delta-tracked through the FULL
// medium to its first collision x (pdf T σ_t: the image is the sum over rays of α × in-scattered radiance at x). At x:
//   ss    = α p(l·r) D                       the single scattering (D: ratio-tracked transmittance to the light)
//   F, J  = ∫ L_s dω, ∫ L_s ω dω             fluence and flux of the scattered radiance L_s (≥ 1 scattering) arriving at x,
//                                           from `paths` uniform directions (ω the light's TRAVEL direction)
//   E     = ∫ p(ω·o) L_s dω                  the exact MS in-scattering toward the camera (o = −r), from `paths` directions
//                                           sampled from the phase around o (weight 1)
// and the MS estimates, each × α (the same F and J for all; only the angular model differs):
//   iso        F / 4π                                   (the frame today, with a perfect fluence)
//   dipole     Σ_i w_i max(F + 3 g_i J·o, 0) / 4π         (P1 radiance; per-lobe clamp as K6.Q1c)
//   dipole-L   the same with J's component along the light's travel (−l) only (one scalar output per slot)
//   hg         F Σ_i w_i HG(g_i μ, ĵ·o),  μ = |J| / F     (the radiance as an HG lobe of mean cosine μ about ĵ; K7.4c 'hg')
//   hg-L       F Σ_i w_i HG(g_i μ_L, −l·o), μ_L = max(J·(−l), 0) / F
//   model      K7.4c's msExit 'hg' with its modelled μ = clamp((D^{1−αḡ} − D) / F, 0, ḡ) and the true F
// Reported: the MS term's bias Σ est / Σ E − 1 and the frame's (ss + MS) bias against (ss + E), over the volume pixels.
//
//   pnpm build && node --max-old-space-size=16000 scripts/k6/neural/dipole-oracle.mjs [--scenes=a,b] [--size=96x54]
//     [--paths=64] [--workers=12] [--seed=1] [--out=<dir>] [--positions]
//   K6.Nb2-b: --positions also writes each sample's collision point x (world, 3 floats) to `<scene>-s<seed>-p<paths>.pos.bin`
//   (the same order as the records), for bunny-decompose.mjs.
//   scenes: bunny-thin[-hg], bunny-absorbing[-hg], wdas[-hg] (the report's), proc-<kind>-<seed>-<extinction>[-hg]
//   (a procedural medium of media.mjs at 128³, normalised as an asset: e.g. proc-cumulus-3-40-hg)
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createRandom } from './features.mjs';
import { createMedium } from './media.mjs';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=').slice(1).join('=') ?? fallback;
const CELL = 8;
const MAX_BOUNCES = 4096;
const SUN = [100, 200, 100];
const VIEW = { dir: [0.9, 0.35, 1.1], dist: 0.8, fov: 60 };
const DUAL = { g1: 0.8, g2: -0.3, w: 0.2 };
const HG = { g1: 0.8, g2: 0.8, w: 0 };
// Record layout per collision sample (Float64)
const REC = 17; // pixel, D, F, Jx, Jy, Jz, E, rx, ry, rz, paths, F2 (mean square of F's path values), E2, Eu (E from the uniform paths: a check),
// m2, m3, m4 (the Legendre moments ∫ L P_l(ω·(−l)) dω about the light's travel; m0 = F, m1 = J·(−l))
const norm = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const hg = (c, g) => (1 - g * g) / (4 * Math.PI * Math.pow(Math.max(1 + g * g - 2 * g * c, 1e-6), 1.5));
const phaseOf = (c, ph) => (ph.w > 0 ? (1 - ph.w) * hg(c, ph.g1) + ph.w * hg(c, ph.g2) : hg(c, ph.g1));

// --- scenes -------------------------------------------------------------------------------------------------------------

function sceneDef(name) {
  const isHg = name.endsWith('-hg');
  const base = isHg ? name.slice(0, -3) : name;
  const phase = isHg ? HG : DUAL;
  if (base === 'bunny-thin') return { name, asset: 'bunny', extinction: 5, albedo: 1, phase };
  if (base === 'bunny-absorbing') return { name, asset: 'bunny', extinction: 100, albedo: 0.5, phase };
  if (base === 'wdas') return { name, asset: 'wdas', extinction: 40, albedo: 1, phase };
  const m = /^proc-([a-z]+)-(\d+)-([\d.]+)(?:-a([\d.]+))?$/.exec(base);
  if (m) return { name, asset: `proc-${m[1]}-${m[2]}`, extinction: Number(m[3]), albedo: m[4] ? Number(m[4]) : 1, phase };
  throw new Error(`unknown scene ${name}`);
}

/** A medium: density (normalised, Float32 over a SharedArrayBuffer, x fastest), its texel dims, world box and mean. */
async function loadAsset(asset) {
  const shared = (n) => new Float32Array(new SharedArrayBuffer(n * 4));
  if (asset === 'bunny') {
    const t = await import(path.join(ROOT, 'packages/vdb/dist/tools/index.js'));
    const v = t.wvdbDenseVolume(t.readWvdb(new Uint8Array(readFileSync(path.join(ROOT, 'fixtures/k3/bunny_cloud.wvdb')))));
    const dims = [...v.density.dimensions];
    const density = shared(dims[0] * dims[1] * dims[2]);
    for (let i = 0; i < density.length; i++) density[i] = v.density.data[i * v.density.texelBytes] / 255;
    return { dims, lo: [...v.bbox[0]], hi: [...v.bbox[1]], mean: v.meanDensity, density };
  }
  if (asset === 'wdas') {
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
    const density = shared(dims[0] * dims[1] * dims[2]);
    // vdbResampleDense is x-major (z fastest); the tracer reads x fastest
    const [nx, ny, nz] = dims;
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) density[x + nx * (y + ny * z)] = dense[(x * ny + y) * nz + z];
    return { dims, lo, hi, mean: stats.meanNonZero, density };
  }
  const [, kind, seed] = asset.split('-');
  const medium = createMedium(kind, Number(seed));
  const n = 128;
  const dims = [n, n, n];
  const lo = medium.boxMin;
  const hi = medium.boxMax;
  const density = shared(n * n * n);
  let sum = 0;
  let count = 0;
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const p = [x, y, z].map((v, a) => lo[a] + ((v + 0.5) / n) * (hi[a] - lo[a]));
        const d = medium.density(p[0], p[1], p[2]);
        density[x + n * (y + n * z)] = d;
        if (d > 0) {
          sum += d;
          count++;
        }
      }
  return { dims, lo, hi, mean: count ? sum / count : 1, density };
}

/** Majorant of each CELL³ block, over the texels its (edge-clamped) trilinear lookups read. */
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
              const c = [x + dx, y + dy, z + dz].map((q, a) => Math.floor(q / CELL));
              if (c.some((q, a) => q < 0 || q >= cd[a])) continue;
              const i = c[0] + cd[0] * (c[1] + cd[1] * c[2]);
              if (maj[i] < v) maj[i] = v;
            }
      }
  return { cd, maj };
}

/** The camera of the report scene at 16:9 (k6SceneFrame): eye and the world ray of a pixel (u, v in [0, 1], v down). */
function camera(lo, hi) {
  const center = [0, 1, 2].map((a) => (lo[a] + hi[a]) / 2);
  const size = [0, 1, 2].map((a) => hi[a] - lo[a]);
  const diag = Math.hypot(...size);
  const d = norm(VIEW.dir);
  const eye = center.map((c, a) => c + d[a] * diag * VIEW.dist);
  const z = norm(eye.map((e, a) => e - center[a]));
  const x = norm(cross([0, 1, 0], z));
  const y = cross(z, x);
  const t = Math.tan((VIEW.fov * Math.PI) / 360);
  const aspect = 16 / 9;
  return { eye, ray: (u, v) => norm([0, 1, 2].map((a) => -z[a] + (2 * u - 1) * t * aspect * x[a] + (1 - 2 * v) * t * y[a])) };
}

// --- the tracer (worker) ------------------------------------------------------------------------------------------------

function makeTracer({ dims, density, cd, maj, vs, sigma }) {
  const [nx, ny, nz] = dims;
  const inBox = (p) => p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] <= nx && p[1] <= ny && p[2] <= nz;
  const cl = (i, n) => (i < 0 ? 0 : i >= n ? n - 1 : i);
  const at = (x, y, z) => density[cl(x, nx) + nx * (cl(y, ny) + ny * cl(z, nz))];
  // edge-clamped trilinear at texel-space p (centres at i + 0.5), the dense reference's sampler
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
  // a world direction in texel space: unit texel direction and σ per texel-space unit per density unit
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
  // delta tracking from p (moved to the collision) along world direction w; false when it leaves the box
  const collide = (p, w, random) => {
    const { d, k } = toTexel(w);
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
  // ratio tracking from p (not moved) along world direction w to the box exit
  const transmittance = (from, w, random) => {
    const { d, k } = toTexel(w);
    const p = [from[0], from[1], from[2]];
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
  return { collide, transmittance, inBox };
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

if (!isMainThread) {
  const { medium, majorants, scene, cam, pixels, size, paths, seed, sigma } = workerData;
  const vs = [0, 1, 2].map((a) => (medium.hi[a] - medium.lo[a]) / medium.dims[a]);
  const tr = makeTracer({ dims: medium.dims, density: medium.density, cd: majorants.cd, maj: majorants.maj, vs, sigma });
  const toLight = norm(SUN);
  const ph = scene.phase;
  const albedo = scene.albedo;
  const camera_ = camera(medium.lo, medium.hi);
  const toTex = (w) => [0, 1, 2].map((a) => (w[a] - medium.lo[a]) / vs[a]);
  const out = [];
  const pos = [];
  const d = [0, 0, 0];
  const n = [0, 0, 0];
  // the scattered radiance (≥ 1 scattering) arriving at x from direction `dir` (the path leaves x along dir)
  const radiance = (x, dir, random) => {
    const p = [x[0], x[1], x[2]];
    d[0] = dir[0];
    d[1] = dir[1];
    d[2] = dir[2];
    let weight = 1;
    let L = 0;
    for (let bounce = 0; bounce < MAX_BOUNCES; bounce++) {
      if (!tr.collide(p, d, random)) break;
      weight *= albedo;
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
  for (const pixel of pixels) {
    const random = createRandom(seed * 1000003 + pixel * 7919 + 17);
    const u = ((pixel % size[0]) + random()) / size[0];
    const v = (Math.floor(pixel / size[0]) + random()) / size[1];
    const r = camera_.ray(u, v);
    // the ray's entry into the box (slab test; the camera is outside the box)
    let t0 = 0;
    let t1 = Infinity;
    for (let a = 0; a < 3; a++) {
      if (Math.abs(r[a]) < 1e-12) {
        if (cam.eye[a] < medium.lo[a] || cam.eye[a] > medium.hi[a]) t1 = -1;
        continue;
      }
      const ta = (medium.lo[a] - cam.eye[a]) / r[a];
      const tb = (medium.hi[a] - cam.eye[a]) / r[a];
      t0 = Math.max(t0, Math.min(ta, tb));
      t1 = Math.min(t1, Math.max(ta, tb));
    }
    if (!(t1 > t0)) continue;
    const x = toTex(cam.eye.map((e, a) => e + r[a] * (t0 + 1e-6 * (t1 - t0))));
    if (!tr.inBox(x)) continue;
    if (!tr.collide(x, r, random)) continue;
    pos.push(...[0, 1, 2].map((a) => medium.lo[a] + x[a] * vs[a]));
    let D = 0;
    for (let i = 0; i < 4; i++) D += tr.transmittance(x, toLight, random) / 4;
    // uniform directions: F, J (J along the light's travel direction, −dir)
    let F = 0;
    let F2 = 0;
    let Eu = 0;
    let m2 = 0;
    let m3 = 0;
    let m4 = 0;
    const J = [0, 0, 0];
    const dir = [0, 0, 0];
    for (let i = 0; i < paths; i++) {
      const zc = 1 - 2 * random();
      const s = Math.sqrt(Math.max(0, 1 - zc * zc));
      const phi = 2 * Math.PI * random();
      dir[0] = s * Math.cos(phi);
      dir[1] = s * Math.sin(phi);
      dir[2] = zc;
      const L = 4 * Math.PI * radiance(x, dir, random);
      F += L / paths;
      F2 += (L * L) / paths;
      for (let a = 0; a < 3; a++) J[a] -= (L * dir[a]) / paths;
      Eu += (L * phaseOf(dir[0] * r[0] + dir[1] * r[1] + dir[2] * r[2], ph)) / paths; // ω_i = −dir, o = −r
      // ω·(−l) = dir·l (ω = −dir)
      const c = dir[0] * toLight[0] + dir[1] * toLight[1] + dir[2] * toLight[2];
      m2 += (L * (3 * c * c - 1)) / 2 / paths;
      m3 += (L * (5 * c * c * c - 3 * c)) / 2 / paths;
      m4 += (L * (35 * c ** 4 - 30 * c * c + 3)) / 8 / paths;
    }
    // phase-sampled directions: the incoming travel direction ω ~ p(ω·o) about o = −r; the path leaves along −ω
    const o = [-r[0], -r[1], -r[2]];
    let E = 0;
    let E2 = 0;
    const w = [0, 0, 0];
    for (let i = 0; i < paths; i++) {
      samplePhaseAround(o, ph, random, w);
      const L = radiance(x, [-w[0], -w[1], -w[2]], random);
      E += L / paths;
      E2 += (L * L) / paths;
    }
    out.push(pixel, D, F, J[0], J[1], J[2], E, r[0], r[1], r[2], paths, F2, E2, Eu, m2, m3, m4);
  }
  parentPort.postMessage({ rec: new Float64Array(out), pos: new Float64Array(pos) });
}

// --- the estimators -----------------------------------------------------------------------------------------------------

function estimates(rec, scene) {
  const ph = scene.phase;
  const a = scene.albedo;
  const l = norm(SUN);
  const gMean = (1 - ph.w) * ph.g1 + ph.w * ph.g2;
  const lobes = ph.w > 0 ? [[1 - ph.w, ph.g1], [ph.w, ph.g2]] : [[1, ph.g1]];
  const sums = { ss: 0, exact: 0, uniform: 0, iso: 0, dipole: 0, 'dipole-L': 0, 'P2-L': 0, 'P4-L': 0, hg: 0, 'hg-L': 0, model: 0 };
  const gl = (l) => (1 - ph.w) * ph.g1 ** l + ph.w * ph.g2 ** l; // the phase's Legendre coefficients
  let n = 0;
  let mu = 0;
  let muL = 0;
  let muModel = 0;
  let F = 0;
  for (let i = 0; i < rec.length; i += REC) {
    const [, D, f, jx, jy, jz, E, rx, ry, rz, , , , Eu, m2, m3, m4] = rec.subarray(i, i + REC);
    const o = [-rx, -ry, -rz];
    const cosLight = l[0] * rx + l[1] * ry + l[2] * rz; // the direct term's: view ray · direction to the light
    const J = [jx, jy, jz];
    const jl = -(J[0] * l[0] + J[1] * l[1] + J[2] * l[2]); // J along the light's travel
    const jo = J[0] * o[0] + J[1] * o[1] + J[2] * o[2];
    const jmag = Math.hypot(jx, jy, jz);
    const lo = -(l[0] * o[0] + l[1] * o[1] + l[2] * o[2]); // (−l)·o = cosLight
    let dip = 0;
    let dipL = 0;
    let hgFit = 0;
    let hgL = 0;
    let model = 0;
    const m = f > 0 ? Math.min(jmag / f, 0.99) : 0;
    const mL = f > 0 ? Math.min(Math.max(jl / f, 0), 0.99) : 0;
    const jHat = jmag > 0 ? J.map((v) => v / jmag) : [0, 0, 0];
    const cosJ = jHat[0] * o[0] + jHat[1] * o[1] + jHat[2] * o[2];
    const mModel = f > 1e-6 && D > 0 ? Math.min(Math.max((Math.exp(Math.log(D) * (1 - a * gMean)) - D) / f, Math.min(gMean, 0)), Math.max(gMean, 0)) : 0;
    for (const [w, g] of lobes) {
      dip += w * Math.max(f + 3 * g * jo, 0);
      dipL += w * Math.max(f + 3 * g * jl * lo, 0);
      hgFit += w * f * 4 * Math.PI * hg(cosJ, g * m);
      hgL += w * f * 4 * Math.PI * hg(lo, g * mL);
      model += w * f * 4 * Math.PI * hg(cosLight, g * mModel);
    }
    const k = a / (4 * Math.PI);
    // truncated Legendre series about the light's travel: Σ_l (2l + 1) g_l m_l P_l(o·(−l))
    const P = [1, lo, (3 * lo * lo - 1) / 2, (5 * lo ** 3 - 3 * lo) / 2, (35 * lo ** 4 - 30 * lo * lo + 3) / 8];
    const mom = [f, jl, m2, m3, m4];
    let s2 = 0;
    let s4 = 0;
    for (let l = 0; l <= 4; l++) {
      const t = (2 * l + 1) * gl(l) * mom[l] * P[l];
      if (l <= 2) s2 += t;
      s4 += t;
    }
    sums['P2-L'] += k * Math.max(s2, 0);
    sums['P4-L'] += k * Math.max(s4, 0);
    sums.ss += a * phaseOf(cosLight, ph) * D;
    sums.exact += a * E;
    sums.uniform += a * Eu;
    sums.iso += k * f;
    sums.dipole += k * dip;
    sums['dipole-L'] += k * dipL;
    sums.hg += k * hgFit;
    sums['hg-L'] += k * hgL;
    sums.model += k * model;
    n++;
    mu += m;
    muL += mL;
    muModel += mModel;
    F += f;
  }
  const ms = {};
  const total = {};
  for (const key of ['iso', 'dipole', 'dipole-L', 'P2-L', 'P4-L', 'hg', 'hg-L', 'model']) {
    ms[key] = sums[key] / sums.exact - 1;
    total[key] = (sums.ss + sums[key]) / (sums.ss + sums.exact) - 1;
  }
  return { samples: n, check: sums.uniform / sums.exact - 1, msShare: sums.exact / (sums.ss + sums.exact), ms, total, mean: { mu: mu / n, muL: muL / n, muModel: muModel / n, F: F / n }, sums };
}

// --- main ---------------------------------------------------------------------------------------------------------------

if (isMainThread) {
  const names = option('scenes', 'bunny-thin-hg,bunny-thin,bunny-absorbing-hg,bunny-absorbing').split(',');
  const [W, H] = option('size', '96x54').split('x').map(Number);
  const paths = Number(option('paths', 64));
  const workers = Number(option('workers', 12));
  const seed = Number(option('seed', 1));
  const outDir = option('out', path.join(ROOT, 'artifacts', 'k6-dipole-oracle'));
  mkdirSync(outDir, { recursive: true });
  const cache = new Map();
  const results = {};
  for (const name of names) {
    const scene = sceneDef(name);
    const started = Date.now();
    if (!cache.has(scene.asset)) {
      const medium = await loadAsset(scene.asset);
      cache.set(scene.asset, { medium, majorants: buildMajorants(medium) });
    }
    const { medium, majorants } = cache.get(scene.asset);
    const side = Math.max(...[0, 1, 2].map((a) => medium.hi[a] - medium.lo[a]));
    const sigma = (scene.extinction / medium.mean / side); // per world unit per density unit (vdbReferenceSigma)
    const cam = camera(medium.lo, medium.hi);
    const all = Array.from({ length: W * H }, (_, i) => i);
    const parts = Array.from({ length: workers }, (_, k) => all.filter((_, i) => i % workers === k));
    const chunks = await Promise.all(
      parts.map(
        (pixels) =>
          new Promise((resolve, reject) => {
            const worker = new Worker(fileURLToPath(import.meta.url), {
              workerData: { medium, majorants, scene, cam: { eye: cam.eye }, pixels, size: [W, H], paths, seed, sigma },
            });
            worker.once('message', resolve);
            worker.once('error', reject);
          }),
      ),
    );
    const rec = new Float64Array(chunks.reduce((s, c) => s + c.rec.length, 0));
    const positions = new Float64Array(chunks.reduce((s, c) => s + c.pos.length, 0));
    let offset = 0;
    let offsetPos = 0;
    for (const c of chunks) {
      rec.set(c.rec, offset);
      positions.set(c.pos, offsetPos);
      offset += c.rec.length;
      offsetPos += c.pos.length;
    }
    writeFileSync(path.join(outDir, `${name}-s${seed}-p${paths}.bin`), Buffer.from(rec.buffer));
    if (process.argv.includes('--positions')) writeFileSync(path.join(outDir, `${name}-s${seed}-p${paths}.pos.bin`), Buffer.from(positions.buffer));
    const r = estimates(rec, scene);
    // the error of each bias: 8 interleaved subsets of the samples, std of their biases / √8
    const groups = 8;
    const parts8 = Array.from({ length: groups }, (_, g) => {
      const idx = [];
      for (let i = g; i < r.samples; i += groups) idx.push(i);
      const sub = new Float64Array(idx.length * REC);
      idx.forEach((s, j) => sub.set(rec.subarray(s * REC, s * REC + REC), j * REC));
      return estimates(sub, scene);
    });
    const spread = (pick) => {
      const v = parts8.map(pick);
      const m = v.reduce((x, y) => x + y, 0) / groups;
      return Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / (groups - 1) / groups);
    };
    r.msError = Object.fromEntries(Object.keys(r.ms).map((k) => [k, spread((e) => e.ms[k])]));
    r.totalError = Object.fromEntries(Object.keys(r.total).map((k) => [k, spread((e) => e.total[k])]));
    results[name] = r;
    const pct = (v) => `${(100 * v).toFixed(1)}`.padStart(7);
    console.log(
      `${name.padEnd(22)} n ${String(r.samples).padStart(5)}  MS share ${pct(r.msShare)} %  μ ${r.mean.mu.toFixed(3)} μL ${r.mean.muL.toFixed(3)} μmodel ${r.mean.muModel.toFixed(3)}  check ${pct(r.check)} %  ${((Date.now() - started) / 1000).toFixed(0)} s`,
    );
    console.log(`  MS bias %    ${Object.entries(r.ms).map(([k, v]) => `${k} ${pct(v)} ±${(100 * r.msError[k]).toFixed(1)}`).join('  ')}`);
    console.log(`  frame bias % ${Object.entries(r.total).map(([k, v]) => `${k} ${pct(v)} ±${(100 * r.totalError[k]).toFixed(1)}`).join('  ')}`);
    writeFileSync(path.join(outDir, `oracle-s${seed}-p${paths}.json`), JSON.stringify({ size: [W, H], paths, seed, results }, null, 1));
  }
}
