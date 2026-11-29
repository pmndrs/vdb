// K6.Nb2-d / K6.Nb2-b-a: RESEARCH ONLY. The scenes and media of dipole-oracle.mjs and bunny-decompose.mjs (one definition
// for both). Our code (MIT). The assets (his bunny, the WDAS cloud quarter, openvdb.org's smoke) are read for EVALUATION
// ONLY: nothing derived from them is trained on, shipped or committed beyond numbers in docs (D35 (2)).
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createMedium } from './media.mjs';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
export const DUAL = { g1: 0.8, g2: -0.3, w: 0.2 };
export const HG = { g1: 0.8, g2: 0.8, w: 0 };

/** A report scene (k6-scenes.ts, sun only) or a procedural one: `<base>[-hg]`. */
export function sceneDef(name) {
  const isHg = name.endsWith('-hg');
  const base = isHg ? name.slice(0, -3) : name;
  const phase = isHg ? HG : DUAL;
  if (base === 'bunny-thin') return { name, asset: 'bunny', extinction: 5, albedo: 1, phase };
  if (base === 'bunny-absorbing') return { name, asset: 'bunny', extinction: 100, albedo: 0.5, phase };
  if (base === 'wdas') return { name, asset: 'wdas', extinction: 40, albedo: 1, phase };
  if (base === 'smoke') return { name, asset: 'smoke', extinction: 40, albedo: 1, phase };
  const m = /^proc-([a-z]+)-(\d+)-([\d.]+)(?:-a([\d.]+))?$/.exec(base);
  if (m) return { name, asset: `proc-${m[1]}-${m[2]}`, extinction: Number(m[3]), albedo: m[4] ? Number(m[4]) : 1, phase };
  throw new Error(`unknown scene ${name}`);
}

/** A medium: density (normalised, Float32 over a SharedArrayBuffer, x fastest), its texel dims, world box and mean. */
export async function loadAsset(asset) {
  const shared = (n) => new Float32Array(new SharedArrayBuffer(n * 4));
  if (asset === 'bunny') {
    const t = await import(path.join(ROOT, 'packages/vdb/dist/tools/index.js'));
    const v = t.wvdbDenseVolume(t.readWvdb(new Uint8Array(readFileSync(path.join(ROOT, 'fixtures/k3/bunny_cloud.wvdb')))));
    const dims = [...v.density.dimensions];
    const density = shared(dims[0] * dims[1] * dims[2]);
    for (let i = 0; i < density.length; i++) density[i] = v.density.data[i * v.density.texelBytes] / 255;
    return { dims, lo: [...v.bbox[0]], hi: [...v.bbox[1]], mean: v.meanDensity, density };
  }
  if (asset === 'wdas' || asset === 'smoke') {
    // the sparse image as k6-scenes.ts loads it (k6LoadAsset), resampled at its own voxels over its index box
    const t = await import(path.join(ROOT, 'packages/vdb/dist/tools/internal.js'));
    const { readImageHeader } = await import(path.join(ROOT, 'packages/vdb/dist/core/pool/image-header.js'));
    const bytes = readFileSync(path.join(ROOT, asset === 'wdas' ? 'fixtures/wdas/wdas_cloud_quarter_fp8.nvdb' : 'fixtures/vdb-samples/smoke.vdb'));
    const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
    const image = asset === 'wdas' ? t.NvdbFile.fromArrayBuffer(buffer).gridImage(0) : t.buildFromVdb(t.parseVdb(buffer).grids.find((g) => g.valueType === 'float'));
    const h = readImageHeader(image);
    const dims = [0, 1, 2].map((k) => h.indexBBoxMax[k] - h.indexBBoxMin[k] + 1);
    const vs = h.voxelSize[0];
    const lo = [0, 1, 2].map((k) => (h.indexBBoxMin[k] - 0.5) * vs + h.vecD[k]);
    const hi = [0, 1, 2].map((k) => (h.indexBBoxMax[k] + 0.5) * vs + h.vecD[k]);
    const stats = t.vdbSparseDensityStats(image, false);
    const dense = t.vdbResampleDense(image, { bbox: [lo, hi], dimensions: dims, filter: 'point' }).values;
    const density = shared(dims[0] * dims[1] * dims[2]);
    // vdbResampleDense's lattice is x fastest (x + y·X + z·X·Y), as the tracer reads it. K6.Nb2-b-a: until this fix
    // dipole-oracle.mjs transposed it as if x-major, so K6.Nb2-d's `wdas` rows traced a scrambled medium (its covered
    // pixels were 1.8× the reference's and its single-scattering share 20.6 % against the report reference's 12.7 %).
    density.set(dense);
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
