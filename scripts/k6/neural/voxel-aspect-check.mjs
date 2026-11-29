// K7.4d (issue #16): RESEARCH ONLY. Does a non-cubic shadow-grid voxel explain a network's fit error on a dumped scene?
// Our code (MIT). The dumps are of his bunny, the WDAS cloud and openvdb.org's smoke: EVALUATION ONLY (D35 (2)).
//
// The network's level inputs are log(1 + mean sigma * h 2^k) with h the LARGEST voxel side of the last cascade, but its
// mip boxes are 2^k VOXELS on each axis: with voxels (1, 2, 1) a box is half as wide on two axes as the input's length
// says. This runs a network on the dumped grid as it is and on the same medium regridded to cubic voxels of the largest
// side (box means: the voxel sides are powers of two, so that is an anisotropic mip), at the same world positions, and
// compares both with the trainer's own target in the dumped grid medium (bunny-decompose.mjs `gridtargets`).
//
//   node scripts/k6/neural/voxel-aspect-check.mjs <label> <train.mjs --json network | shipped>
//     (artifacts/k6-neural/decompose/<label>-dump.json and <label>-targets.json of bunny-decompose.mjs)
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as F from './features.mjs';
import { sceneDef } from './oracle-assets.mjs';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const [label, netPath] = process.argv.slice(2).filter((x) => !x.startsWith('--'));
const OUT = path.join(root, 'artifacts/k6-neural/decompose');
const dump = JSON.parse(readFileSync(path.join(OUT, `${label}-dump.json`), 'utf8'));
const data = JSON.parse(readFileSync(path.join(OUT, `${label}-targets.json`), 'utf8'));
const scene = sceneDef(data.scene);
const pairs = (b64) => {
  const bytes = Buffer.from(b64, 'base64');
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
};
// <net>: a train.mjs --json network without extra inputs, or `shipped` (packages/vdb/src/tools/frame/neural-weights.ts).
let net;
if (netPath === 'shipped') {
  net = F.readNetworkModule(readFileSync(path.join(root, 'packages/vdb/src/tools/frame/neural-weights.ts'), 'utf8'));
} else {
  const json = JSON.parse(readFileSync(netPath, 'utf8'));
  if (json.spec.extra !== 'none') throw new Error('networks without extra inputs only');
  net = F.createNetwork(F.neuralInputs, F.neuralHidden);
  let offset = 0;
  for (const key of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) {
    net[key].set(json.weights.slice(offset, offset + net[key].length));
    offset += net[key].length;
  }
}
// the shipped network was trained for Henyey-Greenstein g 0.8: its own target is the grid medium with that phase
const targetKey = process.argv.includes('--training-target') || netPath === 'shipped' ? 'gridMediumTraining' : 'gridMedium';
const r = dump.resolution;
const unit = Math.max(...dump.voxel);
const gridA = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit };
const dataA = pairs(dump.grid);
const levelsA = F.buildMips(gridA, dataA);
// cubic: voxels of the largest side from the same corner; a cubic voxel is the mean of the dumped voxels inside it
const f = dump.voxel.map((v) => Math.round(unit / v));
const gridB = { resolution: r, voxel: [unit, unit, unit], min: dump.min, size: [unit * r, unit * r, unit * r], unit };
const dataB = new Float32Array(r * r * r * 2);
for (let z = 0; z < r; z++)
  for (let y = 0; y < r; y++)
    for (let x = 0; x < r; x++) {
      let e = 0;
      let a = 0;
      for (let dz = 0; dz < f[2]; dz++)
        for (let dy = 0; dy < f[1]; dy++)
          for (let dx = 0; dx < f[0]; dx++) {
            const sx = x * f[0] + dx;
            const sy = y * f[1] + dy;
            const sz = z * f[2] + dz;
            if (sx >= r || sy >= r || sz >= r) continue;
            const i = (sx + (sy + sz * r) * r) * 2;
            e += dataA[i];
            a += dataA[i + 1];
          }
      const n = f[0] * f[1] * f[2];
      const i = (x + (y + z * r) * r) * 2;
      dataB[i] = e / n;
      dataB[i + 1] = a / n;
    }
const levelsB = F.buildMips(gridB, dataB);
const ph = scene.phase;
const ms = 1 - ((1 - ph.w) * ph.g1 + ph.w * ph.g2);
const norm = (v) => {
  const l = Math.hypot(...v);
  return v.map((x) => x / l);
};
const toLight = norm([100, 200, 100]);
const features = new Float32Array(F.neuralInputs);
const depths = [0, 0, 0];
const cache = { h1: new Float32Array(F.neuralHidden), h2: new Float32Array(F.neuralHidden) };
// the kernel's 'world' reaches when the dump has them (a grid finer than 64: bunny-decompose.mjs does the same)
const reach = dump.reach && dump.reach.shift !== 0 ? dump.reach : null;
const run = (grid, levels, world, depthOverride) => {
  F.marchShadow(grid, levels, world, toLight, ms, depths);
  const d0 = depths[0];
  if (depthOverride !== undefined) depths[0] = depthOverride;
  F.getFeatures(grid, levels, world, toLight, depths, features, reach);
  return { value: Math.exp(Math.min(F.runNetwork(net, features, cache), 4)), depth: d0 };
};
const rows = [];
for (const v of data.voxels) {
  if (v.gridMedium === undefined) continue;
  const world = v.ijk.map((x, a) => dump.min[a] + (x + 0.5) * dump.voxel[a]);
  const A = run(gridA, levelsA, world);
  const B = run(gridB, levelsB, world);
  const C = run(gridB, levelsB, world, A.depth); // cubic level inputs, the dumped grid's direct depth
  rows.push({ w: v.weight, tau: -Math.log(Math.max(v.direct, 1e-9)), a: A.value, b: B.value, c: C.value, t: v[targetKey], cell: v.cell, da: A.depth, db: B.depth });
}
const pct = (x) => `${x >= 0 ? '+' : ''}${(100 * x).toFixed(1)}`;
const sum = (set, k) => set.reduce((s, x) => s + x.w * (typeof k === 'function' ? k(x) : x[k]), 0);
console.log(`${label} (${data.scene}; voxel ${dump.voxel.join(' x ')}, cubic ${unit}; ${path.basename(netPath)}; ${rows.length} voxels, read-weighted)`);
console.log('| class | read share % | as dumped vs grid-medium target % | cubic voxels vs target % | cubic levels, dumped direct depth vs target % | cubic / dumped % | direct depth cubic / dumped % |');
console.log('|---|---|---|---|---|---|---|');
const total = sum(rows, () => 1);
for (const [name, pick] of [['all', () => true], ['tau < 1', (x) => x.tau < 1], ['1 <= tau < 3', (x) => x.tau >= 1 && x.tau < 3], ['tau >= 3', (x) => x.tau >= 3]]) {
  const set = rows.filter(pick);
  if (!set.length) continue;
  console.log(`| ${name} | ${(100 * sum(set, () => 1) / total).toFixed(1)} | ${pct(sum(set, 'a') / sum(set, 't') - 1)} | ${pct(sum(set, 'b') / sum(set, 't') - 1)} | ${pct(sum(set, 'c') / sum(set, 't') - 1)} | ${pct(sum(set, 'b') / sum(set, 'a') - 1)} | ${pct(sum(set, 'db') / Math.max(sum(set, 'da'), 1e-9) - 1)} |`);
}
