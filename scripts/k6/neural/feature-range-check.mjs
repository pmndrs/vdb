// K7.4d-a (issue #66): RESEARCH ONLY. Why does a network miss a dumped scene's fluence in that scene's own grid medium?
// Our code (MIT). The dumps are of his bunny, the WDAS cloud and openvdb.org's smoke: EVALUATION ONLY (D35 (2)); the
// dataset is procedural.
//
// For every read voxel of a dump (bunny-decompose.mjs dump / targets / gridtargets) this computes the network's inputs
// (the K6.3 chain, or with --chain the cubic chain of `mlpFeatures: 'cubic'`), then looks the voxel up in a training
// dataset (dataset.mjs) by its inputs: the k nearest training samples in standardised input space. Three readings:
//   out of range   the share of voxels whose input lies outside the training set's [0.5 %, 99.5 %] range, per input, and
//                  the neighbour distance against the distance training samples have to their own neighbours;
//   neighbours     Σ neighbour targets / Σ the scene's own target: what the training data says for those inputs. Near 1:
//                  the inputs carry the answer, and a network that misses it under-fits there. Off by the network's
//                  error: media with the same inputs have another fluence, so the inputs lack something;
//   network        the network at the voxel and at its neighbours against their targets.
//
//   node scripts/k6/neural/feature-range-check.mjs <label> <train.mjs --json network> <dataset.bin> [--chain] [--k=64]
//     [--train=400000] (training samples searched, evenly spaced) [--voxels=3000] (read voxels, the heaviest first)
//     [--kinds=blobs,shape] (search only those medium kinds)
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as F from './features.mjs';
import { mediumKinds } from './media.mjs';
import { sceneDef } from './oracle-assets.mjs';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const [label, netPath, datasetPath] = process.argv.slice(2).filter((x) => !x.startsWith('--'));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
const K = Number(option('k', 64));
const TRAIN = Number(option('train', 400000));
const VOXELS = Number(option('voxels', 3000));
const chain = process.argv.includes('--chain');
// --kinds=blobs,shape: search only training samples of these medium kinds (do lookalikes of one kind have the scene's fluence?)
const onlyKinds = option('kinds', '') ? option('kinds', '').split(',').map((name) => mediumKinds.indexOf(name)) : null;
const OUT = path.join(root, 'artifacts/k6-neural/decompose');
const dump = JSON.parse(readFileSync(path.join(OUT, `${label}-dump.json`), 'utf8'));
const data = JSON.parse(readFileSync(path.join(OUT, `${label}-targets.json`), 'utf8'));
const scene = sceneDef(data.scene);
const pairs = (b64) => {
  const bytes = Buffer.from(b64, 'base64');
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
};
const json = JSON.parse(readFileSync(netPath, 'utf8'));
if (json.spec.extra !== 'none') throw new Error('networks without extra inputs only');
const net = F.createNetwork(F.neuralInputs, F.neuralHidden);
let at = 0;
for (const key of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) {
  net[key].set(json.weights.slice(at, at + net[key].length));
  at += net[key].length;
}
const cache = { h1: new Float32Array(F.neuralHidden), h2: new Float32Array(F.neuralHidden) };
const run = (inputs) => Math.exp(Math.min(F.runNetwork(net, inputs, cache), 4));
const N = F.neuralInputs;

// --- the scene's read voxels: inputs, the network, the trainer's target in the dumped grid medium -------------------
const r = dump.resolution;
const grid = { resolution: r, voxel: dump.voxel, min: dump.min, size: dump.size, unit: Math.max(...dump.voxel) };
const gridData = pairs(dump.grid);
const march = F.buildMips(grid, gridData);
const feature = chain ? F.buildCubicMips(grid, gridData) : march;
const reach = dump.reach && dump.reach.shift !== 0 ? dump.reach : null;
const ph = scene.phase;
const ms = 1 - ((1 - ph.w) * ph.g1 + ph.w * ph.g2);
const sun = [100, 200, 100];
const toLight = sun.map((v) => v / Math.hypot(...sun));
const depths = [0, 0, 0];
const voxels = data.voxels
  .filter((v) => v.gridMedium !== undefined)
  .sort((a, b) => b.weight - a.weight)
  .slice(0, VOXELS)
  .map((v) => {
    const world = v.ijk.map((x, a) => dump.min[a] + (x + 0.5) * dump.voxel[a]);
    const inputs = new Float32Array(N);
    F.marchShadow(grid, march, world, toLight, ms, depths);
    F.getFeatures(grid, feature, world, toLight, depths, inputs, reach);
    return { w: v.weight, target: v.gridMedium, inputs, net: run(inputs) };
  });
const share = voxels.reduce((s, v) => s + v.w, 0) / data.voxels.filter((v) => v.gridMedium !== undefined).reduce((s, v) => s + v.weight, 0);

// --- the training set ------------------------------------------------------------------------------------------------
const meta = JSON.parse(readFileSync(`${datasetPath}.json`, 'utf8'));
const floats = meta.sampleFloats;
const bytes = readFileSync(datasetPath);
const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const total = all.length / floats;
// the samples searched: evenly spaced, of the kinds asked for
const picked = [];
for (let i = 0; i < total; i++) if (!onlyKinds || onlyKinds.includes(all[i * floats + F.neuralInputs + 6])) picked.push(i);
const stride = Math.max(1, Math.floor(picked.length / TRAIN));
const n = Math.floor(picked.length / stride);
const X = new Float32Array(n * N);
const T = new Float32Array(n);
const P = new Float32Array(n);
const kindOf = new Uint8Array(n);
const mean = new Float64Array(N);
const dev = new Float64Array(N);
for (let i = 0; i < n; i++) {
  const o = picked[i * stride] * floats;
  for (let k = 0; k < N; k++) {
    X[i * N + k] = all[o + k];
    mean[k] += all[o + k];
  }
  T[i] = all[o + N];
  kindOf[i] = all[o + N + 6];
  P[i] = run(all.subarray(o, o + N));
}
for (let k = 0; k < N; k++) mean[k] /= n;
for (let i = 0; i < n; i++) for (let k = 0; k < N; k++) dev[k] += (X[i * N + k] - mean[k]) ** 2;
for (let k = 0; k < N; k++) dev[k] = Math.sqrt(dev[k] / n) || 1;
for (let i = 0; i < n; i++) for (let k = 0; k < N; k++) X[i * N + k] = (X[i * N + k] - mean[k]) / dev[k];
// per-input [0.5 %, 99.5 %] of the training set (a 20 000-sample sketch)
const ranges = [];
for (let k = 0; k < N; k++) {
  const col = [];
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 20000))) col.push(X[i * N + k] * dev[k] + mean[k]);
  col.sort((a, b) => a - b);
  ranges.push([col[Math.floor(col.length * 0.005)], col[Math.floor(col.length * 0.5)], col[Math.floor(col.length * 0.995)]]);
}

// the k nearest training samples of a standardised input vector (skip: one index to leave out)
const q = new Float32Array(N);
const best = new Float64Array(K);
const bestAt = new Int32Array(K);
const nearest = (inputs, skip = -1) => {
  for (let k = 0; k < N; k++) q[k] = (inputs[k] - mean[k]) / dev[k];
  best.fill(Infinity);
  let worst = 0;
  for (let i = 0; i < n; i++) {
    if (i === skip) continue;
    let d = 0;
    const o = i * N;
    for (let k = 0; k < N && d < best[worst]; k++) {
      const e = X[o + k] - q[k];
      d += e * e;
    }
    if (d < best[worst]) {
      best[worst] = d;
      bestAt[worst] = i;
      worst = 0;
      for (let j = 1; j < K; j++) if (best[j] > best[worst]) worst = j;
    }
  }
  let target = 0;
  let predicted = 0;
  let distance = 0;
  const kinds = new Array(mediumKinds.length).fill(0);
  for (let j = 0; j < K; j++) {
    target += T[bestAt[j]];
    predicted += P[bestAt[j]];
    distance += Math.sqrt(best[j] / N);
    kinds[kindOf[bestAt[j]]]++;
  }
  return { target: target / K, predicted: predicted / K, distance: distance / K, kinds };
};

// the distance training samples have to their own neighbours (500 of them)
let own = 0;
const ownCount = 500;
const raw = new Float32Array(N);
for (let j = 0; j < ownCount; j++) {
  const i = Math.floor(((j + 0.5) / ownCount) * n);
  for (let k = 0; k < N; k++) raw[k] = X[i * N + k] * dev[k] + mean[k];
  own += nearest(raw, i).distance;
}
own /= ownCount;

const sums = { w: 0, target: 0, net: 0, knnTarget: 0, knnNet: 0, distance: 0, far: 0 };
const kinds = new Array(mediumKinds.length).fill(0);
const outside = new Array(N).fill(0);
for (const v of voxels) {
  const near = nearest(v.inputs);
  sums.w += v.w;
  sums.target += v.w * v.target;
  sums.net += v.w * v.net;
  sums.knnTarget += v.w * near.target;
  sums.knnNet += v.w * near.predicted;
  sums.distance += v.w * near.distance;
  if (near.distance > 2 * own) sums.far += v.w;
  near.kinds.forEach((c, i) => (kinds[i] += (v.w * c) / K));
  for (let k = 0; k < N; k++) if (v.inputs[k] < ranges[k][0] - 1e-3 || v.inputs[k] > ranges[k][2] + 1e-3) outside[k] += v.w;
}
const pct = (x) => `${x >= 0 ? '+' : ''}${(100 * x).toFixed(1)}`;
console.log(`${label} (${data.scene}; voxel ${dump.voxel.join(' x ')}; ${chain ? 'cubic chain' : 'K6.3 chain'}; ${path.basename(netPath)}; ${voxels.length} read voxels = ${(100 * share).toFixed(0)} % of the read weight; ${n} training samples of ${path.basename(datasetPath)}${onlyKinds ? ` (${option('kinds', '')} only)` : ''}, k ${K})`);
console.log(`network vs the scene's grid-medium target:                 ${pct(sums.net / sums.target - 1)} %`);
console.log(`neighbours' targets vs the scene's grid-medium target:     ${pct(sums.knnTarget / sums.target - 1)} %   (what the training data says for these inputs)`);
console.log(`network at the neighbours vs the neighbours' targets:      ${pct(sums.knnNet / sums.knnTarget - 1)} %   (the fit where the training data is)`);
console.log(`network at the voxels vs the neighbours' targets:          ${pct(sums.net / sums.knnTarget - 1)} %`);
console.log(`neighbour distance (RMS per input, in training σ): ${(sums.distance / sums.w).toFixed(3)}; training samples to their own neighbours: ${own.toFixed(3)}; read weight farther than twice that: ${(100 * sums.far / sums.w).toFixed(1)} %`);
console.log(`neighbour kinds (read-weighted %): ${mediumKinds.map((name, i) => `${name} ${(100 * kinds[i] / sums.w).toFixed(0)}`).join(', ')}`);
const names = [...Array.from({ length: 6 }, (_, k) => `local ${k}`), ...Array.from({ length: 6 }, (_, k) => `toward ${k}`), ...Array.from({ length: 6 }, (_, k) => `away ${k}`), 'direct depth', 'albedo'];
console.log('| input | training 0.5 % / median / 99.5 % | scene read-weighted mean | read weight outside the range % |');
console.log('|---|---|---|---|');
for (let k = 0; k < N; k++) {
  const m = voxels.reduce((s, v) => s + v.w * v.inputs[k], 0) / sums.w;
  console.log(`| ${names[k]} | ${ranges[k].map((x) => x.toFixed(2)).join(' / ')} | ${m.toFixed(2)} | ${(100 * outside[k] / sums.w).toFixed(1)} |`);
}
