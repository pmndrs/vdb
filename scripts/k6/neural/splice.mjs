// K7.4d-a: splices a part made with `dataset.mjs --kinds=…` (only scenes of some kinds, e.g. with --cubic, which changes
// only the kinds whose box is not a cube) into a dataset of the same scenes made without it. Every scene the part holds
// takes the part's samples (their number may differ: a cubic grid has fewer voxels to pick from); the others keep the
// base's. The scenes stay in the base's order. Procedural data only (D35 (2)).
// Run: node scripts/k6/neural/splice.mjs <base.bin> <part.bin>[,<part.bin>…] <out.bin>
import { readFileSync, writeFileSync } from 'node:fs';
import { neuralInputs } from './features.mjs';
import { mediumKinds } from './media.mjs';

const [basePath, partPaths, outPath] = process.argv.slice(2);
const meta = (path) => JSON.parse(readFileSync(`${path}.json`, 'utf8'));
const floats = (path) => {
  const bytes = readFileSync(path);

  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
};
const baseMeta = meta(basePath);
const n = baseMeta.sampleFloats;
// the runs of one scene in a dataset, in order: [scene, kind, samples]
const runs = (data) => {
  const out = [];

  for (let i = 0; i < data.length / n; ) {
    const scene = data[i * n + neuralInputs + 5];
    let end = i;

    while (end < data.length / n && data[end * n + neuralInputs + 5] === scene) end++;

    out.push([scene, data[i * n + neuralInputs + 6], data.subarray(i * n, end * n)]);
    i = end;
  }

  return out;
};
const replacement = new Map();

for (const path of partPaths.split(',')) {
  const partMeta = meta(path);

  if (partMeta.sampleFloats !== n || partMeta.seed !== baseMeta.seed) throw new Error(`${path}: another seed or sample layout`);

  for (const run of runs(floats(path))) replacement.set(run[0], run);
}

const chunks = [];
const kinds = new Set();
let replaced = 0;

for (const run of runs(floats(basePath))) {
  const other = replacement.get(run[0]);

  if (other && other[1] !== run[1]) throw new Error(`scene ${run[0]}: another kind in the part`);
  if (other) {
    kinds.add(mediumKinds[other[1]]);
    replaced++;
  }

  chunks.push((other ?? run)[2]);
}

if (replaced !== replacement.size) throw new Error(`${replacement.size - replaced} scenes of the parts are not in the base`);

const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
const out = new Float32Array(total);
let offset = 0;

for (const chunk of chunks) {
  out.set(chunk, offset);
  offset += chunk.length;
}

writeFileSync(outPath, Buffer.from(out.buffer));
writeFileSync(`${outPath}.json`, JSON.stringify({ ...baseMeta, samples: total / n, spliced: { parts: partPaths.split(',').map((p) => p.split('/').pop()), scenes: replaced, kinds: [...kinds] } }, null, 2));
console.log(`${replaced} of ${chunks.length} scenes replaced (${[...kinds].join(', ')}), ${total / n} samples -> ${outPath}`);
