// K6.N: compares the 'neural' networks on the held-out scenes of a dataset (scene index % 10 = 0, or any scenes a
// dataset from another seed holds): ours, optionally his (K6.N history: --his=<ts file>, e.g. from git show 070aae6:packages/vdb/src/tools/frame/neural-weights.ts) and the diffusion / octave modes, against the
// path-traced scattered light. Our code (MIT).
// Run: node scripts/k6/neural/eval.mjs [dataset] [--weights=<ts file>] [--his=<ts file>] [--all]   (--all: every scene, e.g. a fresh seed)
// K6.Nb: --features=grid|world (the inputs the --weights / --his modules read: his grid reaches or the 'world' reaches of a
// K6.Nb dataset), --net=<label>=<json> (repeatable: a train.mjs --json network with its own input spec), --by=kind|g
// (rows per medium kind, or per g bin of a --g=random dataset), --json-out=<path> (the table as JSON), --scenes=<n> (scenes < n only).
// K6.Nb2: --by=albedo (rows per albedo input bin, dense: level-1 local input log(1 + σ 2h) > log 2), --by=phase (HG or
// dual-lobe by the back weight w of a --phase=dual-random dataset; the report scenes' (0.8, −0.3, 0.2) has its own row).
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createNetwork, neuralHidden, neuralInputs, readNetworkModule, runNetwork } from './features.mjs';
import { inputSpec, loadSampleInputs } from './inputs.mjs';
import { mediumKinds } from './media.mjs';

const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=').slice(1).join('=') ?? fallback;
const options = (name) => process.argv.filter((a) => a.startsWith(`--${name}=`)).map((a) => a.split('=').slice(1).join('='));
const root = fileURLToPath(new URL('../../../', import.meta.url));
const datasetPath = positional[0] ?? `${root}artifacts/k6-neural/dataset.bin`;
const oursPath = option('weights', `${root}packages/vdb/src/tools/frame/neural-weights.ts`);
const hisPath = option('his', null);
const all = process.argv.includes('--all');
const by = option('by', 'kind');
const sceneLimit = Number(option('scenes', Infinity));
const moduleSpec = inputSpec(option('features', 'grid'), 'none');
let meta = {};

try {
  meta = JSON.parse(readFileSync(`${datasetPath}.json`, 'utf8'));
} catch {
  // a K6.N dataset without its JSON: 27 floats
}

const floats = meta.sampleFloats ?? neuralInputs + 7;

// K6.Nb: a train.mjs --json network (his vec4 layout, scaling folded in) with its input spec
const readJsonNetwork = (path) => {
  const json = JSON.parse(readFileSync(path, 'utf8'));
  const spec = inputSpec(json.spec.features, json.spec.extra);
  const network = createNetwork(spec.inputs, neuralHidden);
  let offset = 0;

  for (const key of ['w1', 'b1', 'w2', 'b2', 'w3', 'b3']) {
    network[key].set(json.weights.slice(offset, offset + network[key].length));
    offset += network[key].length;
  }

  return { network, spec };
};

const buffer = readFileSync(datasetPath);
const data = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
const count = data.length / floats;
const networks = {
  ours: { network: readNetworkModule(readFileSync(oursPath, 'utf8'), neuralInputs), spec: moduleSpec },
  ...(hisPath ? { his: { network: readNetworkModule(readFileSync(hisPath, 'utf8'), neuralInputs), spec: moduleSpec } } : {}),
};

for (const entry of options('net')) {
  const [label, path] = entry.split('=');

  networks[label] = readJsonNetwork(path);
}

const gBins = [-0.5, 0, 0.3, 0.6, 0.75, 0.85, 0.96];
// K6.Nb2: albedo bins (from the albedo input a = 1 − x², x = √(absorption / extinction) at level 1) × dense or not
const albedoBins = [0, 0.4, 0.6, 0.8, 0.97, 1.01];
const albedoNames = albedoBins.slice(0, -1).flatMap((a, i) => [`a ${a}..${Math.min(albedoBins[i + 1], 1)} dense`, `a ${a}..${Math.min(albedoBins[i + 1], 1)} thin`]);
const phaseNames = ['HG g < 0.6', 'HG g >= 0.6', 'dual w < 0.15', 'dual w 0.15..0.3', 'dual w >= 0.3', 'dual ~(0.8, -0.3, 0.2)'];
const rowNames = by === 'g' ? gBins.slice(0, -1).map((g, i) => `g ${g}..${gBins[i + 1]}`) : by === 'albedo' ? albedoNames : by === 'phase' ? phaseNames : mediumKinds;
const rowOf = (offset) => {
  if (by === 'albedo') {
    const x = data[offset + 3 * 6 + 1];
    const albedo = 1 - x * x;
    const bin = Math.max(0, albedoBins.findIndex((edge, i) => albedo >= edge && albedo < albedoBins[i + 1]));

    return 2 * bin + (data[offset + 1] > Math.LN2 ? 0 : 1);
  }
  if (by === 'phase') {
    if (floats < neuralInputs + 7 + 3 + neuralInputs + 3) return data[offset + neuralInputs + 7] < 0.6 ? 0 : 1;
    const at = offset + neuralInputs + 7 + 3 + neuralInputs;
    const [g1, g2, w] = [data[at], data[at + 1], data[at + 2]];
    if (!(w > 0)) return g1 < 0.6 ? 0 : 1;
    if (Math.abs(g1 - 0.8) < 0.1 && Math.abs(g2 + 0.3) < 0.15 && Math.abs(w - 0.2) < 0.08) return 5;
    return w < 0.15 ? 2 : w < 0.3 ? 3 : 4;
  }
  if (by !== 'g') return data[offset + neuralInputs + 6];
  const g = data[offset + neuralInputs + 7];

  return Math.max(0, gBins.findIndex((edge, i) => g >= edge && g < gBins[i + 1]));
};
const rows = [...rowNames, 'all'].map(() => ({ count: 0, target: 0, noise: 0, err: {}, bias: {} }));
const modes = [...Object.keys(networks), 'diffusion', 'octaves'];
const raw = new Float32Array(64);
const cache = { h1: new Float32Array(neuralHidden), h2: new Float32Array(neuralHidden) };

for (let i = 0; i < count; i++) {
  const offset = i * floats;

  if ((!all && data[offset + neuralInputs + 5] % 10 !== 0) || data[offset + neuralInputs + 5] >= sceneLimit) {
    continue;
  }

  const target = data[offset + neuralInputs];
  const values = {
    diffusion: data[offset + neuralInputs + 2],
    octaves: data[offset + neuralInputs + 3],
  };

  for (const [label, { network, spec }] of Object.entries(networks)) {
    if (spec.features === 'world' && floats <= neuralInputs + 7) throw new Error(`${label}: 'world' inputs need a K6.Nb dataset`);
    values[label] = Math.exp(Math.min(runNetwork(network, loadSampleInputs(data, offset, spec, raw, floats), cache), 4));
  }

  for (const row of [rows[rowOf(offset)], rows[rows.length - 1]]) {
    row.count++;
    row.target += target;
    row.noise += Math.sqrt(data[offset + neuralInputs + 1]) * Math.sqrt(2 / Math.PI);

    for (const mode of modes) {
      row.err[mode] = (row.err[mode] ?? 0) + Math.abs(values[mode] - target);
      row.bias[mode] = (row.bias[mode] ?? 0) + values[mode] - target;
    }
  }
}

const cell = (row, mode) => `${((100 * row.err[mode]) / row.target).toFixed(1).padStart(5)}% ${((100 * row.bias[mode]) / row.target).toFixed(1).padStart(6)}%`;
const table = {};

console.log(`${all ? 'all scenes' : 'held-out scenes (index % 10 = 0)'} of ${datasetPath}: relative mean abs error, relative bias`);
[...rowNames, 'all'].forEach((name, k) => {
  const row = rows[k];

  if (row.count) {
    console.log(
      `${name.padEnd(by === 'albedo' || by === 'phase' ? 24 : 12)} ${String(row.count).padStart(6)}  ${modes.map((m) => `${m} ${cell(row, m)}`).join('   ')}   noise ${((100 * row.noise) / row.target).toFixed(1)}%`,
    );
    table[name] = Object.fromEntries(modes.map((m) => [m, { error: row.err[m] / row.target, bias: row.bias[m] / row.target }]));
    table[name].count = row.count;
    table[name].noise = row.noise / row.target;
  }
});

const jsonOut = option('json-out', null);

if (jsonOut) {
  writeFileSync(jsonOut, JSON.stringify({ dataset: datasetPath, all, by, table }, null, 2));
}
