// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0): scripts/neural-indirect/train.mjs.
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see packages/vdb/THIRD_PARTY_NOTICES.md).
// Changes (K6.N): writes a TS data module (tools/frame/neural-weights.ts) and a JSON, held-out scenes by index, seed and epochs on the command line, a lr/width option, a per-kind report.
// Divergences: DIVERGES.md (K6.N rows).
// NOTE Trains the neural indirect light network on the data of dataset.mjs and writes the weights module
// src/three-openvdb/frame/core/frameNeuralIndirect.js.
// Run: node scripts/k6/neural/train.mjs [dataset] [epochs] [--seed=12345] [--out=<ts path>|none] [--name=<label>] [--holdout-kind=<kind>]
// K6.Nb options: --features=grid|world (which feature set of a K6.Nb dataset), --extra=none|g|g-blob|side|side-blob (an
// anisotropy or grid-side input after the features: raw, or a 4-bin one-blob encoding, K6-Nc §6), --ema=<decay> (export
// an exponential moving average of the weights, NRC style; 0: off), --scenes=<n> (train on scenes < n only),
// --json=<path> (the network and its input spec as JSON, for eval.mjs --net).
// K6.Nb2: --extra=phase|phase-g (the phase's lobes g1, g2, w; phase-g adds the mean cosine), --weight=<k> (dense absorbing
// samples count k times in the loss: albedo input < 0.8 and level-1 optical size σ 2h > 1; default 1).
// K7.4d: --floor=<f> (the loss floor, default 0.02), --drop-kinds=<kind,kind> (leave those medium kinds out).
// Loss: relative squared error (prediction - target)^2 / (prediction + 0.02)^2, the prediction in the
// denominator is a constant for the gradient. Then noisy path-traced targets give the mean (no bias).
// Scenes with index % 10 = 0 are the validation set.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createNetwork, createRandom, runNetwork, neuralInputs, neuralHidden, neuralLevels } from './features.mjs';
import { inputSpec, loadSampleInputs } from './inputs.mjs';
import { mediumKinds } from './media.mjs';

const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
const datasetPath = positional[0] ?? fileURLToPath(new URL('../../../artifacts/k6-neural/dataset.bin', import.meta.url));
const epochs = Number(positional[1] ?? 40);
const seed = Number(option('seed', 12345));
const networkName = option('name', 'pmndrs procedural');
const holdoutKind = option('holdout-kind', null);
const outputPath = option(
  'out',
  fileURLToPath(new URL('../../../packages/vdb/src/tools/frame/neural-weights.ts', import.meta.url)),
);
const spec = inputSpec(option('features', 'grid'), option('extra', 'none'));
const emaDecay = Number(option('ema', 0));
const sceneLimit = Number(option('scenes', Infinity));
const jsonPath = option('json', null);
const networkInputs = spec.inputs;

const meta = JSON.parse(readFileSync(`${datasetPath}.json`, 'utf8'));
const sampleFloats = meta.sampleFloats ?? neuralInputs + 7;
const targetOffset = neuralInputs;
const varianceOffset = neuralInputs + 1;
const diffusionOffset = neuralInputs + 2;
const octaveOffset = neuralInputs + 3;
const sceneOffset = neuralInputs + 5;
const kindOffset = neuralInputs + 6;
const batchSize = 256;
const learningRate = 2e-3;
const finalLearningRate = 5e-5;
// K7.4d --floor: the loss is relative above the floor and absolute below it. 0.02 (his) weights a sample by about
// 1 / prediction², so the many dark samples outweigh the bright ones the frame reads most; a larger floor moves weight to them.
const lossFloor = Number(option('floor', 0.02));
// K6.Nb2 --weight: the loss weight of dense absorbing samples (K6.Nb-b)
const absorbingWeight = Number(option('weight', 1));

const buffer = readFileSync(datasetPath);
const data = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
const count = data.length / sampleFloats;
const train = [];
const validation = [];

const heldKind = holdoutKind ? mediumKinds.indexOf(holdoutKind) : -1;
// K7.4d --drop-kinds=<kind,kind>: those kinds are neither trained on nor validated (cumulus and layer are the kinds whose
// boxes give non-cubic shadow-grid voxels: the features read them at the wrong scale, handoff K7-4d)
const droppedKinds = new Set(option('drop-kinds', '').split(',').filter(Boolean).map((kind) => mediumKinds.indexOf(kind)));

// NOTE Scenes with index % 10 = 0 are validation. --holdout-kind=<kind>: that kind is never trained on (it joins the
// validation rows), the leave-one-kind-out check.
for (let i = 0; i < count; i++) {
  if (data[i * sampleFloats + sceneOffset] >= sceneLimit) {
    continue;
  }

  if (droppedKinds.has(data[i * sampleFloats + kindOffset])) {
    continue;
  }

  const held = data[i * sampleFloats + sceneOffset] % 10 === 0 || data[i * sampleFloats + kindOffset] === heldKind;

  (held ? validation : train).push(i);
}

// K6.Nb: the network's raw inputs of sample `index` (features of the spec, then the extra inputs)
const raw = new Float32Array(networkInputs);
const rawInputs = (index) => loadSampleInputs(data, index * sampleFloats, spec, raw, sampleFloats);

// NOTE Input scaling from the training set. It is moved into w1 and b1 for export.
const mean = new Float64Array(networkInputs);
const deviation = new Float64Array(networkInputs);

train.forEach((index) => {
  const x = rawInputs(index);

  for (let i = 0; i < networkInputs; i++) {
    mean[i] += x[i] / train.length;
  }
});
train.forEach((index) => {
  const x = rawInputs(index);

  for (let i = 0; i < networkInputs; i++) {
    deviation[i] += (x[i] - mean[i]) ** 2 / train.length;
  }
});
for (let i = 0; i < networkInputs; i++) {
  deviation[i] = Math.sqrt(deviation[i]) || 1;
}

const random = createRandom(seed);
const gaussian = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const network = createNetwork(networkInputs);
const parameters = ['w1', 'b1', 'w2', 'b2', 'w3', 'b3'];

// NOTE He initialisation. b3 starts at the log of the mean target.
network.w1.forEach((_, i) => (network.w1[i] = gaussian() * Math.sqrt(2 / networkInputs)));
network.w2.forEach((_, i) => (network.w2[i] = gaussian() * Math.sqrt(2 / neuralHidden)));
network.w3.forEach((_, i) => (network.w3[i] = gaussian() * Math.sqrt(1 / neuralHidden)));
network.b3[0] = Math.log(train.reduce((sum, index) => sum + data[index * sampleFloats + targetOffset], 0) / train.length);

const gradients = Object.fromEntries(parameters.map((key) => [key, new Float32Array(network[key].length)]));
const moments = Object.fromEntries(parameters.map((key) => [key, new Float32Array(network[key].length)]));
const velocities = Object.fromEntries(parameters.map((key) => [key, new Float32Array(network[key].length)]));
const inputs = new Float32Array(networkInputs);
const cache = { h1: new Float32Array(neuralHidden), h2: new Float32Array(neuralHidden) };
const delta1 = new Float32Array(neuralHidden);
const delta2 = new Float32Array(neuralHidden);

const loadInputs = (index) => {
  const x = rawInputs(index);

  for (let i = 0; i < networkInputs; i++) {
    inputs[i] = (x[i] - mean[i]) / deviation[i];
  }
};

// K6.Nb --ema: the averaged weights (Adam updates the live ones; evaluation and export read `averaged` when set)
const averaged = emaDecay > 0 ? Object.fromEntries(parameters.map((key) => [key, Float32Array.from(network[key])])) : null;
const evaluated = averaged ? { ...network, ...averaged } : network;

const predict = (index, net = network) => {
  loadInputs(index);

  return Math.exp(Math.min(runNetwork(net, inputs, cache), 4));
};

// NOTE Adds the gradient of one sample. Returns its loss.
const backward = (index) => {
  const prediction = predict(index);
  const target = data[index * sampleFloats + targetOffset];
  const scale = prediction + lossFloor;
  const error = (prediction - target) / scale;
  const outputGradient = ((2 * error) / scale) * prediction;
  const { w2, w3 } = network;
  const { h1, h2 } = cache;

  gradients.b3[0] += outputGradient;

  for (let j = 0; j < neuralHidden; j++) {
    gradients.w3[j] += outputGradient * h2[j];
    delta2[j] = h2[j] > 0 ? outputGradient * w3[j] : 0;
  }

  delta1.fill(0);

  for (let j = 0; j < neuralHidden; j++) {
    const d = delta2[j];

    if (d === 0) {
      continue;
    }

    gradients.b2[j] += d;

    const row = j * neuralHidden;

    for (let i = 0; i < neuralHidden; i++) {
      gradients.w2[row + i] += d * h1[i];
      delta1[i] += d * w2[row + i];
    }
  }

  for (let j = 0; j < neuralHidden; j++) {
    const d = h1[j] > 0 ? delta1[j] : 0;

    if (d === 0) {
      continue;
    }

    gradients.b1[j] += d;

    const row = j * networkInputs;

    for (let i = 0; i < networkInputs; i++) {
      gradients.w1[row + i] += d * inputs[i];
    }
  }

  return error * error;
};

// K6.Nb2: a sample is dense and absorbing when its albedo input √(absorption / extinction) says albedo < 0.8 and its
// level-1 local input log(1 + σ 2h) > log 2 (the 'grid' features; the 'world' ones at side 64 are the same numbers)
const isDenseAbsorbing = (index) => {
  const offset = index * sampleFloats;
  const absorbed = data[offset + 3 * neuralLevels + 1];

  return absorbed * absorbed > 0.2 && data[offset + 1] > Math.LN2;
};

let step = 0;

const adam = (rate, size) => {
  step++;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const correction1 = 1 - beta1 ** step;
  const correction2 = 1 - beta2 ** step;

  parameters.forEach((key) => {
    const values = network[key];
    const gradient = gradients[key];
    const moment = moments[key];
    const velocity = velocities[key];

    for (let i = 0; i < values.length; i++) {
      const g = gradient[i] / size;

      moment[i] = beta1 * moment[i] + (1 - beta1) * g;
      velocity[i] = beta2 * velocity[i] + (1 - beta2) * g * g;
      values[i] -= (rate * (moment[i] / correction1)) / (Math.sqrt(velocity[i] / correction2) + 1e-8);
      gradient[i] = 0;
    }

    if (averaged) {
      // NRC: the EMA with bias correction (the first steps are not pulled toward the initial weights)
      const average = averaged[key];
      const decay = Math.min(emaDecay, (1 + step) / (10 + step));

      for (let i = 0; i < values.length; i++) {
        average[i] = decay * average[i] + (1 - decay) * values[i];
      }
    }
  });
};

// NOTE Validation numbers of each kind: relative mean absolute error and relative bias (sum error / sum target)
// of the network, the diffusion mode and the octave mode. noise: the error that the target noise alone gives.
const evaluate = () => {
  const rows = mediumKinds.map(() => ({ count: 0, target: 0, noise: 0, net: [0, 0], diffusion: [0, 0], octaves: [0, 0] }));
  const all = { count: 0, target: 0, noise: 0, net: [0, 0], diffusion: [0, 0], octaves: [0, 0] };

  validation.forEach((index) => {
    const offset = index * sampleFloats;
    const target = data[offset + targetOffset];
    const values = {
      net: predict(index, evaluated),
      diffusion: data[offset + diffusionOffset],
      octaves: data[offset + octaveOffset],
    };

    [rows[data[offset + kindOffset]], all].forEach((row) => {
      row.count++;
      row.target += target;
      row.noise += Math.sqrt(data[offset + varianceOffset]) * Math.sqrt(2 / Math.PI);

      Object.entries(values).forEach(([key, value]) => {
        row[key][0] += Math.abs(value - target);
        row[key][1] += value - target;
      });
    });
  });

  const format = (row, key) =>
    `${((100 * row[key][0]) / row.target).toFixed(0).padStart(4)}% ${((100 * row[key][1]) / row.target).toFixed(0).padStart(5)}%`;
  const line = (name, row) =>
    `${name.padEnd(8)} ${String(row.count).padStart(6)}  net ${format(row, 'net')}   diffusion ${format(row, 'diffusion')}   octaves ${format(row, 'octaves')}   noise ${((100 * row.noise) / row.target).toFixed(0)}%`;

  console.log('kind     samples  (relative mean abs error, relative bias)');
  rows.forEach((row, kind) => row.count && console.log(line(mediumKinds[kind], row)));
  console.log(line('all', all));
};

console.log(`${train.length} training samples, ${validation.length} validation samples, ${epochs} epochs`);

const order = Int32Array.from(train);

for (let epoch = 0; epoch < epochs; epoch++) {
  const started = Date.now();
  const rate =
    finalLearningRate + 0.5 * (learningRate - finalLearningRate) * (1 + Math.cos((Math.PI * epoch) / epochs));
  let loss = 0;

  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    const swap = order[i];

    order[i] = order[j];
    order[j] = swap;
  }

  for (let start = 0; start < order.length; start += batchSize) {
    const end = Math.min(start + batchSize, order.length);

    for (let i = start; i < end; i++) {
      // K6.Nb2 --weight: a weighted sample adds its gradient k times (Adam divides by the batch size either way)
      const repeat = absorbingWeight !== 1 && isDenseAbsorbing(order[i]) ? absorbingWeight : 1;

      for (let r = 0; r < repeat; r++) {
        loss += backward(order[i]) / repeat;
      }
    }

    adam(rate, end - start);
  }

  console.log(`epoch ${epoch + 1}: loss ${(loss / order.length).toFixed(4)}, ${((Date.now() - started) / 1000).toFixed(1)} s`);
}

evaluate();

// NOTE Export. Input scaling moved into w1 and b1. vec4 layout for the shaders:
// w1 rows (inputs / 4 vec4 each), b1, w2 rows (hidden / 4 vec4 each), b2, w3, b3 (x).
const w1 = new Float32Array(evaluated.w1.length);
const b1 = new Float32Array(neuralHidden);

for (let j = 0; j < neuralHidden; j++) {
  let bias = evaluated.b1[j];

  for (let i = 0; i < networkInputs; i++) {
    const weight = evaluated.w1[j * networkInputs + i] / deviation[i];

    w1[j * networkInputs + i] = weight;
    bias -= weight * mean[i];
  }

  b1[j] = bias;
}

const packed = [...w1, ...b1, ...evaluated.w2, ...evaluated.b2, ...evaluated.w3, evaluated.b3[0], 0, 0, 0];

if (jsonPath) {
  writeFileSync(jsonPath, JSON.stringify({ spec, name: networkName, dataset: datasetPath, epochs, seed, ema: emaDecay, absorbingWeight, floor: lossFloor, weights: packed.map((v) => Number(v.toPrecision(7))) }));
  console.log(`network -> ${jsonPath}`);
}

if (outputPath === 'none') {
  process.exit(0);
}
const values = packed.map((value) => Number(value.toPrecision(7)));
const rows = [];

for (let i = 0; i < values.length; i += 8) {
  rows.push(`  ${values.slice(i, i + 8).join(', ')},`);
}

writeFileSync(
  outputPath,
  `// Data: the weights of @pmndrs/vdb's own 'neural' / 'mlp' multiple-scattering network (K6.N). Our code and data (MIT).
// Made by scripts/k6/neural/train.mjs from PROCEDURAL media only (scripts/k6/neural/media.mjs: no openvdb.org, WDAS,
// EmberGen, Stanford or gallery asset), the target: path-traced scattered fluence (scripts/k6/neural/trace.mjs).
// The trainer is derived from mjurczyk/openvdb's scripts/neural-indirect (MIT, commit 75e7345): see THIRD_PARTY_NOTICES.md.
// Do not edit by hand. Dataset: ${meta.sceneCount} scenes, seed ${meta.seed}, next-event ${meta.nee ?? 'grid'}, ${meta.samples} samples; ${epochs} epochs, seed ${seed}.
// Reproduce: see docs/archive/handoffs/K6-N.md.

import type { VDBFrameNeuralNetwork } from "./neural.js";

/**
 * Our trained network, the same shape as his: ${neuralInputs} inputs → ${neuralHidden} (ReLU) → ${neuralHidden} (ReLU) → 1, output
 * exp(min(o, 4)): the scattered light of a shadow slot (total − direct) per unit of light, for Henyey-Greenstein
 * g 0.8. Inputs: for each of the ${neuralLevels} box mip levels k of the last shadow grid cascade, log(1 + σ h 2^k) at the
 * voxel, h 2^k toward the light and h 2^k away from it (h: the largest voxel side); then log(1 + direct optical depth)
 * and √(absorption / extinction) at level 1. Input scaling is folded into w1 and b1. vec4 layout: w1 rows, b1, w2
 * rows, b2, w3, b3 (x). Use it as \`renderer.mlp = vdbFrameMlpFromNeural(vdbFrameNeuralWeights)\`.
 */
export const vdbFrameNeuralWeights: VDBFrameNeuralNetwork = {
  name: "${networkName}",
  levels: ${neuralLevels},
  inputs: ${networkInputs},
  hidden: ${neuralHidden},
  weights: new Float32Array([
${rows.map((row) => '  ' + row).join('\n')}
  ]),
};
`,
);

console.log(`${packed.length / 4} vec4 -> ${outputPath}`);
