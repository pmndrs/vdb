// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0): scripts/neural-indirect/dataset.mjs.
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see packages/vdb/THIRD_PARTY_NOTICES.md).
// Changes (K6.N): procedural media only, three new procedural kinds (blobs, plume, puffs) replace his two .wvdb assets, --seed option, output under artifacts/k6-neural/.
// Divergences: DIVERGES.md (K6.N rows).
// NOTE Makes the training data of the neural indirect light: network inputs and path-traced scattered light
// at voxels of random media, light directions, densities and albedos.
// Run: node scripts/k6/neural/dataset.mjs [scenes] [workers] [output] [--seed=1] [--nee=ratio|march|grid]. Defaults: 600 scenes, 8 workers,
// artifacts/k6-neural/dataset.bin (not in git).
// K6.Nb options: --side=64|mixed|<n> (grid side; mixed: 32, 64, 96 or 128 per scene), --g=0.8|random|<g> (Henyey-Greenstein g
// of the target; random: uniform in [-0.5, 0.95] per scene), --points=1000, --paths=16,128,0.15 (batch, most paths,
// relative error stop), --bootstrap=<weights .ts>[,at] (paths end at collision `at`, default 1, with that network's
// scattered fluence: K6-Nc §6), --target-side=<n> (trace the target in the same medium on an n³ grid, finer than the
// features' grid: a target closer to the medium itself). Defaults give the K6.N dataset (the first 27 floats of a sample
// are the same numbers). --first=<n>: start at scene n (parts of one dataset concatenate).
// K6.Nb2 options: --phase=dual-random (a random phase per scene: a quarter Henyey-Greenstein with g in [-0.3, 0.95], the
// rest dual-lobe (1 − w) HG(g1) + w HG(g2), g1 in [0.4, 0.95], g2 in [-0.6, 0.3], w in [0, 0.5]; the target traces that phase,
// the march uses 1 − its mean cosine as the core's; --phase=g1,g2,w: one fixed phase), --absorbing=<p> (the share of scenes with albedo in [0.2, 0.97],
// default 0.4), --dense=<q> (the share whose voxel optical depth is log-uniform in [1, 15], default 0.5; the rest
// [0.03, 30]). The defaults draw the same numbers as before. Every sample now ends with the phase (g1, g2, w): 53 floats.
// K7.4d option: --stretch=sx,sy,sz|size|aspect (each medium and its box scaled per axis; size / aspect: random per scene: 1,2,1 gives the cubic kinds shadow-grid voxels
// (h/2, h, h/2), as openvdb.org's smoke has; default 1,1,1: the same numbers as before), --cubic (the shadow grid takes the
// largest voxel side on every axis: the control for the features' one-length assumption; side 64 only).
// K7.4d-a option: --kinds=cumulus,layer (only scenes of these kinds; the others give no samples: with --cubic only the
// kinds whose box is not a cube change, and `splice.mjs` puts such a part into a dataset made without it).
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import {
  createRandom,
  featureWork,
  buildMips,
  marchShadow,
  getFeatures,
  getDiffusionIndirect,
  getOctaveIndirect,
  neuralInputs,
  readNetworkModule,
  referenceReach,
  runNetwork,
  trainingPhaseG,
} from './features.mjs';
import { createMedium, buildMediumGrid, mediumKinds } from './media.mjs';
import { createTraceScene, estimateScatteredFluence, traceWork } from './trace.mjs';

// NOTE Floats of one sample: inputs, target, target variance, diffusion, octaves, direct, scene, kind (27, K6.N), then
// (K6.Nb) the phase g, the grid side, the 'world' level shift and the 'world' inputs (neuralInputs), then (K6.Nb2) the
// phase lobes g1, g2, w (an HG phase: g, g, 0). The g at extraOffset is the phase's mean cosine.
export const baseFloats = neuralInputs + 7;
export const extraOffset = baseFloats;
export const worldOffset = baseFloats + 3;
export const phaseOffset = worldOffset + neuralInputs;
export const sampleFloats = phaseOffset + 3;

const defaults = { points: 1000, minPaths: 16, maxPaths: 128, targetRelativeError: 0.15, side: '64', g: String(trainingPhaseG), bootstrap: null, targetSide: 0, phase: 'none', absorbing: 0.4, dense: 0.5, stretch: '1,1,1' };
const sides = [32, 64, 96, 128];
// NOTE Kind weights: cumulus, wisps, layer, shape, blobs, plume, puffs (media.mjs: all procedural)
const kindWeights = [0.2, 0.12, 0.08, 0.12, 0.18, 0.18, 0.12];

const pickKind = (random) => {
  let value = random();

  for (let i = 0; i < kindWeights.length; i++) {
    value -= kindWeights[i];

    if (value <= 0) {
      return i;
    }
  }

  return kindWeights.length - 1;
};

const logUniform = (random, min, max) => Math.exp(Math.log(min) + random() * (Math.log(max) - Math.log(min)));

const randomDirection = (random) => {
  const z = 1 - 2 * random();
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  const phi = 2 * Math.PI * random();

  return [r * Math.cos(phi), r * Math.sin(phi), z];
};

// NOTE Smallest optical depth from each voxel centre to the grid box along the 6 axis directions (prefix sums).
// Deep voxels are not visible from outside, so they get fewer samples.
const getSurfaceDepths = (grid, data) => {
  const { resolution: r, voxel } = grid;
  const depths = new Float32Array(r * r * r).fill(Infinity);
  const line = new Float32Array(r);

  for (let axis = 0; axis < 3; axis++) {
    const stride = axis === 0 ? 1 : axis === 1 ? r : r * r;

    for (let a = 0; a < r; a++) {
      for (let b = 0; b < r; b++) {
        const base =
          axis === 0 ? (a + b * r) * r : axis === 1 ? a + b * r * r : a + b * r;

        for (let i = 0; i < r; i++) {
          line[i] = data[(base + i * stride) * 2] * voxel[axis];
        }

        let forward = 0;

        for (let i = 0; i < r; i++) {
          const index = base + i * stride;

          depths[index] = Math.min(depths[index], forward + line[i] * 0.5);
          forward += line[i];
        }

        let backward = 0;

        for (let i = r - 1; i >= 0; i--) {
          const index = base + i * stride;

          depths[index] = Math.min(depths[index], backward + line[i] * 0.5);
          backward += line[i];
        }
      }
    }
  }

  return depths;
};

// NOTE Voxels for samples: voxels with extinction, and empty voxels next to them (the shader lights both).
// Weight exp(-surface depth / 4) + 0.05.
const pickPoints = (grid, data, random, count) => {
  const r = grid.resolution;
  const surface = getSurfaceDepths(grid, data);
  const candidates = [];
  const weights = [];

  for (let z = 0; z < r; z++) {
    for (let y = 0; y < r; y++) {
      for (let x = 0; x < r; x++) {
        const index = x + (y + z * r) * r;
        let near = data[index * 2] > 0;

        for (let i = 0; i < 27 && !near; i++) {
          const nx = x + (i % 3) - 1;
          const ny = y + (Math.floor(i / 3) % 3) - 1;
          const nz = z + Math.floor(i / 9) - 1;

          near = nx >= 0 && ny >= 0 && nz >= 0 && nx < r && ny < r && nz < r && data[(nx + (ny + nz * r) * r) * 2] > 0;
        }

        if (near) {
          candidates.push(index);
          weights.push((data[index * 2] > 0 ? 1 : 0.2) * (Math.exp(-surface[index] / 4) + 0.05));
        }
      }
    }
  }

  const cumulative = new Float64Array(weights.length);
  let total = 0;

  for (let i = 0; i < weights.length; i++) {
    total += weights[i];
    cumulative[i] = total;
  }

  return Array.from({ length: Math.min(count, candidates.length) }, () => {
    const value = random() * total;
    let low = 0;
    let high = cumulative.length - 1;

    while (low < high) {
      const middle = (low + high) >> 1;

      if (cumulative[middle] < value) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }

    return candidates[low];
  });
};

// K6.Nb: the per-scene side and g draws use their own stream, so the main stream (medium, light, points) is the K6.N one.
const sceneExtras = (sceneIndex, seed, options) => {
  const extra = createRandom(seed * 7727 + sceneIndex * 131 + 3);
  const side = options.side === 'mixed' ? sides[Math.floor(extra() * sides.length)] : Number(options.side);
  const g = options.g === 'random' ? -0.5 + 1.45 * extra() : Number(options.g);

  // K6.Nb2 --phase=dual-random: the phase's lobes (drawn after the side and g, so those streams are unchanged)
  if (options.phase === 'dual-random') {
    if (extra() < 0.25) {
      const hg = -0.3 + 1.25 * extra();

      return { side, phase: { g1: hg, g2: hg, w: 0 } };
    }

    return { side, phase: { g1: 0.4 + 0.55 * extra(), g2: -0.6 + 0.9 * extra(), w: 0.5 * extra() } };
  }

  // --phase=g1,g2,w: one fixed phase (e.g. the report scenes' dual-lobe 0.8,-0.3,0.2)
  if (options.phase.includes(',')) {
    const [g1, g2, w] = options.phase.split(',').map(Number);

    return { side, phase: { g1, g2, w } };
  }

  return { side, phase: { g1: g, g2: g, w: 0 } };
};

// K6.Nb2: the phase's mean cosine (the core's `vdbFramePhaseAsymmetry`: the march's 1 − g and the 'g' input)
export const phaseMeanCosine = ({ g1, g2, w }) => (1 - w) * g1 + w * g2;

// NOTE Medium, grid, mips, light and sample voxels of a scene. The same for the same scene index and seed.
export const makeSceneSetup = (sceneIndex, seed, options = defaults) => {
  const merged = { ...defaults, ...options };
  const { side, phase } = sceneExtras(sceneIndex, seed, merged);
  const g = phaseMeanCosine(phase);
  const random = createRandom(seed * 104729 + sceneIndex * 31 + 7);
  const kind = pickKind(random);
  const base = createMedium(mediumKinds[kind], sceneIndex + seed * 100000);
  // K7.4d --stretch=sx,sy,sz: the medium and its box scaled on each axis (the same random draws). A stretched box gives
  // the shadow grid non-cubic voxels (fitGrid snaps each axis on its own), which the features read at one length h
  // 'size': one random scale 2^U[0, 0.97) per scene, so the medium spans 32 to 63 voxels of the 64 grid (unscaled, every
  // box side is 2 units: exactly 32 voxels; an asset's box lands anywhere in (31.5, 63]). 'aspect': a scale 2^U[-0.35, 0.97)
  // per axis, so about half the scenes get non-cubic voxels of either kind. Both from the scene's own stream.
  const stretchRandom = createRandom(seed * 15485863 + sceneIndex * 613 + 29);
  const stretch =
    merged.stretch === 'size'
      ? Array(3).fill(2 ** (0.97 * stretchRandom()))
      : merged.stretch === 'aspect'
        ? [0, 1, 2].map(() => 2 ** (-0.35 + 1.32 * stretchRandom()))
        : (merged.stretch ?? '1,1,1').split(',').map(Number);
  const medium = stretch.every((value) => value === 1)
    ? base
    : { ...base, boxMin: base.boxMin.map((value, axis) => value * stretch[axis]), boxMax: base.boxMax.map((value, axis) => value * stretch[axis]), density: (x, y, z) => base.density(x / stretch[0], y / stretch[1], z / stretch[2]) };
  // K6.Nb2 --dense, --absorbing: the same draws, other thresholds (defaults 0.5 and 0.4: the K6.N numbers)
  const voxelDepth = random() < merged.dense ? logUniform(random, 1, 15) : logUniform(random, 0.03, 30);
  const albedoRoll = random();
  const notAbsorbing = 1 - merged.absorbing;
  const albedo = albedoRoll < notAbsorbing * 0.75 ? 1 : albedoRoll < notAbsorbing ? 0.97 + random() * 0.03 : 0.2 + random() * 0.77;
  const extent = Math.max(...medium.boxMax.map((value, axis) => value - medium.boxMin[axis]));
  const offset = [0, 1, 2].map(() => (random() - 0.5) * extent * 0.1);
  const { grid, data, boxMin, boxMax } = buildMediumGrid(medium, { voxelDepth, albedo, offset, resolution: side, cubic: merged.cubic === true });
  const levels = buildMips(grid, data);
  const lightDirection = randomDirection(random);
  const points = pickPoints(grid, data, random, options.points ?? defaults.points);
  const reach = referenceReach(boxMin, boxMax, grid);

  // K6.Nb --target-side: the medium on a finer grid for the target only (the extinction scale is the 64 grid's, as above)
  const fine = options.targetSide > 0 ? buildMediumGrid(medium, { voxelDepth, albedo, offset, resolution: options.targetSide }) : null;

  return { random, kind, albedo, grid, data, levels, lightDirection, points, side, g, phase, reach, fine };
};

// K6.Nb: a network's scattered fluence at a voxel-space point of a scene (the bootstrap of the target)
const networkFluence = (network, grid, levels, lightDirection, g) => {
  const features = new Float32Array(neuralInputs);
  const depths = [0, 0, 0];

  return (point) => {
    const position = [0, 1, 2].map((axis) => grid.min[axis] + point[axis] * grid.voxel[axis]);

    marchShadow(grid, levels, position, lightDirection, 1 - g, depths);
    getFeatures(grid, levels, position, lightDirection, depths, features);

    return Math.exp(Math.min(runNetwork(network, features), 4));
  };
};

const makeScene = (sceneIndex, seed, nee, options = defaults) => {
  const { random, kind, albedo, grid, data, levels, lightDirection, points, side, g, phase, reach, fine } = makeSceneSetup(sceneIndex, seed, options);

  // K7.4d-a --kinds: scenes of other kinds give no samples (a part to splice into a dataset, splice.mjs)
  if (options.kinds && !options.kinds.includes(mediumKinds[kind])) {
    return new Float32Array(0);
  }

  const scene = fine ? createTraceScene(fine.grid, fine.data, lightDirection, albedo) : createTraceScene(grid, data, lightDirection, albedo);
  // the voxel-space point of the trace scene at a feature voxel's centre
  const tracePoint = (position, voxel) => (fine ? position.map((w, axis) => (w - fine.grid.min[axis]) / fine.grid.voxel[axis]) : voxel.map((v) => v + 0.5));
  const samples = new Float32Array(points.length * sampleFloats);
  const features = new Float32Array(neuralInputs);
  const world = new Float32Array(neuralInputs);
  const depths = [0, 0, 0];
  const r = grid.resolution;
  const { minPaths, maxPaths, targetRelativeError } = options;
  const bootstrap = options.bootstrapNetwork ? { at: options.bootstrapAt, fluence: networkFluence(options.bootstrapNetwork, grid, levels, lightDirection, g) } : undefined;

  points.forEach((index, sample) => {
    const x = index % r;
    const y = Math.floor(index / r) % r;
    const z = Math.floor(index / (r * r));
    const position = [0, 1, 2].map((axis) => grid.min[axis] + ([x, y, z][axis] + 0.5) * grid.voxel[axis]);

    marchShadow(grid, levels, position, lightDirection, 1 - g, depths);
    getFeatures(grid, levels, position, lightDirection, depths, features);
    getFeatures(grid, levels, position, lightDirection, depths, world, reach);

    // NOTE Paths in batches until the relative error is small, or maxPaths
    let sum = 0;
    let sumVariance = 0;
    let paths = 0;

    while (paths < maxPaths) {
      // K6.Nb2: the scene's phase (an HG phase traces exactly as before)
      const batch = estimateScatteredFluence(scene, tracePoint(position, [x, y, z]), minPaths, random, phase.w > 0 ? phase : g, { nee, bootstrap });

      sum += batch.mean * minPaths;
      sumVariance += batch.variance * minPaths * minPaths;
      paths += minPaths;

      const mean = sum / paths;

      if (mean <= 0 || Math.sqrt(sumVariance) / paths < targetRelativeError * mean) {
        break;
      }
    }

    const offsetFloats = sample * sampleFloats;

    samples.set(features, offsetFloats);
    samples[offsetFloats + extraOffset] = g;
    samples[offsetFloats + extraOffset + 1] = side;
    samples[offsetFloats + extraOffset + 2] = reach.shift;
    samples.set(world, offsetFloats + worldOffset);
    samples[offsetFloats + phaseOffset] = phase.g1;
    samples[offsetFloats + phaseOffset + 1] = phase.g2;
    samples[offsetFloats + phaseOffset + 2] = phase.w;
    samples[offsetFloats + neuralInputs] = sum / paths;
    samples[offsetFloats + neuralInputs + 1] = sumVariance / (paths * paths);
    samples[offsetFloats + neuralInputs + 2] = getDiffusionIndirect(depths);
    samples[offsetFloats + neuralInputs + 3] = getOctaveIndirect(depths);
    samples[offsetFloats + neuralInputs + 4] = Math.exp(-depths[0]);
    samples[offsetFloats + neuralInputs + 5] = sceneIndex;
    samples[offsetFloats + neuralInputs + 6] = kind;
  });

  return samples;
};

const isScript = process.argv[1] === fileURLToPath(import.meta.url);

if (isMainThread && isScript) {
  const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
  const option = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
  const sceneCount = Number(positional[0] ?? 600);
  const workerCount = Number(positional[1] ?? 8);
  const outputPath = positional[2] ?? fileURLToPath(new URL('../../../artifacts/k6-neural/dataset.bin', import.meta.url));
  const seed = Number(option('seed', 1));
  // NOTE Next-event transmittance of the targets (trace.mjs): 'ratio' (default, K6.N), 'march' or his 'grid'
  const nee = option('nee', 'ratio');
  const [minPaths, maxPaths, targetRelativeError] = option('paths', `${defaults.minPaths},${defaults.maxPaths},${defaults.targetRelativeError}`).split(',').map(Number);
  const [bootstrapPath, bootstrapAt] = (option('bootstrap', '') || ',').split(',');
  const options = {
    points: Number(option('points', defaults.points)),
    minPaths,
    maxPaths,
    targetRelativeError,
    side: option('side', defaults.side),
    g: option('g', defaults.g),
    bootstrap: bootstrapPath || null,
    bootstrapAt: Number(bootstrapAt || 1),
    targetSide: Number(option('target-side', 0)),
    phase: option('phase', defaults.phase),
    absorbing: Number(option('absorbing', defaults.absorbing)),
    dense: Number(option('dense', defaults.dense)),
    stretch: option('stretch', defaults.stretch),
    cubic: process.argv.includes('--cubic'),
    kinds: option('kinds', '') ? option('kinds', '').split(',') : null,
  };
  const started = Date.now();
  // K6.Nb: work of the whole run: tracer lookups, feature lookups, network evaluations
  const lookups = [0, 0, 0];
  // K6.Nb --first=<n>: scene indices n to n + scenes - 1 (a dataset in parts: the parts concatenate to the whole)
  const first = Number(option('first', 0));
  const results = new Array(sceneCount);
  let next = 0;
  let done = 0;

  const runWorker = () =>
    new Promise((resolve, reject) => {
      const worker = new Worker(fileURLToPath(import.meta.url), { workerData: { seed, nee, options } });

      const send = () => {
        if (next >= sceneCount) {
          worker.terminate().then(resolve);

          return;
        }

        worker.postMessage(first + next++);
      };

      worker.on('message', ({ sceneIndex, samples, work }) => {
        results[sceneIndex - first] = samples;
        work.forEach((value, i) => (lookups[i] += value));
        done++;

        if (done % 20 === 0 || done === sceneCount) {
          const seconds = (Date.now() - started) / 1000;

          console.log(`${done} / ${sceneCount} scenes, ${seconds.toFixed(0)} s`);
        }

        send();
      });
      worker.on('error', reject);
      send();
    });

  await Promise.all(Array.from({ length: workerCount }, runWorker));

  const total = results.reduce((sum, samples) => sum + samples.length, 0);
  const all = new Float32Array(total);
  let offset = 0;

  results.forEach((samples) => {
    all.set(samples, offset);
    offset += samples.length;
  });

  mkdirSync(dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, Buffer.from(all.buffer));
  writeFileSync(
    `${outputPath}.json`,
    JSON.stringify({ sceneCount, first, seed, nee, sampleFloats, samples: total / sampleFloats, options, lookups }, null, 2),
  );
  console.log(`${total / sampleFloats} samples -> ${outputPath}`);
} else if (!isMainThread) {
  const options = { ...defaults, ...workerData.options };

  if (options.bootstrap) {
    options.bootstrapNetwork = readNetworkModule(readFileSync(options.bootstrap, 'utf8'));
  }

  parentPort.on('message', (sceneIndex) => {
    const before = [traceWork.lookups, featureWork.lookups, featureWork.networks];
    const samples = makeScene(sceneIndex, workerData.seed, workerData.nee, options);
    const work = [traceWork.lookups - before[0], featureWork.lookups - before[1], featureWork.networks - before[2]];

    parentPort.postMessage({ sceneIndex, samples, work }, [samples.buffer]);
  });
}
