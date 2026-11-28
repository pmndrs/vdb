// K6.Nb: the input specs of the trainer's A/Bs (train.mjs, eval.mjs). Our code (MIT).
// A spec picks the feature set of a K6.Nb dataset sample (dataset.mjs: 'grid' at float 0, 'world' at worldOffset) and an
// extra input after the 3 L + 2 features: none (the shipped layout), the Henyey-Greenstein g of the target ('g': raw,
// 'g-blob': a 4-bin one-blob encoding, K6-Nc §6, @pathtracer/mlp's quartic kernel) or the grid side as the 'world'
// level shift log2(h0 / h) ('side', 'side-blob').
// K6.Nb2: 'phase' (the phase's lobes g1, g2, w as three raw inputs, canonical: the main lobe first, w ≤ ½, an HG phase
// (g, g, 0); the core's `extra: 'phase'`, `vdbFrameMlpPhaseInputs`) and 'phase-g' (the same and the mean cosine: 4 inputs).
import { neuralInputs } from './features.mjs';

// NOTE Offsets of a K6.Nb sample (dataset.mjs): the extras after the 27 K6.N floats, then the 'world' inputs, then
// (K6.Nb2) the phase lobes g1, g2, w (samples of 53 floats; a 50-float sample has an HG phase of its g)
const extraOffset = neuralInputs + 7;
const worldOffset = extraOffset + 3;
const phaseOffset = worldOffset + neuralInputs;
export const phaseFloats = phaseOffset + 3;
export const blobBins = 4;
// NOTE The ranges the one-blob maps to [0, 1]: g in [-0.5, 0.95] (dataset.mjs --g=random), the shift in [-1, 2] (sides 32 to 128 at 64's unit)
const ranges = { g: [-0.5, 0.95], side: [-1, 2] };

export const inputSpec = (features = 'grid', extra = 'none') => {
  if (!['grid', 'world'].includes(features)) throw new Error(`--features: grid or world (got ${features})`);
  if (!['none', 'g', 'g-blob', 'side', 'side-blob', 'phase', 'phase-g'].includes(extra)) throw new Error(`--extra: none, g, g-blob, side, side-blob, phase or phase-g (got ${extra})`);

  const count = extra === 'none' ? 0 : extra === 'phase' ? 3 : extra === 'phase-g' ? 4 : extra.endsWith('-blob') ? blobBins : 1;

  return { features, extra, inputs: neuralInputs + count };
};

// K6.Nb2: the canonical lobes of a phase (the core's `vdbFrameMlpPhaseInputs`): the lobe of weight ≥ ½ first, w in [0, ½];
// one lobe (w 0, or both lobes equal) is (g, g, 0).
export const canonicalPhase = (g1, g2, w) => {
  if (w > 0.5) [g1, g2, w] = [g2, g1, 1 - w];
  if (!(w > 0) || g1 === g2) return [g1, g1, 0];

  return [g1, g2, w];
};

// NRC one-blob (Müller et al. 2019): bin i of n is K(n (t − (i + ½) / n)), K(x) = 15/16 (1 − x²)² on |x| < 1.
export const oneBlob = (t, n = blobBins, out = new Float32Array(n), at = 0) => {
  for (let i = 0; i < n; i++) {
    const x = n * (Math.min(Math.max(t, 0), 1) - (i + 0.5) / n);

    out[at + i] = Math.abs(x) < 1 ? (15 / 16) * (1 - x * x) ** 2 : 0;
  }

  return out;
};

/**
 * The raw (unnormalised) inputs of a sample at `offset` of `data` for `spec`, into `out`. `floats`: the dataset's floats
 * per sample (K6.Nb2: the phase lobes exist from 53; before, the phase is HG of the sample's g).
 */
export const loadSampleInputs = (data, offset, spec, out, floats = phaseFloats) => {
  const from = offset + (spec.features === 'world' ? worldOffset : 0);

  for (let i = 0; i < neuralInputs; i++) {
    out[i] = data[from + i];
  }

  if (spec.extra === 'phase' || spec.extra === 'phase-g') {
    const g = data[offset + extraOffset];
    const lobes = floats >= phaseFloats ? canonicalPhase(data[offset + phaseOffset], data[offset + phaseOffset + 1], data[offset + phaseOffset + 2]) : [g, g, 0];

    out[neuralInputs] = lobes[0];
    out[neuralInputs + 1] = lobes[1];
    out[neuralInputs + 2] = lobes[2];

    if (spec.extra === 'phase-g') {
      out[neuralInputs + 3] = g;
    }
  } else if (spec.extra !== 'none') {
    const kind = spec.extra.startsWith('g') ? 'g' : 'side';
    const value = data[offset + extraOffset + (kind === 'g' ? 0 : 2)];

    if (spec.extra.endsWith('-blob')) {
      const [lo, hi] = ranges[kind];

      oneBlob((value - lo) / (hi - lo), blobBins, out, neuralInputs);
    } else {
      out[neuralInputs] = value;
    }
  }

  return out;
};
