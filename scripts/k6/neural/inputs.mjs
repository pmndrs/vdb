// K6.Nb: the input specs of the trainer's A/Bs (train.mjs, eval.mjs). Our code (MIT).
// A spec picks the feature set of a K6.Nb dataset sample (dataset.mjs: 'grid' at float 0, 'world' at worldOffset) and an
// extra input after the 3 L + 2 features: none (the shipped layout), the Henyey-Greenstein g of the target ('g': raw,
// 'g-blob': a 4-bin one-blob encoding, K6-Nc §6, @pathtracer/mlp's quartic kernel) or the grid side as the 'world'
// level shift log2(h0 / h) ('side', 'side-blob').
import { neuralInputs } from './features.mjs';

// NOTE Offsets of a K6.Nb sample (dataset.mjs): the extras after the 27 K6.N floats, then the 'world' inputs
const extraOffset = neuralInputs + 7;
const worldOffset = extraOffset + 3;
export const blobBins = 4;
// NOTE The ranges the one-blob maps to [0, 1]: g in [-0.5, 0.95] (dataset.mjs --g=random), the shift in [-1, 2] (sides 32 to 128 at 64's unit)
const ranges = { g: [-0.5, 0.95], side: [-1, 2] };

export const inputSpec = (features = 'grid', extra = 'none') => {
  if (!['grid', 'world'].includes(features)) throw new Error(`--features: grid or world (got ${features})`);
  if (!['none', 'g', 'g-blob', 'side', 'side-blob'].includes(extra)) throw new Error(`--extra: none, g, g-blob, side or side-blob (got ${extra})`);

  return { features, extra, inputs: neuralInputs + (extra === 'none' ? 0 : extra.endsWith('-blob') ? blobBins : 1) };
};

// NRC one-blob (Müller et al. 2019): bin i of n is K(n (t − (i + ½) / n)), K(x) = 15/16 (1 − x²)² on |x| < 1.
export const oneBlob = (t, n = blobBins, out = new Float32Array(n), at = 0) => {
  for (let i = 0; i < n; i++) {
    const x = n * (Math.min(Math.max(t, 0), 1) - (i + 0.5) / n);

    out[at + i] = Math.abs(x) < 1 ? (15 / 16) * (1 - x * x) ** 2 : 0;
  }

  return out;
};

/** The raw (unnormalised) inputs of a sample at `offset` of `data` for `spec`, into `out`. */
export const loadSampleInputs = (data, offset, spec, out) => {
  const from = offset + (spec.features === 'world' ? worldOffset : 0);

  for (let i = 0; i < neuralInputs; i++) {
    out[i] = data[from + i];
  }

  if (spec.extra !== 'none') {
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
