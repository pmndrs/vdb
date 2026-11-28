import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { decodePng } from "../../../../scripts/k3/png.mjs";
import { flipLdr, flipMagma, flipMagmaImage, flipPpd } from "../../../../scripts/k6/flip.mjs";

// K6.R2: our port of NVIDIA's LDR-FLIP (scripts/k6/flip.mjs) against their published test (NVlabs/flip @ d3ab02a,
// src/tests/test.py: reference.png vs test.png at 67 ppd, mean 0.159693 to 6 decimals, error map
// correct_ldrflip_cpp.png). The images are a test-only fixture (`pnpm fixtures:flip`); without them that case skips.
// The other cases need no fixture: closed forms of the colour pipeline on flat images, symmetry, zero for equal images.

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const FIXTURE = path.join(ROOT, "fixtures", "flip");
const haveFixture = ["reference.png", "test.png", "correct_ldrflip_cpp.png"].every((f) => existsSync(path.join(FIXTURE, f)));

const image = (w, h, fn) => {
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data.set([...fn(x, y), 255], (y * w + x) * 4);
  return { width: w, height: h, data };
};
const rand = (seed) => () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);

/** FLIP's colour term of two flat colours, written out from the paper's formulas (not the port's helpers). */
function flatColourError(a, b) {
  const lin = (c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  // sRGB (D65) → XYZ as the rational matrix FLIP.h uses
  const M = [
    [10135552 / 24577794, 8788810 / 24577794, 4435075 / 24577794],
    [2613072 / 12288897, 8788810 / 12288897, 887015 / 12288897],
    [1425312 / 73733382, 8788810 / 73733382, 70074185 / 73733382],
  ];
  const white = [0.950428545, 1, 1.088900371];
  const lab = (rgb) => {
    const xyz = M.map((row) => row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]);
    const f = (t) => (t > (6 / 29) ** 3 ? Math.cbrt(t) : t / (3 * (6 / 29) ** 2) + 4 / 29);
    const [fx, fy, fz] = xyz.map((v, i) => f(v / white[i]));
    const L = 116 * fy - 16;
    return [L, 0.01 * L * 500 * (fx - fy), 0.01 * L * 200 * (fy - fz)];
  };
  const hyab = (p, q) => Math.abs(p[0] - q[0]) + Math.hypot(p[1] - q[1], p[2] - q[2]);
  const cmax = hyab(lab([0, 1, 0]), lab([0, 0, 1])) ** 0.7;
  const pccmax = 0.4 * cmax;
  const d = hyab(lab(a.map(lin)), lab(b.map(lin))) ** 0.7;
  return d < pccmax ? (d * 0.95) / pccmax : 0.95 + ((d - pccmax) / (cmax - pccmax)) * 0.05;
}

describe("K6.R2 LDR-FLIP", () => {
  it("their default 67.02 pixels per degree; 0 for equal images; symmetric", () => {
    expect(flipPpd()).toBeCloseTo(67.0206, 3);
    const r = rand(5);
    const a = image(40, 30, () => [r() * 255, r() * 255, r() * 255].map(Math.round));
    const b = image(40, 30, (x, y) => [x * 6, y * 8, (x * y) % 255]);
    expect(flipLdr(a, a).mean).toBe(0);
    expect(flipLdr(a, b).mean).toBeCloseTo(flipLdr(b, a).mean, 12);
    expect(flipLdr(a, b).mean).toBeGreaterThan(0.1);
  });

  it("flat images: the error is the remapped Hunt-adjusted HyAB^0.7 of the two colours (no features)", () => {
    for (const [a, b] of [
      [[120, 60, 200], [130, 70, 190]],
      [[20, 20, 20], [240, 240, 240]],
      [[255, 0, 0], [0, 0, 255]],
      [[90, 140, 60], [90, 141, 60]],
    ]) {
      const r = flipLdr(image(32, 24, () => a), image(32, 24, () => b));
      const want = flatColourError(a, b);
      // f32 storage and their f32 matrix constants: 1e-5
      expect(Math.abs(r.mean - want), JSON.stringify({ a, b, got: r.mean, want })).toBeLessThan(1e-5);
      expect(Math.max(...r.errorMap) - Math.min(...r.errorMap)).toBeLessThan(1e-6);
    }
  });

  it("the mask mean is over the masked pixels; magma indexes as their tool does", () => {
    const a = image(20, 10, (x) => (x < 10 ? [50, 50, 50] : [200, 200, 200]));
    const b = image(20, 10, () => [50, 50, 50]);
    const mask = new Uint8Array(200).map((_, i) => (i % 20 < 5 ? 1 : 0));
    const r = flipLdr(a, b, { mask });
    let s = 0;
    for (let i = 0; i < 200; i++) if (mask[i]) s += r.errorMap[i];
    expect(r.maskMean).toBeCloseTo(s / 50, 12);
    expect(flipMagma(0)).toEqual([0.0014619999565184116, 0.0004659999976865947, 0.01386599987745285]);
    // index int(v · 255 + 0.5): 0.5/255 rounds up
    expect(flipMagma(0.5 / 255)).toEqual(flipMagma(1 / 255));
  });

  it.skipIf(!haveFixture)("= NVIDIA's published LDR test: mean 0.159693 and their magma error map (pnpm fixtures:flip)", () => {
    const load = (n) => decodePng(readFileSync(path.join(FIXTURE, n)));
    const ref = load("reference.png");
    const test = load("test.png");
    const want = load("correct_ldrflip_cpp.png");
    const r = flipLdr(ref, test);
    expect(r.mean.toFixed(6)).toBe("0.159693");
    // per pixel: the magma index their map shows vs ours (nearest table entry); f32 sums in a different order move a
    // value across an index boundary now and then (their own C++ and CUDA maps differ the same way, misc/precision.md)
    const ours = flipMagmaImage(r.errorMap, ref.width, ref.height);
    const table = Array.from({ length: 256 }, (_, i) => flipMagma(i / 255).map((c) => Math.trunc(255 * c + 0.5)));
    const indexOf = (d, i) => {
      let best = 0;
      let bestD = Infinity;
      for (let k = 0; k < 256; k++) {
        const e = Math.abs(table[k][0] - d[i * 4]) + Math.abs(table[k][1] - d[i * 4 + 1]) + Math.abs(table[k][2] - d[i * 4 + 2]);
        if (e < bestD) {
          bestD = e;
          best = k;
        }
      }
      return best;
    };
    let same = 0;
    let maxIndex = 0;
    const n = ref.width * ref.height;
    for (let i = 0; i < n; i++) {
      if (ours.data[i * 4] === want.data[i * 4] && ours.data[i * 4 + 1] === want.data[i * 4 + 1] && ours.data[i * 4 + 2] === want.data[i * 4 + 2]) same++;
      else maxIndex = Math.max(maxIndex, Math.abs(indexOf(ours.data, i) - indexOf(want.data, i)));
    }
    expect(same / n).toBeGreaterThan(0.9999);
    expect(maxIndex).toBeLessThanOrEqual(1);
  }, 600_000);
});
