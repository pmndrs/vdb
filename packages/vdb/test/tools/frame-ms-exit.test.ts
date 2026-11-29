import { describe, expect, it } from "vitest";
import {
  vdbFrameHenyeyGreenstein,
  vdbFrameMsExitCode,
  vdbFrameMsExitFactor,
  vdbFrameMsExitFactorGrey,
  vdbFrameMsExitGrey,
  vdbFrameMsExitMean,
  vdbFrameShadowAbsorption,
  vdbFrameShadowDepth,
  vdbFrameShadowStep,
} from "../../src/tools/internal.js";

// K7.4b: his 1D diffusion total and K7.4c: the exit of the scattered light (tools/frame/ms-exit.ts). Each test pins a
// property a port error would break; the GPU parity and the mutations are in e2e/k6-core.spec.ts.

type V3 = [number, number, number];
type V4 = [number, number, number, number];

/** The depths of a homogeneous march of optical depth `tau` in `n` equal steps (his frameShadowStep sums). */
function march(tau: number, albedo: number, ms: number, n = 64): V3 {
  const depths: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const e = tau / n;
    const s = vdbFrameShadowStep(e, vdbFrameShadowAbsorption(e, [albedo, albedo, albedo]), ms);
    for (let k = 0; k < 3; k++) depths[k] += s[k]!;
  }
  return depths;
}

describe("K7.4b his 1D diffusion total (frameShadowDepth) in absorbing media", () => {
  // depth = min(τ, τ_eff + log(1 + 0.75 τ_r)) with τ_eff = sqrt(3 a (a + s')) τ per unit extinction (a = 1 − α, s' = α m):
  // when sqrt(3 a (a + α m)) ≥ 1 the diffusion branch never wins and the total is the direct transmittance
  const threshold = (ms: number) => {
    // 3 x (x + (1 − x) m) = 1 with x = 1 − α: 3 (1 − m) x² + 3 m x − 1 = 0, x = 2 / (3m + sqrt(9m² + 12 (1 − m)))
    const x = 2 / (3 * ms + Math.sqrt(9 * ms * ms + 12 * (1 - ms)));
    return 1 - x;
  };
  it("is exactly the direct depth at albedo 0.5 for the report phases (no scattered light)", () => {
    // m = 1 − ḡ: dual-lobe 0.8 / −0.3 / 0.2 (0.42), the k6-core probe's 0.6 / −0.3 / 0.2 (0.58)
    for (const ms of [0.42, 0.58, 1]) {
      expect(threshold(ms)).toBeGreaterThan(0.5);
      for (const tau of [0.1, 1, 3, 6, 8, 30]) {
        const d = march(tau, 0.5, ms);
        expect(vdbFrameShadowDepth(d, ms)).toBe(d[0]);
      }
    }
  });
  it("HG g 0.8 (m 0.2) is just below the line at 0.5: diffusion wins only past optical depth ~14 (marches stop at 6 / 8)", () => {
    expect(threshold(0.2)).toBeLessThan(0.5);
    for (const tau of [1, 6, 8, 12]) {
      const d = march(tau, 0.5, 0.2);
      expect(vdbFrameShadowDepth(d, 0.2)).toBe(d[0]);
    }
    const deep = march(20, 0.5, 0.2);
    expect(vdbFrameShadowDepth(deep, 0.2)).toBeLessThan(deep[0]);
  });
  it("carries scattered light at albedo 0.9 (the diffusion branch wins)", () => {
    for (const ms of [0.42, 0.58]) {
      expect(threshold(ms)).toBeLessThan(0.9);
      const d = march(2, 0.9, ms);
      expect(vdbFrameShadowDepth(d, ms)).toBeLessThan(d[0]);
    }
  });
  it("the threshold albedo solves 3 (1 − α)((1 − α) + α m) = 1", () => {
    for (const ms of [0.2, 0.42, 0.58, 1]) {
      const a = threshold(ms);
      expect(3 * (1 - a) * (1 - a + a * ms)).toBeCloseTo(1, 12);
    }
  });
});

describe("K7.4c vdbFrameMsExitMean", () => {
  it("is the Poisson small-angle first moment: Σ_{n≥1} P(n; α τ) ḡⁿ e^{−(1−α) τ} over the scattered total, clamped to ḡ", () => {
    for (const [tau, albedo, g] of [
      [0.3, 1, 0.8],
      [2, 0.9, 0.58],
      [5, 0.5, 0.8],
    ] as const) {
      const lambda = albedo * tau;
      let flux = 0;
      let scattered = 0;
      let p = Math.exp(-lambda);
      for (let n = 1; n < 200; n++) {
        p *= lambda / n;
        flux += p * Math.pow(g, n);
        scattered += p;
      }
      flux *= Math.exp(-(1 - albedo) * tau);
      scattered *= Math.exp(-(1 - albedo) * tau);
      const direct = Math.exp(-tau);
      expect(Math.exp(Math.log(direct) * (1 - albedo * g)) - direct).toBeCloseTo(flux, 12);
      // with the Poisson model's own scattered total: its mean cosine E[gⁿ | n ≥ 1] ≤ ḡ (no clamp)
      expect(vdbFrameMsExitMean(direct, scattered, albedo, g)).toBeCloseTo(flux / scattered, 12);
      expect(flux / scattered).toBeLessThanOrEqual(g);
    }
  });
  it("tends to ḡ (the first order) at small depth and to 0 when the scattered total is a deep diffuse reservoir", () => {
    expect(vdbFrameMsExitMean(Math.exp(-1e-4), 1e-4, 1, 0.8)).toBeCloseTo(0.8, 3);
    expect(vdbFrameMsExitMean(Math.exp(-10), 0.4, 1, 0.8)).toBeLessThan(0.35);
    expect(vdbFrameMsExitMean(Math.exp(-10), 50, 1, 0.8)).toBeLessThan(0.003);
  });
  it("is 0 without scattered light, without direct light or at albedo 0; negative g gives a negative mean", () => {
    expect(vdbFrameMsExitMean(0.5, 0, 1, 0.8)).toBe(0);
    expect(vdbFrameMsExitMean(0, 0.2, 1, 0.8)).toBe(0);
    expect(vdbFrameMsExitMean(0.5, 0.2, 0, 0.8)).toBe(0);
    const m = vdbFrameMsExitMean(0.5, 0.2, 1, -0.3);
    expect(m).toBeLessThan(0);
    expect(m).toBeGreaterThanOrEqual(-0.3);
  });
});

describe("K7.4c vdbFrameMsExitFactor", () => {
  const hg: V4 = [0.8, 0, 0, 0];
  const dual: V4 = [0.8, -0.3, 0.2, 0];
  const grey: V3 = [1, 1, 0];
  it("code 0 (his isotropic exit) is 1; the codes", () => {
    expect(vdbFrameMsExitFactor(0, hg, grey, -1, [0.3, 0.3, 0.3], [0.5, 0.5, 0.5], [1, 1, 1])).toEqual([1, 1, 1]);
    expect([vdbFrameMsExitCode("isotropic"), vdbFrameMsExitCode("dipole"), vdbFrameMsExitCode("hg"), vdbFrameMsExitCode("hg-chroma"), vdbFrameMsExitCode(undefined)]).toEqual([0, 1, 2, 3, 0]);
  });
  it("'hg' is the HG convolution: lobe g_i × μ at cos θ, and averages to 1 over the sphere (moves no energy)", () => {
    const direct = 0.6;
    const scattered = 0.25;
    for (const phase of [hg, dual]) {
      const gMean = phase[0] + (phase[1] - phase[0]) * phase[2];
      const m = vdbFrameMsExitMean(direct, scattered, 1, gMean);
      expect(m).toBeGreaterThan(0.2);
      const at = (c: number) => vdbFrameMsExitFactor(2, phase, grey, c, [direct, direct, direct], [scattered, scattered, scattered], [1, 1, 1])[1];
      const want = vdbFrameHenyeyGreenstein(-0.7, phase[0] * m) * (1 - phase[2]) + vdbFrameHenyeyGreenstein(-0.7, phase[1] * m) * phase[2];
      expect(at(-0.7)).toBeCloseTo(want, 12);
      // ∫ f dω / 4π = ½ ∫ f(c) dc (midpoint rule, 20000 cells)
      let mean = 0;
      const n = 20000;
      for (let i = 0; i < n; i++) mean += at(-1 + (2 * (i + 0.5)) / n) / n;
      expect(mean).toBeCloseTo(1, 4);
      // back-lobe views see less of the scattered light, forward views more
      expect(at(-1)).toBeLessThan(0.6);
      expect(at(1)).toBeGreaterThan(2);
    }
  });
  it("'dipole' is mix_i max(1 + 3 g_i μ cos θ, 0) (the K6.Q1c form per lobe)", () => {
    const direct = 0.6;
    const scattered = 0.25;
    const gMean = 0.8 * 0.8 - 0.3 * 0.2;
    const m = vdbFrameMsExitMean(direct, scattered, 1, gMean);
    for (const c of [-1, -0.3, 0, 0.4, 1]) {
      const f = vdbFrameMsExitFactor(1, dual, grey, c, [direct, direct, direct], [scattered, scattered, scattered], [1, 1, 1]);
      const want = Math.max(1 + 3 * 0.8 * m * c, 0) * 0.8 + Math.max(1 - 3 * 0.3 * m * c, 0) * 0.2;
      expect(f[0]).toBeCloseTo(want, 12);
      expect(f[1]).toBeCloseTo(want, 12);
    }
  });
  it("per channel: a spectral phase scales each lobe's g (clamped to ±0.99) and each channel has its own mean", () => {
    const spectrum: V3 = [1.4, 0.6, 1];
    const f = vdbFrameMsExitFactor(2, hg, spectrum, -0.8, [0.6, 0.6, 0.6], [0.25, 0.25, 0.25], [1, 1, 1]);
    // red g 0.99 (clamped), green 0.8, blue 0.48: the back view sees least of the most forward channel
    expect(f[0]).toBeLessThan(f[1]);
    expect(f[1]).toBeLessThan(f[2]);
    const perChannel = vdbFrameMsExitFactor(2, hg, grey, -0.8, [0.6, 0.4, 0.2], [2, 2, 2], [1, 0.8, 0.5]);
    expect(new Set(perChannel).size).toBe(3);
  });
  it("Lorenz-Mie modes use the table asymmetry (0.8526) for both lobes", () => {
    const mie = vdbFrameMsExitFactor(2, [0.8, -0.3, 0.2, 1], grey, -0.5, [0.6, 0.6, 0.6], [0.25, 0.25, 0.25], [1, 1, 1])[1];
    const asHg = vdbFrameMsExitFactor(2, [0.8526, 0.8526, 0.2, 0], grey, -0.5, [0.6, 0.6, 0.6], [0.25, 0.25, 0.25], [1, 1, 1])[1];
    expect(mie).toBeCloseTo(asHg, 6);
  });
  it("the grey slots' factor is the green channel's with the albedo's luminance", () => {
    const albedo: V3 = [0.9, 0.5, 0.2];
    const lum = 0.2126 * 0.9 + 0.7152 * 0.5 + 0.0722 * 0.2;
    const g = vdbFrameMsExitFactorGrey(2, hg, grey, -0.6, 0.5, 0.3, albedo);
    expect(g).toBeCloseTo(vdbFrameMsExitFactor(2, hg, grey, -0.6, [0.5, 0.5, 0.5], [0.3, 0.3, 0.3], [lum, lum, lum])[1], 14);
  });
});

describe("K7.4a-2 'hg-chroma': the chromatic part of the 'hg' exit", () => {
  // his 'dark-smoke' preset: HG g 0.577 at 550 nm, phaseGExponent 0.513 (red g 0.530, blue 0.639)
  const smoke: V4 = [0.577, 0, 0, 0];
  const spectrum: V3 = [Math.pow(650 / 550, -0.513), Math.pow(450 / 550, -0.513), 1];
  const direct: V3 = [0.4, 0.3, 0.2];
  const scattered: V3 = [0.35, 0.4, 0.45];
  const albedo: V3 = [0.84, 0.86, 0.88];
  it("is the 'hg' factor of each channel over the green channel's (green exactly 1)", () => {
    for (const cos of [-0.9, -0.2, 0.5]) {
      const hgF = vdbFrameMsExitFactor(2, smoke, spectrum, cos, direct, scattered, albedo);
      const chroma = vdbFrameMsExitFactor(3, smoke, spectrum, cos, direct, scattered, albedo);
      expect(chroma[1]).toBe(1);
      expect(chroma[0]).toBeCloseTo(hgF[0] / hgF[1], 14);
      expect(chroma[2]).toBeCloseTo(hgF[2] / hgF[1], 14);
    }
    // a back-lobe view (the report scenes' sun): the most forward channel (blue) sees the least, red the most
    const back = vdbFrameMsExitFactor(3, smoke, spectrum, -0.8, [0.3, 0.3, 0.3], [0.4, 0.4, 0.4], [0.86, 0.86, 0.86]);
    expect(back[0]).toBeGreaterThan(1);
    expect(back[2]).toBeLessThan(1);
  });
  it("is exactly 1 for a grey medium (equal channels, no phase spectrum), so it moves no grey frame", () => {
    for (const phase of [smoke, [0.8, -0.3, 0.2, 0] as V4]) {
      for (const cos of [-1, -0.4, 0.3, 1]) {
        expect(vdbFrameMsExitFactor(3, phase, [1, 1, 0], cos, [0.3, 0.3, 0.3], [0.5, 0.5, 0.5], [0.9, 0.9, 0.9])).toEqual([1, 1, 1]);
      }
    }
    // the grey 'frame' slots skip codes 0 and 3 (green factor 1: his code path), and apply 1 and 2
    expect([0, 1, 2, 3].map(vdbFrameMsExitGrey)).toEqual([false, true, true, false]);
  });
});
