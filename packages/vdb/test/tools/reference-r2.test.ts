import { describe, expect, it } from "vitest";
import {
  vdbRefBeerLambert,
  vdbRefEnvPdf,
  vdbRefEnvSample,
  vdbRefEnvTexelOf,
  vdbRefEnvTexelPdf,
  vdbRefEnvironmentRadiance,
  vdbRefHenyeyGreenstein,
  vdbRefInvert4,
  vdbRefMisWeight,
  vdbRefPhaseTablePdf,
  vdbRefPhaseTableSample,
  vdbRefRng,
  vdbRefVolumeInterval,
  vdbReferenceConstantMediumCpu,
  vdbReferenceEnvironmentSampler,
  vdbReferenceMiePhaseTable,
  vdbReferencePhaseTable,
  vdbReferenceRenderCpu,
  vdbReferenceStatistics,
  type VDBRefVec3,
  type VDBReferenceEquirect,
  type VDBReferenceMutation,
  type VDBReferenceScene,
  type VDBReferenceSettings,
} from "../../src/tools/internal.js";

// K6.R2: next-event estimation of the reference's equirect map with multiple importance sampling (power heuristic
// against the phase-sampled escape). Each piece against a closed form or a quadrature, with fail-before mutations:
// the sampler (E[L/p] = ∫ L dω, E[1/p] = 4π, the sampled texel is the looked-up one), the phase tables' densities,
// single scattering of a non-uniform rotated map through a ball (both estimators = the quadrature), the white furnace
// under a constant map, and 'mis' = 'phase' per channel through many bounces with a Mie RGB table. The GPU kernel runs
// against this twin in e2e/k6-reference.spec.ts (`variant=env`).

const W = 8;
const H = 8;
const HALF = 1.5;

function orthoCamera(): VDBReferenceScene["camera"] {
  const n = 0.1;
  const f = 100;
  const p = [1 / HALF, 0, 0, 0, 0, 1 / HALF, 0, 0, 0, 0, -2 / (f - n), 0, 0, 0, -(f + n) / (f - n), 1];
  return { cameraToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1], projectionInverse: vdbRefInvert4(p), orthographic: true };
}

function orthoRay(px: number, py: number): { o: VDBRefVec3; d: VDBRefVec3 } {
  const x = (((px + 0.5) / W) * 2 - 1) * HALF;
  const y = ((1 - (py + 0.5) / H) * 2 - 1) * HALF;
  return { o: [x, y, 5], d: [0, 0, -1] };
}

const BALL = [2.4, 0, 0, 0, 0, 2.4, 0, 0, 0, 0, 2.4, 0, 0.1, -0.05, 0, 1];
const TURN = 0.7;
const ROTATION = [Math.cos(TURN), 0, Math.sin(TURN), 0, 1, 0, -Math.sin(TURN), 0, Math.cos(TURN)];

/** A sky (blue up, warm down) with a sun texel ~40× the sky, rotated. */
function skyMap(w: number, h: number, sun: [number, number] = [11, 2]): VDBReferenceEquirect {
  const data = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const up = 1 - (y + 0.5) / h;
    const k = (y * w + x) * 4;
    data.set([0.2 + 0.4 * (1 - up), 0.25 + 0.3 * up, 0.3 + 0.7 * up, 1], k);
    if (x === sun[0] && y === sun[1]) data.set([30, 26, 18, 1], k);
  }
  return { width: w, height: h, data, intensity: 0.8, rotation: ROTATION };
}

/** Σ L Ω per channel over the map's texels (f64 edges). */
function mapIntegral(m: VDBReferenceEquirect): number[] {
  const out = [0, 0, 0];
  for (let y = 0; y < m.height; y++) {
    const omega = ((2 * Math.PI) / m.width) * (Math.sin(Math.PI * (0.5 - y / m.height)) - Math.sin(Math.PI * (0.5 - (y + 1) / m.height)));
    for (let x = 0; x < m.width; x++) for (let c = 0; c < 3; c++) out[c] += m.data[(y * m.width + x) * 4 + c]! * (m.intensity ?? 1) * omega;
  }
  return out;
}

interface Check {
  over: number;
  maxZ: number;
  meanZ: number;
}

function check(scene: VDBReferenceScene, settings: VDBReferenceSettings, batches: number, expected: (px: number, py: number) => number[], mutate?: VDBReferenceMutation): Check {
  const accum = vdbReferenceRenderCpu(scene, [vdbReferenceConstantMediumCpu(1)], settings, { batches, ...(mutate ? { mutate } : {}) });
  const { mean, stderr } = vdbReferenceStatistics(accum);
  let over = 0;
  let maxZ = 0;
  let sumE = 0;
  let sumS2 = 0;
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const want = expected(px, py);
    let bad = false;
    for (let c = 0; c < 4; c++) {
      const i = (py * W + px) * 4 + c;
      const e = mean[i]! - want[c]!;
      const s = stderr[i]!;
      if (Math.abs(e) > 4.5 * s + 1e-6) bad = true;
      if (Math.abs(e) > 1e-6) maxZ = Math.max(maxZ, Math.abs(e) / Math.max(s, 1e-12));
      sumE += e;
      sumS2 += s * s;
    }
    if (bad) over++;
  }
  return { over, maxZ, meanZ: sumE / Math.sqrt(Math.max(sumS2, 1e-30)) };
}
const passes = (c: Check) => {
  if (process.env.REF_DEBUG) console.log(JSON.stringify(c));
  return c.over <= 1 && Math.abs(c.meanZ) < 4;
};

describe("K6.R2 environment sampler", { timeout: 300_000 }, () => {
  const map = skyMap(24, 12);
  const s = vdbReferenceEnvironmentSampler(map);

  it("the power heuristic's weights of two techniques sum to 1, also at extreme densities", () => {
    for (const [p, q] of [[1, 1], [0.3, 7], [1e-9, 2], [5e30, 1e-3], [0, 3], [2, 0]]) {
      expect(vdbRefMisWeight(p!, q!) + vdbRefMisWeight(q!, p!)).toBeCloseTo(1, 12);
    }
    expect(vdbRefMisWeight(0, 0)).toBe(1);
  });

  it("is unbiased: E[L/p] = ∫ L dω per channel, E[1/p] = 4π, and the sampled texel is the one the lookup reads", () => {
    const run = (mutate?: string) => {
      const rng = vdbRefRng(7, 0, 0);
      const n = 100000;
      const e = [0, 0, 0];
      let inv = 0;
      let unit = 0;
      let same = 0;
      let pdfEqual = 0;
      const counts = new Float64Array(map.width * map.height);
      for (let i = 0; i < n; i++) {
        const smp = vdbRefEnvSample(map, s, [rng.next(), rng.next(), rng.next(), rng.next()], mutate);
        counts[smp.texel[1] * map.width + smp.texel[0]]++;
        for (let c = 0; c < 3; c++) e[c] += smp.radiance[c]! / smp.pdf / n;
        inv += 1 / smp.pdf / n;
        unit = Math.max(unit, Math.abs(Math.hypot(...smp.dir) - 1));
        const t = vdbRefEnvTexelOf(map, smp.dir);
        if (t[0] === smp.texel[0] && t[1] === smp.texel[1]) {
          same++;
          if (vdbRefEnvPdf(map, s, smp.dir, mutate) === smp.pdf) pdfEqual++;
        }
      }
      // each texel's sampling frequency against its density × its exact solid angle (texels sampled ≥ 200 times)
      let freq = 0;
      for (let y = 0; y < map.height; y++) {
        const omega = ((2 * Math.PI) / map.width) * (Math.sin(Math.PI * (0.5 - y / map.height)) - Math.sin(Math.PI * (0.5 - (y + 1) / map.height)));
        for (let x = 0; x < map.width; x++) {
          const c = counts[y * map.width + x]!;
          if (c >= 200) freq = Math.max(freq, Math.abs(c / n / (vdbRefEnvTexelPdf(s, x, y, mutate) * omega) - 1));
        }
      }
      return { e, inv, unit, same: same / n, pdfEqual: pdfEqual / n, freq };
    };
    const want = mapIntegral(map);
    const ok = run();
    if (process.env.REF_DEBUG) console.log(JSON.stringify({ ok, want }));
    // luminance-proportional sampling: L/p is nearly constant, so the per-channel means converge fast
    for (let c = 0; c < 3; c++) expect(ok.e[c]! / want[c]! - 1).toBeLessThan(2e-3);
    for (let c = 0; c < 3; c++) expect(ok.e[c]! / want[c]! - 1).toBeGreaterThan(-2e-3);
    expect(ok.inv / (4 * Math.PI) - 1).toBeCloseTo(0, 1);
    expect(ok.unit).toBeLessThan(1e-12);
    expect(ok.same).toBeGreaterThan(0.9999);
    expect(ok.pdfEqual).toBe(ok.same);
    expect(ok.freq).toBeLessThan(0.25);
    // fail-before: the texel's mean solid angle instead of its own
    const bad = run("env-pdf");
    if (process.env.REF_DEBUG) console.log(JSON.stringify({ bad }));
    expect(bad.freq).toBeGreaterThan(0.5);
  });

  it("a map with no light has nothing to sample (total 0: the escapes gather it alone)", () => {
    const dark = { width: 8, height: 4, data: new Float32Array(8 * 4 * 4) };
    expect(vdbReferenceEnvironmentSampler(dark).total).toBe(0);
    const scene: VDBReferenceScene = { camera: orthoCamera(), volumes: [{ localToWorld: BALL, sigma: 1, majorant: 1, shape: "sphere" }], environment: { equirect: dark } };
    const a = vdbReferenceRenderCpu(scene, [vdbReferenceConstantMediumCpu(1)], { width: W, height: H, spp: 2, maxBounces: 4, seed: 2 }, { batches: 2 });
    expect(a.sum.every((v, i) => (i % 4 === 3 ? true : v === 0))).toBe(true);
  });
});

describe("K6.R2 phase table densities", { timeout: 300_000 }, () => {
  const hg = (c: number, g: number) => (1 - g * g) / Math.pow(1 + g * g - 2 * g * c, 1.5);
  const mixed = vdbReferencePhaseTable(
    Array.from({ length: 512 * 3 }, (_, k) => {
      const u = Math.floor(k / 3) / 511;
      const c = Math.cos(Math.PI * u * u);
      return [1, hg(c, 0.8), hg(c, -0.6)][k % 3]!;
    }),
    512,
  );
  it("the density at a sample's cos θ is the sample's density, and it integrates to 1 over the sphere", () => {
    for (const t of [mixed, vdbReferenceMiePhaseTable("rgb")]) {
      let close = 0;
      const n = 20000;
      for (let i = 0; i < n; i++) {
        const smp = vdbRefPhaseTableSample(t, (i + 0.5) / n);
        if (Math.abs(vdbRefPhaseTablePdf(t, smp.cosTheta) / smp.pdf - 1) < 1e-6) close++;
      }
      // a sample on an interval edge can read the neighbour's (equal-size) interval
      expect(close / n).toBeGreaterThan(0.995);
      // from u = 1e-3 on: below it cos θ = cos(π u²) rounds toward 1 and the density (∝ u⁻³ there) loses its digits;
      // the cone holds < 1e-6 of the mass
      let integral = 0;
      const m = 400000;
      for (let i = 0; i < m; i++) {
        const u = 1e-3 + ((i + 0.5) / m) * (1 - 1e-3);
        integral += (vdbRefPhaseTablePdf(t, Math.cos(Math.PI * u * u)) * 4 * Math.PI * Math.PI * u * Math.sin(Math.PI * u * u) * (1 - 1e-3)) / m;
      }
      expect(integral).toBeCloseTo(1, 3);
    }
  });
});

describe("K6.R2 single scattering of a non-uniform map (maxBounces 1)", { timeout: 300_000 }, () => {
  // A 16 × 8 rotated sky with a sun through an HG 0.4 ball, RGB albedo: the quadrature integrates every texel on 6 × 6
  // sub-cells (uniform in solid angle), so it reads exactly the map the twin reads.
  const map = skyMap(16, 8);
  const albedo: VDBRefVec3 = [0.9, 0.8, 0.7];
  const sigma = 0.9;
  const g = 0.4;
  const scene: VDBReferenceScene = { camera: orthoCamera(), volumes: [{ localToWorld: BALL, sigma, majorant: 1, albedo, phase: { g }, shape: "sphere" }], environment: { equirect: map } };
  const m = { localToWorld: BALL, sphere: true, sigma };
  const w2l = vdbRefInvert4(BALL);
  const K = 6;
  const dirs: { d: VDBRefVec3; w: number[] }[] = [];
  for (let y = 0; y < map.height; y++) {
    const top = Math.sin(Math.PI * (0.5 - y / map.height));
    const bottom = Math.sin(Math.PI * (0.5 - (y + 1) / map.height));
    const omega = ((2 * Math.PI) / map.width) * (top - bottom);
    for (let x = 0; x < map.width; x++) {
      const k = (y * map.width + x) * 4;
      const L = [0, 1, 2].map((c) => map.data[k + c]! * map.intensity!);
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
        const phi = 2 * Math.PI * ((x + (i + 0.5) / K) / map.width - 0.5);
        const my = bottom + ((top - bottom) * (j + 0.5)) / K;
        const r = Math.sqrt(1 - my * my);
        const mm = [r * Math.cos(phi), my, r * Math.sin(phi)];
        const R = ROTATION;
        const d: VDBRefVec3 = [R[0]! * mm[0]! + R[3]! * mm[1]! + R[6]! * mm[2]!, R[1]! * mm[0]! + R[4]! * mm[1]! + R[7]! * mm[2]!, R[2]! * mm[0]! + R[5]! * mm[1]! + R[8]! * mm[2]!];
        dirs.push({ d, w: L.map((l) => (l * omega) / (K * K)) });
      }
    }
  }
  const expected = (px: number, py: number) => {
    const r = orthoRay(px, py);
    const T = vdbRefBeerLambert(m, r.o, r.d);
    const [t0, t1] = vdbRefVolumeInterval(w2l, true, r.o, r.d, 1e30);
    if (!(t0 < t1)) return [0, 0, 0, T];
    const n = 32;
    const h = (t1 - t0) / n;
    const s = [0, 0, 0];
    for (let k = 0; k <= n; k++) {
      const t = t0 + k * h;
      const x = [r.o[0] + t * r.d[0], r.o[1] + t * r.d[1], r.o[2] + t * r.d[2]];
      const inner = [0, 0, 0];
      for (const { d, w } of dirs) {
        const [, e1] = vdbRefVolumeInterval(w2l, true, x, d, 1e30);
        const f = vdbRefHenyeyGreenstein(r.d[0] * d[0] + r.d[1] * d[1] + r.d[2] * d[2], g) * Math.exp(-sigma * Math.max(e1, 0));
        for (let c = 0; c < 3; c++) inner[c] += w[c]! * f;
      }
      const wk = (k === 0 || k === n ? 1 : k % 2 ? 4 : 2) * Math.exp(-sigma * (t - t0));
      for (let c = 0; c < 3; c++) s[c] += wk * inner[c]!;
    }
    return [0, 1, 2].map((c) => (sigma * albedo[c]! * s[c]! * h) / 3).concat([T]);
  };
  const cache = new Map<string, number[]>();
  const exp = (px: number, py: number) => {
    const key = `${px},${py}`;
    if (!cache.has(key)) cache.set(key, expected(px, py));
    return cache.get(key)!;
  };
  const settings = (environmentSampling: "mis" | "phase"): VDBReferenceSettings => ({ width: W, height: H, spp: 16, maxBounces: 1, seed: 21, environmentSampling });

  it("'mis' and 'phase' = the quadrature", () => {
    expect(passes(check(scene, settings("mis"), 24, exp)), "mis").toBe(true);
    // the escapes find the sun by chance: heavy-tailed batch means, so more batches for the σ estimates
    expect(passes(check(scene, settings("phase"), 96, exp)), "phase").toBe(true);
  });

  it("'mis' is less noisy than 'phase' on the sun-lit map", () => {
    const noise = (e: "mis" | "phase") => {
      const { mean, stderr } = vdbReferenceStatistics(vdbReferenceRenderCpu(scene, [vdbReferenceConstantMediumCpu(1)], settings(e), { batches: 24 }));
      let rel = 0;
      let n = 0;
      for (let i = 0; i < mean.length; i += 4) if (mean[i + 1]! > 1e-3) {
        rel += stderr[i + 1]! / mean[i + 1]!;
        n++;
      }
      return rel / n;
    };
    const a = noise("mis");
    const b = noise("phase");
    if (process.env.REF_DEBUG) console.log(JSON.stringify({ mis: a, phase: b }));
    expect(a).toBeLessThan(0.7 * b);
  });

  it("fail-before: the map's density without each texel's solid angle, or the escape's weight 1, fails the quadrature", () => {
    expect(passes(check(scene, settings("mis"), 24, exp, "env-pdf"))).toBe(false);
    expect(passes(check(scene, settings("mis"), 24, exp, "mis-weight"))).toBe(false);
  });
});

describe("K6.R2 white furnace and many bounces under a map", { timeout: 300_000 }, () => {
  /** L + T·Le = Le per channel. */
  function furnace(scene: VDBReferenceScene, le: number[], mutate?: VDBReferenceMutation) {
    const accum = vdbReferenceRenderCpu(scene, [vdbReferenceConstantMediumCpu(1)], { width: W, height: H, spp: 8, maxBounces: 4096, seed: 3 }, { batches: 24, ...(mutate ? { mutate } : {}) });
    const { mean, stderr } = vdbReferenceStatistics(accum);
    let over = 0;
    let sumE = 0;
    let sumS2 = 0;
    for (let i = 0; i < W * H; i++) {
      for (let c = 0; c < 3; c++) {
        const e = mean[i * 4 + c]! + mean[i * 4 + 3]! * le[c]! - le[c]!;
        const s = stderr[i * 4 + c]! + le[c]! * stderr[i * 4 + 3]!;
        if (Math.abs(e) > 4.5 * s + 1e-6) over++;
        sumE += e;
        sumS2 += s * s;
      }
    }
    if (process.env.REF_DEBUG) console.log(JSON.stringify({ mutate, over, meanZ: sumE / Math.sqrt(sumS2) }));
    return over <= 2 && Math.abs(sumE / Math.sqrt(sumS2)) < 4;
  }

  it("a constant map conserves energy with MIS (dual-lobe and Mie RGB); counting the map twice breaks it", () => {
    const le = [0.5, 0.4, 0.3];
    const data = new Float32Array(16 * 8 * 4);
    for (let i = 0; i < 16 * 8; i++) data.set([...le, 1], i * 4);
    const environment = { equirect: { width: 16, height: 8, data, rotation: ROTATION } };
    const dual: VDBReferenceScene = { camera: orthoCamera(), volumes: [{ localToWorld: BALL, sigma: 1.4, majorant: 1.1, albedo: [1, 1, 1], phase: { g: 0.6, backG: -0.3, backWeight: 0.25 }, shape: "sphere" }], environment };
    const mie: VDBReferenceScene = { ...dual, volumes: [{ ...dual.volumes[0]!, phase: { g: 0, table: vdbReferenceMiePhaseTable("rgb") } }] };
    expect(furnace(dual, le)).toBe(true);
    expect(furnace(mie, le)).toBe(true);
    expect(furnace(dual, le, "mis-weight")).toBe(false);
  });

  it("'mis' = 'phase' per channel through many bounces (Mie RGB, a non-uniform map); the wrong density moves a channel", () => {
    const scene: VDBReferenceScene = {
      camera: orthoCamera(),
      volumes: [{ localToWorld: BALL, sigma: 1.2, majorant: 1.1, albedo: [0.95, 0.9, 0.85], phase: { g: 0, table: vdbReferenceMiePhaseTable("rgb") }, shape: "sphere" }],
      environment: { equirect: skyMap(16, 8, [5, 3]), uniform: [0.02, 0.02, 0.03] },
    };
    const run = (e: "mis" | "phase", batches: number, mutate?: VDBReferenceMutation) =>
      vdbReferenceStatistics(vdbReferenceRenderCpu(scene, [vdbReferenceConstantMediumCpu(1)], { width: W, height: H, spp: 16, maxBounces: 64, seed: e === "mis" ? 5 : 6 }, { batches, ...(mutate ? { mutate } : {}) }));
    const z = (a: ReturnType<typeof run>, b: ReturnType<typeof run>) =>
      [0, 1, 2].map((c) => {
        let e = 0;
        let s2 = 0;
        for (let i = c; i < a.mean.length; i += 4) {
          e += a.mean[i]! - b.mean[i]!;
          s2 += a.stderr[i]! ** 2 + b.stderr[i]! ** 2;
        }
        return e / Math.sqrt(s2);
      });
    const mis = run("mis", 48);
    const phase = run("phase", 192);
    const ok = z(mis, phase);
    const bad = z(run("mis", 96, "env-pdf"), phase);
    if (process.env.REF_DEBUG) console.log(JSON.stringify({ ok, bad }));
    expect(Math.max(...ok.map(Math.abs))).toBeLessThan(4);
    expect(Math.max(...bad.map(Math.abs))).toBeGreaterThan(6);
  });
});

// CPU path tracing at f64: minutes on a loaded machine (each describe carries a 300 s timeout)
// keep the environment lookup and the sampler's texel mapping one function (the twin's radiance reads the same texel)
it("K6.R2: the radiance lookup and the sampler map a direction to the same texel", () => {
  const map = skyMap(16, 8);
  const rng = vdbRefRng(9, 0, 0);
  for (let i = 0; i < 2000; i++) {
    const z = 2 * rng.next() - 1;
    const phi = 2 * Math.PI * rng.next();
    const r = Math.sqrt(1 - z * z);
    const d = [r * Math.cos(phi), z, r * Math.sin(phi)];
    const [x, y] = vdbRefEnvTexelOf(map, d);
    const want = [0, 1, 2].map((c) => map.data[(y * 16 + x) * 4 + c]! * map.intensity!);
    expect(vdbRefEnvironmentRadiance({ equirect: map }, d)).toEqual(want);
  }
});
