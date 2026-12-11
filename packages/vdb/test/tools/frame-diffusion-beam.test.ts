/**
 * K7.4b-a (issue #25, V320): the internal `diffusionBeam` setting gives his 1D diffusion total the beam term of 'two-sided'
 * (the particular solution p · beam with a Robin boundary), so absorbing media (albedo ≤ ~0.5, where his total is the
 * direct light: V228) scatter. Off is his total bit for bit; albedo 1 is unchanged on (weight 0). The GPU kernels read the
 * same twins (`vdbFrameShadowTransmittanceBeam` / `vdbFrameSpectralShadowTransmittanceBeam` in core/frame/wgsl/chunks.ts).
 */
import { describe, expect, it } from "vitest";
import {
  vdbFrameBeamParamsQuantized,
  vdbFrameBeamStrengthByExtinction,
  vdbFrameBeamTopCode,
  vdbFrameDiffusionBeam,
  vdbFrameMultiScaleLight,
  vdbFrameSpectralMultiScaleLight,
  vdbFrameShadowDepth,
  vdbFrameShadowMarch,
  vdbFrameShadowStep,
  vdbFrameShadowTransmittance,
  vdbFrameSpectralShadowMarch,
  vdbFrameSpectralTransmittanceVoxel3d,
  vdbFrameTransmittanceVoxel3d,
  vdbFrameUnpackSpectralGroup,
  type VDBFrameGridLayout,
} from "../../src/tools/internal.js";

type V3 = [number, number, number];
type V4 = [number, number, number, number];

// m = 1 − ḡ of his dual-lobe 0.8 / −0.3 / 0.2 (0.42) and of HG 0.8 (0.2)
const DUAL = 0.42;
const HG = 0.2;
/** The march depths of a homogeneous path of optical depth x (extinction 1 per unit) at albedo α. */
const depthsAt = (x: number, albedo: number, m: number): V3 => {
  const s = vdbFrameShadowStep(1, 1 - albedo, m);
  return [s[0] * x, s[1] * x, s[2] * x];
};

describe("K7.4b-a diffusion beam term", () => {
  it("is the half-space diffusion solution: φ'' − σ_tr² φ = −3 σ_t' σ_s e^(−x) and the Robin boundary at the light side", () => {
    for (const [albedo, m] of [
      [0.5, DUAL],
      [0.5, HG],
      [0.4, DUAL],
      [0.3, HG],
    ] as const) {
      const a = 1 - albedo;
      const t = a + albedo * m; // σ_t' per unit of extinction
      const q = Math.sqrt(3 * a * t); // σ_tr / σ_t
      const u = Math.min(Math.max((q - 0.75) / 0.25, 0), 1);
      const w = u * u * (3 - 2 * u);
      expect(w).toBeGreaterThan(0);
      const phi = (x: number) => vdbFrameDiffusionBeam(depthsAt(x, albedo, m), 0.75) / w;
      const h = 1e-3;
      for (const x of [0.25, 0.5, 1, 2, 4]) {
        const d2 = (phi(x + h) - 2 * phi(x) + phi(x - h)) / (h * h);
        const source = 3 * t * albedo * Math.exp(-x);
        expect(d2 - q * q * phi(x) + source).toBeCloseTo(0, 4);
      }
      // the Robin boundary φ(0) = 2 D φ'(0), D = 1 / (3 σ_t'): B(x) = φ − 2D φ' extrapolated to 0 from x0 and 2 x0 (the
      // twin returns 0 below x = 1e-4)
      const robin = (x: number) => phi(x) - (2 / (3 * t)) * ((phi(x + h) - phi(x - h)) / (2 * h));
      const x0 = 4e-3;
      expect(2 * robin(x0) - robin(2 * x0)).toBeCloseTo(0, 4);
      expect(phi(1)).toBeGreaterThan(0);
    }
  });

  it("off is his total bit for bit; on keeps his total at albedo 1 (the min rule) and adds light where his total is the direct light", () => {
    for (const m of [DUAL, HG]) {
      for (const x of [0.1, 0.7, 2, 5]) {
        for (const albedo of [1, 0.9, 0.5, 0.3]) {
          const d = depthsAt(x, albedo, m);
          const his: [number, number] = [Math.exp(-d[0]), Math.exp(-vdbFrameShadowDepth(d, m))];
          expect(vdbFrameShadowTransmittance(d, m)).toEqual(his);
          expect(vdbFrameShadowTransmittance(d, m, undefined, false)).toEqual(his);
          const on = vdbFrameShadowTransmittance(d, m, undefined, { scale: 1, ramp: 0.75 });
          expect(on[0]).toBe(his[0]);
          if (albedo >= 0.9) expect(on[1]).toBe(his[1]);
          else expect(on[1]).toBeGreaterThan(his[0] * (1 + 1e-3));
          // ms off (0) never takes the term
          expect(vdbFrameShadowTransmittance(d, 0, undefined, true)).toEqual(vdbFrameShadowTransmittance(d, 0));
          // D54: the default ramp is 0.25 (true = { scale: 1, ramp: 0.25 }); albedo 1 (q = 0) stays his total
          if (albedo === 1) expect(vdbFrameShadowTransmittance(d, m, undefined, true)).toEqual(his);
        }
      }
    }
  });

  // one cascade, 8³ voxels over a 2-unit box; a smooth blob, absorbing (albedo 0.5) or white (albedo 1)
  const grid: VDBFrameGridLayout = { count: 1, resolution: 8, columns: 8, atlasSize: [64, 8], gridMin: [[-1, -1, -1]], gridSize: [[2, 2, 2]], gridVoxel: [[0.25, 0.25, 0.25]] };
  const blobAt = (albedo: number) => (_c: number, uvw: V3) => {
    const d = Math.hypot(uvw[0] - 0.5, uvw[1] - 0.45, uvw[2] - 0.55);
    const e = Math.max(0, 1 - d * 2.4) * 6;
    return [e, e * (1 - albedo)] as [number, number];
  };
  const lights: V4[] = [
    [-0.4, 0.8, 0.45, 1],
    [0.8, 0.9, 0.3, 2],
    [-0.5, 1.2, -0.6, 3],
  ];
  const cells: V3[] = [];
  for (let x = 1; x < 7; x += 2) for (let y = 1; y < 7; y += 2) for (let z = 1; z < 7; z += 2) cells.push([x, y, z]);

  it("slot totals of the transmittance twin: off = no option; albedo 0.5 on > ms off; albedo 1 on = off", () => {
    let brighter = 0;
    for (const cell of cells) {
      const absorbing = blobAt(0.5);
      const none = vdbFrameTransmittanceVoxel3d(absorbing, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, {});
      const off = vdbFrameTransmittanceVoxel3d(absorbing, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, { diffusionBeam: false });
      expect(off).toEqual(none);
      const msOff = vdbFrameTransmittanceVoxel3d(absorbing, grid, 0, cell, lights, [0, 1, 0], 0, -1, null, {});
      const on = vdbFrameTransmittanceVoxel3d(absorbing, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, { diffusionBeam: true });
      // slot totals: t0.zw (slots 0, 1), t1.x (slot 2); directs t2.xyz
      const totals = (t: typeof on) => [t[0][2], t[0][3], t[1][0]];
      const directs = (t: typeof on) => [t[2][0], t[2][1], t[2][2]];
      for (let i = 0; i < 3; i++) {
        // V228: diffusion at albedo 0.5 is the direct light (his total), so off equals ms off
        expect(totals(none)[i]).toBeCloseTo(totals(msOff)[i]!, 12);
        expect(directs(on)[i]).toBe(directs(none)[i]);
        expect(totals(on)[i]).toBeGreaterThanOrEqual(totals(none)[i]!);
        if (directs(on)[i]! < 0.999 && totals(on)[i]! > totals(msOff)[i]! * 1.01) brighter++;
      }
      const white = blobAt(1);
      expect(vdbFrameTransmittanceVoxel3d(white, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, { diffusionBeam: true })).toEqual(
        vdbFrameTransmittanceVoxel3d(white, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, {}),
      );
    }
    expect(brighter).toBeGreaterThan(cells.length);
  });

  it("the spectral twins of a grey medium equal the grey twins with the term on (transmittance and 'volume' march)", () => {
    const greyAt = blobAt(0.5);
    const spectralAt = (c: number, uvw: V3) => {
      const [e, a] = greyAt(c, uvw);
      return { extinction: [e, e, e] as V3, absorption: [a, a, a] as V3 };
    };
    for (const cell of cells.slice(0, 12)) {
      const grey = vdbFrameTransmittanceVoxel3d(greyAt, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, null, { diffusionBeam: true });
      const groups = [0, 1].map((g) => {
        const t = vdbFrameSpectralTransmittanceVoxel3d(spectralAt, grid, 0, cell, lights, [0, 1, 0], DUAL, -1, g, { diffusionBeam: true });
        return vdbFrameUnpackSpectralGroup(t[0], t[1], t[2]);
      });
      const slot = (i: number) => (i === 0 ? groups[0]!.b : i === 1 ? groups[1]!.a : groups[1]!.b);
      for (let c = 0; c < 3; c++) {
        expect(slot(0).x[c]).toBeCloseTo(grey[0][2], 12);
        expect(slot(1).x[c]).toBeCloseTo(grey[0][3], 12);
        expect(slot(2).x[c]).toBeCloseTo(grey[1][0], 12);
      }
    }
    const steps = [0.3, 0.5, 0.8, 0.6, 0.4];
    for (const beam of [false, true]) {
      const g = vdbFrameShadowMarch(steps, [0.5, 0.5, 0.5], DUAL, undefined, beam);
      const s = vdbFrameSpectralShadowMarch(steps, [1, 1, 1], [0.5, 0.5, 0.5], DUAL, undefined, beam);
      for (let c = 0; c < 3; c++) expect(s.y[c]).toBeCloseTo(g[1], 12);
    }
    expect(vdbFrameShadowMarch(steps, [0.5, 0.5, 0.5], DUAL, undefined, true)[1]).toBeGreaterThan(vdbFrameShadowMarch(steps, [0.5, 0.5, 0.5], DUAL)[1] * 1.05);
  });
});

// K7.4b-a1 (D45): the renderer's default is on (absorbing media scatter under diffusion; albedo-1 frames do not move)
describe("diffusionBeam default (D45)", () => {
  it("is on in the core renderer's defaults", async () => {
    const { vdbFrameDefaultSettings } = await import("../../src/core/frame/settings.js");
    expect((vdbFrameDefaultSettings() as unknown as { diffusionBeam: boolean }).diffusionBeam).toBe(true);
  });
});

describe("K7.4b-a2 beam term in the 'multi-scale' lookup", () => {
  // a uniform medium: every level reads (extinction, absorption) = (e, a), so the summed depths are those of one march of
  // the lookup's total length (the levels cover h (2^k - 1) to h (2^(k+1) - 1): 2^levels - 1 voxels of h)
  const lookup = (e: number, a: number, beam: boolean | undefined, g: number) => {
    const grid = { unit: 1, levels: 5, multipleScattering: g, beam };
    return vdbFrameMultiScaleLight(() => [e, a], grid, [0, 0, 0], [0, 1, 0], 1e20);
  };
  const m = DUAL;
  it("is the plain lookup when off, and max(plain, beam) of the same depths when on", () => {
    const depths = vdbFrameShadowStep(0.12, 0.5 * 0.12, m).map((d) => d * 31) as V3;
    const plain = lookup(0.12, 0.06, undefined, m);
    expect(lookup(0.12, 0.06, false, m)).toBe(plain);
    expect(lookup(0.12, 0.06, true, m)).toBeCloseTo(Math.max(plain, vdbFrameDiffusionBeam(depths)), 12);
  });
  it("adds scattered light where his total is the direct light (albedo 0.5) and none at albedo 1 or without scattering", () => {
    expect(lookup(0.12, 0.06, false, m)).toBe(0);
    expect(lookup(0.12, 0.06, true, m)).toBeGreaterThan(1e-3);
    expect(lookup(0.12, 0, true, m)).toBe(lookup(0.12, 0, false, m));
    expect(lookup(0.12, 0.06, true, 0)).toBe(0);
  });
  it("is the same per channel in the spectral lookup", () => {
    const grid = { unit: 1, levels: 5, multipleScattering: m, beam: true };
    const rgb = vdbFrameSpectralMultiScaleLight((): { extinction: V3; absorption: V3 } => ({ extinction: [0.12, 0.12, 0.2], absorption: [0.06, 0.12, 0.1] }), grid, [0, 0, 0], [0, 1, 0], 1e20);
    expect(rgb[0]).toBe(lookup(0.12, 0.06, true, m));
    expect(rgb[2]).toBe(lookup(0.2, 0.1, true, m));
  });
});

describe("K7.4b-a3 beam strength and ramp (internal diffusionBeamScale / diffusionBeamRamp)", () => {
  it("the default ramp is 0.25 (D54; 0.75 is the K7.4b-a1 term); the strength is a plain factor; a lower ramp wakes the beam at mid albedo", () => {
    const d = depthsAt(2, 0.5, DUAL);
    const b = vdbFrameDiffusionBeam(d);
    expect(b).toBeGreaterThan(0);
    expect(vdbFrameDiffusionBeam(d, 0.25)).toBe(b);
    expect(vdbFrameDiffusionBeam(d, 0.75)).toBe(b); // albedo 0.5: q > 1 for both ramps, the weight is 1
    const direct = Math.exp(-d[0]);
    const total = (beam: Parameters<typeof vdbFrameShadowTransmittance>[3]) => vdbFrameShadowTransmittance(d, DUAL, undefined, beam)[1];
    expect(total(true)).toBe(total({ scale: 1, ramp: 0.25 }));
    expect(total(0.5) - direct).toBeCloseTo(0.5 * (total(true) - direct), 12);
    expect(total(0)).toBe(total(false));
    // albedo 0.7: q is below 0.75, so the K7.4b-a1 ramp gives weight 0; the default 0.25 and ramp 0.5 give the beam
    const mid = depthsAt(2, 0.7, DUAL);
    expect(vdbFrameDiffusionBeam(mid, 0.75)).toBe(0);
    expect(vdbFrameDiffusionBeam(mid)).toBeGreaterThan(vdbFrameDiffusionBeam(mid, 0.5));
    expect(vdbFrameDiffusionBeam(mid, 0.5)).toBeGreaterThan(0);
    // albedo 1 (q = 0): off for every ramp above 0
    expect(vdbFrameDiffusionBeam(depthsAt(2, 1, DUAL), 0.25)).toBe(0);
  });

  it("K7.4b-a4: the top ends the weight ramp earlier (full weight from q = top); top 1 is the K7.4b-a3 term; albedo 1 stays off", () => {
    for (const a of [0.5, 0.7, 0.8, 0.9]) {
      const d = depthsAt(2, a, DUAL);
      const q = d[1] / d[0];
      const plain = vdbFrameDiffusionBeam(d);
      expect(vdbFrameDiffusionBeam(d, 0.25, 1)).toBe(plain);
      const u = Math.min(Math.max((q - 0.25) / (0.5 - 0.25), 0), 1);
      const w = (v: number) => v * v * (3 - 2 * v);
      const u1 = Math.min(Math.max((q - 0.25) / 0.75, 0), 1);
      // the weight is the only change: the beam without the ramp is the same, so the ratio is the weight ratio
      expect(vdbFrameDiffusionBeam(d, 0.25, 0.5) * w(u1)).toBeCloseTo(plain * w(u), 12);
      expect(vdbFrameDiffusionBeam(d, 0.25, 0.5)).toBeGreaterThanOrEqual(plain);
    }
    expect(vdbFrameDiffusionBeam(depthsAt(2, 1, DUAL), 0.01, 0.3)).toBe(0);
    expect(vdbFrameDiffusionBeam(depthsAt(2, 0.7, DUAL), 0.25, 1.01)).toBe(vdbFrameDiffusionBeam(depthsAt(2, 0.7, DUAL)));
    const d = depthsAt(2, 0.8, DUAL);
    expect(vdbFrameShadowTransmittance(d, DUAL, undefined, { scale: 1, top: 0.5 })[1]).toBeGreaterThan(vdbFrameShadowTransmittance(d, DUAL, undefined, true)[1]);
    expect(vdbFrameBeamTopCode(1)).toBe(0);
    expect(vdbFrameBeamTopCode(0.4)).toBe(13);
  });

  it("K7.4b-a6: the strength follows the medium's extinction (thin 1 = off); the multi-scale twin reads the word's quantized values", () => {
    // off: thin >= 1 is the base strength at any extinction
    for (const e of [0, 5, 20, 100, 400]) expect(vdbFrameBeamStrengthByExtinction(0.7, 1, 100, e)).toBe(0.7);
    // thin media get `thin` x the strength up to 0.2 x thick, thick media the full one, smoothly between (smoothstep)
    expect(vdbFrameBeamStrengthByExtinction(0.7, 0.75, 100, 5)).toBeCloseTo(0.7 * 0.75, 12);
    expect(vdbFrameBeamStrengthByExtinction(0.7, 0.75, 100, 20)).toBeCloseTo(0.7 * 0.75, 12);
    expect(vdbFrameBeamStrengthByExtinction(0.7, 0.75, 100, 100)).toBeCloseTo(0.7, 12);
    expect(vdbFrameBeamStrengthByExtinction(0.7, 0.75, 100, 1000)).toBeCloseTo(0.7, 12);
    const mid = vdbFrameBeamStrengthByExtinction(0.7, 0.75, 100, 60);
    expect(mid).toBeCloseTo(0.7 * (0.75 + 0.25 * 0.5), 12);
    // strength 0 (beam off) stays 0
    expect(vdbFrameBeamStrengthByExtinction(0, 0.5, 100, 20)).toBe(0);
    // the 'multi-scale' params word stores strength x512, ramp x128, top x32: the twin reads those values
    const [sc, ramp, top] = vdbFrameBeamParamsQuantized({ scale: 0.7, ramp: 0.01, top: 0.4 });
    expect(sc).toBe(358 / 512);
    expect(ramp).toBe(1 / 128);
    expect(top).toBe(13 / 32);
    expect(vdbFrameBeamParamsQuantized({ scale: 1, ramp: 0.25, top: 1 })).toEqual([1, 0.25, 1]);
  });
});
