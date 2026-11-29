/**
 * K7.4c (internal `msExit`, DIVERGES V229): the exit of the scattered light of a scene light. His frame renderer adds the
 * scattered part of a light (total − direct, from any multiple-scattering mode: diffusion, 'two-sided', the network,
 * 'multi-scale') with an isotropic phase. With a forward-peaked phase (Henyey-Greenstein g 0.8) the scattered light near
 * the lit side still travels away from the light, so a view into the back lobe sees too much of it (K7.4 §1.1: +168 % /
 * +194 % on the absorbing and thin bunnies).
 *
 * The model (small-angle transport, Poisson scattering orders): light that reached optical depth τ toward the light has
 * been scattered n ~ Poisson(α τ) times (α the albedo), and the n-th order's mean cosine about the light's travel is ḡⁿ
 * (ḡ the phase's mean cosine; Legendre coefficients multiply under convolution). The scattered light's first moment
 * (flux along the light) is then F = Σ_{n≥1} P(n) ḡⁿ e^{−(1−α)τ} = D^{1 − α ḡ} − D with D = e^{−τ} the direct
 * transmittance. Divided by the scattered total S of the mode it is the scattered radiance's mean cosine μ = F / S,
 * clamped between 0 and ḡ (the first order's; a thick medium's diffuse reservoir makes S ≫ F and μ → 0, isotropic).
 * The exit then weights the scattered light by its phase-weighted angular distribution, relative to isotropic:
 * - `'dipole'`: the K6.Q1c dipole form per lobe, mix_i max(1 + 3 g_i μ cos θ, 0) (the radiance's first Legendre moment);
 * - `'hg'`: the radiance as an HG lobe of mean cosine μ, convolved with each lobe: mix_i HG(g_i μ, cos θ) (exact for HG
 *   under convolution; averages to 1 over the sphere, so it moves no energy on average).
 * `'isotropic'` (default) is his: factor 1. cos θ is the direct term's (view ray · direction to the light).
 * K7.4a-2 `'hg-chroma'`: the `'hg'` factor of each channel divided by the green channel's: only the chromatic part of the
 * exit (a medium whose g differs per channel, `phaseGExponent`, otherwise overshoots most in its most forward-scattering
 * channel); the green channel, and every channel of a grey medium, exit as `'isotropic'`.
 */

import { vdbFrameHenyeyGreenstein, type Vec3, type Vec4 } from "./index.js";
import { vdbFrameMieAsymmetry, vdbFrameMieRgbMode } from "./mie.js";

/** The exit of the scattered light: his isotropic exit, the dipole form or the HG form (module doc). */
export type VDBFrameMsExit = "isotropic" | "dipole" | "hg" | "hg-chroma";

/** The uniform code of an exit mode (0 isotropic, 1 dipole, 2 hg, 3 hg-chroma). */
export function vdbFrameMsExitCode(mode: VDBFrameMsExit | undefined): number {
  return mode === "dipole" ? 1 : mode === "hg" ? 2 : mode === "hg-chroma" ? 3 : 0;
}

/** K7.4a-2: whether the grey slots apply an exit code (`'hg-chroma'`'s green factor is 1: the grey gathers skip it). */
export function vdbFrameMsExitGrey(mode: number): boolean {
  return mode > 0.5 && mode < 2.5;
}

/**
 * The scattered radiance's mean cosine along the light's travel: (D^{1 − α ḡ} − D) / S clamped between 0 and ḡ; 0 when
 * the scattered total S ≤ 1e-6 or D ≤ 0. `direct` D, `scattered` S, `albedo` α (clamped to [0, 1]), `g` ḡ.
 */
export function vdbFrameMsExitMean(direct: number, scattered: number, albedo: number, g: number): number {
  if (!(scattered > 1e-6) || !(direct > 0)) return 0;
  const a = Math.min(1, Math.max(0, albedo));
  const flux = Math.exp(Math.log(direct) * (1 - a * g)) - direct;
  return Math.min(Math.max(flux / scattered, Math.min(g, 0)), Math.max(g, 0));
}

/** Each lobe's g of each channel (as `vdbFramePhaseLobes`, tools/frame/ambient.ts; not imported: grid.ts imports this file). */
function msExitLobes(phase: Vec4, phaseSpectrum: Vec3): [Vec3, Vec3] {
  const mieG: Vec3 = [vdbFrameMieAsymmetry, vdbFrameMieAsymmetry, vdbFrameMieAsymmetry];
  if (phase[3] > vdbFrameMieRgbMode - 0.5) return [mieG, mieG];
  const scale: Vec3 = phaseSpectrum[2] > 0.5 ? [phaseSpectrum[0], 1, phaseSpectrum[1]] : [1, 1, 1];
  const clampG = (g: number) => Math.min(0.99, Math.max(-0.99, g));
  const mie = Math.min(phase[3], 1);
  const lobe = (g: number) => scale.map((s) => clampG(s * g) + (vdbFrameMieAsymmetry - clampG(s * g)) * mie) as Vec3;
  return [lobe(phase[0]), lobe(phase[1])];
}

/**
 * The factor of each channel on the scattered light (module doc). `mode` the uniform code (0: [1, 1, 1]); `phase`,
 * `phaseSpectrum` the renderer's or volume's packing (each lobe's g of each channel as `vdbFramePhaseLobes`);
 * `cosTheta` view ray · direction to the light; `direct`, `scattered`, `albedo` of each channel.
 */
export function vdbFrameMsExitFactor(mode: number, phase: Vec4, phaseSpectrum: Vec3, cosTheta: number, direct: Vec3, scattered: Vec3, albedo: Vec3): Vec3 {
  if (mode < 0.5) return [1, 1, 1];
  const [g0, g1] = msExitLobes(phase, phaseSpectrum);
  const w = phase[2];
  const factor = [0, 1, 2].map((c) => {
    const gMean = g0[c]! + (g1[c]! - g0[c]!) * w;
    const m = vdbFrameMsExitMean(direct[c]!, scattered[c]!, albedo[c]!, gMean);
    if (mode < 1.5) {
      const k = 3 * m * cosTheta;
      const a = Math.max(1 + g0[c]! * k, 0);
      const b = Math.max(1 + g1[c]! * k, 0);
      return a + (b - a) * w;
    }
    const a = vdbFrameHenyeyGreenstein(cosTheta, g0[c]! * m);
    const b = vdbFrameHenyeyGreenstein(cosTheta, g1[c]! * m);
    return a + (b - a) * w;
  }) as Vec3;
  // K7.4a-2 'hg-chroma': the chromatic part only
  if (mode > 2.5) {
    const green = Math.max(factor[1], 1e-6);
    return [factor[0] / green, factor[1] / green, factor[2] / green];
  }
  return factor;
}

/** The grey slots' factor: the green channel's, with the albedo's Rec. 709 luminance (the shadow absorption's). */
export function vdbFrameMsExitFactorGrey(mode: number, phase: Vec4, phaseSpectrum: Vec3, cosTheta: number, direct: number, scattered: number, albedo: Vec3): number {
  const lum = Math.min(1, Math.max(0, albedo[0] * 0.2126 + albedo[1] * 0.7152 + albedo[2] * 0.0722));
  return vdbFrameMsExitFactor(mode, phase, phaseSpectrum, cosTheta, [direct, direct, direct], [scattered, scattered, scattered], [lum, lum, lum])[1];
}
