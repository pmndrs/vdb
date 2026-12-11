// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/webgpu/FrameRenderer.js L191–246 (the settings: names, meanings and defaults).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: engine-free (K6.1); the K6 fields (occlusion, ambient occlusion, multi-scale, the adaptive shadow grid).
// Divergences: DIVERGES.md V33, V67, K6.1 rows.

import { vdbFrameBeamStrengthByExtinction } from "../../tools/frame/index.js";

/**
 * The settings of the core frame renderer (K6.1, design §2.2): his `frameRenderer.settings` (the same names, meanings
 * and v0.26 defaults), plus the K6 fields. Since K6.8 `@pmndrs/vdb/three`'s `VDBFrameRenderer.settings` is this type
 * (one declaration).
 */

/** Phase functions (his `phase`). */
export type VDBFramePhaseName = "isotropic" | "henyey-greenstein" | "dual-lobe" | "lorenz-mie" | "lorenz-mie-rgb";

/**
 * Multiple scattering modes (his `multipleScattering`, plus K6.3: `'mlp'` and `'multi-scale'` (K7.3, his 4e2d46f)).
 * `'neural'` and `'mlp'` are EXPERIMENTAL: both run the core's generic small-MLP evaluator on `renderer.mlp` (our
 * trained network by default, K6.N), whose data shape may change before 1.0.
 */
export type VDBFrameMultipleScatteringMode = boolean | "two-sided" | "octaves" | "neural" | "mlp" | "multi-scale";

/**
 * The renderer's settings (`vdbFrameDefaultSettings()`; his `frameRenderer.settings`, K6.10a: each field's doc ported
 * from the deleted `./three` `VDBFrameRendererSettings`). Values out of the device's range clamp with a one-time
 * warning (`shadowResolution`, `castShadowMapSize`).
 */
export interface VDBFrameSettings {
  /** Froxel grid width (default 512). */
  width: number;
  /** Froxel grid height (default 512). */
  height: number;
  /** N > 0: at most one froxel per N x N viewport pixels. 0: no cap. */
  pixelsPerFroxel: number;
  /** Slices (default 24). */
  depth: number;
  /** Most sub-steps across one slice (default 32). */
  subSteps: number;
  /** Near distance of the froxel slices in view units (default 0.1). */
  near: number;
  /** Far distance of the froxel slices in view units (default Infinity: the camera far plane). */
  far: number;
  /** View distance where the density fades to 0 (FogExp2-like). Infinity: no fade. */
  fadeRadius: number;
  /** Golden-ratio jitter of the sub-steps, shadow start and grid marches (default false). */
  jitter: boolean;
  /** His froxel reprojection with a neighbourhood clamp (default true, his; V33). */
  temporal: boolean;
  /** History weight of the temporal pass (0.01–1; his default 0.2). */
  temporalBlend: number;
  /** `'volume'`: each volume lights itself with its own shadow march. `'frame'`: the world shadow grid (default, his; V33). */
  lighting: "volume" | "frame";
  /**
   * `'frame'` lighting: voxels on each side of each shadow grid cascade (default 64). Clamped (warned once) to what the
   * device holds: the transmittance stack must tile in `maxTextureDimension3D` and fit `maxBufferSize` (K6.8, K6.10a).
   */
  shadowResolution: number;
  /**
   * K6.Q1b: `'frame'` lighting: a size-adaptive shadow grid, up to this many voxels per side (default 0: off, the grid
   * is `shadowResolution`). Above `shadowResolution`, the grid grows until a cell spans at most 16 of a caster's voxels
   * and 2 optical depths at its mean density (a large sparse cloud, a dense medium; a small thin one keeps
   * `shadowResolution`). Memory grows
   * with the cube of the side (about 48 B per voxel grey: R 128 ≈ 96 MiB, 64 ≈ 12 MiB) and the transmittance pass with
   * about its fourth power, but it is redrawn only when the lights or the casters change (every frame with `jitter`).
   * A host can read the side in use from `shadowGridResolution`.
   */
  shadowResolutionMax: number;
  /** `'frame'` lighting: shadow grid cascades, 1–4 (default 1). */
  shadowCascades: number;
  /** `'frame'` lighting: half size of the finest cascades around the camera (default 512). */
  shadowDistance: number;
  /**
   * The phase of every volume this renderer draws (default 'dual-lobe' 0.8 / -0.3 / 0.2 since 0.2.0, D39: a forward
   * lobe `phaseG` and a back lobe `phaseBackG` of weight `phaseBackWeight`; `'henyey-greenstein'` is the 0.1 default, one
   * forward lobe), and of `phaseG` … `phaseGExponent`: `'frame'` lighting lights all volumes with it in one pass; in `'volume'` lighting
   * a volume's own phase parameters override it where set.
   */
  phase: VDBFramePhaseName;
  /** Henyey-Greenstein asymmetry `g` of the forward lobe (default 0.8). */
  phaseG: number;
  /** `g` of the backward lobe of the dual-lobe phases (default -0.3). */
  phaseBackG: number;
  /** Weight of the backward lobe of the dual-lobe phases (default 0.2). */
  phaseBackWeight: number;
  /** Wavelength exponent of `g` in spectral rendering (default 0: the same `g` in every channel). */
  phaseGExponent: number;
  /** Blend the volumes over the scene in sRGB, as WebGLRenderer (default true). false blends in linear space. */
  srgbBlending: boolean;
  /**
   * `'frame'` lighting: the environment as lights: `'outward'` (SH irradiance along each volume's outward direction),
   * `'directional'` (≤ 8 lights from a 64 × 32 map, default) or `'spherical-harmonics'` (SH quadrature lights).
   */
  environmentLighting: "outward" | "directional" | "spherical-harmonics";
  /** Lights of `'directional'` (1–8, default 8). */
  environmentSamples: number;
  /** SH order of `'spherical-harmonics'` (1 or 2, default 1). */
  environmentShOrder: number;
  /**
   * Multiple scattering in the shadow marches: false (single scattering), true (1D diffusion toward the light),
   * `'two-sided'` (2D slab diffusion toward and away from the light), `'octaves'` (indirect light octaves,
   * `scatteringOctave*`), `'multi-scale'` (diffusion from mips of the shadow grid, `multiScaleLevels`; 'frame'
   * lighting) or `'neural'` (default: the scattered light of the scene light slots from our small trained network, K6.N,
   * in `'frame'` lighting, diffusion elsewhere). `'neural'` and `'mlp'` (the same evaluator by its own name) are
   * EXPERIMENTAL: they run the generic small-MLP evaluator on `renderer.mlp` (null: 1D diffusion), whose data shape may
   * change before 1.0.
   */
  multipleScattering: VDBFrameMultipleScatteringMode;
  /** `'octaves'`: octaves N (1–8, default 4). Octave n has extinction × aⁿ, light × bⁿ, phase g × cⁿ. */
  scatteringOctaves: number;
  /** `'octaves'`: a (0–1, default 0.5). */
  scatteringOctaveExtinction: number;
  /** `'octaves'`: b (0–1, default 0.5). */
  scatteringOctaveContribution: number;
  /** `'octaves'`: c (0–1, default 0.5). */
  scatteringOctavePhase: number;
  /**
   * Spectral media (his `spectral`, default false): per-channel extinction (each volume's `extinctionScale` ×
   * (λ / 550)^−`angstromExponent`), per-channel albedo and multiple scattering. 'frame' lighting draws one
   * transmittance pass per slot group; the froxels get a second texture. K7.4a: `'neural'` / `'mlp'` run the network
   * once per channel (his `isNeural` ran them as 1D diffusion; a grey medium renders as with spectral off); K7.4a-3:
   * `'multi-scale'` runs its lookup once per channel too.
   */
  spectral: boolean;
  /**
   * Volumes cast shadows on meshes (his `castShadows`, default false), for directional, point and spot lights that ask
   * for a map: Beer shadow maps from the world shadow grid's last cascade, read by the host's receivers
   * (`vdbVolumeShadowWgsl`; `./three` multiplies them into each light's shadow).
   */
  castShadows: boolean;
  /**
   * Texels on each side of a volume shadow map (each cascade tile and cube face; default 512). Clamped (warned once)
   * to `maxTextureDimension2D` and to a map whose zero-fill staging fits `maxBufferSize` (a point light's 6 faces
   * count; K6.10a).
   */
  castShadowMapSize: number;
  /** Directional lights: cascades of the volume shadow map (1–4, default 1). */
  castShadowCascades: number;
  /** Directional lights: the largest view distance the cascades cover (default 4000). */
  castShadowDistance: number;
  /** Grid samples on each light ray of a volume shadow map (1–256, default 32). */
  castShadowSteps: number;
  /** Map pieces drawn again in one update (a cascade tile or spot map 1, a cube map 6; default 1). */
  castShadowUpdatesPerFrame: number;
  /** Very small maps (64) and few samples (8): soft blob shadows at almost no cost (default false). */
  castShadowCoarse: boolean;
  /** K6.3 `'multi-scale'`: levels read, base included (2–8; his `multiScaleLevels`, default 6). */
  multiScaleLevels: number;
  /**
   * K6.5b: the host's depth shadow maps (`VDBFrameInput.occluders`) shadow the volumes (mesh → volume shadows: the
   * 'frame' transmittance and gather, the 'volume' march). Default true; it does nothing without maps.
   */
  occlusion: boolean;
  /**
   * K6.Q1 (V85): shadowed ambient. Ambient, hemisphere and light-probe light (and 'frame' lighting's 'outward'
   * environment) is attenuated by the medium: transmittance marched along `ambientOcclusionPairs` opposite direction
   * pairs, averaged per hemisphere around the sky direction, each the lighting mode's isotropic-light total (white
   * furnace with multiple scattering). 'frame' lighting marches them in the transmittance pass (a grid lookup in the
   * gather); 'volume' lighting per froxel through the volume's shadow march. Default true (D35): the unshadowed light
   * of his renderer was +35 to +148 % too bright in single scattering (the K6.R reference). `false` gives his unshadowed
   * ambient, hemisphere and probe light.
   */
  ambientOcclusion: boolean;
  /** K6.Q1: direction pairs of the shadowed ambient (1–8; 1: ± the sky direction only). */
  ambientOcclusionPairs: number;
  /** K6.Q1: march steps of each 'volume'-lighting ambient direction (0: the volume's `shadowSteps`). */
  ambientOcclusionSteps: number;
}

/**
 * K6.8: the settings the renderer also reads that are not public in 0.2.0 (A/B settings of 'multi-scale'; K6.3a
 * recommends dropping multi-scale as a default candidate, the owner decides). The renderer's settings object has them
 * (`vdbFrameDefaultSettings()` makes them); set them through this type (`core/internal.ts`).
 */
export interface VDBFrameInternalSettings extends VDBFrameSettings {
  /**
   * K6.3 `'multi-scale'`: the mip edge rule (V75): `'zero'` (default; density outside the grid is 0) or his
   * `'clamp'` (clamp-to-edge). An A/B setting for K6.R1.
   */
  multiScaleEdge: "zero" | "clamp";
  /**
   * K6.3a `'multi-scale'`: the blur of each level (V75 item 5). `'his'` (default; his 4e2d46f): level k reads the
   * binomial mip k, σ ≈ 2^(k−1) voxels. `'paper'`: level k reads mip k + 1, σ ≈ 2^k voxels (Disney "Deep Scattering"
   * §4.2: the Gaussian width equals the level's stencil spacing); the chain holds one more mip. An A/B setting.
   */
  multiScaleSigma: "his" | "paper";
  /**
   * K6.Q1b: the cell rule of the size-adaptive shadow grid (`shadowResolutionMax`): `'both'` (default: the finer of the
   * two), `'optical'` (2 optical depths per cell at the mean density) or `'voxels'` (16 source voxels per cell). An A/B
   * setting.
   */
  shadowResolutionRule: "both" | "optical" | "voxels";
  /**
   * K6.Q1c / K6.Q1d / K6.Q1d-a (V128, D41): the phase weight of the shadowed distant light (ambient, hemisphere, probe;
   * 'frame' lighting's 'outward' environment) with `ambientOcclusion`, both lightings. `'dipole'` (default): a dipole
   * fit to the pair totals, T(ω) ≈ a + b·ω, weighted by each phase lobe's mean cosine g: every distant term ×
   * Σ_lobes w_i clamp(a + g_i b·r, 0, 1) / a (r the view ray), except on diffusion totals (any multiple scattering but
   * `'octaves'`: isotropic, the white furnace holds). `'isotropic'` (K6.Q1): the solid-angle mean of the pair totals.
   * 'volume' lighting fits the dipole per froxel in the gather. 'frame' lighting stores b per shadow-grid voxel in the
   * transmittance stack (one more rgba16float target per cascade, +8 B per voxel; spectral: 3 targets, +24 B), only
   * while something reads it (`vdbFrameDipoleTargetsWanted`: distant light, `ambientOcclusion`, multiple scattering
   * off or `'octaves'`); b is view-independent (no redraw on camera moves). Internal: the public switch is
   * `ambientOcclusion` (K6-Q1d-a handoff).
   */
  ambientPhase: "isotropic" | "dipole";
  /**
   * K6.Na: the evaluator of `'neural'` / `'mlp'` (EXPERIMENTAL). `'generic'` (default, K6.3): scalar loops over a flat
   * weight array. `'packed'`: the layer layout of the pmndrs neural tooling (pmndrs/denoiser `denoiser-wgsl`: mat4x4 per
   * output group and input chunk, `mat4x4f * vec4f`, vec4 activations), the same network to f32 rounding. An A/B setting
   * (K6-Na handoff); DECISIONS changes only after the A/B.
   */
  mlpRuntime: "generic" | "packed";
  /**
   * K6.Nb: the feature reaches of `'neural'` / `'mlp'` (EXPERIMENTAL). `'grid'` (K6.N, his): h 2^k with h the last shadow
   * grid cascade's voxel, so the network's inputs move with the grid side (`shadowResolution`, `shadowResolutionMax`).
   * `'world'` (default since K6.Nb): the voxel the last cascade would have at side 64 (the networks' training side), read
   * at the mip level of the same reach (`tools/frame/mlp.ts` `vdbFrameMlpReach`): the inputs stay put across sides, and at
   * side 64 the two are the same numbers. The K6.Nb reference A/B (16 groups): mean |bias| 10.9 % against 11.5 % at the
   * adaptive side, 11.1 % against 11.9 % at side 128, identical at 64 (K6-Nb handoff).
   */
  mlpReach: "grid" | "world";
  /**
   * K7.4d-a (issue #66): the boxes of the `'neural'` / `'mlp'` feature levels (EXPERIMENTAL). `'voxel'` (default, K6.3,
   * his): level k is a box of 2^k VOXELS per axis, while its input is log(1 + σ h 2^k) with h the largest voxel side, so
   * on a last cascade with non-cubic voxels (each axis snaps to its own power of two) the box is narrower than its input
   * says. `'cubic'`: the chain starts with an anisotropic step (2^e voxels per axis, `tools/frame/mlp.ts`
   * `vdbFrameMlpCubicReduce`), so every level is a cube of side h 2^k; level 0 is read from the chain too. With cubic
   * voxels the two are the same chain. An A/B setting (K7-4d-a handoff); DECISIONS changes only after the A/B.
   */
  mlpFeatures: "voxel" | "cubic";
  /**
   * Issue #2 step 2: how the slice march (both lightings) reads the density. `'trilinear'` (default): the source's
   * filter. `'stochastic'` (Pharr et al. 2024): at lod 0 one voxel of the trilinear cell, picked with its weight from
   * three uniforms per sub-step (`vdbFrameRand3`: the froxel, the volume and step, the frame id), so a sparse source
   * reads one voxel instead of eight; temporal accumulation averages the picks. exp(−Σσ dt) is not linear in σ, so
   * the mean transmittance is biased upward (Jensen; V182; measured +0.01 to +0.08 %, K6.S2). `'auto'` (default since
   * #4, D49): `'stochastic'` while `temporal` is on (its accumulation averages the picks: 1.7 to 3.4x faster, K6.S2 /
   * TIMING-2026-12), `'trilinear'` while it is off (one frame would show the picks' noise). An explicit value wins.
   * Resolved per update by {@link vdbFrameDensityStochastic}.
   */
  densityFilter: "auto" | "trilinear" | "stochastic";
  /**
   * K7.4c (V229): the exit of a scene light's scattered part (total − direct of any multiple-scattering mode but octaves,
   * whose octaves are phased already), both lightings. `'isotropic'` (default): his isotropic exit. `'dipole'` / `'hg'`:
   * the scattered radiance's mean cosine along the light's travel, μ = (D^{1 − α ḡ} − D) / S clamped to [0, ḡ] (D the
   * direct transmittance, S the scattered total, α the albedo, ḡ the phase's mean cosine: small-angle transport with
   * Poisson scattering orders), weights the scattered part by mix_i max(1 + 3 g_i μ cos θ, 0) (`'dipole'`, the K6.Q1c form)
   * or mix_i HG(g_i μ, cos θ) (`'hg'`, the HG convolution). An A/B setting (K7-4bc handoff, `tools/frame/ms-exit.ts`).
   * K7.4a-2 `'hg-chroma'`: the `'hg'` factor of each channel over the green channel's, so only the chromatic part of the
   * exit acts (media whose g differs per channel: `phaseGExponent`); green and grey media exit as `'isotropic'`.
   */
  msExit: "isotropic" | "dipole" | "hg" | "hg-chroma";
  /**
   * K7.4b-a (V320, issue #25): the 1D diffusion total (multipleScattering `true`, and 'neural' in 'volume' lighting, which
   * runs as diffusion there) takes the beam term of 'two-sided': total = max(his total, direct + the scattered fluence of
   * the particular solution p · beam), weighted by smoothstep(0.75, 1, σ_tr / σ_t), so absorbing media (albedo ≤ ~0.5,
   * where his total is the direct light, V228) scatter too; 0 at albedo 1. Both lightings, grey and spectral (twins:
   * `vdbFrameDiffusionBeam`). Not 'multi-scale' yet. Default true since K7.4b-a1 (D45): the absorbing-bunny rows
   * ('frame' diffusion bias −57 → +1 %, 'volume' ms on −47 → +24 %; albedo-1 frames byte-identical). `false` is his total.
   */
  diffusionBeam: boolean;
  /**
   * K7.4b-a3 (internal): the beam term's strength, a factor on `vdbFrameDiffusionBeam` in every use (march, 'volume'
   * shadow march, 'multi-scale' lookup). Default 0.7 since K7.4b-a7 (D59; 1 was the K7.4b-a1 term). 0 or `diffusionBeam: false` is off.
   */
  diffusionBeamScale: number;
  /**
   * K7.4b-a3 (internal): where the beam's weight ramp starts, in q = sigma_tr / sigma_t: the weight is
   * smoothstep(ramp, 1, q). Default 0.01 since K7.4b-a7 (D59; 0.25 since D54, 0.75 the K7.4b-a1 term). A lower start lets the beam act at mid albedo (0.7-0.8),
   * where his total adds nothing at depth either; albedo 1 (q = 0) stays 0 for any ramp above 0. Quantized to 1/128.
   */
  diffusionBeamRamp: number;
  /**
   * K7.4b-a4 (internal): where the beam's weight ramp ends, in q = sigma_tr / sigma_t: the weight is
   * smoothstep(ramp, top, q). Default 0.4 since K7.4b-a7 (D59; 1 was the K7.4b-a3 ramp). A top below 1 lets the beam reach its full
   * strength at mid and high albedo (q 0.4 at albedo 0.9), with `diffusionBeamScale` as the strength there. Quantized to 1/32.
   */
  diffusionBeamTop: number;
  /**
   * K7.4b-a6 (internal): the beam strength's factor for thin media: strength x (thin + (1 - thin) x smoothstep(0.2 x thick,
   * thick, E)), E the largest extinction of the frame's volumes (x their largest channel scale when spectral). Default 0.75 since K7.4b-a7 (D59; 1 = off). Thin and HG media (extinction 20) overshoot at the strength the thick bunny (extinction 100) wants.
   */
  diffusionBeamThin: number;
  /** K7.4b-a6 (internal): the extinction at which the thin factor ends (default 100, his default extinction). */
  diffusionBeamThick: number;
  /**
   * K7.4b-a6 (internal): a further factor on the beam strength in the 'multi-scale' lookup only (default 1.3 since K7.4b-a7, D59; 1 = off). The
   * lookup is more negative than the march at albedo 0.5 once the march's strength is raised, so it can take its own.
   */
  diffusionBeamMs: number;
}

/** The ramp start the shaders read (camera.w, units of 1/128): 32 = 0.25 (D54), 96 = 0.75. */
export function vdbFrameBeamRampCode(s: { diffusionBeamRamp?: number }): number {
  const r = s.diffusionBeamRamp ?? 0.01;
  return Math.min(127, Math.max(1, Math.round(r * 128)));
}

/** The ramp word the march shaders read (camera.w): the ramp code plus 128 x the top code (K7.4b-a4; 0 = top 1, the plain ramp code). */
export function vdbFrameBeamWord(s: { diffusionBeamRamp?: number; diffusionBeamTop?: number }): number {
  const c = Math.min(32, Math.max(1, Math.round((s.diffusionBeamTop ?? 0.4) * 32)));
  return vdbFrameBeamRampCode(s) + (c === 32 ? 0 : 128 * c);
}

/** K7.4b-a6: the strength the shaders read for a frame whose largest extinction is `extinction` (see `diffusionBeamThin`). */
export function vdbFrameBeamStrength(s: Pick<VDBFrameInternalSettings, "diffusionBeam"> & { diffusionBeamScale?: number; diffusionBeamThin?: number; diffusionBeamThick?: number }, extinction: number): number {
  return vdbFrameBeamStrengthByExtinction(vdbFrameBeamScale(s), s.diffusionBeamThin ?? 0.75, s.diffusionBeamThick ?? 100, extinction);
}

/** The beam term's factor the shaders read: 0 off, else `diffusionBeamScale` (K7.4b-a3). */
export function vdbFrameBeamScale(s: Pick<VDBFrameInternalSettings, "diffusionBeam"> & { diffusionBeamScale?: number }): number {
  if (!s.diffusionBeam) return 0;
  const c = s.diffusionBeamScale ?? 0.7;
  return c > 0 ? c : 0;
}

/** His v0.26 defaults (`FrameRenderer.js` L191–246, as `VDBFrameRenderer.settings`), plus `occlusion: true` and the K6.Q1 ambient occlusion (on since D35). */
export function vdbFrameDefaultSettings(): VDBFrameSettings {
  return vdbFrameDefaultInternalSettings();
}

/** The defaults with the internal fields typed ({@link VDBFrameInternalSettings}). */
export function vdbFrameDefaultInternalSettings(): VDBFrameInternalSettings {
  return {
    width: 512,
    height: 512,
    pixelsPerFroxel: 0,
    depth: 24,
    subSteps: 32,
    near: 0.1,
    far: Infinity,
    fadeRadius: Infinity,
    jitter: false,
    temporal: true,
    temporalBlend: 0.2,
    lighting: "frame",
    shadowResolution: 64,
    shadowResolutionMax: 0,
    shadowCascades: 1,
    shadowDistance: 512,
    phase: "dual-lobe",
    phaseG: 0.8,
    phaseBackG: -0.3,
    phaseBackWeight: 0.2,
    phaseGExponent: 0.0,
    srgbBlending: true,
    environmentLighting: "directional",
    environmentSamples: 8,
    environmentShOrder: 1,
    multipleScattering: "neural",
    scatteringOctaves: 4,
    scatteringOctaveExtinction: 0.5,
    scatteringOctaveContribution: 0.5,
    scatteringOctavePhase: 0.5,
    spectral: false,
    castShadows: false,
    castShadowMapSize: 512,
    castShadowCascades: 1,
    castShadowDistance: 4000,
    castShadowSteps: 32,
    castShadowUpdatesPerFrame: 1,
    castShadowCoarse: false,
    multiScaleLevels: 6,
    multiScaleEdge: "zero",
    multiScaleSigma: "his",
    shadowResolutionRule: "both",
    ambientPhase: "dipole",
    mlpRuntime: "generic",
    mlpReach: "world",
    mlpFeatures: "voxel",
    densityFilter: "auto",
    msExit: "isotropic",
    diffusionBeam: true,
    diffusionBeamScale: 0.7,
    diffusionBeamRamp: 0.01,
    diffusionBeamTop: 0.4,
    diffusionBeamThin: 0.75,
    diffusionBeamThick: 100,
    diffusionBeamMs: 1.3,
    occlusion: true,
    ambientOcclusion: true,
    ambientOcclusionPairs: 4,
    ambientOcclusionSteps: 0,
  };
}

/**
 * #4 (D49): whether the slice march reads the density stochastically: `densityFilter` `'stochastic'`, or `'auto'` (the
 * default) with `temporal` on. `'trilinear'` never; a missing value counts as `'auto'`.
 */
export function vdbFrameDensityStochastic(settings: Pick<VDBFrameSettings, "temporal"> & { densityFilter?: VDBFrameInternalSettings["densityFilter"] }): boolean {
  const filter = settings.densityFilter ?? "auto";
  return filter === "stochastic" || (filter === "auto" && !!settings.temporal);
}
