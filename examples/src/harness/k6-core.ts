/**
 * K6.1 harness: the core frame renderer on raw WebGPU (no three). Each probe runs one kernel on seeded
 * synthetic data and compares its texels with the CPU twin (tools/frame, f64), within 2 f16 ulp:
 *
 * - `?probe=view`: the source-free WGSL chunks (froxel view maths, noise, fade, box, lod, phase, shadow
 *   maths, slice coordinate, two-tap integrate, sRGB composite) vs their twins.
 * - `?probe=gather` (`&groups=1|2`, `&mips=0|1`): `update()` on two overlapping
 *   synthetic dense volumes (albedo, mask and emission channels; every light kind) → the scatter texture vs
 *   `gatherTwin` (his inject pass on the CPU dense sampler + `vdbFrameGatherFroxel`). `&swap=1`: counts
 *   `create*Pipeline*` / `createShaderModule` calls in a second identical update (must be 0).
 * - `?probe=resolve` (`&temporal=0|1`): the resolve kernel on a synthetic scatter (and history) vs
 *   `vdbFrameTemporalFroxel` + `vdbFrameScanColumn`.
 * - `?probe=integrate`: the composite pass on a synthetic prefix and r32float depth vs
 *   `vdbFrameSliceCoord` + `vdbFrameIntegratePrefix`.
 * - `?probe=compile`: every K6.1 pipeline variant compiles (`getCompilationInfo`, validation scope).
 * - K6.1c `?scene=<name>`: his Step 1 / Step 3 scenes (and k3-frame's CC0 `smoke`) rendered by the core on raw WebGPU,
 *   no three.js, through the host frame loop of demo 17 (`k6-raw-scene.ts`); `result.scene`, `width`, `height`, `rgba`.
 * - `?mutate=<term>`: flips one twin term (`mix`: the order-dependent "over" blend instead of the mixture, `phase`, `extinction`, `fade`, `scan-stop`,
 *   `temporal-clamp`, `coverage`, `taps`); the probe must then fail.
 *
 * Results: `window.__VDB_K6_CORE__` (e2e/k6-core.spec.ts).
 */
import {
  CHUNK_PROBE_INPUTS,
  CHUNK_PROBE_OUTPUTS,
  VDB_FRAME_ENVIRONMENT,
  VDB_FRAME_LIGHTS,
  VDB_FRAME_UNIFORMS,
  VDBUniformWriter,
  computePipeline,
  renderPipeline,
  vdbCreateFrameRenderer,
  vdbDenseSource,
  vdbFrameChunkProbeSpec,
  vdbFrameCompositeSpec,
  vdbFrameGatherSpec,
  vdbFrameRendererGrid,
  vdbFrameRendererTextures,
  vdbFrameRendererEnvironment,
  vdbFrameRendererScattering,
  vdbFramePhaseVector,
  vdbFramePhaseSpectrum,
  vdbFrameMultipleScatteringValue,
  type VDBFramePhaseName,
  type VDBFrameMultipleScatteringMode,
  vdbFrameGridMipSpec,
  VDBFrameEnvironmentState,
  vdbFrameResolveSpec,
  vdbFrameGridDensitySpec,
  vdbFrameTransmittanceSpec,
  vdbFrameVolumeShadowSpec,
  vdbFrameEmissionDirectionSpec,
  vdbFrameEmissionReduceSpec,
  vdbFrameEmissionProbeSpec,
  vdbFrameRendererEmission,
  vdbVolumeShadowProbeWgsl,
  vdbEmissionIrradianceProbeWgsl,
  vdbValidateEmissionHook,
  vdbFrameEnvPrefilterSpec,
  vdbFrameEnvBlurSpec,
  vdbFrameEnvReduceSpec,
  vdbFrameEnvironmentGridSpec,
  vdbSparseSource,
  type VDBFrameLight,
  type VDBFrameVolume,
  type VDBFrameVolumeParams,
  type VDBSparseSource,
  type VDBSparseVolume,
  type VDBVolumeSlot,
} from "../../../packages/vdb/src/core/internal.js";
import { VDBGridPool } from "@pmndrs/vdb";
import {
  vdbFloatToHalf,
  vdbFrameAtlasLayout,
  vdbFrameClipCamera,
  vdbFrameClipVolume,
  vdbFrameDistanceFade,
  vdbFrameFroxelRect,
  vdbFrameHenyeyGreenstein,
  vdbFrameIntegratePrefix,
  vdbFrameIsotropicDiffusion,
  vdbFrameNoise,
  vdbFramePhaseColor,
  vdbFrameScanColumn,
  vdbFrameShadowDepth,
  vdbFrameShadowStep,
  vdbFrameShadowTransmittance,
  vdbFrameSliceCoord,
  vdbFrameSliceDepth,
  vdbFrameSrgbBlend,
  vdbFrameSceneViewDepth,
  vdbFrameViewPosition,
  vdbFrameVolumeSlices,
  vdbHalfToFloat,
  vdbMat4Invert,
  vdbMat4MaxScale,
  vdbMat4Multiply,
  wvdbMipAtlas,
  vdbBuildFromDense,
  vdbBoxPyramid,
  vdbPyramidToHalf,
  vdbSparseAlbedoCpu,
  vdbSparseDensityCpu,
  vdbSparseDensityStochasticCpu,
  vdbSparseEmissionCpu,
  vdbSparseMaskCpu,
  vdbFrameDensityFroxel,
  vdbFrameFroxel,
  vdbFrameGridDensityVoxel,
  vdbFrameGridVoxelWorld,
  vdbFrameFindCascade,
  vdbFrameLightingFroxel,
  vdbFrameStackSample,
  vdbFrameStackShadows,
  vdbFrameStackTarget,
  vdbFrameAmbientDipoleMatrix as ambientDipoleMatrix,
  vdbFrameAmbientPhaseWeight,
  vdbFramePhaseLobes as phaseLobes,
  vdbFrameTransmittanceVoxel3d,
  vdbFrameAmbientDirections,
  vdbFrameMieLutWords,
  vdbFrameMieTexelsHalf,
  vdbFrameMieTexel,
  vdbFramePhaseWeight,
  vdbFrameOctaveLight,
  vdbFrameScatteringOctaves,
  vdbFrameMsExitCode,
  type VDBFrameMsExit,
  vdbFrameShadowTotal,
  vdbFrameTwoSidedDiffusion,
  vdbFrameShadowedLightColor,
  vdbFrameShadowMarchDepth,
  vdbFrameMlpForward,
  vdbFrameMlpInputs,
  vdbFrameMlpReach,
  vdbFrameMlpExtraValues,
  vdbUnitBoxBounds,
  vdbFrameMlpMipTexel,
  vdbFrameMlpCubicReduce,
  vdbFrameMlpCubicTexel,
  vdbFrameMlpSampleLevel,
  vdbFrameMlpMipTexelRgb,
  vdbFrameMlpSampleLevelRgb,
  vdbFrameSpectralMlpLight,
  vdbFrameMultiScaleLevelOffset,
  vdbFrameMultiScaleLight,
  vdbFrameMultiScaleSample,
  vdbFrameMultiScaleSampleRgb,
  vdbFrameSpectralMultiScaleLight,
  vdbFrameTexture3DLinear,
  vdbFrameMultiScaleMips,
  type VDBFrameMlp,
  vdbFrameShadowMapTexel,
  vdbFrameShadowMapRay,
  vdbFrameCubeFaceDirection,
  vdbFrameCubeFaceUv,
  vdbFrameVolumeShadowLookup,
  vdbFrameVolumeShadowLookupRgb,
  vdbMat4Vec4,
  vdbFrameOccluderVisibility,
  vdbFrameEmissionLutRow,
  vdbFrameEmissionLutColor,
  vdbFrameEmitterBounds,
  vdbFrameEmissionDirectionTexel,
  vdbFrameEmissionReduce,
  vdbFrameEmissionProbe,
  vdbFrameEmissionIrradiance,
  vdbFrameEmissionLookupWith,
  vdbFrameEnvironmentGridVoxel3d,
  vdbFrameExtinctionSpectrum,
  vdbFrameIntegratePrefixSpectral,
  vdbFrameCompositeSpectral,
  vdbFrameScanColumnSpectral,
  vdbFrameSpectralGridDensityVoxel,
  vdbFrameSpectralTransmittanceVoxel3d,
  vdbFrameSpectralEnvironmentGridVoxel3d,
  vdbFrameSpectralStackGroups,
  vdbFrameSpectralDensitySums,
  vdbFrameSpectralEnvironmentDensityTerm,
  vdbFrameSpectralLightingFroxel,
  vdbFrameUnpackSpectralGroup,
  vdbFrameSpectralGroups,
  vdbFrameTemporalFroxel,
  vdbFrameEnvironmentAreaTexel,
  vdbFrameEnvironmentCubeTexel,
  vdbFrameEnvironmentBlurTexel,
  vdbFrameEnvironmentIrradianceSh,
  vdbFrameEnvironmentReduce,
  vdbFrameEnvironmentDensityTerm,
  vdbFrameGridUvw,
  vdbFrameInsideGrid,
  vdbFrameEnvironmentMapWidth,
  vdbFrameEnvironmentMapHeight,
  VDB_FRAME_ENV_WORK_WIDTH,
  VDB_FRAME_ENV_WORK_HEIGHT,
  type VDBFrameEnvImage,
  type VDBFrameEnvironmentGpuResult,
  type VDBFrameGridLayout,
  type VDBFrameTexture3d,
  type VDBSparseVolumeCpu,
  type VDBFrameVec3,
  type VDBFrameVec4,
  type WvdbDenseTexture,
  type WvdbDenseVolume,
  vdbFrameBeamStrengthByExtinction,
} from "../../../packages/vdb/src/tools/internal.js";
import { synthOccluders, type SynthOccluders } from "./k6-occluders-synth.js";
import { runRawScene, type RawSceneResult } from "./k6-raw-scene.js";
import {
  albedoAt,
  denseSampler,
  emissionAt,
  extinctionAt,
  gatherTwin,
  gatherSpectralTwin,
  integrateTwin,
  resolveTwin,
  vdbFrameReproject,
  type TwinFrame,
  type TwinMutation,
  type TwinSampler,
  type TwinVolume,
} from "./k6-core-twin.js";

interface Stats {
  compared: number;
  covered: number;
  over: number;
  maxUlp: number;
  maxAbs: number;
  bound: string;
  firstBad?: { at: number[]; gpu: number[]; cpu: number[] };
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  probe?: string;
  mutate?: string;
  stats?: Stats;
  /** K6.10b `?probe=resolve&move=1`: froxels with a history, those whose blend is below 1, and of those off a texel centre. */
  motion?: { valid: number; partial: number; offCentre: number };
  /** `?probe=gather`: `render()` (the core composite pass) vs its twin. */
  renderStats?: Stats;
  /** `?probe=gather&swap=1`: builds in the second identical update. */
  builds?: { first: number; second: number };
  /** `?probe=frame`: the shadow grid and the transmittance stacks vs their twins (`stats` is the scatter texture). */
  gridStats?: Stats;
  /** K6.2b `?probe=environment`: the work map, his map and the environment buffer vs their twins; `?probe=frame&env=`: the environment grid. */
  workStats?: Stats;
  mapStats?: Stats;
  bufferStats?: Stats;
  environmentGridStats?: Stats;
  /** K6.2b: kernel runs after identical / intensity / rotation updates, and the lights the GPU found. */
  environment?: { runs: unknown[]; count: number; mode: number; valid: number; directions: number[][]; colors: number[][] };
  transmittanceStats?: Stats;
  /** K6.3 `?probe=frame&ms=mlp|multi-scale`: the scattered-light term's mips vs their twin. */
  mipStats?: Stats;
  // K6.Nb: the MLP feature reach of the twin and of the renderer (`?mlpReach=`)
  mlpReach?: { twin: unknown; renderer: unknown };
  // K7.4d-a: the cubic chain's reduction (twin, renderer) and the read-back mip sizes
  mlpCubic?: { reduce: number[]; renderer: number[]; sizes: number[][] };
  /** K7.4b `?albedo=`: the scene slots' scattered part (total − direct) on the GPU transmittance and the twin's. */
  scattered?: unknown;
  /** K6.Nb `?mlpExtra=g`: the twin's anisotropy input; K6.Nb2 `?mlpExtra=phase`: its three (g1, g2, w). */
  mlpG?: number;
  mlpExtra?: number[];
  /** `?probe=frame`: live cascades, redraw counters after a second identical update. */
  frame?: { cascades: number; redraw: unknown };
  /**
   * K7.15 `?probe=frame`: the read-back sky up / down entries of the voxels the transmittance pass marched (grey: the first
   * target's x, y; spectral: group 0's sky entry), how many are not 1, and whether the twin marched them.
   */
  skyEntries?: { checked: number; notOne: number; twinMarched: boolean };
  /** K6.4 `&spectral=1`: the slot groups the twin expects and the groups the renderer's stack holds. */
  spectral?: { groups: number; gpuGroups: number };
  compile?: { variants: number; errors: string[]; seconds: Record<string, number> };
  /** K6.5 `?probe=shadow`: the receivers vs their twin (`stats` is the map); redraw counts. */
  receiverStats?: Stats;
  shadow?: Record<string, unknown>;
  /** K6.5b `&occluders=1`: twin lookups that found an occluder (visibility < 1) per kernel, and the maps bound. */
  occluders?: { maps: number; transmittance: number; density: number; lighting: number; gather: number };
  /** K6.5 `?probe=emission`: the reduce, probes and receiver vs their twins (`stats` is the direction pass). */
  reduceStats?: Stats;
  probeStats?: Stats;
  irradianceStats?: Stats;
  emission?: Record<string, unknown>;
  /** K6.1c `?scene=`: the raw scene render (`rgba`: base64 sRGB RGBA8, top row first). */
  scene?: RawSceneResult;
  width?: number;
  height?: number;
  rgba?: string;
  warnings: string[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K6_CORE__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const SCENE = params.get("scene");
const PROBE = SCENE ? "scene" : (params.get("probe") ?? "view");
const MUTATE = (params.get("mutate") ?? "none") as TwinMutation;
/** K6.2b `?env=directional|spherical-harmonics|outward`: a synthetic environment for the frame and gather probes. */
const ENV_MODE = params.get("env");
// K6.3 `?phase=` (dual-lobe default; isotropic, henyey-greenstein, lorenz-mie, lorenz-mie-rgb) and `?ms=` (1 default, 0,
// two-sided, octaves, mlp, neural, multi-scale; `&edge=clamp`, `&levels=`) of the gather and frame probes
/** K6.3: the Lorenz-Mie texels as the core reads them (binary16). */
const MIE_HALF = vdbFrameMieTexelsHalf();
const PHASE_NAME = (params.get("phase") ?? "dual-lobe") as VDBFramePhaseName;
const MS_PARAM = params.get("ms");
const MS_MODE: VDBFrameMultipleScatteringMode = MS_PARAM === null || MS_PARAM === "1" ? true : MS_PARAM === "0" ? false : (MS_PARAM as VDBFrameMultipleScatteringMode);
/** Octave settings of `?ms=octaves` (off the defaults so a swapped term shows). */
const OCTAVE_SETTINGS = { scatteringOctaves: 3, scatteringOctaveExtinction: 0.6, scatteringOctaveContribution: 0.45, scatteringOctavePhase: 0.7 };
/**
 * K7.4c `?msExit=dipole|hg` (K7.4a-2: `|hg-chroma`) (gather and frame probes, grey and spectral): the exit of the scene lights' scattered part
 * (internal `msExit`). `?mutate=ms-exit`: the twins exit isotropically (his); `wgsl-ms-exit`: the kernel's forward lobe g halved.
 */
/**
 * K7.4b `?albedo=<a>` (frame probe, dense): every probe volume's albedo is `a` (no albedo channel on A; base colour a on A,
 * B, C), and the result's `scattered` counts the transmittance voxels whose scene-slot total exceeds the direct
 * transmittance (the scattered light of the slot term), on the GPU targets and in the twin's.
 */
const ALBEDO = params.get("albedo") === null ? null : Number(params.get("albedo"));
const MS_EXIT = (params.get("msExit") === "dipole" ? "dipole" : params.get("msExit") === "hg" ? "hg" : params.get("msExit") === "hg-chroma" ? "hg-chroma" : "isotropic") as VDBFrameMsExit;
const MS_EXIT_CODE = vdbFrameMsExitCode(MS_EXIT);
const MS_EXIT_TWIN = MUTATE === "ms-exit" ? 0 : MS_EXIT_CODE;
// K7.4b-a `?beam=1`: the internal diffusionBeam (the 1D diffusion total's beam term); `?mutate=beam`: the twins without it
// (set explicitly: off without `?beam=1` although the renderer's default is on since D45, so the K7.4b rows stay as they were)
const DIFFUSION_BEAM = params.get("beam") === "1";
// K7.4b-a3 `?beamScale=` / `?beamRamp=`: the internal strength and ramp start (default 0.7 and 0.01 since D59 (K7.4b-a7); the ramp is quantized to 1/128 as the shaders read it);
// `?mutate=beam-ramp`: the twins keep the default ramp, `wgsl-beam-ramp` / `wgsl-ms-beam-ramp`: the kernels do
const BEAM_SCALE = Number(params.get("beamScale") ?? 0.7);
const BEAM_RAMP = Math.min(127, Math.max(1, Math.round(Number(params.get("beamRamp") ?? 0.01) * 128))) / 128;
const BEAM_TOP = Number(params.get("beamTop") ?? 0.4); // K7.4b-a4 `?beamTop=`: the ramp top (internal diffusionBeamTop, default 0.4); `?mutate=beam-falloff`: the twins keep top 1
// K7.4b-a6 `?beamThin=` / `?beamThick=`: the strength's thin-medium factor (internal diffusionBeamThin / Thick, default 0.75 and 100);
// the twins take the strength the renderer computes from the probe's volumes (`BEAM_E`: their largest extinction); `?mutate=beam-thin`: the twins keep the plain strength
const BEAM_THIN = Number(params.get("beamThin") ?? 0.75);
const BEAM_THICK = Number(params.get("beamThick") ?? 100);
const BEAM_MS = Number(params.get("beamMs") ?? 1.3); // K7.4b-a6 `?beamMs=`: the 'multi-scale' lookup's own factor (internal diffusionBeamMs); `?mutate=beam-ms`: the twin keeps 1
let BEAM_E = 0;
const setBeamExtinction = (ps: Partial<VDBFrameVolumeParams>[]): void => {
  BEAM_E = Math.max(...ps.map((p) => (p.extinction ?? 100) * (SPECTRAL ? Math.max(...(p.extinctionScale ?? [1, 1, 1])) : 1)));
};
const twinBeamScale = (): number => (MUTATE === "beam-thin" ? BEAM_SCALE : vdbFrameBeamStrengthByExtinction(BEAM_SCALE, BEAM_THIN, BEAM_THICK, BEAM_E));
const twinBeam = (mutate: string): boolean | { scale: number; ramp: number; top: number } => (DIFFUSION_BEAM && MUTATE !== mutate ? { scale: twinBeamScale() * (mutate === "ms-beam" && MUTATE !== "beam-ms" ? BEAM_MS : 1), ramp: MUTATE === "beam-ramp" || MUTATE === "ms-beam-ramp" ? 0.75 : BEAM_RAMP, top: MUTATE === "beam-top" ? 1 : BEAM_TOP } : false);
const MS_SETTINGS = { multipleScattering: MS_MODE, msExit: MS_EXIT, diffusionBeam: DIFFUSION_BEAM, diffusionBeamScale: BEAM_SCALE, diffusionBeamRamp: BEAM_RAMP, diffusionBeamTop: BEAM_TOP, diffusionBeamThin: BEAM_THIN, diffusionBeamThick: BEAM_THICK, diffusionBeamMs: BEAM_MS, ...OCTAVE_SETTINGS, multiScaleEdge: (params.get("edge") ?? "zero") as "zero" | "clamp", multiScaleLevels: Number(params.get("levels") ?? 6), multiScaleSigma: (params.get("sigma") === "paper" ? "paper" : "his") as "his" | "paper", mlpRuntime: (params.get("mlpRuntime") === "packed" ? "packed" : "generic") as "generic" | "packed", mlpReach: (params.get("mlpReach") === "world" ? "world" : "grid") as "grid" | "world", mlpFeatures: (params.get("mlpFeatures") === "cubic" ? "cubic" : "voxel") as "voxel" | "cubic" };
// K7.4d-a `?mlpFeatures=cubic`: the cubic feature chain (`mlpFeatures`, internal). `?squash=<s>` scales the frame probes'
// volumes by s along world y, so the last cascade gets non-cubic voxels (0.3: 1 x 1/4 x 1 of the largest side); without it
// the probe's voxels are cubes and 'cubic' is the K6.3 chain. The twin computes the reduction from the cascade's voxel
// (`vdbFrameMlpCubicReduce`) and checks the renderer's.
const SQUASH = params.get("squash") === null ? 1 : Number(params.get("squash"));
const squash = (m: number[]): number[] => (SQUASH === 1 ? m : m.map((v, i) => (i % 4 === 1 ? v * SQUASH : v)));
/** K7.4d-a: the twin's chain: the reduction (zeros: the K6.3 chain) and the level of mip 0 (`?mutate=mlp-cubic`: the K6.3 chain). */
function twinCubic(voxel: readonly number[], renderer: readonly number[], warnings: string[]): { reduce: number[]; base: 0 | 1 } {
  const reduce = MS_SETTINGS.mlpFeatures === "cubic" ? [...vdbFrameMlpCubicReduce(voxel)] : [0, 0, 0];
  if (reduce.join() !== renderer.join()) warnings.push(`mlp cubic chain: the renderer reduces by ${renderer.join()}, the twin computes ${reduce.join()}`);
  if (MS_SETTINGS.mlpFeatures === "cubic" && SQUASH !== 1 && !reduce.some((e) => e > 0)) warnings.push("mlp cubic chain: the squashed probe has cubic voxels (nothing is tested)");
  const twin = MUTATE === "mlp-cubic" ? [0, 0, 0] : reduce;
  return { reduce: twin, base: twin.some((e) => e > 0) ? 1 : 0 };
}
// K6.Nb `?mlpReach=world`: the 'mlp' features at the side-64 reaches (R = 16 here: shift −2); the twin computes the reach
// from the casters' boxes itself and checks the renderer's (result.mlpReach). Without the parameter the probes set 'grid'
// (the K6.3 rows as they were; the renderer's default is 'world' since K6.Nb, probed by the `mlpReach=world` rows).
// K6.Nb `?mlpExtra=g`: an `extra: 'g'` network (the default network with a 21st input column, 0.4 sin(1.7 j) for hidden unit
// j): the kernel feeds it the phase's mean cosine (`vdbFrameMlpPhaseG`), the twin the same from the probe's phase fields.
// K6.Nb2 `?mlpExtra=phase`: an `extra: 'phase'` network (three columns, 0.4 sin(1.7 j + c) for input c): the phase's lobes
// (`vdbFrameMlpPhaseInputs`).
const MLP_EXTRA = params.get("mlpExtra") === "g" ? "g" : params.get("mlpExtra") === "phase" ? "phase" : null;
const withExtra = (m: VDBFrameMlp, extra: "g" | "phase"): VDBFrameMlp => {
  const n = m.layers[0]!.inputs;
  const h = m.layers[0]!.outputs;
  const e = extra === "g" ? 1 : 3;
  const rest = m.weights.subarray(h * n);
  const w = new Float32Array(m.weights.length + e * h);
  for (let j = 0; j < h; j++) {
    w.set(m.weights.subarray(j * n, (j + 1) * n), j * (n + e));
    for (let c = 0; c < e; c++) w[j * (n + e) + n + c] = 0.4 * Math.sin(1.7 * j + c);
  }
  w.set(rest, h * (n + e));
  return { ...m, name: `${m.name ?? "mlp"} + ${extra}`, extra, layers: [{ ...m.layers[0]!, inputs: n + e }, ...m.layers.slice(1)], weights: w };
};
// K6.Na `?mlpRuntime=packed`: the packed MLP evaluator (pmndrs/denoiser's layer layout); the twin is the same f64 forward
const MS_OCTAVES = vdbFrameScatteringOctaves(MS_SETTINGS) as VDBFrameVec4;
/** K6.5b `?occluders=1`: synthetic host depth maps for the directional, point and spot probe lights (frame and gather probes). */
const OCCLUDERS = params.get("occluders") === "1";
/**
 * K6.4 `?spectral=1`: spectral media in the gather, frame, resolve, integrate and shadow probes. The probe volumes get an
 * Ångström exponent and a per-channel extinction scale (A: 1.8, B: scale (1.3, 1, 0.6) and 0.3).
 */
const SPECTRAL = params.get("spectral") === "1";
const SPECTRAL_A: Partial<VDBFrameVolumeParams> = SPECTRAL ? { angstromExponent: 1.8, baseColor: [0.85, 0.7, 0.55] } : {};
const SPECTRAL_B: Partial<VDBFrameVolumeParams> = SPECTRAL ? { extinctionScale: [1.3, 1, 0.6], angstromExponent: 0.3 } : {};
/** K6.Q1 `?ao=<pairs>` (`&aoSteps=`): the shadowed ambient in the frame and gather probes (0: off). */
const AO_PAIRS = Number(params.get("ao") ?? 0);
const AO_STEPS = Number(params.get("aoSteps") ?? 0);
/**
 * K6.Q1c / K6.Q1d-a `&aoPhase=dipole` (gather and frame probes): the distant light's dipole phase weight (the internal
 * `ambientPhase`, both lightings; the probes run 'isotropic' without it, the renderer's default is 'dipole').
 */
const AO_PHASE = params.get("aoPhase") === "dipole" ? "dipole" : "isotropic";
const AO_PHASE_MODE = AO_PHASE === "dipole" ? 1 : 0;
const AO_SETTINGS = { ambientOcclusion: AO_PAIRS > 0, ambientOcclusionPairs: Math.max(1, AO_PAIRS), ambientOcclusionSteps: AO_STEPS, ambientPhase: AO_PHASE as "dipole" | "isotropic" };
/**
 * K6.Q1d / K6.Q1d-a: 'frame' lighting stores the pairs' dipole only while a gather reads it: AO pairs (the probe lights
 * have distant light, or `&distant=none` throws with pairs), 'dipole', multiple scattering off or 'octaves'. The frame
 * probes check the renderer's stack against it (`frameDipoleCheck`).
 */
const FRAME_DIPOLE = AO_PAIRS > 0 && AO_PHASE === "dipole" && (!MS_MODE || MS_MODE === "octaves");
/** The renderer's stack must hold the dipole targets exactly when the probe expects them (K6.Q1d-a). */
function frameDipoleCheck(held: boolean): void {
  if (held !== FRAME_DIPOLE) throw new Error(`the transmittance stack ${held ? "holds" : "lacks"} the dipole targets; the probe expects ${FRAME_DIPOLE ? "them" : "none"}`);
}
/**
 * K6.Q1a `&aoJitter=<frameId>` (gather probe): jitter and temporal on, the first update at that frame id (the twins read
 * the same jitter). K6.Q1c (D37 (5)): the ambient ring stays fixed under jitter + temporal; ?mutate=ao-ring gives the
 * twins K6.Q1a's ring turned by the frame's jitter × its azimuth step.
 */
const AO_JITTER = Number(params.get("aoJitter") ?? 0);
/** The renderer's jitter of frame `AO_JITTER` (its f32 uniform value), or −1 (off). */
const AO_JITTER_VALUE = AO_JITTER > 0 ? ((AO_JITTER % 1024) * 0.618034) % 1.0 : -1;
/**
 * Issue #2 step 2 `&density=stochastic` (gather and frame probes, grey and spectral): the slice march reads one voxel per
 * sub-step (the internal `densityFilter: 'stochastic'`); the first update runs at frame id `&densitySeed=` (default 5: the
 * filter's seed is the frame id) and the twins draw the same uniforms (`vdbFrameRand3`). WGSL mutations:
 * `wgsl-stochastic-pick` (the upper voxel when xi >= frac), `wgsl-stochastic-key` (one key per volume: every sub-step reads
 * the same uniforms), `wgsl-stochastic-seed` (the seed off by one).
 */
const DENSITY_STOCHASTIC = params.get("density") === "stochastic";
const DENSITY_SEED = Number(params.get("densitySeed") ?? 5);
// #4: explicit both ways (the default `'auto'` would turn stochastic for a probe with `temporal` on; the twins read trilinear)
const DENSITY_SETTINGS = { densityFilter: DENSITY_STOCHASTIC ? ("stochastic" as const) : ("trilinear" as const) };
/** The probes' first frame id: the AO jitter's (`&aoJitter=`), else the stochastic filter's seed, else 0. */
const FIRST_FRAME = AO_JITTER > 0 ? AO_JITTER : DENSITY_STOCHASTIC ? DENSITY_SEED : 0;
/** The pairs' upper directions the probes' twins use (the probe lights' sky is the hemisphere light's +y). */
const AO_DIRECTIONS = AO_PAIRS > 0 ? turnedRing(vdbFrameAmbientDirections([0, 1, 0], AO_PAIRS), MUTATE === "ao-ring" && AO_JITTER > 0 ? AO_JITTER_VALUE : 0) : [];
/** The ?mutate=ao-ring ring: the directions after the sky (+y) turned about +y by `phase` × the azimuth step. */
function turnedRing(directions: readonly (readonly number[])[], phase: number): [number, number, number][] {
  const angle = directions.length > 1 ? (-2 * Math.PI * phase) / (directions.length - 1) : 0;
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  return directions.map((d, k) => (k === 0 ? [d[0]!, d[1]!, d[2]!] : [c * d[0]! - s * d[2]!, d[1]!, s * d[0]! + c * d[2]!]));
}
const root = document.getElementById("demo-root")!;
const result: Result = { done: false, warnings: [], uncaptured: [], probe: PROBE, mutate: MUTATE };
window.__VDB_K6_CORE__ = result;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

// ------------------------------------------------------------------ comparison

/** One f16 ulp at |x| (2^-24 in the subnormal range). */
const ulp16 = (x: number) => (Math.abs(x) < 2 ** -14 ? 2 ** -24 : 2 ** (Math.floor(Math.log2(Math.abs(x))) - 10));

function compare(stats: Stats, at: number[], gpu: readonly number[], cpu: readonly number[], ulps = 2, absFloor = 2 ** -20): void {
  stats.compared++;
  if (cpu.some((v) => v !== 0) || gpu.some((v) => v !== 0)) stats.covered++;
  let bad = false;
  for (let i = 0; i < cpu.length; i++) {
    const d = Math.abs(gpu[i]! - cpu[i]!);
    const u = d / ulp16(Math.max(Math.abs(cpu[i]!), Math.abs(gpu[i]!)));
    stats.maxAbs = Math.max(stats.maxAbs, d);
    if (Number.isFinite(u)) stats.maxUlp = Math.max(stats.maxUlp, u);
    if (!(d <= Math.max(ulps * ulp16(Math.max(Math.abs(cpu[i]!), Math.abs(gpu[i]!))), absFloor))) bad = true;
  }
  if (bad) {
    stats.over++;
    stats.firstBad ??= { at, gpu: [...gpu], cpu: [...cpu] };
  }
}

const newStats = (bound: string): Stats => ({ compared: 0, covered: 0, over: 0, maxUlp: 0, maxAbs: 0, bound });

// ------------------------------------------------------------------ GPU helpers

async function readTexture(device: GPUDevice, texture: GPUTexture, size: readonly number[], texelBytes: number, mipLevel = 0): Promise<Uint8Array> {
  const [w, h, d] = size as [number, number, number];
  const bytesPerRow = Math.ceil((w * texelBytes) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture, mipLevel }, { buffer, bytesPerRow, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([enc.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(w * h * d * texelBytes);
  for (let z = 0; z < d; z++) for (let y = 0; y < h; y++) out.set(src.subarray((z * h + y) * bytesPerRow, (z * h + y) * bytesPerRow + w * texelBytes), (z * h + y) * w * texelBytes);
  buffer.unmap();
  buffer.destroy();
  return out;
}

/** rgba16float texels as numbers (x fastest, then y, then z). */
const halves = (bytes: Uint8Array): Float64Array => {
  const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
  return Float64Array.from(u16, (b) => vdbHalfToFloat(b));
};

function writeHalfTexture(device: GPUDevice, texture: GPUTexture, size: readonly number[], values: ArrayLike<number>): void {
  const u16 = new Uint16Array(values.length);
  for (let i = 0; i < values.length; i++) u16[i] = vdbFloatToHalf(values[i]!);
  const [w, h, d] = size as [number, number, number];
  device.queue.writeTexture({ texture }, u16, { bytesPerRow: w * 8, rowsPerImage: h }, [w, h, d]);
}

/** A seeded PRNG (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const roundHalf = (x: number) => vdbHalfToFloat(vdbFloatToHalf(x));

// ------------------------------------------------------------------ matrices

function perspective(fovY: number, aspect: number, near: number, far: number): number[] {
  const f = 1 / Math.tan(fovY / 2);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
}

function lookAt(eye: VDBFrameVec3, at: VDBFrameVec3): number[] {
  const sub = (a: VDBFrameVec3, b: VDBFrameVec3): VDBFrameVec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const n = (v: VDBFrameVec3): VDBFrameVec3 => {
    const l = Math.hypot(...v);
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross = (a: VDBFrameVec3, b: VDBFrameVec3): VDBFrameVec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const z = n(sub(eye, at));
  const x = n(cross([0, 1, 0], z));
  const y = cross(z, x);
  return [...x, 0, ...y, 0, ...z, 0, ...eye, 1]; // camera → world
}

function compose(t: VDBFrameVec3, angleY: number, s: VDBFrameVec3): number[] {
  const c = Math.cos(angleY);
  const n = Math.sin(angleY);
  return [c * s[0], 0, -n * s[0], 0, 0, s[1], 0, 0, n * s[2], 0, c * s[2], 0, t[0], t[1], t[2], 1];
}

// ------------------------------------------------------------------ synthetic dense volumes

function synthDense(dims: [number, number, number], seed: number, o: { albedo?: boolean; mask?: boolean; emission?: boolean; mips: boolean }): WvdbDenseVolume {
  const r = rng(seed);
  const ph = [r() * 6.28, r() * 6.28, r() * 6.28];
  const [W, H, D] = dims;
  // Smooth, low-gradient data (< ~3/255 per texel): hardware filter-weight precision stays far below 1 f16 ulp.
  const field = (k: number, base: number, amp: number) => {
    const data = new Uint8Array(W * H * D * k);
    for (let z = 0; z < D; z++)
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          for (let c = 0; c < k; c++) {
            const v = base + amp * Math.sin((x / W) * 3.1 + ph[0]! + c) * Math.cos((y / H) * 2.7 + ph[1]!) * Math.sin((z / D) * 2.3 + ph[2]! + 0.5 * c);
            data[((z * H + y) * W + x) * k + c] = Math.round(Math.min(1, Math.max(0, v)) * 255);
          }
    return data;
  };
  const tex = (data: Uint8Array<ArrayBuffer>, k: 1 | 4): WvdbDenseTexture => ({
    data,
    dimensions: [W, H, D],
    format: k === 1 ? "r8unorm" : "rgba8unorm",
    texelBytes: k,
    mip: o.mips ? wvdbMipAtlas(data, [W, H, D], k) : null,
  });
  const density = field(1, 0.55, 0.25);
  let sum = 0;
  let count = 0;
  let max = 0;
  for (const v of density) {
    if (v > 0) {
      sum += v / 255;
      count++;
    }
    max = Math.max(max, v / 255);
  }
  return {
    kind: "dense",
    normalize: "clamp01",
    lod: 0,
    dimensions: [W, H, D],
    bbox: [
      [-0.5, -0.5, -0.5],
      [0.5, 0.5, 0.5],
    ],
    density: tex(density, 1),
    mask: o.mask ? tex(field(1, 0.85, 0.12), 1) : null,
    albedo: o.albedo ? tex(field(4, 0.75, 0.2), 4) : null,
    emission: o.emission ? tex(field(1, 0.45, 0.2), 1) : null,
    densityStats: { sum, count },
    densityStatsSource: "texels",
    meanDensity: count > 0 ? sum / count : 0,
    maxDensity: max,
    activeTexels: count,
    gridNames: { density: "density" },
  } as WvdbDenseVolume;
}

// ------------------------------------------------------------------ probes

async function probeView(device: GPUDevice): Promise<void> {
  const rows = 1024;
  const row = CHUNK_PROBE_INPUTS + CHUNK_PROBE_OUTPUTS;
  const spec = vdbFrameChunkProbeSpec();
  const built = computePipeline(device, spec);
  const r = rng(7);
  const inputs = new Float32Array(rows * row);
  for (let i = 0; i < rows; i++) {
    const x = inputs.subarray(i * row, i * row + CHUNK_PROBE_INPUTS);
    x[0] = r(); // t
    x[1] = r(); // u
    x[2] = r(); // v
    x[3] = 0.2 + r() * 60; // view depth
    x[4] = i % 4 === 0 ? -1 : r(); // jitter
    x[5] = r() * 2 - 1; // cos
    x[6] = r() * 1.6 - 0.8; // g
    x[7] = r() * 3; // extinction
    x[8] = r() * 2; // absorption
    x[9] = i % 3 === 0 ? 0 : r(); // ms
    x[10] = r(); // c
    x[11] = r() * 0.95; // alpha
  }
  const projection = perspective(0.9, 1.5, 0.3, 200);
  const projectionInverse = vdbMat4Invert(projection);
  const range: [number, number] = [0.5, 120];
  const depth = 24;
  const fade = 40;
  const fw = new VDBUniformWriter(VDB_FRAME_UNIFORMS.size);
  fw.set(VDB_FRAME_UNIFORMS, 0, "projectionInverse", projectionInverse);
  fw.set(VDB_FRAME_UNIFORMS, 0, "grid", [64, 48, depth, 5]);
  fw.set(VDB_FRAME_UNIFORMS, 0, "range", [range[0], range[1], range[0], range[1]]);
  fw.set(VDB_FRAME_UNIFORMS, 0, "jitterFade", [0, fade, 0.2, 0]);
  const frameBuffer = device.createBuffer({ size: VDB_FRAME_UNIFORMS.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(frameBuffer, 0, fw.buffer);
  const lightsBuffer = device.createBuffer({ size: VDB_FRAME_LIGHTS.size, usage: GPUBufferUsage.UNIFORM });
  const storage = device.createBuffer({ size: inputs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  device.queue.writeBuffer(storage, 0, inputs);
  const readback = device.createBuffer({ size: inputs.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(built.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: built.layouts[0]!, entries: [{ binding: 0, resource: { buffer: frameBuffer } }, { binding: 1, resource: { buffer: lightsBuffer } }, { binding: 2, resource: device.createSampler() }, envEntry(device), mieEntry(device)] }));
  pass.setBindGroup(1, device.createBindGroup({ layout: built.layouts[1]!, entries: [{ binding: 0, resource: { buffer: storage } }] }));
  pass.dispatchWorkgroups(Math.ceil(rows / 64));
  pass.end();
  enc.copyBufferToBuffer(storage, 0, readback, 0, inputs.byteLength);
  device.queue.submit([enc.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  const stats = newStats("2 f16 ulp of each f32 output (f32 GPU vs f64 twin)");
  const f = Math.fround;
  for (let i = 0; i < rows; i++) {
    const x = Array.from(inputs.subarray(i * row, i * row + CHUNK_PROBE_INPUTS));
    const g = Array.from(out.subarray(i * row + CHUNK_PROBE_INPUTS, (i + 1) * row));
    const p = vdbFrameViewPosition(projectionInverse, [x[1]!, x[2]!], x[3]!);
    const segA: VDBFrameVec3 = [x[1]! * 2 - 1, x[2]! * 2 - 1, x[5]! * 2 - 1];
    const segB: VDBFrameVec3 = [x[6]! * 2 - 0.5, f(x[7]! * 0.1) * 2 - 0.5, x[0]! * 2 - 0.5];
    const d = [0, 1, 2].map((k) => segB[k]! - segA[k]!);
    const t0 = [0, 1, 2].map((k) => (-0.5 - segA[k]!) / d[k]!);
    const t1 = [0, 1, 2].map((k) => (0.5 - segA[k]!) / d[k]!);
    const seg = [Math.max(0, ...t0.map((v, k) => Math.min(v, t1[k]!))), Math.min(1, ...t0.map((v, k) => Math.max(v, t1[k]!)))];
    const pc = vdbFramePhaseColor([x[6]!, -0.3, 0.2, 0], [1.2, 0.8, 1], [1, 0, 0], [x[5]!, Math.sqrt(Math.max(0, 1 - x[5]! ** 2)), 0]);
    const st = vdbFrameShadowStep(x[7]!, x[8]!, x[9]!);
    const depths: VDBFrameVec3 = [st[0] * 3, st[1] * 3, st[2] * 3];
    const tr = vdbFrameShadowTransmittance(depths, x[9]!, [0, 0, 0, 0]);
    const kc = vdbFrameSliceCoord(x[3]!, range, depth);
    const c = MUTATE === "coverage" ? Math.min(1, kc.c * 1.1) : kc.c;
    const taps = vdbFrameIntegratePrefix([x[7]!, x[8]!, x[9]!, f(x[11]! * 0.5)], [f(x[7]! + x[1]!), f(x[8]! + x[2]!), x[9]!, x[11]!], x[10]!);
    const radiance: VDBFrameVec3 = [f(x[1]! * 0.5), f(x[2]! * 0.5), f(x[6]! * 0.5)];
    const blend = vdbFrameSrgbBlend([x[0]!, f(x[5]! * 0.5 + 0.5), x[10]!], radiance, x[11]!, true);
    const cpu = [
      vdbFrameSliceDepth(range, x[0]!),
      p[0],
      p[1],
      p[2],
      vdbFrameNoise(x[4]!, [f(x[1]! * 977), f(x[2]! * 977)]),
      vdbFrameDistanceFade(fade, p),
      seg[0]!,
      seg[1]!,
      Math.max(0, Math.log2(f(x[3]! * 0.01) * 128)),
      vdbFrameHenyeyGreenstein(x[5]!, x[6]!),
      pc[0],
      pc[2],
      st[1],
      st[2],
      vdbFrameShadowDepth(depths, x[9]!),
      tr[0],
      tr[1],
      vdbFrameIsotropicDiffusion(st[2], x[8]!, st[1]),
      kc.k,
      c,
      taps.radiance[0],
      taps.transmittance,
      blend[0],
      x[11]! + 1 * (1 - x[11]!),
      // K6.3 (?mutate=mie: the table off; ?mutate=octaves: one octave fewer; ?mutate=two-sided: no back depth)
      vdbFramePhaseWeight([x[6]!, -0.3, 0.2, MUTATE === "mie" ? 0 : 0.5], [1, 0, 0], [x[5]!, Math.sqrt(Math.max(0, 1 - x[5]! ** 2)), 0]),
      vdbFrameMieTexel(x[5]!, MIE_HALF)[0],
      vdbFrameTwoSidedDiffusion(tr[0], depths[2], depths[1], MUTATE === "two-sided" ? 0 : x[8]!),
      vdbFrameShadowTotal(x[11]!, [MUTATE === "octaves" ? 2 : 3, 0.6, 0.45, 0.7]),
      vdbFrameOctaveLight([MUTATE === "octaves" ? 2 : 3, 0.6, 0.45, 0.7], x[7]!, [x[6]!, -0.3, 0.2, 0], x[5]!),
    ];
    // noise: fract() of large products amplifies f32 rounding (his formula); compare it on its own scale. K6.3 two-sided
    // diffusion: the slab solve subtracts cosh / sinh of k L (f32 cancellation, his formula): 5e-4 absolute
    const tol = (k: number) => (k === 4 ? 2e-3 : k === 26 ? 5e-4 : 0);
    compare(stats, [i], g.map((v, k) => (tol(k) && Math.abs(v - cpu[k]!) < tol(k) ? cpu[k]! : v)), cpu, 2, 1e-5);
  }
  result.stats = stats;
}

// ------------------------------------------------------------------ the sparse source (K6.1d)

type V3 = [number, number, number];

/** A dense field (x-major, z fastest: vdbBuildFromDense's order) as a FLOAT grid at `origin`. */
function sparseGrid(dims: V3, origin: V3, fn: (x: number, y: number, z: number) => number): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++) for (let y = 0; y < dims[1]; y++) for (let z = 0; z < dims[2]; z++) values[(x * dims[1] + y) * dims[2] + z] = fn(x, y, z);
  return vdbBuildFromDense(values, dims, { origin, voxelSize: 0.25 });
}

interface SparseFixture {
  pool: VDBGridPool;
  images: Map<number, Uint32Array>;
  ids: { d1: number; d2: number; m: number; r: number; g: number; b: number; e: number };
}

/** Synthetic grids with empty space (the HDDA has leaves and nodes to skip): two densities, a mask, RGB albedo, emission. */
async function sparseFixture(device: GPUDevice): Promise<SparseFixture> {
  const pool = await VDBGridPool.create(device, { label: "k6-core sparse" });
  const images = new Map<number, Uint32Array>();
  const add = (image: Uint32Array) => {
    const id = pool.add(image);
    images.set(id, image);
    return id;
  };
  const blob = (cx: number, cy: number, cz: number, r: number) => (x: number, y: number, z: number) => Math.max(0, 1 - Math.hypot(x - cx, y - cy, z - cz) / r);
  const a = blob(8, 7, 7, 7);
  const b = blob(17, 13, 15, 6);
  const D1 = sparseGrid([26, 22, 24], [0, 0, 0], (x, y, z) => {
    const v = a(x, y, z) * 1.1 + b(x, y, z) * (0.8 + 0.15 * Math.sin(x * 0.5 + z * 0.3));
    return v > 0.03 ? v : 0;
  });
  const c = blob(9, 11, 8, 8);
  const D2 = sparseGrid([20, 22, 18], [40, 0, 0], (x, y, z) => {
    const v = c(x, y, z) * (0.9 + 0.1 * Math.cos(y * 0.4));
    return v > 0.03 ? v : 0;
  });
  const ids = {
    d1: add(D1),
    d2: add(D2),
    m: add(sparseGrid([20, 22, 18], [40, 0, 0], (x, y, z) => 0.35 + 0.6 * Math.abs(Math.sin(x * 0.21 + y * 0.13 - z * 0.08)))),
    r: add(sparseGrid([26, 22, 24], [0, 0, 0], (x, y) => 0.4 + 0.5 * ((x + y) / 48))),
    g: add(sparseGrid([26, 22, 24], [0, 0, 0], (_x, y, z) => 0.6 + 0.3 * Math.cos(y * 0.2 + z * 0.1))),
    b: add(sparseGrid([26, 22, 24], [0, 0, 0], (x, _y, z) => 0.3 + (x * z) / 1300)),
    e: add(sparseGrid([20, 22, 18], [40, 0, 0], (x, y, z) => Math.max(0, 0.8 - Math.hypot(x - 10, y - 11, z - 9) / 14))),
  };
  pool.flush();
  await pool.settled();
  return { pool, images, ids };
}

/** The CPU side of one sparse volume (each aux grid under its own box, as the source defaults). */
function sparseCpu(fx: SparseFixture, source: VDBSparseSource, slot: VDBSparseVolume): VDBSparseVolumeCpu {
  const own = (id: number) => {
    const b = fx.pool.info(id).indexBBox;
    return { min: [...b.min] as V3, max: [...b.max] as V3 };
  };
  const ids = slot.ids;
  const albedo = ids.albedo === undefined ? undefined : Array.isArray(ids.albedo) ? (ids.albedo as number[]) : [ids.albedo as number];
  const density = fx.images.get(ids.density)!;
  return {
    lod: source.lod,
    density: { image: density, box: slot.indexBox },
    ...(ids.mask !== undefined ? { mask: { image: fx.images.get(ids.mask)!, box: own(ids.mask) } } : {}),
    ...(albedo ? { albedo: { images: albedo.map((id) => fx.images.get(id)!), box: own(albedo[0]!) } } : {}),
    ...(ids.emission !== undefined ? { emission: { image: fx.images.get(ids.emission)!, box: own(ids.emission) } } : {}),
    ...(source.lod === "coarse-pyramid" ? { pyramid: vdbPyramidToHalf(vdbBoxPyramid(density, { indexBox: slot.indexBox, pyramidMax: SPARSE_PYRAMID_MAX })) } : {}),
  };
}

const SPARSE_PYRAMID_MAX = 8;

/** The twin sampler of a sparse volume (`vdbSrc*` of `vdbSparseSource`). */
function sparseSampler(cpu: VDBSparseVolumeCpu, slot: VDBVolumeSlot, source: VDBSparseSource): TwinSampler {
  return {
    texels: [...slot.texels] as V3,
    levels: slot.lodLevels,
    hasEmission: source.channels.emission,
    density: (uvw, lod) => vdbSparseDensityCpu(cpu, uvw, lod).value,
    densityStochastic: (uvw, lod, xi) => vdbSparseDensityStochasticCpu(cpu, uvw, lod, xi).value,
    mask: (uvw) => vdbSparseMaskCpu(cpu, uvw).value,
    albedo: (uvw) => vdbSparseAlbedoCpu(cpu, uvw).value,
    emission: (uvw) => vdbSparseEmissionCpu(cpu, uvw).value,
  };
}

/** Two volumes (and optionally a third slot for a caster) on dense or sparse sources, one or two source groups. */
async function probeScene(device: GPUDevice, o: { kind: "dense" | "sparse"; groups: number; mips: boolean; extra?: boolean; albedo?: boolean }) {
  if (o.kind === "dense") {
    const volA = synthDense([20, 16, 24], 1, { albedo: o.albedo ?? true, mips: o.mips });
    const volB = synthDense([16, 20, 18], 2, { mask: true, emission: true, mips: o.mips });
    const srcA = vdbDenseSource(device, volA, { label: "k6 A" });
    const srcB = o.groups === 2 ? vdbDenseSource(device, volB, { label: "k6 B" }) : srcA;
    const slots: VDBVolumeSlot[] = [srcA, srcB, ...(o.extra ? [srcA] : [])];
    const samplers = [denseSampler(volA), denseSampler(o.groups === 2 ? volB : volA), ...(o.extra ? [denseSampler(volA)] : [])];
    return {
      slots,
      samplers,
      dispose() {
        srcA.dispose();
        if (srcB !== srcA) srcB.dispose();
      },
    };
  }
  const fx = await sparseFixture(device);
  const lod = (params.get("lod") ?? "none") as "none" | "coarse-pyramid" | "node-average";
  const options = { lod, pyramidMax: SPARSE_PYRAMID_MAX, types: ["float" as const], maxVolumes: 8 };
  const srcA = vdbSparseSource(fx.pool, { ...options, label: "k6 sparse A" });
  const srcB = o.groups === 2 ? vdbSparseSource(fx.pool, { ...options, label: "k6 sparse B" }) : srcA;
  const { ids } = fx;
  const slotA = srcA.volume({ density: ids.d1, albedo: [ids.r, ids.g, ids.b] }, { image: fx.images.get(ids.d1)! });
  const slotB = srcB.volume({ density: ids.d2, mask: ids.m, emission: ids.e }, { image: fx.images.get(ids.d2)! });
  const slotC = o.extra ? srcA.volume({ density: ids.d1 }, { image: fx.images.get(ids.d1)! }) : null;
  const slots: VDBVolumeSlot[] = [slotA, slotB, ...(slotC ? [slotC] : [])];
  return {
    slots,
    // channels are known once every volume is added (a sparse source compiles the union)
    samplers: [sparseSampler(sparseCpu(fx, srcA, slotA), slotA, srcA), sparseSampler(sparseCpu(fx, srcB, slotB), slotB, srcB), ...(slotC ? [sparseSampler(sparseCpu(fx, srcA, slotC), slotC, srcA)] : [])],
    dispose() {
      srcA.dispose();
      if (srcB !== srcA) srcB.dispose();
      fx.pool.dispose();
    },
  };
}

/**
 * `?mutate=skip`: the shadow march's HDDA query treats cells whose bound is ≤ 0.6 as empty (skips samples that are
 * not); a GPU patch. It fails only when the march asks the source and skips, so it also shows the HDDA path runs.
 */
function patchShaders(device: GPUDevice): () => void {
  if (MUTATE !== "skip") return () => {};
  const d = device as unknown as { createShaderModule: (desc: GPUShaderModuleDescriptor) => GPUShaderModule };
  const saved = d.createShaderModule;
  d.createShaderModule = (desc) => saved.call(device, { ...desc, code: desc.code.replace("let cutoff = max(vdbFrameVolumes.v[vi].density.y, 0.0);", "let cutoff = 0.6;") });
  return () => (d.createShaderModule = saved);
}

/**
 * K6.10a: `?mutate=wgsl-*` patches the kernel's WGSL text before it compiles (the K6.R / K6.7 style), so the probe proves
 * the KERNEL computes the term, not only that the comparator would see a twin change. Each patch must match at least one
 * module, or the run reports an error (a stale patch never passes silently).
 * - `wgsl-gather-extinction`: every gather slice step attenuates by 1.25 × the extinction (every covered froxel);
 * - `wgsl-gather-phase`: the gather's light phase reads −cos θ (the probe phase is anisotropic);
 * - `wgsl-resolve-order`: the scan adds a slice's radiance after its own attenuation (T·(1 − α)·L instead of T·L).
 */
const WGSL_PATCHES: Record<string, [string, string]> = {
  "wgsl-gather-extinction": ["let stepTransmittance = exp(-", "let stepTransmittance = exp(-1.25 * "],
  "wgsl-gather-phase": ["dot(rayDirection, lightDirection)", "-dot(rayDirection, lightDirection)"],
  "wgsl-resolve-order": ["radiance += transmittance * froxel.rgb;", "radiance += transmittance * (1.0 - alpha) * froxel.rgb;"],
  // K6.10b, the composite: the sRGB blend skips the scene colour's OETF; the scene depth ignores the orthographic or
  // the reversed flag; the depth read takes the pixel to the right
  // K6.10b, the resolve under camera motion: the reprojection ignores the camera's turn in x, y; the motion blend's gain halves
  "wgsl-resolve-reproject": ["let previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;", "let previousUv = uv;"],
  "wgsl-resolve-motion": ["clamp(motion * 4.0, 0.0, 1.0)", "clamp(motion * 2.0, 0.0, 1.0)"],
  // K6.10b, the emission colour in the gathers: the LUT's lower texel read with its channels turned; the hook's result too
  "wgsl-emission-lut": ["textureLoad(vdbFrameEmissionLut, vec2u(column, row), 0).rgb", "textureLoad(vdbFrameEmissionLut, vec2u(column, row), 0).brg"],
  "wgsl-emission-hook": ["return vdbUserEmissionColor(t, temperature);", "return vdbUserEmissionColor(t, temperature).bgr;"],
  "wgsl-composite-srgb": ["var backgroundColor = vdbFrameSrgbOetfColor(sceneColor.rgb);", "var backgroundColor = sceneColor.rgb;"],
  "wgsl-composite-ortho": ["let orthographic = (vdbFrame.flags.z & 2u) != 0u;", "let orthographic = false;"],
  "wgsl-composite-reversed": ["let reversed = (vdbFrame.flags.z & 1u) != 0u;", "let reversed = false;"],
  "wgsl-composite-depth": ["textureLoad(vdbFrameSceneDepth, pixel, 0)", "textureLoad(vdbFrameSceneDepth, pixel + vec2i(1, 0), 0)"],
  // K6.Na, the packed MLP evaluator (?mlpRuntime=packed): each input chunk's lanes turned before its mat4x4
  "wgsl-mlp-packed": ["vdbFrameMlpWeights[at + 3u]) * a[k];", "vdbFrameMlpWeights[at + 3u]) * a[k].yzwx;"],
  // K6.Nb (?mlpReach=world): the level shift dropped in the kernel (the reach unit kept)
  "wgsl-mlp-reach": ["return u32(max(i32(k) + i32(vdbFrameMlp.reach.y), 0));", "return k;"],
  // K7.4d-a (?mlpFeatures=cubic&squash=0.3): the kernel reads the cubic chain as the K6.3 one (level 0 from the grid, level
  // k at mip k - 1); the chain's level 0 from one voxel of each box
  "wgsl-mlp-cubic": ["let base = u32(vdbFrameMlp.reach.w);", "let base = 0u;"],
  "wgsl-mip-reduce": ["let p = min(gid * VDB_FRAME_MIP_REDUCE + vec3u(i, j, k), last);", "let p = min(gid * VDB_FRAME_MIP_REDUCE, last);"],
  // K6.Nb (?mlpExtra=g): the anisotropy inputs left at 0 in the kernel; K6.Nb2 (?mlpExtra=phase): the third (w) only
  "wgsl-mlp-g": ["input[3u * levels + 2u + i] = vdbFrameMlp.extra[i];", "input[3u * levels + 2u + i] = 0.0;"],
  "wgsl-mlp-phase": ["input[3u * levels + 2u + i] = vdbFrameMlp.extra[i];", "input[3u * levels + 2u + i] = select(vdbFrameMlp.extra[i], 0.0, i == 2u);"],
  // K7.4a (?spectral=1&ms=mlp): every channel's network reads the green channel's voxel features
  "wgsl-mlp-channel": ["input[k] = local[k][c];", "input[k] = local[k][1u];"],
  // K7.4a: the spectral kernel's slot totals without the network (the 1D diffusion totals: the spectral 'mlp' before K7.4a)
  "wgsl-mlp-spectral-off": ["results[e].y = results[e].x + vdbFrameMlpLight3(world, directions[e].xyz, opticalDepths[e], local);", ""],
  // K7.4a-3 (?spectral=1&ms=multi-scale): the spectral kernel's slot totals without the lookup (the 1D diffusion totals: the
  // spectral 'multi-scale' before K7.4a-3, the fail-before); every channel's lookup reads the green channel's bulk
  "wgsl-ms-spectral-off": ["results[e].y = min(results[e].x + vdbFrameMultiScaleLight3(vdbFrameShadowGrid, vdbFrameAbsorptionGrid, vdbFrameMsMips, vdbFrameMsAbsorptionMips, vdbFrameLinear, vdbFrameMsParams, world, directions[e].xyz, directions[e].w), vec3f(1.0));", ""],
  // K7.4b-a2 (?beam=1&ms=multi-scale, grey and spectral): the lookup without the beam term (the K7.3 / K7.4a-3 lookup)
  // K7.4b-a3: the march's ramp word (camera.w) ignored (the default 0.75), and the lookup's ramp bits (levelOffset 9..15) ignored
  "wgsl-beam-ramp": ["vec2f(vdbFrame.spectral.w, vdbFrame.camera.w * 0.0078125)", "vec2f(vdbFrame.spectral.w, 0.75)"],
  "wgsl-ms-beam-ramp": ["vdbFrameMultiScaleBeamRamp(ms.levelOffset)", "0.75"],
  "wgsl-beam-top": ["max(top - ramp, 0.001)", "max(1.0 - ramp, 0.001)"],
  "wgsl-ms-beam": ["(ms.levelOffset & 256u) != 0u", "(ms.levelOffset & 256u) == 256u && false"],
  "wgsl-ms-channel": ["let e = (s0.e + s1.e + s2.e + s3.e + s4.e) * 0.2;", "let e = (s0.e + s1.e + s2.e + s3.e + s4.e).yyy * 0.2;"],
  // issue #2 step 2 (`&density=stochastic`): the swapped voxel pick; one key per volume; the seed off by one
  "wgsl-stochastic-pick": ["select(vec3i(0), vec3i(1), xi < p - b);", "select(vec3i(0), vec3i(1), xi >= p - b);"],
  "wgsl-stochastic-key": ["vdbFrameRand3(f.fragCoord, (vi << 16u) | i)", "vdbFrameRand3(f.fragCoord, vi << 16u)"],
  "wgsl-stochastic-seed": ["vec3u(vdbFrame.flags.w, 0x9e3779b9u, 0x7f4a7c15u)", "vec3u(vdbFrame.flags.w + 1u, 0x9e3779b9u, 0x7f4a7c15u)"],
  // K7.15 (`&distant=none|ambient`): the transmittance pass marches the sky up / down although nothing reads them (grey
  // and spectral kernels)
  "wgsl-sky-march": ["let skyMarch = vdbFrameLights.sky.w > 0.5 ||", "let skyMarch = true ||"],
  // K7.15: the pass never marches the sky (the AO pairs' pair 0 and the 'outward' rows must then fail)
  "wgsl-sky-skip": ["let skyMarch = vdbFrameLights.sky.w > 0.5 ||", "let skyMarch = false &&"],
  // K7.4c (`?msExit=`): the exit's forward lobe g halved in the kernel (its mean cosine and its exit lobe)
  "wgsl-ms-exit": ["let g0 = vdbFrameMsExitLobe(phase, spectrum, phase.x);", "let g0 = vdbFrameMsExitLobe(phase, spectrum, phase.x * 0.5);"],
  // K7.4a-2 (`?msExit=hg-chroma`): the kernel returns the whole 'hg' factor, not its ratio to the green channel's
  "wgsl-ms-exit-chroma": ["return hg / max(hg.y, 1e-6);", "return hg;"],
};

/** Installs the `?mutate=wgsl-*` patch; the returned check throws when it matched no module. */
function patchWgsl(device: GPUDevice): () => void {
  const patch = WGSL_PATCHES[MUTATE];
  if (!patch) {
    if (MUTATE.startsWith("wgsl-")) throw new Error(`unknown WGSL mutation ${MUTATE}`);
    return () => {};
  }
  const d = device as unknown as { createShaderModule: (desc: GPUShaderModuleDescriptor) => GPUShaderModule };
  const saved = d.createShaderModule;
  let matched = 0;
  d.createShaderModule = (desc) => {
    if (!desc.code.includes(patch[0])) return saved.call(device, desc);
    matched++;
    return saved.call(device, { ...desc, code: desc.code.replaceAll(patch[0], patch[1]) });
  };
  return () => {
    d.createShaderModule = saved;
    if (matched === 0) throw new Error(`WGSL mutation ${MUTATE} matched no shader module`);
  };
}

/** The renderer's per-volume record twin of a volume (its params, slot and clip). */
function twinRecord(handle: VDBFrameVolume, sampler: TwinSampler, c: { localToView: ArrayLike<number>; viewToLocal: ArrayLike<number>; worldToLocal: ArrayLike<number> }, rect: [number, number, number, number], slices: { first: number; count: number }, g: number, ms: VDBFrameMultipleScatteringMode = true): TwinVolume {
  // K6.3: the renderer's phase packing for ?phase= (dual-lobe back g −0.3, weight 0.2) and ?ms=
  const fields = { phase: PHASE_NAME, phaseG: g, phaseBackG: -0.3, phaseBackWeight: 0.2, phaseGExponent: 0 };
  const p = handle.params;
  const slot = handle.slot;
  const mean = p.densityMean ?? slot.stats.meanNonZero;
  return {
    volume: sampler,
    rect,
    first: slices.first,
    count: slices.count,
    viewToLocal: c.viewToLocal,
    localToView: c.localToView,
    worldToLocal: c.worldToLocal,
    densityScale: p.normalizeDensity && mean > 0 ? p.densityScale / mean : p.densityScale,
    densityCutoff: p.densityCutoff,
    extinction: p.extinction,
    worldScale: vdbMat4MaxScale(p.matrixWorld),
    absorbance: p.absorbance,
    opacity: p.opacity,
    baseColor: [...p.baseColor] as VDBFrameVec3,
    scatterColor: [...p.scatterColor] as VDBFrameVec3,
    offset: [...p.offset3D] as VDBFrameVec3,
    wrap: p.wrap3D === "mirror" ? 2 : p.wrap3D === "repeat" ? 1 : 0,
    phase: vdbFramePhaseVector(fields),
    phaseSpectrum: vdbFramePhaseSpectrum(fields),
    // diffusion: 1 − the dual-lobe asymmetry (back g −0.3, weight 0.2)
    multipleScattering: vdbFrameMultipleScatteringValue(ms, fields),
    lights: p.lights,
    shadowSteps: p.shadowSteps,
    mipmaps: p.mipmaps && slot.lodLevels > 0,
    levels: slot.lodLevels,
    emissiveIntensity: p.emissiveIntensity,
    temperatureRange: [p.temperatureRange[0], p.temperatureRange[1]],
  };
}

const PROBE_LIGHTS: VDBFrameLight[] = [
  { id: 1, kind: "ambient", color: [0.05, 0.06, 0.08] },
  { id: 2, kind: "hemisphere", sky: [0.3, 0.4, 0.6], ground: [0.2, 0.15, 0.1], up: [0, 1, 0] },
  { id: 3, kind: "directional", direction: [-0.4, -0.8, -0.45], color: [1.4, 1.3, 1.2] },
  { id: 4, kind: "point", position: [2, 2, 1.5], color: [2, 1.4, 0.8], distance: 0, decay: 2 },
  { id: 5, kind: "spot", position: [-2.5, 3, 2], direction: [0.55, -0.65, -0.5], color: [1.5, 1.5, 2.2], distance: 0, decay: 2, cosAngle: Math.cos(0.6), cosPenumbra: Math.cos(0.6 * 0.6) },
  { id: 6, kind: "probe", sh: Array.from({ length: 27 }, (_, i) => (i < 3 ? 0.08 : 0.02 * Math.sin(i))) },
];
const PROBE_SH = Array.from({ length: 9 }, (_, i) => [0, 1, 2].map((c) => (i * 3 + c < 3 ? 0.08 : 0.02 * Math.sin(i * 3 + c))) as VDBFrameVec3);
/** K6.Q1b: the twins' light probe (?mutate=probe-term: the probe's sky up / down terms dropped). */
const TWIN_PROBE = MUTATE === "probe-term" ? null : PROBE_SH;
/**
 * K7.15 `&distant=none|ambient` (frame probes): the probe lights without the ambient-class lights (none: no ambient,
 * hemisphere or probe light; ambient: the ambient light only), so the transmittance pass skips the sky marches unless
 * the AO pairs (`&ao=`, with ambient light) or an 'outward' environment (`&env=outward`) read them. Default: all.
 */
const DISTANT = (params.get("distant") ?? "all") as "all" | "none" | "ambient";
const FRAME_LIGHTS = DISTANT === "all" ? PROBE_LIGHTS : PROBE_LIGHTS.filter((l) => l.kind !== "hemisphere" && l.kind !== "probe" && (DISTANT === "ambient" || l.kind !== "ambient"));
/** The frame twins' ambient-class terms of `FRAME_LIGHTS`. */
const FRAME_AMBIENT: VDBFrameVec3 = DISTANT === "none" ? [0, 0, 0] : [0.05, 0.06, 0.08];
const FRAME_HEMI = DISTANT === "all" ? { hemiSky: [0.3, 0.4, 0.6] as VDBFrameVec3, hemiGround: [0.2, 0.15, 0.1] as VDBFrameVec3 } : { hemiSky: [0, 0, 0] as VDBFrameVec3, hemiGround: [0, 0, 0] as VDBFrameVec3 };
const FRAME_PROBE = DISTANT === "all" ? TWIN_PROBE : null;
/**
 * K7.15: whether the transmittance pass marches the sky up / down (the renderer's rule: a probe or hemisphere light, AO
 * pairs over ambient light, an 'outward' environment); `?mutate=sky-skip` makes the twin skip them anyway.
 */
const SKY_MARCH = MUTATE === "sky-skip" ? false : DISTANT === "all" || (DISTANT === "ambient" && AO_PAIRS > 0) || ENV_MODE === "outward";
// K6.Q1d-a: the 'outward' environment alone is distant light too (the pairs run, the dipole targets exist)
if (DISTANT === "none" && AO_PAIRS > 0 && ENV_MODE !== "outward") throw new Error("&distant=none has no ambient-class light: the AO pairs never run (use &distant=ambient or &env=outward)");

/** K6.5b: the synthetic occluder maps of the probe lights (`?occluders=1`), or null. */
async function probeOccluders(device: GPUDevice): Promise<SynthOccluders | null> {
  if (!OCCLUDERS) return null;
  const at = <K extends VDBFrameLight["kind"]>(kind: K) => PROBE_LIGHTS.find((l) => l.kind === kind) as Extract<VDBFrameLight, { kind: K }>;
  return synthOccluders(device, at("directional"), at("point"), at("spot"));
}

/**
 * K6.5b: the twin's occluder lookup by sorted light index (directional, point, spot; `lightRecords` order), counting
 * the lookups that found an occluder; `?mutate=occluder-filter` reads one texel everywhere.
 */
function occluderTwin(o: SynthOccluders, counter: { n: number }): (index: number, world: VDBFrameVec3) => number {
  const ids = ["directional", "point", "spot"].map((kind) => PROBE_LIGHTS.find((l) => l.kind === kind)!.id as number);
  return (index, world) => {
    const cpu = o.cpu.get(ids[index]!);
    if (!cpu) return 1;
    const v = vdbFrameOccluderVisibility(MUTATE === "occluder-filter" ? { ...cpu, filter: "nearest" } : cpu, world);
    if (v < 1) counter.n++;
    return v;
  };
}

/** K6.10b: a synthetic emission LUT row for the gather probe (256 × rgb, f32 as the core's rgba32float LUT; not white). */
const GATHER_LUT = Float32Array.from({ length: 256 * 3 }, (_, i) => {
  const x = Math.floor(i / 3) / 255;
  const c = i % 3;
  return c === 0 ? 0.2 + 0.8 * x : c === 1 ? 1 - 0.7 * x : 0.3 + 0.5 * Math.sin(x * 9) ** 2;
});
/** K6.10b: the gather probe's user hook and its twin. */
const GATHER_HOOK = "fn vdbUserEmissionColor(t: f32, temperature: f32) -> vec3f {\n  return vec3f(1.0 - 0.6 * t, 0.25 + t, temperature / 4000.0);\n}\n";
const gatherHookTwin = (t: number, temperature: number): VDBFrameVec3 => [1 - 0.6 * t, 0.25 + t, temperature / 4000];

/**
 * K6.11 `&emissionColor=lut|hook` on the 'frame' probes (grey and spectral; the 'volume' gather probe has it since K6.10b):
 * volume B's emission colour as params (a synthetic LUT row or a user WGSL hook) and as its twin (null: white;
 * `?mutate=emission-color` drops it, so the probe must fail). A hook draws white until it validated: the probe awaits
 * `renderer.prepare()` after adding the volumes.
 */
const frameEmissionColorKind = params.get("emissionColor");
const frameEmissionColorParams = (): Partial<VDBFrameVolumeParams> =>
  frameEmissionColorKind === "lut" ? { emissionColor: { lut: GATHER_LUT } } : frameEmissionColorKind === "hook" ? { emissionColor: { wgsl: GATHER_HOOK } } : {};
const frameEmissionColorTwin = (): ((t: number, temperature: number) => VDBFrameVec3) | null =>
  MUTATE === "emission-color" ? null : frameEmissionColorKind === "lut" ? (_t, temperature) => vdbFrameEmissionLutColor(GATHER_LUT, temperature) : frameEmissionColorKind === "hook" ? gatherHookTwin : null;

async function probeGather(device: GPUDevice): Promise<void> {
  const groups = Number(params.get("groups") ?? 1);
  const mips = params.get("mips") !== "0";
  const kind = params.get("source") === "sparse" ? "sparse" : "dense";
  // K6.10b `&emissionColor=lut|hook`: volume B's emission colour is a synthetic LUT row or a user WGSL hook (white before)
  const emissionColorKind = params.get("emissionColor");
  const [GW, GH, GD] = [24, 16, 12];
  const restore = patchShaders(device);
  const scene = await probeScene(device, { kind, groups, mips });
  const ms = MS_MODE;
  const settings = {
    lighting: "volume" as const,
    width: GW,
    height: GH,
    depth: GD,
    subSteps: 16,
    // K6.Q1a ?aoJitter=: jitter + temporal (the ring stays fixed; the scatter is the gather's, before the resolve)
    temporal: AO_JITTER > 0,
    jitter: AO_JITTER > 0,
    ...MS_SETTINGS,
    ...AO_SETTINGS,
    ...DENSITY_SETTINGS,
    phase: PHASE_NAME,
    fadeRadius: 9,
    srgbBlending: false,
    environmentLighting: (ENV_MODE ?? "directional") as "directional" | "spherical-harmonics" | "outward",
    environmentSamples: 6,
    environmentShOrder: 1,
    spectral: SPECTRAL,
  };
  const renderer = vdbCreateFrameRenderer(device, { settings, composite: { colorFormat: "rgba16float", depthFormat: "depth32float" } });
  // K6.2b `?env=`: the synthetic sky (rotated and reflected); every environment light is marched in each volume
  const envSource = ENV_MODE ? synthEnvironment(device, "equirect", "rgba16float") : null;
  const environment = envSource ? { id: 1, revision: 0, texture: envSource.texture, projection: "equirect" as const, rotation: Float32Array.from(probeEnvRotation()), intensity: 0.6 } : null;
  // A skips empty space (hdda; the dense source never skips); B wraps with an offset, so it never skips
  const pA: Partial<VDBFrameVolumeParams> = { matrixWorld: compose([0, 0, 0], 0.4, [2, 1.6, 2.2]), extinction: 4, shadowSteps: 12, mipmaps: mips, phaseG: 0.6, hdda: true, ...SPECTRAL_A };
  const pB: Partial<VDBFrameVolumeParams> = {
    ...SPECTRAL_B,
    matrixWorld: compose([0.7, 0.25, -0.3], -0.3, [1.8, 1.5, 1.7]),
    extinction: 3,
    baseColor: [0.9, 0.8, 0.7],
    shadowSteps: 10,
    mipmaps: mips,
    emissiveIntensity: 0.5,
    temperatureRange: [500, 3000],
    scatterColor: [0.01, 0.02, 0.03],
    densityCutoff: 0.05,
    wrap3D: "mirror",
    offset3D: [0.1, 0, -0.05],
    hdda: true,
    ...(emissionColorKind === "lut" ? { emissionColor: { lut: GATHER_LUT } } : emissionColorKind === "hook" ? { emissionColor: { wgsl: GATHER_HOOK } } : {}),
  };
  const a = renderer.addVolume(scene.slots[0]!, pA);
  const b = renderer.addVolume(scene.slots[1]!, pB);
  // a hook draws white until it validated (asynchronously)
  if (emissionColorKind === "hook") await renderer.prepare();
  const eyeWorld = lookAt([3.2, 1.6, 4.4], [0.2, 0, 0]);
  const view = vdbMat4Invert(eyeWorld);
  const projection = perspective(0.75, GW / GH, 0.1, 100);
  const lights = PROBE_LIGHTS;
  const occ = await probeOccluders(device);
  const occluders = occ?.inputs ?? [];
  const frame = (frameId: number) => ({ frameId, camera: { view, projection, near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [GW, GH] as [number, number], canvas: [GW, GH] as [number, number] }, lights, environment, occluders });
  const counter = countBuilds(device);
  let enc = device.createCommandEncoder();
  const u = renderer.update(enc, frame(FIRST_FRAME));
  device.queue.submit([enc.finish()]);
  const first = counter.count;
  if (params.get("swap") === "1") {
    enc = device.createCommandEncoder();
    renderer.update(enc, frame(1));
    device.queue.submit([enc.finish()]);
    result.builds = { first, second: counter.count - first };
  }
  counter.restore();
  restore();
  if (!u.recorded) throw new Error("update recorded nothing");
  const tex = vdbFrameRendererTextures(renderer)!;
  const scatter = halves(await readTexture(device, tex.scatter, [GW, GH, GD], 8));
  // K6.4: the second scatter texture (red alpha, blue alpha, 0, green alpha)
  const scatterAlpha = tex.spectral ? halves(await readTexture(device, tex.spectral.scatterAlpha, [GW, GH, GD], 8)) : null;
  if (SPECTRAL && !scatterAlpha) throw new Error("spectral: no scatterAlpha texture");
  const env = environment ? parseEnvironment(await readBuffer(device, vdbFrameRendererEnvironment(renderer).buffer, VDB_FRAME_ENVIRONMENT.size)) : null;
  if (env) result.environment = { runs: [], count: env.count, mode: env.mode, valid: env.valid ? 1 : 0, directions: env.directions, colors: env.colors };

  // The twin: the renderer's CPU work redone with the same tools functions
  const clip = vdbFrameClipCamera(view, projection, { coordinateSystem: "webgpu" });
  const vols = [
    { h: a, sampler: scene.samplers[0]!, p: a.params },
    { h: b, sampler: scene.samplers[1]!, p: b.params },
  ];
  const clipped = vols.map((v) => ({ ...v, c: vdbFrameClipVolume(clip, v.p.matrixWorld)! }));
  const near = Math.max(Math.min(...clipped.map((v) => v.c.viewNear)), 0.1);
  const far = Math.min(Math.max(...clipped.map((v) => v.c.viewFar)), 100);
  const range: [number, number] = [near, Math.max(far, near * 1.0001)];
  const records: TwinVolume[] = clipped.map(({ h, sampler, p, c }, index) => ({
    index,
    ...twinRecord(h, sampler, c, vdbFrameFroxelRect(c.localToView, projection, GW, GH)!, vdbFrameVolumeSlices(c.viewNear, c.viewFar, range, GD), p.phaseG ?? 0.8, ms),
    // K6.4: the renderer's spectrum packing (his getFrameExtinctionSpectrum)
    extinctionSpectrum: vdbFrameExtinctionSpectrum([...p.extinctionScale], p.angstromExponent),
    // K6.10b: B's emission colour (the LUT row's f32 texels; the hook's maths)
    emissionColor: h === b && MUTATE !== "emission-color" ? (emissionColorKind === "lut" ? (_t: number, temperature: number) => vdbFrameEmissionLutColor(GATHER_LUT, temperature) : emissionColorKind === "hook" ? gatherHookTwin : null) : null,
  }));
  // record order = source-group order: A's source first (one group: add order)
  const ordered = records;
  const twinFrame: TwinFrame = {
    grid: [GW, GH, GD],
    columns: vdbFrameAtlasLayout(GW, GH, GD).columns,
    range,
    projectionInverse: vdbMat4Invert(projection),
    cameraWorld: eyeWorld,
    jitter: AO_JITTER > 0 ? Math.fround(AO_JITTER_VALUE) : -1,
    fadeRadius: settings.fadeRadius,
    subSteps: settings.subSteps,
    ambient: [0.05, 0.06, 0.08],
    probe: PROBE_SH,
    hemi: [{ sky: [0.3, 0.4, 0.6], ground: [0.2, 0.15, 0.1], up: [0, 1, 0] }],
    lights: lightRecords(lights),
    ...(env ? { environment: env } : {}),
    octaves: MS_OCTAVES,
    twoSided: MS_MODE === "two-sided",
    ambientOcclusion: AO_PAIRS > 0 ? { directions: AO_DIRECTIONS, steps: AO_STEPS, phase: AO_PHASE_MODE } : null,
    stochastic: DENSITY_STOCHASTIC ? { seed: FIRST_FRAME } : null,
    msExit: MS_EXIT_CODE,
  };
  const gatherCount = { n: 0 };
  if (occ && MUTATE !== "occluder") twinFrame.occluder = occluderTwin(occ, gatherCount);
  const stats = newStats(`2 f16 ulp (rgba16float scatter vs the f64 twin; ${kind} source${occ ? ", occluder maps" : ""})`);
  for (let z = 0; z < GD; z++)
    for (let y = 0; y < GH; y++)
      for (let x = 0; x < GW; x++) {
        const i = ((z * GH + y) * GW + x) * 4;
        const gpu = [scatter[i]!, scatter[i + 1]!, scatter[i + 2]!, scatter[i + 3]!];
        if (scatterAlpha) {
          // K6.4: both scatter textures vs the spectral twin
          const cpu = gatherSpectralTwin(twinFrame, ordered, [x, y, z], MUTATE);
          compare(stats, [x, y, z], [...gpu, scatterAlpha[i]!, scatterAlpha[i + 1]!, scatterAlpha[i + 2]!, scatterAlpha[i + 3]!], [...cpu.scatter, ...cpu.alpha], 2, 2 ** -20);
          continue;
        }
        const cpu = gatherTwin(twinFrame, ordered, [x, y, z], MUTATE);
        compare(stats, [x, y, z], gpu, cpu, 2, 2 ** -20);
      }
  result.stats = stats;

  // render(): the core composite pass over an empty depth (froxel grid = target size: taps on texel centres) vs the
  // two-tap twin on the read-back prefix (boundary D at an infinite depth)
  const color = device.createTexture({ size: [GW, GH], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depthTex = device.createTexture({ size: [GW, GH], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  // K6.4: spectral composites over a scene colour (a constant grey)
  const SCENE_COLOR: VDBFrameVec4 = [0.25, 0.35, 0.45, 1];
  const sceneColor = device.createTexture({ size: [GW, GH], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  enc = device.createCommandEncoder();
  enc.beginRenderPass({ colorAttachments: [{ view: color.createView(), loadOp: "clear", clearValue: SPECTRAL ? SCENE_COLOR : [0, 0, 0, 0], storeOp: "store" }], depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: "clear", depthClearValue: 1, depthStoreOp: "store" } }).end();
  enc.beginRenderPass({ colorAttachments: [{ view: sceneColor.createView(), loadOp: "clear", clearValue: SCENE_COLOR, storeOp: "store" }] }).end();
  renderer.render(enc, { color: color.createView(), size: [GW, GH], depth: depthTex.createView(), ...(SPECTRAL ? { sceneColor: sceneColor.createView() } : {}) });
  device.queue.submit([enc.finish()]);
  const composite = halves(await readTexture(device, color, [GW, GH, 1], 8));
  const prefix = halves(await readTexture(device, tex.integrated, [GW, GH, GD + 1], 8));
  const prefixAlpha = tex.spectral ? halves(await readTexture(device, tex.spectral.integratedAlpha, [GW, GH, GD + 1], tex.spectral.alphaFormat === "rg16float" ? 4 : 8)) : null;
  const alphaChannels = tex.spectral?.alphaFormat === "rg16float" ? 2 : 4;
  const rstats = newStats(`2 f16 ulp (render() over an empty depth vs the two-tap twin on the read-back prefix${SPECTRAL ? "; spectral: over a scene colour" : ""})`);
  for (let py = 0; py < GH; py++)
    for (let x = 0; x < GW; x++) {
      const y = GH - 1 - py;
      if (prefixAlpha) {
        const at = (k: number): [VDBFrameVec4, [number, number]] => {
          const j = ((k * GH + y) * GW + x) * 4;
          const ja = ((k * GH + y) * GW + x) * alphaChannels;
          return [[prefix[j]!, prefix[j + 1]!, prefix[j + 2]!, prefix[j + 3]!], [prefixAlpha[ja]!, prefixAlpha[ja + 1]!]];
        };
        const [A, Aa] = at(GD);
        // an infinite depth: the last boundary (c = 1 into slice D - 1, so the taps are boundaries D - 1 and D)
        const [P, Pa] = at(GD - 1);
        const r = vdbFrameIntegratePrefixSpectral(P, MUTATE === "spectral-alpha" ? [P[3], P[3]] : Pa, A, MUTATE === "spectral-alpha" ? [A[3], A[3]] : Aa, 1);
        const i = (py * GW + x) * 4;
        const cpu = Math.min(...r.transmittance) >= 1 ? SCENE_COLOR : vdbFrameCompositeSpectral(r.radiance, r.transmittance, SCENE_COLOR, false);
        compare(rstats, [x, py], [composite[i]!, composite[i + 1]!, composite[i + 2]!, composite[i + 3]!], cpu);
        continue;
      }
      const cpu = integrateTwin((k) => {
        const j = ((k * GH + y) * GW + x) * 4;
        return [prefix[j]!, prefix[j + 1]!, prefix[j + 2]!, prefix[j + 3]!];
      }, 1e20, range, GD, MUTATE === "taps" ? "taps" : "none");
      const i = (py * GW + x) * 4;
      compare(rstats, [x, py], [composite[i]!, composite[i + 1]!, composite[i + 2]!, composite[i + 3]!], cpu[3] > 0 ? cpu : [0, 0, 0, 0]);
    }
  result.renderStats = rstats;
  sceneColor.destroy();
  if (occ) result.occluders = { maps: occ.inputs.length, transmittance: 0, density: 0, lighting: 0, gather: gatherCount.n };
  renderer.dispose();
  scene.dispose();
  envSource?.texture.destroy();
  occ?.dispose();
}

/**
 * `?probe=frame` (K6.2): 'frame' lighting on two visible volumes and one caster out of the drawn set (`&source=`,
 * `&groups=`, `&cascades=`, `&ms=0`): the shadow grid stack vs `vdbFrameGridDensityVoxel`, the transmittance stack vs
 * `vdbFrameTransmittanceVoxel3d` on the read-back grid, and the fused gather's scatter vs his density + lighting twins
 * (`vdbFrameDensityFroxel`, `vdbFrameLightingFroxel`) on the read-back transmittance. A second identical update must
 * skip the grid and the transmittance (his redraw signatures).
 */
/**
 * K7.15: the sky up / down entries of the read-back transmittance at the voxels with extinction within half a voxel (the
 * voxels the pass marches; `marched(cc, x, y, z)`), counting those that are not 1 (`entry` reads them from the stack).
 */
function skyEntryCheck(count: number, R: number, marched: (cc: number, cell: VDBFrameVec3) => boolean, entry: (cc: number, cell: VDBFrameVec3) => number[]): NonNullable<Result["skyEntries"]> {
  const out = { checked: 0, notOne: 0, twinMarched: SKY_MARCH };
  for (let cc = 0; cc < count; cc++)
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          if (!marched(cc, [x, y, z])) continue;
          out.checked++;
          if (entry(cc, [x, y, z]).some((v) => v !== 1)) out.notOne++;
        }
  return out;
}

async function probeFrame(device: GPUDevice): Promise<void> {
  if (SPECTRAL) return probeFrameSpectral(device);
  const groups = Number(params.get("groups") ?? 1);
  const cascades = Number(params.get("cascades") ?? 1);
  // K6.3: diffusion (1 − g) for every truthy mode but octaves
  const ms = !!MS_MODE && MS_MODE !== "octaves";
  const kind = params.get("source") === "sparse" ? "sparse" : "dense";
  const [GW, GH, GD] = [24, 16, 12];
  const R = 16;
  if (ALBEDO !== null && kind !== "dense") throw new Error("?albedo= needs the dense probe scene");
  const scene = await probeScene(device, { kind, groups, mips: true, extra: true, albedo: ALBEDO === null });
  const albedoParams: Partial<VDBFrameVolumeParams> = ALBEDO === null ? {} : { baseColor: [ALBEDO, ALBEDO, ALBEDO] };
  const g = 0.6;
  const backG = -0.3;
  const backWeight = 0.2;
  const exponent = Number(params.get("exponent") ?? 0.5);
  const settings = {
    lighting: "frame" as const,
    width: GW,
    height: GH,
    depth: GD,
    subSteps: 16,
    temporal: false,
    jitter: false,
    ...MS_SETTINGS,
    ...AO_SETTINGS,
    ...DENSITY_SETTINGS,
    phase: PHASE_NAME,
    phaseG: g,
    phaseBackG: backG,
    phaseBackWeight: backWeight,
    phaseGExponent: exponent,
    fadeRadius: 9,
    srgbBlending: false,
    shadowResolution: R,
    shadowCascades: cascades,
    shadowDistance: 2.5,
    // K6.2b `?env=`: the environment lighting mode of a synthetic equirect sky (rotated and reflected)
    environmentLighting: (ENV_MODE ?? "directional") as "directional" | "spherical-harmonics" | "outward",
    environmentSamples: 8,
    environmentShOrder: 2,
  };
  const renderer = vdbCreateFrameRenderer(device, { settings });
  const envSource = ENV_MODE ? synthEnvironment(device, "equirect", "rgba16float") : null;
  const environment = envSource ? { id: 1, revision: 0, texture: envSource.texture, projection: "equirect" as const, rotation: Float32Array.from(probeEnvRotation()), intensity: 0.6 } : null;
  const pA: Partial<VDBFrameVolumeParams> = { matrixWorld: squash(compose([0, 0, 0], 0.4, [2, 1.6, 2.2])), extinction: 4, absorbance: 0.7, mipmaps: true, hdda: true, ...albedoParams };
  const pB: Partial<VDBFrameVolumeParams> = {
    matrixWorld: squash(compose([0.7, 0.25, -0.3], -0.3, [1.8, 1.5, 1.7])),
    extinction: 3,
    baseColor: [0.9, 0.8, 0.7],
    mipmaps: true,
    emissiveIntensity: 0.5,
    temperatureRange: [500, 3000],
    scatterColor: [0.01, 0.02, 0.03],
    densityCutoff: 0.05,
    wrap3D: "mirror",
    offset3D: [0.1, 0, -0.05],
    ...frameEmissionColorParams(),
    ...albedoParams,
  };
  // C: a caster that is not drawn (his collector: casters out of the view still shadow), between the sun and A; with
  // two cascades its box holds the camera, so the fine cascade around the camera is not empty
  const pC: Partial<VDBFrameVolumeParams> = { matrixWorld: squash(compose(cascades > 1 ? [1.6, 1.2, 2.4] : [0.6, 1.6, 0.4], 0.2, cascades > 1 ? [4, 2.4, 5] : [1.4, 0.5, 1.2])), extinction: 5, mipmaps: true, ...albedoParams };
  setBeamExtinction([pA, pB, pC]);
  const a = renderer.addVolume(scene.slots[0]!, pA);
  const b = renderer.addVolume(scene.slots[1]!, pB);
  const c = renderer.addVolume(scene.slots[2]!, pC);
  c.visible = false;
  // K6.Nb `?mlpExtra=g`: the default network with a g input column; K6.Nb2 `?mlpExtra=phase`: three lobe columns
  if (MLP_EXTRA && renderer.mlp) renderer.mlp = withExtra(renderer.mlp, MLP_EXTRA);
  if (frameEmissionColorKind === "hook") await renderer.prepare(); // a hook draws white until it validated
  const eyeWorld = lookAt([3.2, 1.6, 4.4], [0.2, 0, 0]);
  const view = vdbMat4Invert(eyeWorld);
  const projection = perspective(0.75, GW / GH, 0.1, 100);
  const lights = FRAME_LIGHTS;
  const occ = await probeOccluders(device);
  const occluders = occ?.inputs ?? [];
  const frame = (frameId: number) => ({ frameId, camera: { view, projection, near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [GW, GH] as [number, number], canvas: [GW, GH] as [number, number] }, lights, environment, occluders });
  let enc = device.createCommandEncoder();
  const u = renderer.update(enc, frame(FIRST_FRAME));
  device.queue.submit([enc.finish()]);
  if (!u.recorded) throw new Error("update recorded nothing");
  const grid = vdbFrameRendererGrid(renderer)!;
  const tex = vdbFrameRendererTextures(renderer)!;
  const gt = grid.textures;
  frameDipoleCheck(gt.dipole);
  const shadowStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.shadow, gt.shadowLayout.size, 8)), size: gt.shadowLayout.size, channels: 4 };
  const transStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.transmittance!, gt.transmittanceLayout.size, 8)), size: gt.transmittanceLayout.size, channels: 4 };
  const scatter = halves(await readTexture(device, tex.scatter, [GW, GH, GD], 8));
  // K6.2b: the environment buffer and grid the kernels read (the buffer is checked by ?probe=environment)
  const env = parseEnvironment(await readBuffer(device, vdbFrameRendererEnvironment(renderer).buffer, VDB_FRAME_ENVIRONMENT.size));
  const envGridTex: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.environment!, [R, R, R], 8)), size: [R, R, R], channels: 4 };
  // K6.3: the scattered-light term's mips ('mlp': rgba16float box mips; 'multi-scale': K7.3's rg16float chain)
  const sc = vdbFrameRendererScattering(renderer);
  const mlpMips: VDBFrameTexture3d[] = [];
  if (sc.mips && MS_MODE !== true && (MS_MODE === "mlp" || MS_MODE === "neural")) {
    for (let k = 0; k < sc.mips.mipLevelCount; k++) {
      const size: [number, number, number] = [Math.max(1, sc.mips.width >> k), Math.max(1, sc.mips.height >> k), Math.max(1, sc.mips.depthOrArrayLayers >> k)];
      mlpMips.push({ data: halves(await readTexture(device, sc.mips, size, 8, k)), size, channels: 4 });
    }
  }
  const msMips: VDBFrameTexture3d[] = [];
  if (sc.multiScale && MS_MODE === "multi-scale") {
    for (const [k, m] of sc.multiScale.layout.mips.entries()) {
      msMips.push({ data: halves(await readTexture(device, sc.multiScale.texture, m.dimensions, 4, k)), size: m.dimensions, channels: 2 });
    }
  }
  enc = device.createCommandEncoder();
  renderer.update(enc, frame(1));
  device.queue.submit([enc.finish()]);
  result.frame = { cascades: grid.count, redraw: JSON.parse(JSON.stringify(renderer.redrawStats)) };

  const layout: VDBFrameGridLayout = {
    count: grid.count,
    resolution: R,
    columns: vdbFrameAtlasLayout(R, R, R * cascades).columns,
    atlasSize: [1, 1],
    gridMin: grid.gridMin as VDBFrameVec3[],
    gridSize: grid.gridSize as VDBFrameVec3[],
    gridVoxel: grid.gridVoxel as VDBFrameVec3[],
  };
  const clip = vdbFrameClipCamera(view, projection, { coordinateSystem: "webgpu" });
  const handles = [a, b, c];
  const clips = handles.map((h) => vdbFrameClipVolume(clip, h.params.matrixWorld));
  const visibleClips = clips.slice(0, 2).map((x) => x!);
  const near = Math.max(Math.min(...visibleClips.map((v) => v.viewNear)), 0.1);
  const far = Math.min(Math.max(...visibleClips.map((v) => v.viewFar)), 100);
  const range: [number, number] = [near, Math.max(far, near * 1.0001)];
  const records = handles.map((h, i) => {
    const cl = clips[i] ?? { localToView: vdbMat4Multiply(view, h.params.matrixWorld), viewToLocal: vdbMat4Invert(vdbMat4Multiply(view, h.params.matrixWorld)), worldToLocal: vdbMat4Invert(h.params.matrixWorld), viewNear: 0, viewFar: 0 };
    const rect = i < 2 ? vdbFrameFroxelRect(cl.localToView, projection, GW, GH)! : ([0, 0, 0, 0] as [number, number, number, number]);
    return { ...twinRecord(h, scene.samplers[i]!, cl, rect, i < 2 ? vdbFrameVolumeSlices(cl.viewNear, cl.viewFar, range, GD) : { first: 0, count: 0 }, 0.8), index: i, emissionColor: i === 1 ? frameEmissionColorTwin() : null };
  });
  const readLod = (r: TwinVolume, lod: number) => (r.mipmaps ? lod : 0);

  // (a) the shadow grid
  const gstats = newStats("2 f16 ulp (rgba16float shadow grid vs vdbFrameGridDensityVoxel)");
  const casters = records.map((r) => ({
    worldToLocal: r.worldToLocal,
    maxTexels: Math.max(...r.volume.texels),
    worldScale: r.worldScale,
    mipmaps: MUTATE === "grid-lod" ? false : r.mipmaps,
    absorbance: MUTATE === "grid-absorbance" ? 1 : r.absorbance,
    extinctionAt: (local: VDBFrameVec3, lod: number) => extinctionAt(r, local, lod),
    albedoAt: (local: VDBFrameVec3, lod: number) => albedoAt(r, local, lod),
  }));
  const at = (t: VDBFrameTexture3d, p: readonly number[]) => {
    const i = (p[0]! + (p[1]! + p[2]! * t.size[1]) * t.size[0]) * 4;
    return [t.data[i]!, t.data[i + 1]!, t.data[i + 2]!, t.data[i + 3]!];
  };
  for (let cc = 0; cc < layout.count; cc++) {
    const voxel = layout.gridVoxel[cc]!;
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const world = vdbFrameGridVoxelWorld(layout, cc, [x, y, z]);
          const e = vdbFrameGridDensityVoxel(world, Math.max(...voxel), casters);
          const o = gt.shadowLayout.origins[cc]!;
          compare(gstats, [cc, x, y, z], at(shadowStack, [o[0] + x, o[1] + y, o[2] + z]), [e[0], e[1], 0, 0], 2, 2 ** -20);
        }
  }
  result.gridStats = gstats;

  // (b) the transmittance from the read-back grid
  const phaseFields = { phase: PHASE_NAME, phaseG: g, phaseBackG: backG, phaseBackWeight: backWeight, phaseGExponent: exponent };
  const msValue = ms ? vdbFrameMultipleScatteringValue(MS_MODE, phaseFields) : 0;
  const lastCascade = layout.count - 1;
  const lastOrigin = layout.count > 0 ? gt.shadowLayout.origins[lastCascade]! : [0, 0, 0];

  // (a') K6.3 the scattered-light term's mips, each from the read-back level before it
  let slotTotal: ((direct: number, world: VDBFrameVec3, direction: VDBFrameVec3, opticalDepth: number, maxDistance: number) => number) | null = null;
  if (mlpMips.length > 0) {
    const mstats = newStats("2 f16 ulp (rgba16float 'mlp' feature mips vs vdbFrameMlpMipTexel on the read-back level before)");
    // K7.4d-a: the cubic chain's mip 0 is level 0 (the anisotropic box of the cascade)
    const cubic = twinCubic(layout.gridVoxel[lastCascade]!, sc.reduce, result.warnings);
    mlpMips.forEach((m, k) => {
      const source = k === 0 ? shadowStack : mlpMips[k - 1]!;
      const origin = k === 0 ? lastOrigin : [0, 0, 0];
      const size = k === 0 ? [R, R, R] : source.size;
      for (let z = 0; z < m.size[2]; z++)
        for (let y = 0; y < m.size[1]; y++)
          for (let x = 0; x < m.size[0]; x++) {
            // ?mutate=mlp-mip: the box one texel off along x
            const from = MUTATE === "mlp-mip" ? [origin[0]! + 1, origin[1]!, origin[2]!] : origin;
            const cpu = k === 0 && cubic.base ? vdbFrameMlpCubicTexel(source, from, R, cubic.reduce, [x, y, z]) : vdbFrameMlpMipTexel(source, from, size, [x, y, z]);
            compare(mstats, [k, x, y, z], at(m, [x, y, z]).slice(0, 2), cpu, 2, 2 ** -20);
          }
    });
    result.mipStats = mstats;
    result.mlpCubic = { reduce: cubic.reduce, renderer: [...sc.reduce], sizes: mlpMips.map((m) => [...m.size]) };
    const mlp = sc.mlp!;
    // D36: the mutation shifts the output bias (the last weight): every voxel reads it, whatever the trained values are
    // (weight 7, K6.3's choice, barely moves our network).
    const weights = MUTATE === "mlp-weights" ? Float32Array.from(mlp.weights, (w, i) => (i === mlp.weights.length - 1 ? w + 0.5 : w)) : mlp.weights;
    const net: VDBFrameMlp = { ...mlp, weights };
    // K6.Nb: the reach from the casters' boxes (the renderer's union box) and the last cascade's voxel
    const boxes = handles.filter((hd) => hd.castsShadow !== false).map((hd) => vdbUnitBoxBounds(hd.params.matrixWorld));
    const extent = [0, 1, 2].map((k) => Math.max(...boxes.map((b) => b.max[k]!)) - Math.min(...boxes.map((b) => b.min[k]!)));
    const reachMode = MS_SETTINGS.mlpReach === "world" ? "world" : "grid";
    const reach = vdbFrameMlpReach(MUTATE === "mlp-reach" ? (reachMode === "world" ? "grid" : "world") : reachMode, extent, layout.gridVoxel[lastCascade]!);
    result.mlpReach = { twin: reach, renderer: sc.reach };
    if (MUTATE !== "mlp-reach" && (sc.reach?.unit !== reach.unit || sc.reach?.shift !== reach.shift)) result.warnings.push(`mlp reach: the renderer wrote ${JSON.stringify(sc.reach)}, the twin computes ${JSON.stringify(reach)}`);
    const sample = (level: number, world: VDBFrameVec3) => vdbFrameMlpSampleLevel(layout, shadowStack, lastOrigin, mlpMips, level, world, cubic.base);
    // K6.Nb / K6.Nb2: the anisotropy inputs of an `extra` network (f32, as the renderer writes them); 'mlp-g' moves the first
    // (the mean cosine, or g1), 'mlp-phase' the second (g2)
    const gInput = vdbFrameMlpExtraValues(net, vdbFramePhaseVector(phaseFields) as VDBFrameVec4, vdbFramePhaseSpectrum(phaseFields) as VDBFrameVec3).map((v, i) => Math.fround(v) + (MUTATE === "mlp-g" && i === 0 ? 0.3 : MUTATE === "mlp-phase" && i === 1 ? 0.3 : 0));
    if (gInput.length > 0) result.mlpG = gInput[0]!;
    if (gInput.length > 1) result.mlpExtra = gInput;
    slotTotal = (direct, world, direction, opticalDepth) => direct + vdbFrameMlpForward(net, vdbFrameMlpInputs(sample, net.levels, reach.unit, world, direction, MUTATE === "mlp-depth" ? 0 : opticalDepth, reach.shift, gInput));
  }
  if (msMips.length > 0) {
    const levels = MS_SETTINGS.multiScaleLevels;
    const edge = MUTATE === "ms-edge" ? (MS_SETTINGS.multiScaleEdge === "clamp" ? "zero" : "clamp") : MS_SETTINGS.multiScaleEdge;
    // K6.3a: the paper's σ = 2^k reads mip k + 1 (one more level in the chain, at most 8)
    const levelOffset = vdbFrameMultiScaleLevelOffset(MS_SETTINGS.multiScaleSigma);
    const chainLevels = Math.min(8, levels + levelOffset);
    // the chain from the read-back last cascade (K7.3's twin), then the lookup twin on the read-back chain
    const base = { data: shadowStack.data, dimensions: [...shadowStack.size] as VDBFrameVec3, channels: 4 };
    const cpuMips = vdbFrameMultiScaleMips(base, { levels: chainLevels, edge, origin: [lastOrigin[0]!, lastOrigin[1]!, lastOrigin[2]!], size: [R, R, R], channels: [0, 1] });
    const mstats = newStats("1 f16 ulp (K7.3 rg16float multi-scale mips of the last cascade vs vdbFrameMultiScaleMips on the read-back grid)");
    msMips.forEach((m, k) => {
      const c = cpuMips.levels[k]!;
      for (let i = 0; i < m.size[0] * m.size[1] * m.size[2]; i++) compare(mstats, [k, i], [m.data[i * 2]!, m.data[i * 2 + 1]!], [c[i * 2]!, c[i * 2 + 1]!], 1, 2 ** -20);
    });
    result.mipStats = mstats;
    const textures = { base, baseOrigin: [lastOrigin[0]!, lastOrigin[1]!, lastOrigin[2]!] as VDBFrameVec3, baseSize: [R, R, R] as VDBFrameVec3, baseChannels: [0, 1], mips: msMips.map((m) => ({ data: m.data, dimensions: [...m.size] as VDBFrameVec3, channels: 2 })) };
    const box = { boxMin: layout.gridMin[lastCascade]!, boxSize: layout.gridSize[lastCascade]! };
    const msGrid = {
      unit: Math.max(...layout.gridVoxel[lastCascade]!),
      levels: MUTATE === "ms-levels" ? 2 : levels,
      multipleScattering: msValue,
      levelOffset: MUTATE === "ms-sigma" ? 1 - levelOffset : levelOffset,
      mipLevels: chainLevels - 1,
      // K7.4b-a2: the lookup's beam term (`?beam=1`; `?mutate=ms-beam`: the twin without it)
      beam: twinBeam("ms-beam"),
    };
    slotTotal = (direct, world, direction, _depth, maxDistance) => Math.min(direct + vdbFrameMultiScaleLight((k, p) => vdbFrameMultiScaleSample(textures, box, k, p), msGrid, world, direction, maxDistance), 1);
  }
  const slotLights = lightRecords(lights).slice(0, 6).map((l) => l.position);
  // K6.2b: his light result: the dominant 'directional' environment light in the next free slot (not with diffusion)
  const sceneSlotCount = slotLights.length;
  const envFlags = {
    useShadows: grid.count > 0,
    slot: !!environment && settings.environmentLighting === "directional" && sceneSlotCount < 6 && !ms && env.valid,
    grid: !!environment && settings.environmentLighting !== "outward" && grid.count > 0,
    diffusion: ms,
  };
  const envSlotUsed = envFlags.slot && env.count > 0;
  if (envSlotUsed && MUTATE !== "env-slot") slotLights.push([...env.directions[0]!, 1]);
  // K6.5b: the scene slots' occluder maps scale the scattered part at each voxel (envSlot: no map)
  const counts = { transmittance: { n: 0 }, density: { n: 0 }, lighting: { n: 0 } };
  const transmittanceOccluder = occ && MUTATE !== "occluder" && MUTATE !== "occluder-scattered" ? occluderTwin(occ, counts.transmittance) : null;
  const densityOccluder = occ && MUTATE !== "occluder" ? occluderTwin(occ, counts.density) : null;
  const lightingOccluder = occ && MUTATE !== "occluder" ? occluderTwin(occ, counts.lighting) : null;
  const tstats = newStats("2 f16 ulp (rgba16float transmittance vs vdbFrameTransmittanceVoxel3d on the read-back grid)");
  const scatterCount = () => ({ slotVoxels: 0, shadowed: 0, scattered: 0, max: 0, sum: 0, directSum: 0 });
  const scattered = { gpu: scatterCount(), twin: scatterCount() };
  const gridAt = (cc: number, uvw: VDBFrameVec3): [number, number] => {
    const s = vdbFrameStackSample(shadowStack, gt.shadowLayout.origins[cc]!, R, uvw);
    return [s[0]!, s[1]!];
  };
  for (let cc = 0; cc < layout.count; cc++)
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const t = vdbFrameTransmittanceVoxel3d(gridAt, layout, cc, [x, y, z], slotLights, [0, 1, 0], MUTATE === "diffusion" ? 0 : msValue, -1, transmittanceOccluder, {
            octaves: MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES,
            twoSided: MS_MODE === "two-sided" && MUTATE !== "two-sided",
            diffusionBeam: twinBeam("beam"),
            slotTotal,
            ambientDirections: MUTATE === "ao-pairs" ? AO_DIRECTIONS.slice(0, -1) : AO_DIRECTIONS,
            // K6.Q1d: the fifth target (?mutate=ao-phase: the twin drops b)
            ambientDipole: FRAME_DIPOLE ? (MUTATE === "ao-phase" ? [0, 0, 0, 0, 0, 0, 0, 0, 0] : ambientDipoleMatrix(AO_DIRECTIONS)) : null,
            // K7.15: the sky marches only when something reads them
            skyMarch: SKY_MARCH,
          });
          const gpuTargets: number[][] = [];
          for (let k = 0; k < 4; k++) {
            const o = gt.transmittanceLayout.origins[4 * cc + k]!;
            gpuTargets.push(at(transStack, [o[0] + x, o[1] + y, o[2] + z]));
            compare(tstats, [cc, k, x, y, z], gpuTargets[k]!, t[k]!, 2, 2 ** -20);
          }
          // K7.4b: the scene slots' scattered part (total − direct) on the GPU targets and the twin's
          for (const [which, tt] of [["gpu", gpuTargets], ["twin", t]] as const) {
            const totals = [tt[0]![2]!, tt[0]![3]!, tt[1]![0]!, tt[1]![1]!, tt[1]![2]!, tt[1]![3]!];
            const directs = [tt[2]![0]!, tt[2]![1]!, tt[2]![2]!, tt[2]![3]!, tt[3]![0]!, tt[3]![1]!];
            const acc = scattered[which];
            for (let k = 0; k < Math.min(sceneSlotCount, 6); k++) {
              const d = totals[k]! - directs[k]!;
              acc.slotVoxels++;
              if (directs[k]! < 1) acc.shadowed++;
              if (d > 0) acc.scattered++;
              acc.max = Math.max(acc.max, d);
              acc.sum += Math.max(d, 0);
              acc.directSum += directs[k]!;
            }
          }
          if (FRAME_DIPOLE) {
            const o = gt.transmittanceLayout.origins[4 * gt.cascades + cc]!;
            compare(tstats, [cc, 4, x, y, z], at(transStack, [o[0] + x, o[1] + y, o[2] + z]), t.dipole!, 2, 2 ** -20);
          }
        }
  result.transmittanceStats = tstats;
  // K7.15: the sky entries (the first target's x, y) of the voxels the pass marched
  const nearGrid = (cc: number, cell: VDBFrameVec3) => {
    const world = vdbFrameGridVoxelWorld(layout, cc, cell);
    const voxel = layout.gridVoxel[cc]!;
    let near = 0;
    for (let i = 0; i < 8; i++) {
      const p: VDBFrameVec3 = [world[0] + ((i & 1) - 0.5) * voxel[0], world[1] + (((i >> 1) & 1) - 0.5) * voxel[1], world[2] + (((i >> 2) & 1) - 0.5) * voxel[2]];
      const c = vdbFrameFindCascade(layout, p, 0);
      if (c >= 0) near += gridAt(c, vdbFrameGridUvw(layout, c, p))[0];
    }
    return near > 0;
  };
  result.skyEntries = skyEntryCheck(layout.count, R, nearGrid, (cc, [x, y, z]) => {
    const o = gt.transmittanceLayout.origins[4 * cc]!;
    return at(transStack, [o[0] + x, o[1] + y, o[2] + z]).slice(0, 2);
  });
  result.scattered = { albedo: ALBEDO, multipleScattering: msValue, ...scattered };

  // (b') K6.2b: the environment grid from the read-back grid and buffer
  if (envFlags.grid && env.valid) {
    const first = envFlags.slot ? 1 : 0;
    const gridLights = env.directions.map((direction, i) => ({ direction, color: env.colors[i]! })).slice(MUTATE === "env-grid" ? first + 1 : first);
    const es = newStats("2 f16 ulp (rgba16float environment grid vs vdbFrameEnvironmentGridVoxel3d on the read-back grid)");
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const cpu = vdbFrameEnvironmentGridVoxel3d(gridAt, layout, [x, y, z], gridLights, msValue, MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES);
          compare(es, [x, y, z], at(envGridTex, [x, y, z]), cpu, 2, 2 ** -20);
        }
    result.environmentGridStats = es;
  }

  // (c) the fused gather from the read-back transmittance
  const shadowsAt =
    layout.count > 0
      ? (world: VDBFrameVec3) => vdbFrameStackShadows((cc, k, uvw) => vdbFrameStackSample(transStack, gt.transmittanceLayout.origins[4 * cc + k]!, R, uvw), layout, world)
      : null;
  // K6.3: the renderer's phase packing (?phase=; ?mutate=mie drops the Lorenz-Mie table)
  const phase = vdbFramePhaseVector(phaseFields) as VDBFrameVec4;
  if (MUTATE === "mie") phase[3] = 0;
  const phaseSpectrum = vdbFramePhaseSpectrum(phaseFields) as VDBFrameVec3;
  // K6.Q1d: the phase weight of the visibilities from the read-back dipole target (not on diffusion totals; ?mutate=ao-phase:
  // the twin drops it)
  const frameAmbientWeight =
    FRAME_DIPOLE && !ms && layout.count > 0 && MUTATE !== "ao-phase"
      ? (world: VDBFrameVec3, ray: VDBFrameVec3, up: number, down: number) => {
          const b = vdbFrameStackTarget((cc, uvw) => vdbFrameStackSample(transStack, gt.transmittanceLayout.origins[4 * gt.cascades + cc]!, R, uvw), layout, world, [0, 0, 0, 0]);
          return vdbFrameAmbientPhaseWeight(up, down, b[0]! * ray[0] + b[1]! * ray[1] + b[2]! * ray[2], phaseLobes(phase, phaseSpectrum));
        }
      : null;
  const octaves: VDBFrameVec4 = MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES;
  const sorted = lightRecords(lights);
  const sceneSlots = Math.min(sorted.length, 6);
  const projectionInverse = vdbMat4Invert(projection);
  const columns = vdbFrameAtlasLayout(GW, GH, GD).columns;
  const stats = newStats(`2 f16 ulp (rgba16float scatter vs his density + lighting twins; ${kind} source, ${groups} group(s), ${layout.count} cascade(s))`);
  for (let z = 0; z < GD; z++)
    for (let y = 0; y < GH; y++)
      for (let x = 0; x < GW; x++) {
        const tile: [number, number] = [z % columns, Math.floor(z / columns)];
        const fragCoord: [number, number] = [tile[0] * GW + x + 0.5, tile[1] * GH + y + 0.5];
        const sums: [VDBFrameVec4, VDBFrameVec4, VDBFrameVec4, VDBFrameVec4] = [
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
        ];
        for (const r of records.slice(0, 2)) {
          if (x < r.rect[0] || y < r.rect[1] || x >= r.rect[2] || y >= r.rect[3] || z < r.first || z >= r.first + r.count) continue;
          const d = vdbFrameDensityFroxel(fragCoord, {
            froxelGrid: [GW, GH, GD],
            columns,
            range,
            projectionInverse,
            cameraWorld: eyeWorld,
            viewToLocal: r.viewToLocal,
            maxTexels: Math.max(...r.volume.texels),
            mipLevels: r.mipmaps ? r.levels : 0,
            worldScale: r.worldScale,
            subSteps: settings.subSteps,
            jitter: -1,
            fadeRadius: settings.fadeRadius,
            opacity: r.opacity,
            baseColor: r.baseColor,
            scatterColor: r.scatterColor,
            extinctionAt: (local, lod) => extinctionAt(r, local, readLod(r, lod), MUTATE),
            stochastic: DENSITY_STOCHASTIC ? { volume: r.index!, seed: FIRST_FRAME, at: (local, lod, xi) => extinctionAt(r, local, readLod(r, lod), MUTATE, xi) } : null,
            albedoAt: (local, lod) => albedoAt(r, local, readLod(r, lod)),
            emissionAt: (local, lod) => emissionAt(r, local, readLod(r, lod), r.emissionColor ?? null),
            shadows: null,
            shadowsAt,
            sceneLightCount: MUTATE === "slots" ? 0 : sceneSlots,
            lightPositions: sorted.map((l) => l.position),
            phase,
            phaseSpectrum,
            octaves,
            occluderAt: densityOccluder,
            ambientOcclusion: AO_PAIRS > 0,
            ambientWeight: frameAmbientWeight,
            msExit: MS_EXIT_TWIN,
            environmentAt: environment
              ? (world, local, skyTotals) => {
                  const outward = MUTATE !== "env-outward" && local && Math.hypot(...local) > 1e-4 ? normalizeV(mat3Of(eyeWorld, mat3Of(r.localToView, local))) : ([0, 1, 0] as VDBFrameVec3);
                  const last = layout.count - 1;
                  const gridAt = () => {
                    if (last < 0) return null;
                    const uvw = vdbFrameGridUvw(layout, last, world);
                    return vdbFrameInsideGrid(R, uvw) ? (vdbFrameStackSample(envGridTex, [0, 0, 0], R, uvw).slice(0, 3) as VDBFrameVec3) : null;
                  };
                  return vdbFrameEnvironmentDensityTerm(env, envFlags, outward, [0, 1, 0], skyTotals, gridAt, octaves);
                }
              : null,
          });
          if (!d) continue;
          for (let k = 0; k < 4; k++) for (let ch = 0; ch < 4; ch++) sums[k]![ch]! += d[k]![ch]!;
        }
        const f = vdbFrameFroxel([GW, GH, GD], columns, range, projectionInverse, fragCoord);
        const cpu = vdbFrameLightingFroxel(sums, f.viewNear, f.viewFar, eyeWorld, {
          ambient: FRAME_AMBIENT,
          ...FRAME_HEMI,
          lights: sorted.map((l) => ({ position: l.position, color: [l.color[0], l.color[1], l.color[2]] as VDBFrameVec3, spot: l.spot, penumbra: l.color[3], falloff: l.falloff })),
          shadowLightCount: sceneSlots,
          phase,
          phaseSpectrum,
          octaves,
          directAt: shadowsAt ? (world) => {
            const s = shadowsAt(world);
            return [s[2]![0]!, s[2]![1]!, s[2]![2]!, s[2]![3]!, s[3]![0]!, s[3]![1]!];
          } : () => [1, 1, 1, 1, 1, 1],
          environmentColors: envFlags.useShadows && envSlotUsed && MUTATE !== "env-slot" ? [env.colors[0]!] : [],
          environmentShadowSlot: sceneSlots,
          occluderAt: lightingOccluder,
          ambientOcclusion: AO_PAIRS > 0 && MUTATE !== "ao",
          ...(MUTATE === "sky" ? {} : { ...(FRAME_PROBE ? { probe: FRAME_PROBE } : {}), sky: [0, 1, 0] as VDBFrameVec3 }),
        });
        const i = ((z * GH + y) * GW + x) * 4;
        compare(stats, [x, y, z], [scatter[i]!, scatter[i + 1]!, scatter[i + 2]!, scatter[i + 3]!], cpu, 2, 2 ** -20);
      }
  result.stats = stats;
  result.environment = { runs: [{ ...vdbFrameRendererEnvironment(renderer).runs }], count: env.count, mode: env.mode, valid: env.valid ? 1 : 0, directions: env.directions, colors: env.colors };
  if (occ) result.occluders = { maps: occ.inputs.length, transmittance: counts.transmittance.n, density: counts.density.n, lighting: counts.lighting.n, gather: 0 };
  renderer.dispose();
  scene.dispose();
  envSource?.texture.destroy();
  occ?.dispose();
}

/**
 * K6.4 `?probe=frame&spectral=1`: spectral 'frame' lighting on the probe scene (A: Ångström 1.8, B: scale (1.3, 1, 0.6)
 * and 0.3, C a caster that is not drawn: scale (0.8, 1, 1.4) and 1): the extinction and absorption stacks vs
 * `vdbFrameSpectralGridDensityVoxel`, every slot group's transmittance targets vs `vdbFrameSpectralTransmittanceVoxel3d`
 * on the read-back stacks, the environment grid vs `vdbFrameSpectralEnvironmentGridVoxel3d`, and the fused gather's two
 * scatter textures vs `vdbFrameSpectralDensitySums` + `vdbFrameSpectralLightingFroxel` on the read-back transmittance.
 */
async function probeFrameSpectral(device: GPUDevice): Promise<void> {
  const groups = Number(params.get("groups") ?? 1);
  const cascades = Number(params.get("cascades") ?? 1);
  const ms = !!MS_MODE && MS_MODE !== "octaves";
  const kind = params.get("source") === "sparse" ? "sparse" : "dense";
  const [GW, GH, GD] = [24, 16, 12];
  const R = 16;
  // K7.4a-3 `?albedo=`: a uniform grey albedo on every volume (no albedo texture; dense only, as the grey frame probe), so
  // that diffusion-type terms (spectral 'multi-scale') carry scattered light in most voxels (V228)
  if (ALBEDO !== null && kind !== "dense") throw new Error("?albedo= needs the dense probe scene");
  const scene = await probeScene(device, { kind, groups, mips: true, extra: true, albedo: ALBEDO === null });
  const albedoParams: Partial<VDBFrameVolumeParams> = ALBEDO === null ? {} : { baseColor: [ALBEDO, ALBEDO, ALBEDO] };
  const g = 0.6;
  const backG = -0.3;
  const backWeight = 0.2;
  const exponent = Number(params.get("exponent") ?? 0.5);
  const settings = {
    lighting: "frame" as const,
    width: GW,
    height: GH,
    depth: GD,
    subSteps: 16,
    temporal: false,
    jitter: false,
    ...MS_SETTINGS,
    phase: PHASE_NAME,
    phaseG: g,
    phaseBackG: backG,
    phaseBackWeight: backWeight,
    phaseGExponent: exponent,
    fadeRadius: 9,
    srgbBlending: false,
    shadowResolution: R,
    shadowCascades: cascades,
    shadowDistance: 2.5,
    environmentLighting: (ENV_MODE ?? "directional") as "directional" | "spherical-harmonics" | "outward",
    environmentSamples: 8,
    environmentShOrder: 2,
    spectral: true,
    // K6.Q1a: the shadowed ambient (?ao=)
    ...AO_SETTINGS,
    ...DENSITY_SETTINGS,
  };
  const renderer = vdbCreateFrameRenderer(device, { settings });
  const envSource = ENV_MODE ? synthEnvironment(device, "equirect", "rgba16float") : null;
  const environment = envSource ? { id: 1, revision: 0, texture: envSource.texture, projection: "equirect" as const, rotation: Float32Array.from(probeEnvRotation()), intensity: 0.6 } : null;
  const pA: Partial<VDBFrameVolumeParams> = { matrixWorld: squash(compose([0, 0, 0], 0.4, [2, 1.6, 2.2])), extinction: 4, absorbance: 0.7, mipmaps: true, hdda: true, ...SPECTRAL_A, ...albedoParams };
  const pB: Partial<VDBFrameVolumeParams> = {
    ...SPECTRAL_B,
    matrixWorld: squash(compose([0.7, 0.25, -0.3], -0.3, [1.8, 1.5, 1.7])),
    extinction: 3,
    baseColor: [0.9, 0.8, 0.7],
    mipmaps: true,
    emissiveIntensity: 0.5,
    temperatureRange: [500, 3000],
    scatterColor: [0.01, 0.02, 0.03],
    densityCutoff: 0.05,
    wrap3D: "mirror",
    offset3D: [0.1, 0, -0.05],
    ...frameEmissionColorParams(),
    ...albedoParams,
  };
  const pC: Partial<VDBFrameVolumeParams> = {
    matrixWorld: squash(compose(cascades > 1 ? [1.6, 1.2, 2.4] : [0.6, 1.6, 0.4], 0.2, cascades > 1 ? [4, 2.4, 5] : [1.4, 0.5, 1.2])),
    extinction: 5,
    mipmaps: true,
    extinctionScale: [0.8, 1, 1.4],
    angstromExponent: 1,
    baseColor: [0.6, 0.9, 0.95],
    ...albedoParams,
  };
  setBeamExtinction([pA, pB, pC]);
  const a = renderer.addVolume(scene.slots[0]!, pA);
  const b = renderer.addVolume(scene.slots[1]!, pB);
  const c = renderer.addVolume(scene.slots[2]!, pC);
  c.visible = false;
  // K6.Nb2 `?mlpExtra=g|phase`: the spectral evaluator's extra inputs (the same network with extra columns)
  if (MLP_EXTRA && renderer.mlp) renderer.mlp = withExtra(renderer.mlp, MLP_EXTRA);
  if (frameEmissionColorKind === "hook") await renderer.prepare(); // a hook draws white until it validated
  const eyeWorld = lookAt([3.2, 1.6, 4.4], [0.2, 0, 0]);
  const view = vdbMat4Invert(eyeWorld);
  const projection = perspective(0.75, GW / GH, 0.1, 100);
  const lights = FRAME_LIGHTS;
  const occ = await probeOccluders(device);
  const occluders = occ?.inputs ?? [];
  const frame = (frameId: number) => ({ frameId, camera: { view, projection, near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [GW, GH] as [number, number], canvas: [GW, GH] as [number, number] }, lights, environment, occluders });
  let enc = device.createCommandEncoder();
  const u = renderer.update(enc, frame(FIRST_FRAME));
  device.queue.submit([enc.finish()]);
  if (!u.recorded) throw new Error("update recorded nothing");
  const grid = vdbFrameRendererGrid(renderer)!;
  const tex = vdbFrameRendererTextures(renderer)!;
  const gt = grid.textures;
  frameDipoleCheck(gt.dipole);
  if (!gt.absorption || !tex.spectral) throw new Error("spectral: no absorption stack or scatterAlpha");
  const shadowStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.shadow, gt.shadowLayout.size, 8)), size: gt.shadowLayout.size, channels: 4 };
  const absorptionStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.absorption, gt.shadowLayout.size, 8)), size: gt.shadowLayout.size, channels: 4 };
  const transStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.transmittance!, gt.transmittanceLayout.size, 8)), size: gt.transmittanceLayout.size, channels: 4 };
  const scatter = halves(await readTexture(device, tex.scatter, [GW, GH, GD], 8));
  const scatterAlpha = halves(await readTexture(device, tex.spectral.scatterAlpha, [GW, GH, GD], 8));
  const env = parseEnvironment(await readBuffer(device, vdbFrameRendererEnvironment(renderer).buffer, VDB_FRAME_ENVIRONMENT.size));
  const envGridTex: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.environment!, [R, R, R], 8)), size: [R, R, R], channels: 4 };
  // K7.4a spectral 'mlp': the extinction rgb and absorption rgb feature mips (rgba16float chains)
  const sc = vdbFrameRendererScattering(renderer);
  const mlpOn = MS_MODE === "mlp" || MS_MODE === "neural";
  const readChain = async (t: GPUTexture): Promise<VDBFrameTexture3d[]> => {
    const out: VDBFrameTexture3d[] = [];
    for (let k = 0; k < t.mipLevelCount; k++) {
      const size: [number, number, number] = [Math.max(1, t.width >> k), Math.max(1, t.height >> k), Math.max(1, t.depthOrArrayLayers >> k)];
      out.push({ data: halves(await readTexture(device, t, size, 8, k)), size, channels: 4 });
    }
    return out;
  };
  const mlpMips = mlpOn && sc.mips ? await readChain(sc.mips) : [];
  const mlpAbsorptionMips = mlpOn && sc.absorptionMips ? await readChain(sc.absorptionMips) : [];
  if (mlpOn && (mlpMips.length === 0 || mlpAbsorptionMips.length === 0)) throw new Error("spectral mlp: the renderer has no extinction or absorption feature mips");
  // K7.4a-3 spectral 'multi-scale': K7.3's chains of the extinction rgb and absorption rgb stacks (rgba16float)
  const msOn = MS_MODE === "multi-scale";
  const readMsChain = async (m: NonNullable<typeof sc.multiScale>): Promise<VDBFrameTexture3d[]> => {
    if (m.format !== "rgba16float") throw new Error(`spectral multi-scale: the chain is ${m.format}, not rgba16float`);
    const out: VDBFrameTexture3d[] = [];
    for (const [k, l] of m.layout.mips.entries()) out.push({ data: halves(await readTexture(device, m.texture, l.dimensions, 8, k)), size: l.dimensions, channels: 4 });
    return out;
  };
  const msMips = msOn && sc.multiScale ? await readMsChain(sc.multiScale) : [];
  const msAbsorptionMips = msOn && sc.multiScaleAbsorption ? await readMsChain(sc.multiScaleAbsorption) : [];
  if (msOn && (msMips.length === 0 || msAbsorptionMips.length === 0)) throw new Error("spectral multi-scale: the renderer has no extinction or absorption chain (still 1D diffusion?)");
  enc = device.createCommandEncoder();
  renderer.update(enc, frame(1));
  device.queue.submit([enc.finish()]);
  result.frame = { cascades: grid.count, redraw: JSON.parse(JSON.stringify(renderer.redrawStats)) };

  const layout: VDBFrameGridLayout = {
    count: grid.count,
    resolution: R,
    columns: vdbFrameAtlasLayout(R, R, R * cascades).columns,
    atlasSize: [1, 1],
    gridMin: grid.gridMin as VDBFrameVec3[],
    gridSize: grid.gridSize as VDBFrameVec3[],
    gridVoxel: grid.gridVoxel as VDBFrameVec3[],
  };
  const clip = vdbFrameClipCamera(view, projection, { coordinateSystem: "webgpu" });
  const handles = [a, b, c];
  const clips = handles.map((h) => vdbFrameClipVolume(clip, h.params.matrixWorld));
  const visibleClips = clips.slice(0, 2).map((x) => x!);
  const near = Math.max(Math.min(...visibleClips.map((v) => v.viewNear)), 0.1);
  const far = Math.min(Math.max(...visibleClips.map((v) => v.viewFar)), 100);
  const range: [number, number] = [near, Math.max(far, near * 1.0001)];
  const spectrumOf = (h: VDBFrameVolume): VDBFrameVec3 => (MUTATE === "spectrum" ? [1, 1, 1] : vdbFrameExtinctionSpectrum([...h.params.extinctionScale], h.params.angstromExponent));
  const records = handles.map((h, i) => {
    const cl = clips[i] ?? { localToView: vdbMat4Multiply(view, h.params.matrixWorld), viewToLocal: vdbMat4Invert(vdbMat4Multiply(view, h.params.matrixWorld)), worldToLocal: vdbMat4Invert(h.params.matrixWorld), viewNear: 0, viewFar: 0 };
    const rect = i < 2 ? vdbFrameFroxelRect(cl.localToView, projection, GW, GH)! : ([0, 0, 0, 0] as [number, number, number, number]);
    return { ...twinRecord(h, scene.samplers[i]!, cl, rect, i < 2 ? vdbFrameVolumeSlices(cl.viewNear, cl.viewFar, range, GD) : { first: 0, count: 0 }, 0.8), index: i, extinctionSpectrum: spectrumOf(h), emissionColor: i === 1 ? frameEmissionColorTwin() : null };
  });
  const readLod = (r: TwinVolume, lod: number) => (r.mipmaps ? lod : 0);
  const at = (t: VDBFrameTexture3d, p: readonly number[]) => {
    const i = (p[0]! + (p[1]! + p[2]! * t.size[1]) * t.size[0]) * 4;
    return [t.data[i]!, t.data[i + 1]!, t.data[i + 2]!, t.data[i + 3]!];
  };

  // (a) the spectral shadow grid: extinction rgb and absorption rgb stacks
  const gstats = newStats("2 f16 ulp (rgba16float spectral extinction and absorption stacks vs vdbFrameSpectralGridDensityVoxel)");
  const casters = records.map((r) => ({
    worldToLocal: r.worldToLocal,
    maxTexels: Math.max(...r.volume.texels),
    worldScale: r.worldScale,
    mipmaps: r.mipmaps,
    absorbance: r.absorbance,
    extinctionSpectrum: r.extinctionSpectrum,
    extinctionAt: (local: VDBFrameVec3, lod: number) => extinctionAt(r, local, lod),
    // ?mutate=spectral-absorption: the grey (luminance) albedo in every channel
    albedoAt: (local: VDBFrameVec3, lod: number): VDBFrameVec3 => {
      const al = albedoAt(r, local, lod);
      if (MUTATE !== "spectral-absorption") return al;
      const lum = 0.2126 * al[0] + 0.7152 * al[1] + 0.0722 * al[2];
      return [lum, lum, lum];
    },
  }));
  for (let cc = 0; cc < layout.count; cc++) {
    const voxel = layout.gridVoxel[cc]!;
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const world = vdbFrameGridVoxelWorld(layout, cc, [x, y, z]);
          const e = vdbFrameSpectralGridDensityVoxel(world, Math.max(...voxel), casters);
          const o = gt.shadowLayout.origins[cc]!;
          const p = [o[0] + x, o[1] + y, o[2] + z];
          compare(gstats, [cc, x, y, z], [...at(shadowStack, p).slice(0, 3), ...at(absorptionStack, p).slice(0, 3)], [...e.extinction, ...e.absorption], 2, 2 ** -20);
        }
  }
  result.gridStats = gstats;

  // (b) every slot group's transmittance targets from the read-back stacks
  const phaseFields = { phase: PHASE_NAME, phaseG: g, phaseBackG: backG, phaseBackWeight: backWeight, phaseGExponent: exponent };
  const msValue = ms ? vdbFrameMultipleScatteringValue(MS_MODE, phaseFields) : 0;

  // (a') K7.4a spectral 'mlp': both feature mip chains from the read-back level before, then the per-channel network
  let spectralSlotTotal: ((direct: VDBFrameVec3, world: VDBFrameVec3, direction: VDBFrameVec3, opticalDepth: VDBFrameVec3, maxDistance: number) => VDBFrameVec3) | null = null;
  if (mlpOn) {
    const lastCascade = layout.count - 1;
    const lastOrigin = gt.shadowLayout.origins[lastCascade]!;
    const mstats = newStats("2 f16 ulp (rgba16float spectral 'mlp' extinction and absorption rgb feature mips vs vdbFrameMlpMipTexelRgb on the read-back level before)");
    // K7.4d-a: the cubic chain's mip 0 is level 0 (the anisotropic box of the cascade), in both chains
    const cubic = twinCubic(layout.gridVoxel[lastCascade]!, sc.reduce, result.warnings);
    result.mlpCubic = { reduce: cubic.reduce, renderer: [...sc.reduce], sizes: mlpMips.map((m) => [...m.size]) };
    for (const [chain, stack, name] of [[mlpMips, shadowStack, 0], [mlpAbsorptionMips, absorptionStack, 1]] as const) {
      chain.forEach((m, k) => {
        const source = k === 0 ? stack : chain[k - 1]!;
        const origin = k === 0 ? lastOrigin : [0, 0, 0];
        const size = k === 0 ? [R, R, R] : source.size;
        for (let z = 0; z < m.size[2]; z++)
          for (let y = 0; y < m.size[1]; y++)
            for (let x = 0; x < m.size[0]; x++) {
              // ?mutate=mlp-mip: the box one texel off along x
              const from = MUTATE === "mlp-mip" ? [origin[0]! + 1, origin[1]!, origin[2]!] : origin;
              const cpu = k === 0 && cubic.base ? vdbFrameMlpCubicTexel(source, from, R, cubic.reduce, [x, y, z], 3) : vdbFrameMlpMipTexelRgb(source, from, size, [x, y, z]);
              compare(mstats, [name, k, x, y, z], at(m, [x, y, z]).slice(0, 3), cpu, 2, 2 ** -20);
            }
      });
    }
    result.mipStats = mstats;
    const mlp = sc.mlp!;
    // the output bias (the last weight): every voxel and channel reads it
    const weights = MUTATE === "mlp-weights" ? Float32Array.from(mlp.weights, (w, i) => (i === mlp.weights.length - 1 ? w + 0.5 : w)) : mlp.weights;
    const net: VDBFrameMlp = { ...mlp, weights };
    const boxes = handles.filter((hd) => hd.castsShadow !== false).map((hd) => vdbUnitBoxBounds(hd.params.matrixWorld));
    const extent = [0, 1, 2].map((k) => Math.max(...boxes.map((bx) => bx.max[k]!)) - Math.min(...boxes.map((bx) => bx.min[k]!)));
    const reachMode = MS_SETTINGS.mlpReach === "world" ? "world" : "grid";
    const reach = vdbFrameMlpReach(MUTATE === "mlp-reach" ? (reachMode === "world" ? "grid" : "world") : reachMode, extent, layout.gridVoxel[lastCascade]!);
    result.mlpReach = { twin: reach, renderer: sc.reach };
    if (MUTATE !== "mlp-reach" && (sc.reach?.unit !== reach.unit || sc.reach?.shift !== reach.shift)) result.warnings.push(`mlp reach: the renderer wrote ${JSON.stringify(sc.reach)}, the twin computes ${JSON.stringify(reach)}`);
    // ?mutate=mlp-channel: every channel gets the green channel's features and depth (a grey network on a spectral medium)
    const green = (v: VDBFrameVec3): VDBFrameVec3 => (MUTATE === "mlp-channel" ? [v[1], v[1], v[1]] : v);
    const extinction = (level: number, world: VDBFrameVec3) => green(vdbFrameMlpSampleLevelRgb(layout, shadowStack, lastOrigin, mlpMips, level, world, cubic.base));
    const absorption = (level: number, world: VDBFrameVec3) => green(vdbFrameMlpSampleLevelRgb(layout, absorptionStack, lastOrigin, mlpAbsorptionMips, level, world, cubic.base));
    const gInput = vdbFrameMlpExtraValues(net, vdbFramePhaseVector(phaseFields) as VDBFrameVec4, vdbFramePhaseSpectrum(phaseFields) as VDBFrameVec3).map((v, i) => Math.fround(v) + (MUTATE === "mlp-phase" && i === 1 ? 0.3 : 0));
    spectralSlotTotal = (direct, world, direction, opticalDepth) => {
      const light = vdbFrameSpectralMlpLight(net, extinction, absorption, reach.unit, world, direction, green(MUTATE === "mlp-depth" ? [0, 0, 0] : opticalDepth), reach.shift, gInput);
      return [direct[0] + light[0], direct[1] + light[1], direct[2] + light[2]];
    };
  }
  // (a'') K7.4a-3 spectral 'multi-scale': both chains from the read-back stacks (K7.3's twin), then the lookup per channel
  // on the read-back chains
  if (msOn) {
    const lastCascade = layout.count - 1;
    const lastOrigin = gt.shadowLayout.origins[lastCascade]!;
    const origin: VDBFrameVec3 = [lastOrigin[0]!, lastOrigin[1]!, lastOrigin[2]!];
    const levels = MS_SETTINGS.multiScaleLevels;
    const edge = MUTATE === "ms-edge" ? (MS_SETTINGS.multiScaleEdge === "clamp" ? "zero" : "clamp") : MS_SETTINGS.multiScaleEdge;
    const levelOffset = vdbFrameMultiScaleLevelOffset(MS_SETTINGS.multiScaleSigma);
    const chainLevels = Math.min(8, levels + levelOffset);
    const mstats = newStats("1 f16 ulp (K7.3 rgba16float multi-scale chains of the extinction rgb and absorption rgb stacks vs vdbFrameMultiScaleMips on the read-back stacks)");
    const box = { boxMin: layout.gridMin[lastCascade]!, boxSize: layout.gridSize[lastCascade]! };
    const textures = [shadowStack, absorptionStack].map((stack, name) => {
      const base = { data: stack.data, dimensions: [...stack.size] as VDBFrameVec3, channels: 4 };
      const gpu = name === 0 ? msMips : msAbsorptionMips;
      const cpu = vdbFrameMultiScaleMips(base, { levels: chainLevels, edge, origin, size: [R, R, R], channels: [0, 1, 2] });
      gpu.forEach((m, k) => {
        const c = cpu.levels[k]!;
        for (let i = 0; i < m.size[0] * m.size[1] * m.size[2]; i++) compare(mstats, [name, k, i], [m.data[i * 4]!, m.data[i * 4 + 1]!, m.data[i * 4 + 2]!], [c[i * 3]!, c[i * 3 + 1]!, c[i * 3 + 2]!], 1, 2 ** -20);
      });
      return { base, baseOrigin: origin, baseSize: [R, R, R] as VDBFrameVec3, mips: gpu.map((m) => ({ data: m.data, dimensions: [...m.size] as VDBFrameVec3, channels: 4 })) };
    });
    result.mipStats = mstats;
    const msGrid = {
      unit: Math.max(...layout.gridVoxel[lastCascade]!),
      levels: MUTATE === "ms-levels" ? 2 : levels,
      multipleScattering: msValue,
      levelOffset: MUTATE === "ms-sigma" ? 1 - levelOffset : levelOffset,
      mipLevels: chainLevels - 1,
      // K7.4b-a2: the lookup's beam term (`?beam=1`; `?mutate=ms-beam`: the twin without it)
      beam: twinBeam("ms-beam"),
    };
    // ?mutate=ms-channel: every channel gets the green channel's levels (a grey lookup on a spectral medium)
    const green = (v: VDBFrameVec3): VDBFrameVec3 => (MUTATE === "ms-channel" ? [v[1], v[1], v[1]] : v);
    const sampleLevel = (k: number, p: VDBFrameVec3) => ({ extinction: green(vdbFrameMultiScaleSampleRgb(textures[0]!, box, k, p)), absorption: green(vdbFrameMultiScaleSampleRgb(textures[1]!, box, k, p)) });
    spectralSlotTotal = (direct, world, direction, _depth, maxDistance) => {
      const light = vdbFrameSpectralMultiScaleLight(sampleLevel, msGrid, world, direction, maxDistance);
      return [Math.min(direct[0] + light[0], 1), Math.min(direct[1] + light[1], 1), Math.min(direct[2] + light[2], 1)];
    };
  }
  const slotLights = lightRecords(lights).slice(0, 6).map((l) => l.position);
  const sceneSlots = slotLights.length;
  const envFlags = {
    useShadows: grid.count > 0,
    slot: !!environment && settings.environmentLighting === "directional" && sceneSlots < 6 && !ms && env.valid,
    grid: !!environment && settings.environmentLighting !== "outward" && grid.count > 0,
    diffusion: ms,
  };
  const envSlotUsed = envFlags.slot && env.count > 0;
  if (envSlotUsed) slotLights.push([...env.directions[0]!, 1]);
  const slotGroups = vdbFrameSpectralGroups(sceneSlots + (envFlags.slot ? 1 : 0));
  result.spectral = { groups: slotGroups, gpuGroups: gt.groups };
  const counts = { transmittance: { n: 0 }, density: { n: 0 }, lighting: { n: 0 } };
  const transmittanceOccluder = occ && MUTATE !== "occluder" && MUTATE !== "occluder-scattered" ? occluderTwin(occ, counts.transmittance) : null;
  const lightingOccluder = occ && MUTATE !== "occluder" ? occluderTwin(occ, counts.lighting) : null;
  const gridAt = (cc: number, uvw: VDBFrameVec3) => {
    const o = gt.shadowLayout.origins[cc]!;
    return { extinction: vdbFrameStackSample(shadowStack, o, R, uvw).slice(0, 3) as VDBFrameVec3, absorption: vdbFrameStackSample(absorptionStack, o, R, uvw).slice(0, 3) as VDBFrameVec3 };
  };
  const targetOrigin = (cc: number, group: number, k: number) => gt.transmittanceLayout.origins[3 * (group * layout.count + cc) + k]!;
  // K6.Q1d: the dipole targets after every kept group's (channel k of cascade cc)
  const dipoleOrigin = (cc: number, k: number) => gt.transmittanceLayout.origins[3 * gt.groups * gt.cascades + 3 * cc + k]!;
  const tstats = newStats(`2 f16 ulp (rgba16float spectral transmittance, ${slotGroups} slot group(s), vs vdbFrameSpectralTransmittanceVoxel3d on the read-back stacks)`);
  for (let group = 0; group < slotGroups; group++)
    for (let cc = 0; cc < layout.count; cc++)
      for (let z = 0; z < R; z++)
        for (let y = 0; y < R; y++)
          for (let x = 0; x < R; x++) {
            // ?mutate=spectral-pack: the twin of the next group in this group's targets
            const twinGroup = MUTATE === "spectral-pack" ? (group + 1) % Math.max(slotGroups, 2) : group;
            const t = vdbFrameSpectralTransmittanceVoxel3d(gridAt, layout, cc, [x, y, z], slotLights, [0, 1, 0], MUTATE === "diffusion" ? 0 : msValue, -1, twinGroup, {
              octaves: MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES,
              twoSided: MS_MODE === "two-sided" && MUTATE !== "two-sided",
              diffusionBeam: twinBeam("beam"),
              visibility: transmittanceOccluder,
              sceneSlots,
              // K6.Q1a: group 0's sky entry holds the visibilities (?mutate=ao-pairs: one pair fewer)
              ambientDirections: MUTATE === "ao-pairs" ? AO_DIRECTIONS.slice(0, -1) : AO_DIRECTIONS,
              // K6.Q1d: group 0's dipole targets (?mutate=ao-phase: the twin drops b)
              ambientDipole: FRAME_DIPOLE ? (MUTATE === "ao-phase" ? [0, 0, 0, 0, 0, 0, 0, 0, 0] : ambientDipoleMatrix(AO_DIRECTIONS)) : null,
              // K7.4a: spectral 'mlp', the network per channel
              slotTotal: spectralSlotTotal,
              // K7.15: the sky marches only when something reads them
              skyMarch: SKY_MARCH,
            });
            // ?mutate=ao-grey: group 0's visibilities grey (the green channel in every channel)
            if (MUTATE === "ao-grey" && twinGroup === 0 && AO_PAIRS > 0) {
              const up = t[0][1];
              const down = t[1][0];
              t[0] = [up, up, up, down];
              t[1] = [down, down, t[1][2], t[1][3]];
            }
            for (let k = 0; k < 3; k++) {
              const o = targetOrigin(cc, group, k);
              compare(tstats, [group, cc, k, x, y, z], at(transStack, [o[0] + x, o[1] + y, o[2] + z]), t[k]!, 2, 2 ** -20);
            }
            if (FRAME_DIPOLE && group === 0) {
              for (let k = 0; k < 3; k++) {
                const o = dipoleOrigin(cc, k);
                compare(tstats, [group, cc, 3 + k, x, y, z], at(transStack, [o[0] + x, o[1] + y, o[2] + z]), t.dipole![k]!, 2, 2 ** -20);
              }
            }
          }
  result.transmittanceStats = tstats;
  // K7.15: group 0's sky entry (t0 xyzw, t1 xy: up rgb, down rgb) of the voxels the pass marched
  const nearSpectral = (cc: number, cell: VDBFrameVec3) => {
    const world = vdbFrameGridVoxelWorld(layout, cc, cell);
    const voxel = layout.gridVoxel[cc]!;
    let near = 0;
    for (let i = 0; i < 8; i++) {
      const p: VDBFrameVec3 = [world[0] + ((i & 1) - 0.5) * voxel[0], world[1] + (((i >> 1) & 1) - 0.5) * voxel[1], world[2] + (((i >> 2) & 1) - 0.5) * voxel[2]];
      const c = vdbFrameFindCascade(layout, p, 0);
      if (c >= 0) near += gridAt(c, vdbFrameGridUvw(layout, c, p)).extinction.reduce((a, b) => a + b, 0);
    }
    return near > 0;
  };
  result.skyEntries = skyEntryCheck(layout.count, R, nearSpectral, (cc, [x, y, z]) => {
    const o0 = targetOrigin(cc, 0, 0);
    const o1 = targetOrigin(cc, 0, 1);
    return [...at(transStack, [o0[0] + x, o0[1] + y, o0[2] + z]), ...at(transStack, [o1[0] + x, o1[1] + y, o1[2] + z]).slice(0, 2)];
  });

  // (b') the environment grid from the read-back stacks and buffer
  if (envFlags.grid && env.valid) {
    const first = envFlags.slot ? 1 : 0;
    const gridLights = env.directions.map((direction, i) => ({ direction, color: env.colors[i]! })).slice(MUTATE === "env-grid" ? first + 1 : first);
    const es = newStats("2 f16 ulp (rgba16float spectral environment grid vs vdbFrameSpectralEnvironmentGridVoxel3d on the read-back stacks)");
    for (let z = 0; z < R; z++)
      for (let y = 0; y < R; y++)
        for (let x = 0; x < R; x++) {
          const cpu = vdbFrameSpectralEnvironmentGridVoxel3d(gridAt, layout, [x, y, z], gridLights, msValue, MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES);
          compare(es, [x, y, z], at(envGridTex, [x, y, z]), cpu, 2, 2 ** -20);
        }
    result.environmentGridStats = es;
  }

  // (c) the fused spectral gather from the read-back transmittance
  const groupsAt = (world: VDBFrameVec3) => vdbFrameSpectralStackGroups((cc, group, k, uvw) => vdbFrameStackSample(transStack, targetOrigin(cc, group, k), R, uvw), layout, world, slotGroups);
  const phase = vdbFramePhaseVector(phaseFields) as VDBFrameVec4;
  if (MUTATE === "mie") phase[3] = 0;
  const phaseSpectrum = vdbFramePhaseSpectrum(phaseFields) as VDBFrameVec3;
  // K6.Q1d: each channel's phase weight from the read-back dipole targets (not on diffusion totals; ?mutate=ao-phase drops it)
  const frameAmbientWeight =
    FRAME_DIPOLE && !ms && layout.count > 0 && MUTATE !== "ao-phase"
      ? (world: VDBFrameVec3, ray: VDBFrameVec3, up: VDBFrameVec3, down: VDBFrameVec3): VDBFrameVec3 => {
          const b = [0, 1, 2].map((k) => vdbFrameStackTarget((cc, uvw) => vdbFrameStackSample(transStack, dipoleOrigin(cc, k), R, uvw), layout, world, [0, 0, 0, 0]));
          const dot = b.map((v) => v[0]! * ray[0] + v[1]! * ray[1] + v[2]! * ray[2]) as VDBFrameVec3;
          return vdbFrameAmbientPhaseWeight(up, down, dot, phaseLobes(phase, phaseSpectrum));
        }
      : null;
  const octaves: VDBFrameVec4 = MUTATE === "octaves" ? [0, 0, 0, 0] : MS_OCTAVES;
  const sorted = lightRecords(lights);
  const projectionInverse = vdbMat4Invert(projection);
  const columns = vdbFrameAtlasLayout(GW, GH, GD).columns;
  const stats = newStats(`2 f16 ulp (rgba16float scatter + scatterAlpha vs his spectral density + lighting twins; ${kind} source, ${groups} group(s), ${layout.count} cascade(s))`);
  for (let z = 0; z < GD; z++)
    for (let y = 0; y < GH; y++)
      for (let x = 0; x < GW; x++) {
        const tile: [number, number] = [z % columns, Math.floor(z / columns)];
        const fragCoord: [number, number] = [tile[0] * GW + x + 0.5, tile[1] * GH + y + 0.5];
        const sums: [VDBFrameVec4, VDBFrameVec4, VDBFrameVec4] = [
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
        ];
        for (const r of records.slice(0, 2)) {
          if (x < r.rect[0] || y < r.rect[1] || x >= r.rect[2] || y >= r.rect[3] || z < r.first || z >= r.first + r.count) continue;
          const d = vdbFrameSpectralDensitySums(fragCoord, {
            froxelGrid: [GW, GH, GD],
            columns,
            range,
            projectionInverse,
            cameraWorld: eyeWorld,
            viewToLocal: r.viewToLocal,
            maxTexels: Math.max(...r.volume.texels),
            mipLevels: r.mipmaps ? r.levels : 0,
            worldScale: r.worldScale,
            subSteps: settings.subSteps,
            jitter: -1,
            fadeRadius: settings.fadeRadius,
            opacity: r.opacity,
            baseColor: r.baseColor,
            scatterColor: r.scatterColor,
            extinctionSpectrum: r.extinctionSpectrum,
            extinctionAt: (local, lod) => extinctionAt(r, local, readLod(r, lod), MUTATE),
            stochastic: DENSITY_STOCHASTIC ? { volume: r.index!, seed: FIRST_FRAME, at: (local, lod, xi) => extinctionAt(r, local, readLod(r, lod), MUTATE, xi) } : null,
            albedoAt: (local, lod) => albedoAt(r, local, readLod(r, lod)),
            emissionAt: (local, lod) => emissionAt(r, local, readLod(r, lod), r.emissionColor ?? null),
            environmentAt: environment
              ? (world, local, albedo, ray) => {
                  const outward = MUTATE !== "env-outward" && Math.hypot(...local) > 1e-4 ? normalizeV(mat3Of(eyeWorld, mat3Of(r.localToView, local))) : ([0, 1, 0] as VDBFrameVec3);
                  const last = layout.count - 1;
                  const envGridAt = () => {
                    if (last < 0) return null;
                    const uvw = vdbFrameGridUvw(layout, last, world);
                    return vdbFrameInsideGrid(R, uvw) ? (vdbFrameStackSample(envGridTex, [0, 0, 0], R, uvw).slice(0, 3) as VDBFrameVec3) : null;
                  };
                  const g0 = groupsAt(world)[0]!;
                  const entry = vdbFrameUnpackSpectralGroup(g0[0]!, g0[1]!, g0[2]!).a;
                  // K6.Q1d: the 'outward' visibilities × the phase weight
                  const w = AO_PAIRS > 0 && frameAmbientWeight ? frameAmbientWeight(world, ray, entry.x, entry.y) : ([1, 1, 1] as VDBFrameVec3);
                  const sky = { x: entry.x.map((v, c) => v * w[c]!) as VDBFrameVec3, y: entry.y.map((v, c) => v * w[c]!) as VDBFrameVec3 };
                  return vdbFrameSpectralEnvironmentDensityTerm(env, envFlags, outward, [0, 1, 0], sky, albedo, envGridAt, octaves, AO_PAIRS > 0);
                }
              : null,
          });
          if (!d) continue;
          for (let ch = 0; ch < 4; ch++) {
            sums[0][ch] = sums[0][ch]! + d.a[ch]!;
            sums[1][ch] = sums[1][ch]! + d.e[ch]!;
            sums[2][ch] = sums[2][ch]! + d.x[ch]!;
          }
        }
        const f = vdbFrameFroxel([GW, GH, GD], columns, range, projectionInverse, fragCoord);
        const [c0, c1] = vdbFrameSpectralLightingFroxel(sums, f.viewNear, f.viewFar, eyeWorld, {
          ambient: FRAME_AMBIENT,
          ...FRAME_HEMI,
          skyDirection: [0, 1, 0],
          ...(MUTATE === "sky" || !FRAME_PROBE ? {} : { lightProbe: FRAME_PROBE }),
          ambientOcclusion: AO_PAIRS > 0 && MUTATE !== "ao",
          ambientWeight: frameAmbientWeight,
          lights: sorted.map((l) => ({ position: l.position, color: [l.color[0], l.color[1], l.color[2]] as VDBFrameVec3, spot: l.spot, penumbra: l.color[3], falloff: l.falloff })),
          shadowLightCount: MUTATE === "slots" ? 0 : sceneSlots,
          phase,
          phaseSpectrum,
          octaves,
          environmentColors: envFlags.useShadows && envSlotUsed && MUTATE !== "env-slot" ? [env.colors[0]!] : [],
          environmentShadowSlot: sceneSlots,
          groupsAt: layout.count > 0 ? groupsAt : null,
          occluderAt: lightingOccluder,
          msExit: MS_EXIT_TWIN,
        });
        const i = ((z * GH + y) * GW + x) * 4;
        compare(stats, [x, y, z], [scatter[i]!, scatter[i + 1]!, scatter[i + 2]!, scatter[i + 3]!, scatterAlpha[i]!, scatterAlpha[i + 1]!, scatterAlpha[i + 2]!, scatterAlpha[i + 3]!], [...c0, ...c1], 2, 2 ** -20);
      }
  result.stats = stats;
  result.environment = { runs: [{ ...vdbFrameRendererEnvironment(renderer).runs }], count: env.count, mode: env.mode, valid: env.valid ? 1 : 0, directions: env.directions, colors: env.colors };
  if (occ) result.occluders = { maps: occ.inputs.length, transmittance: counts.transmittance.n, density: counts.density.n, lighting: counts.lighting.n, gather: 0 };
  renderer.dispose();
  scene.dispose();
  envSource?.texture.destroy();
  occ?.dispose();
}

const normalizeV = (v: readonly number[]): VDBFrameVec3 => {
  const l = Math.hypot(v[0]!, v[1]!, v[2]!);
  return [v[0]! / l, v[1]! / l, v[2]! / l];
};
/** The upper 3x3 of a column-major 4x4 times v. */
const mat3Of = (m: ArrayLike<number>, v: readonly number[]): VDBFrameVec3 => [0, 1, 2].map((r) => m[r]! * v[0]! + m[4 + r]! * v[1]! + m[8 + r]! * v[2]!) as VDBFrameVec3;

/** The lights as the renderer packs them (directional, point, spot; position w kind). */
function lightRecords(lights: readonly VDBFrameLight[]): (TwinFrame["lights"][number] & { falloff: [number, number] })[] {
  const n = (v: readonly number[]) => {
    const l = Math.hypot(v[0]!, v[1]!, v[2]!);
    return [v[0]! / l, v[1]! / l, v[2]! / l];
  };
  const out: (TwinFrame["lights"][number] & { falloff: [number, number] })[] = [];
  for (const kind of ["directional", "point", "spot"] as const) {
    for (const l of lights) {
      if (l.kind !== kind) continue;
      if (l.kind === "directional") {
        const d = n(l.direction);
        out.push({ position: [-d[0]!, -d[1]!, -d[2]!, 1], color: [...l.color, 0], spot: [0, 0, 0, 0], falloff: [0, 0] });
      } else if (l.kind === "point") out.push({ position: [...l.position, 2], color: [...l.color, 0], spot: [0, 0, 0, 0], falloff: [l.distance, l.decay] });
      else if (l.kind === "spot") {
        const d = n(l.direction);
        out.push({ position: [...l.position, 3], color: [...l.color, l.cosPenumbra], spot: [-d[0]!, -d[1]!, -d[2]!, l.cosAngle], falloff: [l.distance, l.decay] });
      }
    }
  }
  return out;
}

function countBuilds(device: GPUDevice): { readonly count: number; restore(): void } {
  const names = ["createShaderModule", "createComputePipeline", "createComputePipelineAsync", "createRenderPipeline", "createRenderPipelineAsync"] as const;
  const d = device as unknown as Record<string, (...a: unknown[]) => unknown>;
  const saved = names.map((name) => d[name]!);
  const state = { count: 0 };
  names.forEach((name, i) => {
    d[name] = (...a: unknown[]) => {
      state.count++;
      return saved[i]!.apply(device, a);
    };
  });
  return {
    get count() {
      return state.count;
    },
    restore() {
      names.forEach((name, i) => (d[name] = saved[i]!));
    },
  };
}

/** Group 0 binding 3 (K6.2b): an empty environment buffer for the probes that run one kernel by hand. */
function envEntry(device: GPUDevice): GPUBindGroupEntry {
  return { binding: 3, resource: { buffer: device.createBuffer({ size: VDB_FRAME_ENVIRONMENT.size, usage: GPUBufferUsage.UNIFORM }) } };
}

/** Group 0 binding 4 (K6.3): the Lorenz-Mie table (binary16 pairs in a uniform buffer), as the renderer makes it. */
let mieLut: GPUBuffer | null = null;
function mieEntry(device: GPUDevice): GPUBindGroupEntry {
  if (!mieLut) {
    const words = vdbFrameMieLutWords();
    mieLut = device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(mieLut, 0, words.buffer as ArrayBuffer);
  }
  return { binding: 4, resource: { buffer: mieLut } };
}

function frameUniforms(device: GPUDevice, values: Record<string, number | ArrayLike<number>>): { frame: GPUBuffer; lights: GPUBuffer } {
  const w = new VDBUniformWriter(VDB_FRAME_UNIFORMS.size);
  for (const [k, v] of Object.entries(values)) w.set(VDB_FRAME_UNIFORMS, 0, k, v);
  const frame = device.createBuffer({ size: VDB_FRAME_UNIFORMS.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(frame, 0, w.buffer);
  const lights = device.createBuffer({ size: VDB_FRAME_LIGHTS.size, usage: GPUBufferUsage.UNIFORM });
  return { frame, lights };
}

/**
 * K6.4 `?probe=resolve&spectral=1` (`&temporal=1`): the spectral resolve on a synthetic scatter and alpha scatter (per
 * channel alphas; a stacked history) vs `vdbFrameTemporalFroxel` on each texture + `vdbFrameScanColumnSpectral`. Checks the
 * prefix, the alpha prefix (rg16float with `&tier1=1` on a device that has texture-formats-tier1) and both history halves.
 */
async function probeResolveSpectral(device: GPUDevice): Promise<void> {
  const temporal = params.get("temporal") === "1";
  const alphaFormat = device.features.has("texture-formats-tier1") ? "rg16float" : "rgba16float";
  const [W, H, D] = [20, 14, 16];
  const r = rng(13);
  const area = [3, 2, 17, 12];
  const slices = [2, 14];
  const scatter = new Float64Array(W * H * D * 4);
  const scatterAlpha = new Float64Array(W * H * D * 4);
  const history = new Float64Array(W * H * 2 * D * 4);
  for (let i = 0; i < W * H * D; i++) {
    const z = Math.floor(i / (W * H));
    // per-channel alphas (blue the densest, like a positive Ångström exponent); deep slices pass the stop
    // (dense enough that every channel's T passes 0.001 in most columns: the spectral stop needs all three)
    const base = r() < 0.15 ? 0 : z > 4 ? 0.65 + r() * 0.3 : r() * 0.35;
    const a = [base * (0.88 + r() * 0.1), base, Math.min(base * (1.05 + r() * 0.1), 0.99)];
    const L = [r() * 2, r() * 2, r() * 2];
    for (let c = 0; c < 3; c++) {
      scatter[i * 4 + c] = roundHalf(L[c]! * a[c]!);
      history[i * 4 + c] = roundHalf(r() * 1.5);
    }
    scatter[i * 4 + 3] = roundHalf(a[1]!);
    scatterAlpha[i * 4] = roundHalf(a[0]!);
    scatterAlpha[i * 4 + 1] = roundHalf(a[2]!);
    scatterAlpha[i * 4 + 3] = roundHalf(a[1]!);
    history[i * 4 + 3] = roundHalf(r());
    // the alpha half of the stacked history (z + D)
    const j = (i + W * H * D) * 4;
    for (let c = 0; c < 4; c++) history[j + c] = roundHalf(c === 2 ? 0 : r());
  }
  for (let z = 0; z < D; z++)
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        if (x >= area[0]! && x < area[2]! && y >= area[1]! && y < area[3]! && z >= slices[0]! && z < slices[1]!) continue;
        const i = ((z * H + y) * W + x) * 4;
        scatter.fill(0, i, i + 4);
        scatterAlpha.fill(0, i, i + 4);
      }
  const projection = perspective(0.8, W / H, 0.2, 50);
  const camera = lookAt([0.5, 0.3, 3], [0, 0, 0]);
  const view = vdbMat4Invert(camera);
  const range: [number, number] = [0.5, 30];
  const blend = 0.2;
  const { frame, lights } = frameUniforms(device, {
    cameraWorld: camera,
    projectionInverse: vdbMat4Invert(projection),
    previousView: view,
    previousProjection: projection,
    grid: [W, H, D, vdbFrameAtlasLayout(W, H, D).columns],
    range: [range[0], range[1], range[0], range[1]],
    areaRect: area,
    areaSlices: slices,
    dispatchBox: [0, 0, W, H],
    jitterFade: [-1, 0, blend, temporal ? 1 : 0],
    flags: [16, temporal ? 1 : 0, 0, 0],
  });
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
  const mk = (d: number, format: GPUTextureFormat = "rgba16float") => device.createTexture({ size: [W, H, d], dimension: "3d", format, usage });
  const scatterTex = mk(D);
  const alphaTex = mk(D);
  const integrated = mk(D + 1);
  const integratedAlpha = mk(D + 1, alphaFormat);
  const historyIn = mk(2 * D);
  const historyOut = mk(2 * D);
  writeHalfTexture(device, scatterTex, [W, H, D], scatter);
  writeHalfTexture(device, alphaTex, [W, H, D], scatterAlpha);
  writeHalfTexture(device, historyIn, [W, H, 2 * D], history);
  const built = computePipeline(device, vdbFrameResolveSpec({ temporal, spectral: true, alphaFormat }));
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(built.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: built.layouts[0]!, entries: [{ binding: 0, resource: { buffer: frame } }, { binding: 1, resource: { buffer: lights } }, { binding: 2, resource: sampler }, envEntry(device), mieEntry(device)] }));
  pass.setBindGroup(
    1,
    device.createBindGroup({
      layout: built.layouts[1]!,
      entries: [
        { binding: 0, resource: scatterTex.createView() },
        { binding: 1, resource: integrated.createView() },
        ...(temporal ? [{ binding: 2, resource: historyIn.createView() }, { binding: 3, resource: historyOut.createView() }] : []),
        { binding: 4, resource: alphaTex.createView() },
        { binding: 5, resource: integratedAlpha.createView() },
      ],
    }),
  );
  pass.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8), 1);
  pass.end();
  device.queue.submit([enc.finish()]);
  const prefix = halves(await readTexture(device, integrated, [W, H, D + 1], 8));
  const alphaChannels = alphaFormat === "rg16float" ? 2 : 4;
  const prefixAlpha = halves(await readTexture(device, integratedAlpha, [W, H, D + 1], alphaChannels * 2));
  const histOut = temporal ? halves(await readTexture(device, historyOut, [W, H, 2 * D], 8)) : null;
  const at = (arr: Float64Array, x: number, y: number, z: number, channels = 4): VDBFrameVec4 => {
    const i = ((z * H + y) * W + x) * channels;
    return [arr[i]!, arr[i + 1]!, channels > 2 ? arr[i + 2]! : 0, channels > 3 ? arr[i + 3]! : 0];
  };
  const projectionInverse = vdbMat4Invert(projection);
  const stats = newStats(`2 f16 ulp per boundary of both prefixes (${alphaFormat} alpha prefix)${temporal ? " and of both history halves" : ""}`);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const inRect = x >= area[0]! && x < area[2]! && y >= area[1]! && y < area[3]!;
      if (!inRect) {
        for (let k = 0; k <= D; k++) {
          compare(stats, [x, y, k], at(prefix, x, y, k), [0, 0, 0, 0]);
          compare(stats, [x, y, k, 1], at(prefixAlpha, x, y, k, alphaChannels).slice(0, 2), [0, 0]);
        }
        if (histOut) for (let z = 0; z < 2 * D; z++) compare(stats, [x, y, z, -1], at(histOut, x, y, z), [0, 0, 0, 0]);
        continue;
      }
      const resolved: { scatter: VDBFrameVec4; alpha: VDBFrameVec4 }[] = [];
      for (let z = 0; z < D; z++) {
        const cur = at(scatter, x, y, z);
        const curA = at(scatterAlpha, x, y, z);
        if (!(z >= slices[0]! && z < slices[1]!)) {
          resolved.push(temporal ? { scatter: [0, 0, 0, 0], alpha: [0, 0, 0, 0] } : { scatter: cur, alpha: curA });
          continue;
        }
        let out = { scatter: cur, alpha: curA };
        if (temporal) {
          const uv: [number, number] = [(x + 0.5) / W, (y + 0.5) / H];
          const viewP = vdbFrameViewPosition(projectionInverse, uv, vdbFrameSliceDepth(range, (z + 0.5) / D));
          const w = [0, 1, 2].map((k) => camera[k]! * viewP[0] + camera[4 + k]! * viewP[1] + camera[8 + k]! * viewP[2] + camera[12 + k]!) as VDBFrameVec3;
          const rp = vdbFrameReproject(w, view, projection, range, [W, H, D], { uv, slice: z }, blend);
          if (rp) {
            const hx = Math.min(W - 1, Math.max(0, Math.round(rp.uv[0] * W - 0.5)));
            const hy = Math.min(H - 1, Math.max(0, Math.round(rp.uv[1] * H - 0.5)));
            const hz = Math.min(D - 1, Math.max(0, Math.round(rp.slice)));
            const neighbours = (arr: Float64Array) => {
              const n = [at(arr, Math.max(x - 1, 0), y, z), at(arr, Math.min(x + 1, W - 1), y, z), at(arr, x, Math.max(y - 1, 0), z), at(arr, x, Math.min(y + 1, H - 1), z)];
              if (z > 0) n.push(at(arr, x, y, z - 1));
              if (z + 1 < D) n.push(at(arr, x, y, z + 1));
              return n;
            };
            out = {
              scatter: vdbFrameTemporalFroxel(cur, at(history, hx, hy, hz), neighbours(scatter), rp.blend),
              alpha: vdbFrameTemporalFroxel(curA, at(history, hx, hy, hz + D), neighbours(scatterAlpha), rp.blend),
            };
          }
        }
        resolved.push(out);
      }
      // ?mutate=spectral-alpha: the green alpha for every channel
      const scan = vdbFrameScanColumnSpectral(
        MUTATE === "spectral-alpha" ? resolved.map((f) => ({ scatter: f.scatter, alpha: [f.scatter[3], f.scatter[3], 0, f.scatter[3]] as VDBFrameVec4 })) : resolved,
        MUTATE === "scan-stop" ? { stop: 0 } : {},
      );
      for (let k = 0; k <= D; k++) {
        compare(stats, [x, y, k], at(prefix, x, y, k), scan.prefix[k]!);
        compare(stats, [x, y, k, 1], at(prefixAlpha, x, y, k, alphaChannels).slice(0, 2), scan.alpha[k]!);
      }
      if (histOut)
        for (let z = 0; z < D; z++) {
          compare(stats, [x, y, z, -1], at(histOut, x, y, z), resolved[z]!.scatter);
          compare(stats, [x, y, z, -2], at(histOut, x, y, z + D), resolved[z]!.alpha);
        }
    }
  result.stats = stats;
  result.spectral = { groups: 0, gpuGroups: alphaFormat === "rg16float" ? 2 : 4 };
}

/**
 * K6.4 `?probe=integrate&spectral=1` (`&srgb=1`): the spectral composite pass (both prefixes, over a scene colour, no
 * hardware blending) on synthetic prefixes from `vdbFrameScanColumnSpectral` vs `vdbFrameSliceCoord` +
 * `vdbFrameIntegratePrefixSpectral` + `vdbFrameCompositeSpectral`.
 */
async function probeIntegrateSpectral(device: GPUDevice): Promise<void> {
  const srgb = params.get("srgb") === "1";
  const [W, H, D] = [40, 28, 10];
  const r = rng(29);
  const range: [number, number] = [1, 80];
  const prefix = new Float64Array(W * H * (D + 1) * 4);
  const prefixAlpha = new Float64Array(W * H * (D + 1) * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const froxels = Array.from({ length: D }, () => {
        const g = r() < 0.3 ? 0 : r() * 0.6;
        const a = [g * (0.5 + r() * 0.3), g, Math.min(g * (1.3 + r() * 0.3), 0.95)];
        return { scatter: [r() * a[0]!, r() * a[1]!, r() * a[2]!, a[1]!] as VDBFrameVec4, alpha: [a[0]!, a[2]!, 0, a[1]!] as VDBFrameVec4 };
      });
      const col = vdbFrameScanColumnSpectral(froxels);
      col.prefix.forEach((b, k) => prefix.set(b.map(roundHalf), ((k * H + y) * W + x) * 4));
      col.alpha.forEach((b, k) => prefixAlpha.set([roundHalf(b[0]), roundHalf(b[1]), 0, 0], ((k * H + y) * W + x) * 4));
    }
  const near = 0.3;
  const far = 200;
  const depthValues = new Float32Array(W * H);
  const viewDepths = new Float64Array(W * H);
  const sceneValues = new Float64Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    for (let c = 0; c < 4; c++) sceneValues[i * 4 + c] = roundHalf(c === 3 ? 1 : r());
    if (i % 17 === 0) {
      depthValues[i] = 1;
      viewDepths[i] = 1e20;
      continue;
    }
    const z = 0.5 + r() * 100;
    depthValues[i] = (far * (z - near)) / (z * (far - near));
    const d = depthValues[i]!;
    viewDepths[i] = -((near * far) / ((far - near) * d - far));
  }
  const { frame, lights } = frameUniforms(device, {
    grid: [W, H, D, 1],
    range: [range[0], range[1], range[0], range[1]],
    flags: [16, 0, 0, 0],
    screen: [W, H, 1, 0],
    camera: [near, far, 0, 0],
  });
  const mk3 = () => device.createTexture({ size: [W, H, D + 1], dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const prefixTex = mk3();
  const alphaTex = mk3();
  writeHalfTexture(device, prefixTex, [W, H, D + 1], prefix);
  writeHalfTexture(device, alphaTex, [W, H, D + 1], prefixAlpha);
  const depthTex = device.createTexture({ size: [W, H], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: depthTex }, depthValues, { bytesPerRow: W * 4 }, [W, H]);
  const sceneTex = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  writeHalfTexture(device, sceneTex, [W, H, 1], sceneValues);
  const color = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
  writeHalfTexture(device, color, [W, H, 1], sceneValues);
  const built = renderPipeline(device, vdbFrameCompositeSpec({ colorFormat: "rgba16float", depth: "r32float", srgb, spectral: true }));
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: color.createView(), loadOp: "load", storeOp: "store" }] });
  pass.setPipeline(built.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: built.layouts[0]!, entries: [{ binding: 0, resource: { buffer: frame } }, { binding: 1, resource: { buffer: lights } }, { binding: 2, resource: sampler }, envEntry(device), mieEntry(device)] }));
  pass.setBindGroup(
    1,
    device.createBindGroup({
      layout: built.layouts[1]!,
      entries: [
        { binding: 0, resource: prefixTex.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: depthTex.createView() },
        { binding: 3, resource: sceneTex.createView() },
        { binding: 4, resource: alphaTex.createView() },
      ],
    }),
  );
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  const out = halves(await readTexture(device, color, [W, H, 1], 8));
  const stats = newStats(`2 f16 ulp (rgba16float target; the spectral composite over the scene colour${srgb ? ", sRGB" : ""})`);
  const at = (arr: Float64Array, x: number, y: number, k: number): VDBFrameVec4 => {
    const i = ((k * H + y) * W + x) * 4;
    return [arr[i]!, arr[i + 1]!, arr[i + 2]!, arr[i + 3]!];
  };
  for (let py = 0; py < H; py++)
    for (let x = 0; x < W; x++) {
      const y = H - 1 - py;
      const pixel = py * W + x;
      const scene: VDBFrameVec4 = [sceneValues[pixel * 4]!, sceneValues[pixel * 4 + 1]!, sceneValues[pixel * 4 + 2]!, sceneValues[pixel * 4 + 3]!];
      const { k, c } = vdbFrameSliceCoord(viewDepths[pixel]!, range, D);
      const a = at(prefix, x, y, k);
      const b = at(prefix, x, y, k + 1);
      const aa = at(prefixAlpha, x, y, k);
      const ba = at(prefixAlpha, x, y, k + 1);
      const rr = vdbFrameIntegratePrefixSpectral(a, MUTATE === "spectral-alpha" ? [a[3], a[3]] : [aa[0], aa[1]], b, MUTATE === "spectral-alpha" ? [b[3], b[3]] : [ba[0], ba[1]], MUTATE === "coverage" ? Math.min(1, c * 1.1) : c);
      const cpu = Math.min(...rr.transmittance) >= 1 ? scene : vdbFrameCompositeSpectral(rr.radiance, rr.transmittance, scene, srgb, true);
      compare(stats, [x, py], [out[pixel * 4]!, out[pixel * 4 + 1]!, out[pixel * 4 + 2]!, out[pixel * 4 + 3]!], cpu);
    }
  result.stats = stats;
}

async function probeResolve(device: GPUDevice): Promise<void> {
  if (SPECTRAL) return probeResolveSpectral(device);
  // K6.10b `&move=1` (temporal): the camera moved a little since the history (a small turn and a step back), so the
  // reprojection lands between history texels (hardware trilinear; twin vdbFrameTexture3DLinear) with a per-froxel
  // motion blend below 1
  const moving = params.get("move") === "1";
  const temporal = params.get("temporal") === "1" || moving;
  const [W, H, D] = [20, 14, 16];
  const r = rng(11);
  const area = [3, 2, 17, 12];
  const slices = [2, 14];
  const scatter = new Float64Array(W * H * D * 4);
  const history = new Float64Array(W * H * D * 4);
  for (let i = 0; i < W * H * D; i++) {
    const z = Math.floor(i / (W * H));
    // dense deep slices: most columns pass T < 0.001 (the scan's stop)
    const a = r() < 0.15 ? 0 : z > 4 ? 0.6 + r() * 0.38 : r() * 0.4;
    const L = [r() * 2, r() * 2, r() * 2];
    for (let c = 0; c < 3; c++) {
      scatter[i * 4 + c] = roundHalf(L[c]! * a);
      history[i * 4 + c] = roundHalf(r() * 1.5);
    }
    scatter[i * 4 + 3] = roundHalf(a);
    history[i * 4 + 3] = roundHalf(r());
  }
  // gather leaves zeros outside its area
  for (let z = 0; z < D; z++)
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        if (x >= area[0]! && x < area[2]! && y >= area[1]! && y < area[3]! && z >= slices[0]! && z < slices[1]!) continue;
        scatter.fill(0, ((z * H + y) * W + x) * 4, ((z * H + y) * W + x) * 4 + 4);
      }
  const projection = perspective(0.8, W / H, 0.2, 50);
  const camera = lookAt([0.5, 0.3, 3], [0, 0, 0]);
  const view = vdbMat4Invert(camera);
  const previousView = moving ? vdbMat4Invert(lookAt([0.5, 0.3, 3.01], [0.02, 0.012, 0])) : view;
  const range: [number, number] = [0.5, 30];
  const blend = 0.2;
  const { frame, lights } = frameUniforms(device, {
    cameraWorld: camera,
    projectionInverse: vdbMat4Invert(projection),
    previousView,
    previousProjection: projection,
    grid: [W, H, D, vdbFrameAtlasLayout(W, H, D).columns],
    range: [range[0], range[1], range[0], range[1]],
    areaRect: area,
    areaSlices: slices,
    dispatchBox: [0, 0, W, H],
    jitterFade: [-1, 0, blend, temporal ? 1 : 0],
    flags: [16, temporal ? 1 : 0, 0, 0],
  });
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
  const mk = (d: number) => device.createTexture({ size: [W, H, d], dimension: "3d", format: "rgba16float", usage });
  const scatterTex = mk(D);
  const integrated = mk(D + 1);
  const historyIn = mk(D);
  const historyOut = mk(D);
  writeHalfTexture(device, scatterTex, [W, H, D], scatter);
  writeHalfTexture(device, historyIn, [W, H, D], history);
  const built = computePipeline(device, vdbFrameResolveSpec({ temporal }));
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(built.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: built.layouts[0]!, entries: [{ binding: 0, resource: { buffer: frame } }, { binding: 1, resource: { buffer: lights } }, { binding: 2, resource: sampler }, envEntry(device), mieEntry(device)] }));
  pass.setBindGroup(
    1,
    device.createBindGroup({
      layout: built.layouts[1]!,
      entries: [
        { binding: 0, resource: scatterTex.createView() },
        { binding: 1, resource: integrated.createView() },
        ...(temporal ? [{ binding: 2, resource: historyIn.createView() }, { binding: 3, resource: historyOut.createView() }] : []),
      ],
    }),
  );
  pass.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8), 1);
  pass.end();
  device.queue.submit([enc.finish()]);
  const prefix = halves(await readTexture(device, integrated, [W, H, D + 1], 8));
  const histOut = temporal ? halves(await readTexture(device, historyOut, [W, H, D], 8)) : null;
  const at = (arr: Float64Array, x: number, y: number, z: number): VDBFrameVec4 => {
    const i = ((z * H + y) * W + x) * 4;
    return [arr[i]!, arr[i + 1]!, arr[i + 2]!, arr[i + 3]!];
  };
  const projectionInverse = vdbMat4Invert(projection);
  const stats = newStats(`2 f16 ulp per boundary of the prefix (and of history′ with temporal${moving ? "; a moving camera" : ""})`);
  const historyTexture = { data: history, dimensions: [W, H, D] as V3, channels: 4 };
  // K6.10b: froxels with a history whose blend is between the temporal blend and 1 (the history counts, off a texel centre)
  const motion = { valid: 0, partial: 0, offCentre: 0 };
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const inRect = x >= area[0]! && x < area[2]! && y >= area[1]! && y < area[3]!;
      const blends: number[] = [];
      let expected: { prefix: VDBFrameVec4[]; history: VDBFrameVec4[] };
      if (!inRect) expected = { prefix: Array.from({ length: D + 1 }, () => [0, 0, 0, 0] as VDBFrameVec4), history: Array.from({ length: D }, () => [0, 0, 0, 0] as VDBFrameVec4) };
      else {
        const column = Array.from({ length: D }, (_, z) => at(scatter, x, y, z));
        expected = resolveTwin({
          column,
          neighbours: (z) => [at(scatter, Math.max(x - 1, 0), y, z), at(scatter, Math.min(x + 1, W - 1), y, z), at(scatter, x, Math.max(y - 1, 0), z), at(scatter, x, Math.min(y + 1, H - 1), z)],
          history: temporal
            ? (z) => {
                const uv: [number, number] = [(x + 0.5) / W, (y + 0.5) / H];
                const viewP = vdbFrameViewPosition(projectionInverse, uv, vdbFrameSliceDepth(range, (z + 0.5) / D));
                const w = [0, 1, 2].map((k) => camera[k]! * viewP[0] + camera[4 + k]! * viewP[1] + camera[8 + k]! * viewP[2] + camera[12 + k]!) as VDBFrameVec3;
                const rp = vdbFrameReproject(w, previousView, projection, range, [W, H, D], { uv, slice: z }, blend);
                if (!rp) return null;
                blends[z] = rp.blend;
                // static camera: the reprojection lands on the texel centre
                if (!moving) return at(history, Math.min(W - 1, Math.max(0, Math.round(rp.uv[0] * W - 0.5))), Math.min(H - 1, Math.max(0, Math.round(rp.uv[1] * H - 0.5))), Math.min(D - 1, Math.max(0, Math.round(rp.slice))));
                // the kernel's clamps (half a texel inside in x, y; the slice to [0, D − 1]), then hardware trilinear
                const p: V3 = [Math.min(Math.max(rp.uv[0] * W, 0.5), W - 0.5), Math.min(Math.max(rp.uv[1] * H, 0.5), H - 0.5), Math.min(Math.max(rp.slice, 0), D - 1) + 0.5];
                if (z >= slices[0]! && z < slices[1]!) {
                  motion.valid++;
                  if (rp.blend < 1 - 1e-3) motion.partial++;
                  if (rp.blend < 1 - 1e-3 && p.some((c) => Math.abs(c - Math.floor(c) - 0.5) > 0.02)) motion.offCentre++;
                }
                return vdbFrameTexture3DLinear(historyTexture, p) as VDBFrameVec4;
              }
            : null,
          blend,
          blendAt: (z) => blends[z] ?? blend,
          inSlices: (z) => z >= slices[0]! && z < slices[1]!,
          mutate: MUTATE,
        });
      }
      for (let k = 0; k <= D; k++) compare(stats, [x, y, k], at(prefix, x, y, k), expected.prefix[k]!);
      if (histOut) for (let z = 0; z < D; z++) compare(stats, [x, y, z, -1], at(histOut, x, y, z), inRect ? expected.history[z]! : [0, 0, 0, 0]);
    }
  result.stats = stats;
  if (moving) result.motion = motion;
}

/**
 * `?probe=integrate`: the composite pass on a synthetic prefix and scene depth vs `vdbFrameSliceCoord` +
 * `vdbFrameIntegratePrefix`. K6.10b: `&srgb=1` the grey sRGB composite over a scene colour (`vdbFrameSrgbBlend`; the
 * target holds the scene, no hardware blending); `&depthMode=perspective|ortho|reversed|ortho-reversed` the scene depth's
 * projection (`flags.z`: 1 reversed, 2 orthographic; twin `vdbFrameSceneViewDepth`); `&depthFormat=depth32float` the
 * depth read as a `texture_depth_2d` (written by a frag_depth pass: depth formats take no buffer copies).
 */
async function probeIntegrate(device: GPUDevice): Promise<void> {
  if (SPECTRAL) return probeIntegrateSpectral(device);
  const srgb = params.get("srgb") === "1";
  const depthMode = params.get("depthMode") ?? "perspective";
  if (!["perspective", "ortho", "reversed", "ortho-reversed"].includes(depthMode)) throw new Error(`unknown depthMode ${depthMode}`);
  const reversed = depthMode.endsWith("reversed");
  const orthographic = depthMode.startsWith("ortho");
  const depthFormat = params.get("depthFormat") === "depth32float" ? "depth32float" : "r32float";
  const [W, H, D] = [40, 28, 10];
  const r = rng(23);
  const range: [number, number] = [1, 80];
  const prefix = new Float64Array(W * H * (D + 1) * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const froxels: VDBFrameVec4[] = Array.from({ length: D }, () => {
        const a = r() < 0.3 ? 0 : r() * 0.6;
        return [r() * a, r() * a, r() * a, a];
      });
      const col = vdbFrameScanColumn(froxels);
      col.forEach((b, k) => prefix.set(b.map(roundHalf), ((k * H + y) * W + x) * 4));
    }
  const near = 0.3;
  const far = 200;
  const depthValues = new Float32Array(W * H);
  const viewDepths = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    if (i % 17 === 0) {
      depthValues[i] = reversed ? 0 : 1;
      viewDepths[i] = 1e20;
      continue;
    }
    // three's viewZTo*Depth of the view depth z (viewZ = −z), stored as f32; the twin reads the f32 back
    const z = 0.5 + r() * 100;
    if (orthographic) depthValues[i] = reversed ? (far - z) / (far - near) : (z - near) / (far - near);
    else depthValues[i] = reversed ? (near * (far - z)) / (z * (far - near)) : (far * (z - near)) / (z * (far - near));
    viewDepths[i] = vdbFrameSceneViewDepth(depthValues[i]!, near, far, { reversed, orthographic });
  }
  // the scene colour under an sRGB composite (its own stream: the default probe's data stay as they were)
  const rs = rng(31);
  const sceneValues = new Float64Array(W * H * 4);
  for (let i = 0; i < W * H * 4; i++) sceneValues[i] = roundHalf(i % 4 === 3 ? 0.5 + rs() * 0.5 : rs());
  const { frame, lights } = frameUniforms(device, {
    grid: [W, H, D, 1],
    range: [range[0], range[1], range[0], range[1]],
    flags: [16, 0, (reversed ? 1 : 0) | (orthographic ? 2 : 0), 0],
    screen: [W, H, 1, 0],
    camera: [near, far, 0, 0],
  });
  const prefixTex = device.createTexture({ size: [W, H, D + 1], dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  writeHalfTexture(device, prefixTex, [W, H, D + 1], prefix);
  const depthR32 = device.createTexture({ size: [W, H], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: depthR32 }, depthValues, { bytesPerRow: W * 4 }, [W, H]);
  let depthTex = depthR32;
  if (depthFormat === "depth32float") {
    // depth32float takes no buffer copy: a pass writes each texel's value through frag_depth (exact for f32 in [0, 1])
    depthTex = device.createTexture({ size: [W, H], format: "depth32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const module = device.createShaderModule({
      code: `@group(0) @binding(0) var src: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let c = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(c * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 {
  return textureLoad(src, vec2i(p.xy), 0).r;
}`,
    });
    const pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [] },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "always" },
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 0.5, depthLoadOp: "clear", depthStoreOp: "store" } });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: depthR32.createView() }] }));
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  const sceneTex = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  writeHalfTexture(device, sceneTex, [W, H, 1], sceneValues);
  const color = device.createTexture({ size: [W, H], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
  // sRGB: the pass writes the blended colour (no hardware blending) over the scene colour; premultiplied: blended over 0
  if (srgb) writeHalfTexture(device, color, [W, H, 1], sceneValues);
  const built = renderPipeline(device, vdbFrameCompositeSpec({ colorFormat: "rgba16float", depth: depthFormat === "depth32float" ? "depth" : "r32float", srgb }));
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: color.createView(), loadOp: srgb ? "load" : "clear", clearValue: [0, 0, 0, 0], storeOp: "store" }] });
  pass.setPipeline(built.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: built.layouts[0]!, entries: [{ binding: 0, resource: { buffer: frame } }, { binding: 1, resource: { buffer: lights } }, { binding: 2, resource: sampler }, envEntry(device), mieEntry(device)] }));
  pass.setBindGroup(
    1,
    device.createBindGroup({
      layout: built.layouts[1]!,
      entries: [
        { binding: 0, resource: prefixTex.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: depthTex.createView() },
        ...(srgb ? [{ binding: 3, resource: sceneTex.createView() }] : []),
      ],
    }),
  );
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  const out = halves(await readTexture(device, color, [W, H, 1], 8));
  const what = [srgb ? "grey sRGB composite over the scene colour" : "premultiplied", depthMode, depthFormat].join(", ");
  const stats = newStats(`2 f16 ulp (rgba16float target; froxel grid = screen, so taps sit on texel centres; ${what})`);
  for (let py = 0; py < H; py++)
    for (let x = 0; x < W; x++) {
      const y = H - 1 - py; // texel y is bottom-up; pixel rows top-down
      const i = py * W + x;
      const cpu = integrateTwin((k) => {
        const j = ((k * H + y) * W + x) * 4;
        return [prefix[j]!, prefix[j + 1]!, prefix[j + 2]!, prefix[j + 3]!];
      }, viewDepths[i]!, range, D, MUTATE);
      const alpha = cpu[3];
      let expected: VDBFrameVec4;
      if (!srgb) expected = alpha > 0 ? cpu : [0, 0, 0, 0];
      else {
        const scene: VDBFrameVec4 = [sceneValues[i * 4]!, sceneValues[i * 4 + 1]!, sceneValues[i * 4 + 2]!, sceneValues[i * 4 + 3]!];
        // the pass discards where nothing is in front (T = 1): the scene colour stays
        expected = alpha > 0 ? [...vdbFrameSrgbBlend([scene[0], scene[1], scene[2]], [cpu[0], cpu[1], cpu[2]], alpha), alpha + scene[3] * (1 - alpha)] : scene;
      }
      compare(stats, [x, py], [out[i * 4]!, out[i * 4 + 1]!, out[i * 4 + 2]!, out[i * 4 + 3]!], expected);
    }
  result.stats = stats;
}

// ------------------------------------------------------------------ K6.2b environment

/** |gpu − cpu| ≤ rel · |cpu| + abs per value (f32 outputs); `maxUlp` holds the largest relative error. */
function compareRel(stats: Stats, at: number[], gpu: readonly number[], cpu: readonly number[], rel: number, abs: number): void {
  stats.compared++;
  if (cpu.some((v) => v !== 0) || gpu.some((v) => v !== 0)) stats.covered++;
  let bad = false;
  for (let i = 0; i < cpu.length; i++) {
    const d = Math.abs(gpu[i]! - cpu[i]!);
    stats.maxAbs = Math.max(stats.maxAbs, d);
    if (Math.abs(cpu[i]!) > abs) stats.maxUlp = Math.max(stats.maxUlp, d / Math.abs(cpu[i]!));
    if (!(d <= rel * Math.abs(cpu[i]!) + abs)) bad = true;
  }
  if (bad) {
    stats.over++;
    stats.firstBad ??= { at, gpu: [...gpu], cpu: [...cpu] };
  }
}

/** The synthetic host environment of the probes: a sky with a sun and a red blob (equirect) or six graded faces (cube). */
function synthEnvironment(device: GPUDevice, projection: "equirect" | "cube", format: "rgba16float" | "rgba32float"): { texture: GPUTexture; cpu: VDBFrameEnvImage[]; size: number } {
  const round = format === "rgba16float" ? roundHalf : (x: number) => Math.fround(x);
  const upload = (texture: GPUTexture, data: Float64Array, w: number, h: number, layer: number) => {
    const bytes = format === "rgba16float" ? Uint16Array.from(data, (v) => vdbFloatToHalf(v)) : Float32Array.from(data);
    device.queue.writeTexture({ texture, origin: [0, 0, layer] }, bytes, { bytesPerRow: w * (format === "rgba16float" ? 8 : 16), rowsPerImage: h }, [w, h, 1]);
  };
  if (projection === "equirect") {
    const [w, h] = [300, 150];
    const data = new Float64Array(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const u = (x + 0.5) / w;
        const v = (y + 0.5) / h;
        let c = v < 0.5 ? [0.2 + 0.3 * (1 - v), 0.3 + 0.4 * (1 - v), 0.6 + 0.3 * (1 - v)] : [0.15 * v, 0.12 * v, 0.1 * v];
        if (Math.hypot((u - 0.7) * w, (v - 0.3) * h) < 2.2) c = [40, 36, 30];
        if (Math.hypot((u - 0.2) * w, (v - 0.45) * h) < 8) c = [2, 0.3, 0.2];
        for (let k = 0; k < 3; k++) data[(y * w + x) * 4 + k] = round(c[k]!);
        data[(y * w + x) * 4 + 3] = 1;
      }
    const texture = device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    upload(texture, data, w, h, 0);
    return { texture, cpu: [{ data, width: w, height: h }], size: w };
  }
  const size = 40;
  const texture = device.createTexture({ size: [size, size, 6], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const cpu: VDBFrameEnvImage[] = [];
  for (let f = 0; f < 6; f++) {
    const data = new Float64Array(size * size * 4);
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        let c = [0.2 + 0.1 * f, 0.3 + (0.4 * y) / size, 0.5 + (0.3 * x) / size];
        if (f === 0 && Math.hypot(x - 12, y - 15) < 1.6) c = [30, 28, 25];
        for (let k = 0; k < 3; k++) data[(y * size + x) * 4 + k] = round(c[k]!);
        data[(y * size + x) * 4 + 3] = 1;
      }
    upload(texture, data, size, size, f);
    cpu.push({ data, width: size, height: size });
  }
  return { texture, cpu, size };
}

/** A world → map 3x3 (column-major): a reflection of y (three's flipY equirect) times rotations about y and x. */
function probeEnvRotation(): number[] {
  const [a, b] = [0.7, 0.3];
  const ry = [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
  const rx = [1, 0, 0, 0, Math.cos(b), -Math.sin(b), 0, Math.sin(b), Math.cos(b)];
  const mul = (p: number[], q: number[]) => [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => p[r * 3]! * q[c]! + p[r * 3 + 1]! * q[3 + c]! + p[r * 3 + 2]! * q[6 + c]!));
  const m = mul([1, 0, 0, 0, -1, 0, 0, 0, 1], mul(ry, rx)); // row-major
  return [0, 1, 2].flatMap((c) => [0, 1, 2].map((r) => m[r * 3 + c]!));
}

async function readBuffer(device: GPUDevice, buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, read, 0, size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const out = read.getMappedRange().slice(0);
  read.unmap();
  read.destroy();
  return out;
}

/** The environment buffer as plain values. */
function parseEnvironment(bytes: ArrayBuffer): VDBFrameEnvironmentGpuResult & { info: number[] } {
  const u32 = new Uint32Array(bytes);
  const f32 = new Float32Array(bytes);
  const at = (name: string) => VDB_FRAME_ENVIRONMENT.fields.get(name)!.offset / 4;
  const vec = (name: string, i: number): VDBFrameVec3 => [f32[at(name) + i * 4]!, f32[at(name) + i * 4 + 1]!, f32[at(name) + i * 4 + 2]!];
  const info = [u32[0]!, u32[1]!, u32[2]!, u32[3]!];
  const count = info[0]!;
  return {
    info,
    valid: info[2] === 1,
    mode: info[1]!,
    count,
    sh: Array.from({ length: 9 }, (_, k) => vec("sh", k)),
    directions: Array.from({ length: count }, (_, i) => vec("direction", i)),
    colors: Array.from({ length: count }, (_, i) => vec("color", i)),
  };
}

/** Compares the environment buffer with its twin (lights by index: same count, directions, colours; the SH). */
function compareEnvironment(stats: Stats, gpu: VDBFrameEnvironmentGpuResult, cpu: VDBFrameEnvironmentGpuResult): void {
  compareRel(stats, [-1], [gpu.valid ? 1 : 0, gpu.mode, gpu.count], [cpu.valid ? 1 : 0, cpu.mode, cpu.count], 0, 0);
  const scale = Math.max(1e-6, ...cpu.colors.flat().map(Math.abs), ...cpu.sh.flat().map(Math.abs));
  for (let i = 0; i < Math.min(gpu.count, cpu.count); i++) {
    compareRel(stats, [0, i], gpu.directions[i]!, cpu.directions[i]!, 0, 2e-3);
    compareRel(stats, [1, i], gpu.colors[i]!, cpu.colors[i]!, 2e-3, 1e-5 * scale);
  }
  for (let k = 0; k < 9; k++) compareRel(stats, [2, k], gpu.sh[k]!, cpu.sh[k]!, 2e-3, 1e-5 * scale);
}

/** Reads the environment state's maps and buffer and compares them with the twins (`?probe=environment`). */
async function checkEnvironment(
  device: GPUDevice,
  maps: { work: GPUTexture; map: GPUTexture },
  buffer: GPUBuffer,
  o: { projection: "equirect" | "cube"; source: VDBFrameEnvImage[]; size: number; rotation: number[]; settings: { environmentLighting: string; environmentSamples: number; environmentShOrder: number; pairs: boolean; intensity: number } },
): Promise<VDBFrameEnvironmentGpuResult> {
  const WW = VDB_FRAME_ENV_WORK_WIDTH;
  const WH = VDB_FRAME_ENV_WORK_HEIGHT;
  const work = new Float32Array((await readTexture(device, maps.work, [WW, WH, 1], 16)).buffer);
  const map = new Float32Array((await readTexture(device, maps.map, [vdbFrameEnvironmentMapWidth, vdbFrameEnvironmentMapHeight, 1], 16)).buffer);
  const gpu = parseEnvironment(await readBuffer(device, buffer, VDB_FRAME_ENVIRONMENT.size));
  // (a) the work map from the host texture (f16-rounded source as uploaded)
  const ws = newStats("1e-3 relative + 1e-6 (rgba32float work map vs vdbFrameEnvironmentArea/CubeTexel)");
  const workW = MUTATE === "env-area" ? WW + 1 : WW;
  for (let y = 0; y < WH; y++)
    for (let x = 0; x < WW; x++) {
      const cpu = o.projection === "cube" ? vdbFrameEnvironmentCubeTexel(o.source, MUTATE === "env-area" ? o.size + 8 : o.size, x, y) : vdbFrameEnvironmentAreaTexel(o.source[0]!, x, y, workW);
      const i = (y * WW + x) * 4;
      compareRel(ws, [x, y], [work[i]!, work[i + 1]!, work[i + 2]!], cpu.slice(0, 3), 1e-3, 1e-6);
    }
  result.workStats = ws;
  // (b) his 64 x 32 map from the read-back work map
  const workImage: VDBFrameEnvImage = { data: work, width: WW, height: WH };
  const ms = newStats("1e-3 relative + 1e-6 (rgba32float map vs vdbFrameEnvironmentBlurTexel on the read-back work map)");
  for (let y = 0; y < vdbFrameEnvironmentMapHeight; y++)
    for (let x = 0; x < vdbFrameEnvironmentMapWidth; x++) {
      const cpu = vdbFrameEnvironmentBlurTexel(workImage, o.rotation, x, y, MUTATE === "env-blur" ? 0.3 : 0.4);
      const i = (y * vdbFrameEnvironmentMapWidth + x) * 4;
      compareRel(ms, [x, y], [map[i]!, map[i + 1]!, map[i + 2]!], cpu.slice(0, 3), 1e-3, 1e-6);
    }
  result.mapStats = ms;
  // (c) the buffer from the read-back maps
  const sh = vdbFrameEnvironmentIrradianceSh(workImage, MUTATE === "env-sh" ? [0, 0, -1, 0, 1, 0, 1, 0, 0] : o.rotation);
  const cpu = vdbFrameEnvironmentReduce(map, sh, { ...o.settings, pairs: MUTATE === "env-seeds" ? !o.settings.pairs : o.settings.pairs });
  const bs = newStats("count exact; directions 2e-3; colours and SH 2e-3 relative (environment buffer vs vdbFrameEnvironmentReduce on the read-back maps)");
  compareEnvironment(bs, gpu, cpu);
  result.bufferStats = bs;
  return gpu;
}

async function probeEnvironment(device: GPUDevice): Promise<void> {
  const projection: "equirect" | "cube" = params.get("projection") === "cube" ? "cube" : "equirect";
  const format = params.get("format") === "rgba32float" ? "rgba32float" : "rgba16float";
  const mode = (params.get("mode") ?? "directional") as "directional" | "spherical-harmonics" | "outward";
  const pairs = params.get("pairs") === "1";
  const order = Number(params.get("order") ?? 2);
  const rotation = params.get("rotate") === "1" ? probeEnvRotation() : [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const src = synthEnvironment(device, projection, format);
  const state = new VDBFrameEnvironmentState(device, "k6 probe");
  const settings = { environmentLighting: mode, environmentSamples: Number(params.get("samples") ?? 8), environmentShOrder: order, multipleScattering: pairs };
  const env = { id: 1, revision: 0, texture: src.texture, projection, rotation: Float32Array.from(rotation), intensity: 0.7 };
  const run = (e: typeof env, s: typeof settings) => {
    state.prepare(e, s);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    state.record(pass);
    pass.end();
    device.queue.submit([enc.finish()]);
    return { ...state.runs };
  };
  const runs: unknown[] = [run(env, settings)];
  const gpu = await checkEnvironment(device, state.maps!, state.buffer, { projection, source: src.cpu, size: src.size, rotation: Array.from(Float32Array.from(rotation)), settings: { ...settings, pairs, intensity: 0.7 } });
  // the stages rerun only for their inputs: identical (nothing), intensity (reduce), rotation (blur + reduce), revision (all)
  runs.push(run(env, settings), run({ ...env, intensity: 0.5 }, settings), run({ ...env, intensity: 0.5, rotation: Float32Array.from([0, 0, 1, 0, 1, 0, -1, 0, 0]) }, settings), run({ ...env, revision: 1 }, settings));
  result.environment = { runs, count: gpu.count, mode: gpu.mode, valid: gpu.valid ? 1 : 0, directions: gpu.directions, colors: gpu.colors };
  result.stats = result.workStats!;
  state.dispose();
  src.texture.destroy();
}

// ------------------------------------------------------------------ K6.5: volume shadow maps, emission

/** |gpu − cpu| ≤ rel · max(|cpu|, scale) per value (f32 outputs: the direction and emitter textures, receivers). */
function compareScaled(stats: Stats, at: number[], gpu: readonly number[], cpu: readonly number[], rel: number, scale: number): void {
  stats.compared++;
  if (cpu.some((v) => v !== 0) || gpu.some((v) => v !== 0)) stats.covered++;
  let bad = false;
  for (let i = 0; i < cpu.length; i++) {
    const d = Math.abs(gpu[i]! - cpu[i]!);
    stats.maxAbs = Math.max(stats.maxAbs, d);
    const r = d / Math.max(Math.abs(cpu[i]!), scale, 1e-30);
    stats.maxUlp = Math.max(stats.maxUlp, r);
    if (!(r <= rel)) bad = true;
  }
  if (bad) {
    stats.over++;
    stats.firstBad ??= { at, gpu: [...gpu], cpu: [...cpu] };
  }
}

/** rgba32float texels as numbers. */
const floats = (bytes: Uint8Array): Float64Array => Float64Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));

/** A clamp-to-edge bilinear read of one layer of a read-back rgba texture (s, t in [0, 1], t down the rows). */
function bilinearLayer(data: ArrayLike<number>, size: number, layer: number, s: number, t: number): [number, number, number, number] {
  const x = s * size - 0.5;
  const y = t * size - 0.5;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const at = (xi: number, yi: number, c: number) => data[((layer * size + Math.min(size - 1, Math.max(0, yi))) * size + Math.min(size - 1, Math.max(0, xi))) * 4 + c]!;
  return [0, 1, 2, 3].map((c) => (at(x0, y0, c) * (1 - fx) + at(x0 + 1, y0, c) * fx) * (1 - fy) + (at(x0, y0 + 1, c) * (1 - fx) + at(x0 + 1, y0 + 1, c) * fx) * fy) as [number, number, number, number];
}

/** Runs a receiver probe kernel (`code`, entry `entry`) over `rows` (vec4f each) with its four group-0 bindings. */
async function runRowProbe(device: GPUDevice, code: string, entry: string, uniform: GPUBuffer, view: GPUTextureView, rows: Float32Array<ArrayBuffer>, viewDimension: GPUTextureViewDimension, rgbView: GPUTextureView | null = null): Promise<Float32Array> {
  device.pushErrorScope("validation");
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float", viewDimension } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      // K6.4: the spectral map's rgb twin
      ...(rgbView ? [{ binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" as const, viewDimension } }] : []),
    ],
  });
  const pipeline = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module: device.createShaderModule({ code }), entryPoint: entry } });
  const buffer = device.createBuffer({ size: rows.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, rows);
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
  const group = device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: uniform } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: { buffer } },
      ...(rgbView ? [{ binding: 4, resource: rgbView }] : []),
    ],
  });
  const read = device.createBuffer({ size: rows.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(rows.length / 4 / 64));
  pass.end();
  enc.copyBufferToBuffer(buffer, 0, read, 0, rows.byteLength);
  device.queue.submit([enc.finish()]);
  const error = await device.popErrorScope();
  if (error) throw new Error(`receiver probe: ${error.message}`);
  await read.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(read.getMappedRange().slice(0));
  read.unmap();
  read.destroy();
  buffer.destroy();
  return out;
}

/**
 * `?probe=shadow` (K6.5; `&light=dir|spot|point`, `&cascades=`, `&source=`): 'volume' lighting with castShadows over
 * two volumes and a caster that is not drawn. (a) Every texel of the light's Beer map vs `vdbFrameShadowMapTexel` on
 * the read-back shadow grid with the ray from the drawn view (`vdbFrameShadowMapRay` / the cube face table); (b) the
 * receiver functions (`vdbVolumeShadow` / `vdbVolumeShadowCube` in a compute kernel) at points on a ground plane and in
 * the volumes vs `vdbFrameVolumeShadowLookup` on the read-back map; (c) a second identical update draws nothing, a
 * moved light draws one piece.
 */
async function probeShadow(device: GPUDevice): Promise<void> {
  const light = (params.get("light") ?? "dir") as "dir" | "spot" | "point";
  const cascades = Number(params.get("cascades") ?? (light === "dir" ? 2 : 1));
  const kind = params.get("source") === "sparse" ? "sparse" : "dense";
  const [GW, GH, GD] = [24, 16, 12];
  const R = 16;
  const SIZE = 32;
  const STEPS = 24;
  const scene = await probeScene(device, { kind, groups: 1, mips: true, extra: true });
  const settings = {
    lighting: "volume" as const,
    width: GW,
    height: GH,
    depth: GD,
    subSteps: 8,
    temporal: false,
    jitter: false,
    multipleScattering: true,
    srgbBlending: false,
    shadowResolution: R,
    shadowCascades: 1,
    shadowDistance: 50,
    castShadows: true,
    castShadowCascades: cascades,
    castShadowSteps: STEPS,
    castShadowUpdatesPerFrame: 16,
    castShadowDistance: 40,
    // K6.4 `&spectral=1`: spectral maps (the grey map with the channel mean, the rgb twin)
    spectral: SPECTRAL,
  };
  const renderer = vdbCreateFrameRenderer(device, { settings });
  renderer.addVolume(scene.slots[0]!, { matrixWorld: compose([0, 0, 0], 0.4, [2, 1.6, 2.2]), extinction: 4, mipmaps: true, ...SPECTRAL_A });
  renderer.addVolume(scene.slots[1]!, { ...SPECTRAL_B, matrixWorld: compose([0.7, 0.25, -0.3], -0.3, [1.8, 1.5, 1.7]), extinction: 3, mipmaps: true });
  const c = renderer.addVolume(scene.slots[2]!, { matrixWorld: compose([0.6, 1.6, 0.4], 0.2, [1.4, 0.5, 1.2]), extinction: 5, mipmaps: true });
  c.visible = false;
  const eyeWorld = lookAt([3.2, 1.6, 4.4], [0.2, 0, 0]);
  const view = vdbMat4Invert(eyeWorld);
  const projection = perspective(0.75, GW / GH, 0.1, 100);
  const spotPos: VDBFrameVec3 = [-2.5, 3, 2];
  const spotVP = vdbMat4Multiply(perspective(1.3, 1, 0.5, 12), vdbMat4Invert(lookAt(spotPos, [0.3, -0.2, -0.1])));
  const id = light === "dir" ? "sun" : light === "spot" ? "spot" : "lamp";
  const lightOf = (dx: number): VDBFrameLight =>
    light === "dir"
      ? { id, kind: "directional", direction: [-0.4 + dx, -0.8, -0.45], color: [1, 1, 1], shadow: { size: SIZE } }
      : light === "spot"
        ? { id, kind: "spot", position: spotPos, direction: [0.55, -0.65, -0.5], color: [1, 1, 1], distance: 0, decay: 2, cosAngle: Math.cos(0.65), cosPenumbra: Math.cos(0.4), shadow: { size: SIZE, view: { viewProjection: dx ? vdbMat4Multiply(perspective(1.3, 1, 0.5, 12), vdbMat4Invert(lookAt([spotPos[0] + dx, spotPos[1], spotPos[2]], [0.3, -0.2, -0.1]))) : spotVP, near: 0.5, far: 12 } } }
        : { id, kind: "point", position: [0.4 + dx, 2.9, 0.6], color: [1, 1, 1], distance: 0, decay: 2, shadow: { size: SIZE, view: { near: 0.1, far: 10 } } };
  const frame = (frameId: number, dx = 0) => ({ frameId, camera: { view, projection, near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [GW, GH] as [number, number], canvas: [GW, GH] as [number, number] }, lights: [lightOf(dx)] });
  let enc = device.createCommandEncoder();
  renderer.update(enc, frame(0));
  device.queue.submit([enc.finish()]);
  const map = renderer.outputs.volumeShadows.get(id);
  if (!map) throw new Error("no volume shadow map");
  const grid = vdbFrameRendererGrid(renderer)!;
  const gt = grid.textures;
  const shadowStack: VDBFrameTexture3d = { data: halves(await readTexture(device, gt.shadow, gt.shadowLayout.size, 8)), size: gt.shadowLayout.size, channels: 4 };
  const mapData = halves(await readTexture(device, map.texture, [SIZE, SIZE, map.layers], 8));
  if (SPECTRAL && !map.rgbTexture) throw new Error("spectral: the map has no rgb twin");
  const rgbData = map.rgbTexture ? halves(await readTexture(device, map.rgbTexture, [SIZE, SIZE, map.layers], 8)) : null;
  const layout: VDBFrameGridLayout = {
    count: grid.count,
    resolution: R,
    columns: vdbFrameAtlasLayout(R, R, R).columns,
    atlasSize: [1, 1],
    gridMin: grid.gridMin as VDBFrameVec3[],
    gridSize: grid.gridSize as VDBFrameVec3[],
    gridVoxel: grid.gridVoxel as VDBFrameVec3[],
  };
  const last = grid.count - 1;
  const box = { min: layout.gridMin[last]!, max: layout.gridMin[last]!.map((v, k) => v + layout.gridSize[last]![k]!) as VDBFrameVec3 };
  // K6.4: the spectral grid holds each channel's extinction (?mutate=spectrum: the green channel for every channel)
  const extinction = (world: VDBFrameVec3): number | VDBFrameVec3 => {
    const e = vdbFrameStackSample(shadowStack, gt.shadowLayout.origins[last]!, R, vdbFrameGridUvw(layout, last, world));
    if (!SPECTRAL) return e[0]!;
    return MUTATE === "spectrum" ? [e[1]!, e[1]!, e[1]!] : [e[0]!, e[1]!, e[2]!];
  };
  const drawn = { ...map.drawn, origin: map.drawn.origin.map((o) => [...o] as VDBFrameVec3), forward: [...map.drawn.forward] as VDBFrameVec3 };
  const layers = light === "dir" ? drawn.cascadeCount : light === "spot" ? 1 : 6;
  const steps = MUTATE === "map-steps" ? STEPS + 1 : STEPS;
  const stats = newStats(`2 f16 ulp (rgba16float Beer map vs vdbFrameShadowMapTexel on the read-back grid; ${light}, ${kind})`);
  let shadowed = 0;
  for (let layer = 0; layer < layers; layer++)
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++) {
        const s = (x + 0.5) / SIZE;
        const t = (y + 0.5) / SIZE;
        let origin: VDBFrameVec3;
        let direction: VDBFrameVec3;
        let ray: { origin: VDBFrameVec3; forward: VDBFrameVec3; perspective: number; far: number };
        if (light === "point") {
          const d = vdbFrameCubeFaceDirection(layer, s * 2 - 1, t * 2 - 1);
          const l = Math.hypot(...d);
          origin = drawn.origin[0]!;
          direction = [d[0] / l, d[1] / l, d[2] / l];
          ray = { origin, forward: drawn.forward, perspective: 1, far: drawn.far[0]! };
        } else {
          const r = vdbFrameShadowMapRay(vdbMat4Invert(drawn.viewProjection[layer]!), drawn.origin[layer]!, drawn.perspective, [s * 2 - 1, 1 - t * 2]);
          origin = r.origin;
          direction = r.direction;
          ray = { origin: drawn.origin[layer]!, forward: drawn.forward, perspective: drawn.perspective ? 1 : 0, far: drawn.far[layer]! };
        }
        if (MUTATE === "map-far") ray = { ...ray, far: ray.far * 1.01 };
        const texel = vdbFrameShadowMapTexel(extinction, origin, direction, box, steps, ray, SPECTRAL);
        const cpu = texel.map;
        const i = ((layer * SIZE + y) * SIZE + x) * 4;
        const gpu = [mapData[i]!, mapData[i + 1]!, mapData[i + 2]!, mapData[i + 3]!];
        if (cpu[3] > 1e-3) shadowed++;
        // K6.4: the grey map (the channel mean) and the rgb twin
        if (rgbData) compare(stats, [layer, x, y], [...gpu, rgbData[i]!, rgbData[i + 1]!, rgbData[i + 2]!, rgbData[i + 3]!], [...cpu, ...texel.spectral!], 2, 2 ** -20);
        else compare(stats, [layer, x, y], gpu, cpu, 2, 2 ** -20);
      }
  result.stats = stats;

  // (b) the receivers through the drawn view, at points on a ground plane below the volumes and inside them
  const rand = rng(11);
  const rows: number[] = [];
  const points: { world: VDBFrameVec3; depth: number }[] = [];
  const viewCpu = {
    kind: light === "dir" ? 0 : light === "spot" ? 1 : 2,
    viewProjection: drawn.viewProjection,
    origin: drawn.origin as VDBFrameVec3[],
    far: drawn.far,
    forward: drawn.forward as VDBFrameVec3,
    perspective: drawn.perspective,
    breaks: drawn.breaks,
    cascadeCount: drawn.cascadeCount,
    size: SIZE,
    enabled: map.enabled,
  };
  while (points.length < 1024) {
    const world: VDBFrameVec3 = points.length % 2 ? [rand() * 5 - 2.5, -1.4, rand() * 5 - 2.5] : [rand() * 3 - 1.5, rand() * 2 - 1, rand() * 3 - 1.5];
    if (light === "point") {
      const f = vdbFrameCubeFaceUv([world[0] - drawn.origin[0]![0], world[1] - drawn.origin[0]![1], world[2] - drawn.origin[0]![2]]);
      const m = 1.5 / SIZE;
      if (f.s < m || f.s > 1 - m || f.t < m || f.t > 1 - m) continue;
    }
    const v = vdbMat4Vec4(view, [...world, 1]);
    points.push({ world, depth: -v[2]! });
    rows.push(...world, -v[2]!);
  }
  const gpuRows = await runRowProbe(
    device,
    vdbVolumeShadowProbeWgsl(light === "point", !!rgbData),
    "vdbVolumeShadowProbeCs",
    map.view,
    map.texture.createView({ dimension: light === "point" ? "cube" : "2d-array" }),
    new Float32Array(rows),
    light === "point" ? "cube" : "2d-array",
    map.rgbTexture ? map.rgbTexture.createView({ dimension: light === "point" ? "cube" : "2d-array" }) : null,
  );
  const rstats = newStats("|d| ≤ 1e-3 (receiver transmittance vs vdbFrameVolumeShadowLookup on the read-back map; SwiftShader filters f16 texels in f32)");
  let receiverShadowed = 0;
  const viewForCpu = MUTATE === "receiver-far" ? { ...viewCpu, far: viewCpu.far.map((f) => f * 1.01) } : viewCpu;
  points.forEach((p, i) => {
    const depth = MUTATE === "receiver-layer" ? p.depth * 3 : p.depth;
    if (rgbData) {
      // K6.4: the rgb receivers on the read-back map and its twin
      const cpu = vdbFrameVolumeShadowLookupRgb(viewForCpu, p.world, depth, (layer, s, t) => bilinearLayer(mapData, SIZE, layer, s, t), (layer, s, t) => bilinearLayer(rgbData, SIZE, layer, s, t));
      if (Math.min(...cpu) < 0.999) receiverShadowed++;
      compareScaled(rstats, [i], [gpuRows[i * 4]!, gpuRows[i * 4 + 1]!, gpuRows[i * 4 + 2]!], cpu, 1e-3, 1);
      return;
    }
    const cpu = vdbFrameVolumeShadowLookup(viewForCpu, p.world, depth, (layer, s, t) => bilinearLayer(mapData, SIZE, layer, s, t));
    if (cpu < 0.999) receiverShadowed++;
    compareScaled(rstats, [i], [gpuRows[i * 4]!], [cpu], 1e-3, 1);
  });
  result.receiverStats = rstats;

  // (c) the redraw: nothing changed → no piece; the light moved → one piece (the drawn view moves with it)
  enc = device.createCommandEncoder();
  renderer.update(enc, frame(1));
  device.queue.submit([enc.finish()]);
  const same = { ...renderer.redrawStats.volumeShadows };
  enc = device.createCommandEncoder();
  renderer.update(enc, frame(2, 0.05));
  device.queue.submit([enc.finish()]);
  const moved = { ...renderer.redrawStats.volumeShadows };
  result.shadow = { light, layers, shadowed, receiverShadowed, same, moved, cascades: drawn.cascadeCount, enabled: map.enabled };
  renderer.dispose();
  scene.dispose();
}

/**
 * `?probe=emission` (K6.5; `&source=`, `&cascades=`, `&hook=1`): the emission light's kernels on volume B (emission
 * channel; 'planck' colour, or a user WGSL hook) and their twins: (a) the 16 direction texels vs
 * `vdbFrameEmissionDirectionTexel` with the CPU samplers and the LUT colour; (b) the reduce vs `vdbFrameEmissionReduce`
 * on the read-back directions; (c) every probe vs `vdbFrameEmissionProbe` on the read-back emitter; (d) the receiver
 * `vdbEmissionIrradiance` vs `vdbFrameEmissionLookupWith` + `vdbFrameEmissionIrradiance` on the read-back stack; (e) a
 * second identical update draws nothing. `&hook=1` also checks that bad hooks throw VDB_BAD_WGSL naming the line.
 */
async function probeEmission(device: GPUDevice): Promise<void> {
  const kind = params.get("source") === "sparse" ? "sparse" : "dense";
  const cascades = Number(params.get("cascades") ?? 1);
  const hooked = params.get("hook") === "1";
  const [GW, GH, GD] = [24, 16, 12];
  const RES = 8;
  const STEPS = 12;
  const scene = await probeScene(device, { kind, groups: 2, mips: true });
  const settings = { lighting: "volume" as const, width: GW, height: GH, depth: GD, subSteps: 8, temporal: false, jitter: false, multipleScattering: true, srgbBlending: false };
  const renderer = vdbCreateFrameRenderer(device, { settings });
  const HOOK = "// a user colour\nfn vdbUserEmissionColor(t: f32, temperature: f32) -> vec3f {\n  return vec3f(t, 1.0 - 0.5 * t, temperature / 3000.0);\n}\n";
  const exponent = 1.39;
  const color = hooked ? { wgsl: HOOK } : ({ spectrum: "soot", exponent } as const);
  const pB: Partial<VDBFrameVolumeParams> = { matrixWorld: compose([0.7, 0.25, -0.3], -0.3, [1.8, 1.5, 1.7]), extinction: 3, absorbance: 0.8, mipmaps: true, emissiveIntensity: 2, temperatureRange: [500, 3000], emissionColor: color };
  renderer.addVolume(scene.slots[0]!, { matrixWorld: compose([0, 0, 0], 0.4, [2, 1.6, 2.2]), extinction: 4, mipmaps: true });
  const b = renderer.addVolume(scene.slots[1]!, pB);
  const hookErrors: string[] = [];
  if (hooked) {
    await renderer.prepare();
    for (const bad of [
      "fn emissionColour(t: f32, temperature: f32) -> vec3f { return vec3f(t); }",
      "fn vdbUserEmissionColor(t: f32, temperature: f32) -> vec3f {\n  let k = t;\n  return k;\n}\n",
      "fn vdbUserEmissionColor(t: f32) -> vec3f {\n  return vec3f(t);\n}\n",
    ]) {
      try {
        await vdbValidateEmissionHook(device, bad);
        hookErrors.push("no error");
      } catch (e) {
        hookErrors.push(`${(e as { code?: string }).code}: ${(e as Error).message}`);
      }
    }
  }
  const eyeWorld = lookAt([3.2, 1.6, 4.4], [0.2, 0, 0]);
  const view = vdbMat4Invert(eyeWorld);
  const projection = perspective(0.75, GW / GH, 0.1, 100);
  const emissionLight = { resolution: RES, cascades, steps: STEPS, range: 3, distance: 3 };
  const frame = (frameId: number) => ({ frameId, camera: { view, projection, near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [GW, GH] as [number, number], canvas: [GW, GH] as [number, number] }, lights: PROBE_LIGHTS, emissionLight });
  let enc = device.createCommandEncoder();
  renderer.update(enc, frame(0));
  device.queue.submit([enc.finish()]);
  const probes = renderer.outputs.emissionProbes;
  if (!probes || probes.state.emitters !== 1) throw new Error(`emission probes: ${JSON.stringify(probes?.state)}`);
  const E = vdbFrameRendererEmission(renderer);
  const directions = floats(await readTexture(device, E.directions!, [32, E.slots, 1], 16));
  const emitterTex = floats(await readTexture(device, E.emitters!, [2, E.slots, 1], 16));
  const stack: VDBFrameTexture3d = { data: halves(await readTexture(device, probes.texture, probes.layout.size, 8)), size: probes.layout.size as [number, number, number], channels: 4 };

  // (a) the direction pass
  const r = twinRecord(b, scene.samplers[1]!, { localToView: vdbMat4Multiply(view, b.params.matrixWorld), viewToLocal: vdbMat4Invert(vdbMat4Multiply(view, b.params.matrixWorld)), worldToLocal: vdbMat4Invert(b.params.matrixWorld) }, [0, 0, 0, 0], { first: 0, count: 0 }, 0.8);
  const row = vdbFrameEmissionLutRow(exponent);
  const colorOf = MUTATE === "emission-color" ? null : hooked ? (t: number, temperature: number): VDBFrameVec3 => [t, 1 - 0.5 * t, temperature / 3000] : (_t: number, temperature: number) => vdbFrameEmissionLutColor(row, temperature);
  const bounds = vdbFrameEmitterBounds(b.params.matrixWorld);
  const maxTexels = Math.max(...r.volume.texels);
  const emitter = {
    sampleExtinction: (local: VDBFrameVec3, lod: number) => extinctionAt(r, local, lod),
    sampleEmission: (local: VDBFrameVec3, lod: number) => emissionAt(r, local, lod, colorOf),
    getLod: (size: number) => (r.mipmaps ? Math.max(0, Math.log2(size * maxTexels)) : 0),
    worldToLocal: r.worldToLocal,
    center: bounds.center,
    radius: bounds.radius,
    worldScale: r.worldScale,
    absorbance: r.absorbance,
    steps: MUTATE === "emission-direction" ? STEPS + 1 : STEPS,
  };
  const cpuTexels = Array.from({ length: 16 }, (_, i) => vdbFrameEmissionDirectionTexel(emitter, i));
  const scale = Math.max(...cpuTexels.flatMap((t) => [...t.intensity.slice(0, 3), ...t.center.slice(0, 3).map(Math.abs), t.center[3]]));
  const dstats = newStats("rel 1e-3 of the texel set's largest value (rgba32float direction texels vs vdbFrameEmissionDirectionTexel; SwiftShader's ~12-bit division moves the box segments by ~2.4e-4)");
  const gpuTexels = Array.from({ length: 16 }, (_, i) => ({ intensity: [0, 1, 2, 3].map((k) => directions[i * 4 + k]!) as VDBFrameVec4, center: [0, 1, 2, 3].map((k) => directions[(16 + i) * 4 + k]!) as VDBFrameVec4 }));
  cpuTexels.forEach((t, i) => {
    compareScaled(dstats, [i, 0], gpuTexels[i]!.intensity, t.intensity, 1e-3, scale);
    compareScaled(dstats, [i, 1], gpuTexels[i]!.center, t.center, 1e-3, scale);
  });
  result.stats = dstats;

  // (b) the reduce on the read-back directions
  const reduced = vdbFrameEmissionReduce(gpuTexels);
  if (MUTATE === "emission-reduce") reduced.intensity[0] *= 1.001;
  const restats = newStats("rel 1e-5 (rgba32float emitter vs vdbFrameEmissionReduce on the read-back directions)");
  compareScaled(restats, [0], [0, 1, 2, 3].map((k) => emitterTex[k]!), reduced.intensity, 1e-5, 1e-12);
  compareScaled(restats, [1], [0, 1, 2, 3].map((k) => emitterTex[4 + k]!), reduced.center, 1e-5, 1);
  result.reduceStats = restats;

  // (c) every probe from the read-back emitter
  const light = { intensity: [0, 1, 2, 3].map((k) => emitterTex[k]!) as VDBFrameVec4, center: [0, 1, 2, 3].map((k) => emitterTex[4 + k]!) as VDBFrameVec4 };
  if (MUTATE === "emission-probe") light.intensity[3] *= 1.2;
  const state = probes.state;
  const pstats = newStats("2 f16 ulp (rgba16float probe stack vs vdbFrameEmissionProbe on the read-back emitter)");
  const at = (t: VDBFrameTexture3d, p: readonly number[]) => {
    const i = (p[0]! + (p[1]! + p[2]! * t.size[1]) * t.size[0]) * 4;
    return [t.data[i]!, t.data[i + 1]!, t.data[i + 2]!, t.data[i + 3]!];
  };
  for (let cc = 0; cc < state.count; cc++)
    for (let z = 0; z < RES; z++)
      for (let y = 0; y < RES; y++)
        for (let x = 0; x < RES; x++) {
          const world = [0, 1, 2].map((k) => state.min[cc]![k]! + (([x, y, z][k]! + 0.5) / RES) * state.size[cc]![k]!) as VDBFrameVec3;
          const cpu = vdbFrameEmissionProbe(world, [light]);
          for (let k = 0; k < 3; k++) {
            const o = probes.layout.origins[3 * cc + k]!;
            compare(pstats, [cc, k, x, y, z], at(stack, [o[0] + x, o[1] + y, o[2] + z]), cpu[k]!, 2, 2 ** -20);
          }
        }
  result.probeStats = pstats;

  // (d) the receiver on the read-back stack, at points around the volumes and past the grid
  const gridLayout: VDBFrameGridLayout = { count: state.count, resolution: state.resolution, columns: 1, atlasSize: [1, 1], gridMin: state.min as VDBFrameVec3[], gridSize: state.size as VDBFrameVec3[], gridVoxel: state.size.map((s) => s.map((v) => v / state.resolution) as VDBFrameVec3) };
  const rand = rng(5);
  const rows: number[] = [];
  const pts: { world: VDBFrameVec3; normal: VDBFrameVec3 }[] = [];
  for (let i = 0; i < 512; i++) {
    const spread = i % 4 === 0 ? 30 : 6;
    const world: VDBFrameVec3 = [(rand() - 0.5) * spread, (rand() - 0.5) * spread, (rand() - 0.5) * spread];
    const n0: VDBFrameVec3 = [rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...n0);
    const normal: VDBFrameVec3 = [n0[0] / l, n0[1] / l, n0[2] / l];
    pts.push({ world, normal });
    rows.push(...world, 0, ...normal, 0);
  }
  const gpuRows = await runRowProbe(device, vdbEmissionIrradianceProbeWgsl(), "vdbEmissionIrradianceProbeCs", probes.grid, probes.texture.createView({ dimension: "3d" }), new Float32Array(rows), "3d");
  const cpuE = pts.map((p) => {
    const look = vdbFrameEmissionLookupWith((cc, k, uvw) => vdbFrameStackSample(stack, probes.layout.origins[3 * cc + k]!, state.resolution, uvw), gridLayout, state.center as VDBFrameVec3, p.world);
    return vdbFrameEmissionIrradiance(look.probe, p.normal, MUTATE === "emission-irradiance" ? look.falloff * look.falloff : look.falloff);
  });
  const escale = Math.max(...cpuE.flat());
  const istats = newStats("rel 1e-4 of the largest irradiance (vdbEmissionIrradiance vs vdbFrameEmissionLookupWith on the read-back stack)");
  cpuE.forEach((e, i) => compareScaled(istats, [i], [gpuRows[i * 8]!, gpuRows[i * 8 + 1]!, gpuRows[i * 8 + 2]!], e, 1e-4, escale * 1e-2));
  result.irradianceStats = istats;

  // (e) nothing changed: no direction pass, no probes
  enc = device.createCommandEncoder();
  renderer.update(enc, frame(1));
  device.queue.submit([enc.finish()]);
  result.emission = { state: JSON.parse(JSON.stringify(state)), first: probes.lastUpdate, second: { ...renderer.outputs.emissionProbes!.lastUpdate }, hookErrors, outside: pts.filter((p) => p.world.some((v) => Math.abs(v) > 12)).length };
  renderer.dispose();
  scene.dispose();
}

const COMPILE_HOOK = "fn vdbUserEmissionColor(t: f32, temperature: f32) -> vec3f {\n  return vec3f(t, 0.5, temperature * 1e-4);\n}\n";

async function probeCompile(device: GPUDevice): Promise<void> {
  const vol = synthDense([8, 8, 8], 3, { albedo: true, mask: true, emission: true, mips: true });
  const plain = synthDense([8, 8, 8], 4, { mips: false });
  // K6.1d / K6.2: the sparse source (K6.7) with every channel, and the 'frame' lighting kernels
  const fx = await sparseFixture(device);
  const sparse = vdbSparseSource(fx.pool, { types: ["float"], maxVolumes: 8, label: "k6 compile" });
  sparse.volume({ density: fx.ids.d2, mask: fx.ids.m, albedo: fx.ids.r, emission: fx.ids.e }, { image: fx.images.get(fx.ids.d2)! });
  // K6.4 `&spectral=1`: the spectral variants only (the gathers (volume) and 'frame', the spectral shadow
  // grid, transmittance, environment grid, shadow map and resolve in both alpha prefix formats the device has)
  const spectralSpecs = [
    ...[vdbDenseSource(device, vol), vdbDenseSource(device, plain), sparse].flatMap((s) => [
      ...[false, true].map((multi) => vdbFrameGatherSpec(s, { multi, spectral: true })),
      ...[false, true].map((multi) => vdbFrameGatherSpec(s, { multi, lighting: "frame", spectral: true })),
      ...[false, true].map((multi) => vdbFrameGridDensitySpec(s, { multi, spectral: true })),
    ]),
    vdbFrameTransmittanceSpec({ spectral: true }),
    // K7.4a: spectral 'mlp' (the network per channel), both evaluators
    vdbFrameTransmittanceSpec({ scattering: "mlp", spectral: true }),
    vdbFrameTransmittanceSpec({ scattering: "mlp-packed", spectral: true }),
    // K7.4a-3: spectral 'multi-scale' (the lookup per channel)
    vdbFrameTransmittanceSpec({ scattering: "multi-scale", spectral: true }),
    vdbFrameEnvironmentGridSpec({ spectral: true }),
    vdbFrameVolumeShadowSpec({ spectral: true }),
    ...[false, true].flatMap((temporal) => (["rgba16float", ...(device.features.has("texture-formats-tier1") ? (["rg16float"] as const) : [])] as const).map((alphaFormat) => vdbFrameResolveSpec({ temporal, spectral: true, alphaFormat }))),
  ];
  const greySpecs = [
    ...[vdbDenseSource(device, vol), vdbDenseSource(device, plain), sparse].flatMap((s) => [
      ...[false, true].map((multi) => vdbFrameGatherSpec(s, { multi })),
      ...[false, true].map((multi) => vdbFrameGatherSpec(s, { multi, lighting: "frame" })),
      ...[false, true].map((multi) => vdbFrameGridDensitySpec(s, { multi })),
    ]),
    vdbFrameTransmittanceSpec(),
    // K6.3: the scattered-light variants and the 'mlp' feature mips
    vdbFrameTransmittanceSpec({ scattering: "mlp" }),
    // K6.Na: the packed MLP evaluator
    vdbFrameTransmittanceSpec({ scattering: "mlp-packed" }),
    vdbFrameTransmittanceSpec({ scattering: "multi-scale" }),
    vdbFrameGridMipSpec({ first: true }),
    vdbFrameGridMipSpec({ first: false }),
    vdbFrameResolveSpec({ temporal: false }),
    vdbFrameResolveSpec({ temporal: true }),
    vdbFrameChunkProbeSpec(),
    // K6.2b: the environment kernels
    vdbFrameEnvPrefilterSpec("equirect"),
    vdbFrameEnvPrefilterSpec("cube"),
    vdbFrameEnvBlurSpec(),
    vdbFrameEnvReduceSpec(),
    vdbFrameEnvironmentGridSpec(),
    // K6.5: the shadow map kernel, the emission kernels (dense and sparse sources with emission, with a user hook)
    vdbFrameVolumeShadowSpec(),
    vdbFrameEmissionReduceSpec(),
    vdbFrameEmissionProbeSpec(),
    ...[vdbDenseSource(device, vol), sparse].flatMap((s) => [
      vdbFrameEmissionDirectionSpec(s, {}),
      vdbFrameEmissionDirectionSpec(s, { hook: COMPILE_HOOK }),
      vdbFrameGatherSpec(s, { multi: true, hook: COMPILE_HOOK }),
      vdbFrameGatherSpec(s, { multi: true, lighting: "frame", hook: COMPILE_HOOK }),
    ]),
  ];
  const specs = SPECTRAL ? spectralSpecs : greySpecs;
  const errors: string[] = [];
  // `&only=`: compile the specs whose label contains it (diagnostics); per-spec seconds in result.compileSeconds
  const only = params.get("only");
  const seconds: Record<string, number> = {};
  for (const spec of only ? specs.filter((s) => s.label.includes(only)) : specs) {
    const t0 = performance.now();
    device.pushErrorScope("validation");
    const module = device.createShaderModule({ code: spec.code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) if (m.type === "error") errors.push(`${spec.label}: ${m.lineNum}:${m.linePos} ${m.message}`);
    try {
      await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: spec.groups.map((g) => device.createBindGroupLayout(g)) }),
        compute: { module, entryPoint: spec.entryPoint },
      });
    } catch (e) {
      errors.push(`${spec.label}: ${String(e)}`);
    }
    const e = await device.popErrorScope();
    if (e) errors.push(`${spec.label}: ${e.message}`);
    seconds[spec.label] = (performance.now() - t0) / 1000;
    console.log(`k6 compile ${spec.label}: ${seconds[spec.label]!.toFixed(1)} s`);
  }
  let variants = specs.length;
  for (const depth of ["depth", "r32float"] as const)
    for (const [srgb, spectral] of SPECTRAL ? ([[false, true], [true, true]] as const) : ([[false, false], [true, false]] as const)) {
      const spec = vdbFrameCompositeSpec({ colorFormat: "rgba16float", depth, srgb, spectral });
      variants++;
      device.pushErrorScope("validation");
      const module = device.createShaderModule({ code: spec.code });
      const info = await module.getCompilationInfo();
      for (const m of info.messages) if (m.type === "error") errors.push(`${spec.label}: ${m.lineNum}:${m.linePos} ${m.message}`);
      try {
        await device.createRenderPipelineAsync({
          layout: device.createPipelineLayout({ bindGroupLayouts: spec.groups.map((g) => device.createBindGroupLayout(g)) }),
          vertex: { module, entryPoint: spec.vertexEntryPoint },
          fragment: { module, entryPoint: spec.fragmentEntryPoint, targets: [...spec.targets] },
        });
      } catch (e) {
        errors.push(`${spec.label}: ${String(e)}`);
      }
      const e = await device.popErrorScope();
      if (e) errors.push(`${spec.label}: ${e.message}`);
    }
  result.compile = { variants, errors, seconds };
}

async function main(): Promise<void> {
  root.textContent = "";
  const warn = console.warn.bind(console);
  console.warn = (...a: unknown[]) => {
    result.warnings.push(a.map(String).join(" "));
    warn(...a);
  };
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  // K6.4 `?tier1=1`: the rg16float alpha prefix (texture-formats-tier1) when the adapter has it
  const tier1 = params.get("tier1") === "1" && adapter.features.has("texture-formats-tier1");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter), ...(tier1 ? { requiredFeatures: ["texture-formats-tier1" as GPUFeatureName] } : {}) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkWgslPatch = patchWgsl(device);
  if (SCENE) await runRawScene(device, SCENE, params, result);
  else if (PROBE === "view") await probeView(device);
  else if (PROBE === "gather") await probeGather(device);
  else if (PROBE === "resolve") await probeResolve(device);
  else if (PROBE === "integrate") await probeIntegrate(device);
  else if (PROBE === "compile") await probeCompile(device);
  else if (PROBE === "frame") await probeFrame(device);
  else if (PROBE === "environment") await probeEnvironment(device);
  else if (PROBE === "shadow") await probeShadow(device);
  else if (PROBE === "emission") await probeEmission(device);
  else throw new Error(`unknown ?probe=${PROBE}`);
  checkWgslPatch();
  await device.queue.onSubmittedWorkDone();
  const s = result.stats;
  if (s) log(`${PROBE}${MUTATE !== "none" ? ` (mutate ${MUTATE})` : ""}: ${s.compared} texels (${s.covered} non-zero), max ${s.maxUlp.toFixed(2)} f16 ulp, ${s.over} over ${s.bound}`, s.over === 0 ? "ok" : "fail");
  if (result.compile) log(`compile: ${result.compile.variants} variants, ${result.compile.errors.length} errors\n${result.compile.errors.join("\n")}`, result.compile.errors.length ? "fail" : "ok");
  if (result.scene) log(`scene ${result.scene.name} (${result.scene.lighting}, ${result.scene.source}, ${result.scene.placement}): ${result.width}x${result.height}, ${result.scene.nonBackground} volume px, repeat identical ${result.scene.inPageIdentical}, second-update builds ${result.scene.secondBuilds}`, result.scene.inPageIdentical && result.scene.secondBuilds === 0 ? "ok" : "fail");
  if (result.builds) log(`builds: ${result.builds.first} in the first update, ${result.builds.second} in the second`, result.builds.second === 0 ? "ok" : "fail");
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
