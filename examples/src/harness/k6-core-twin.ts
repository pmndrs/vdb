/**
 * K6.1 CPU twins of the core frame kernels, assembled from the tools/frame twins (f64): the gather kernel's
 * per-froxel work (his inject pass on the dense source's CPU sampler, then the 'mixture' / 'over' combine),
 * the resolve kernel's temporal blend and column scan, and the composite's two taps. `mutate` flips one term
 * so the probe must fail (fail-before, CLAUDE.md "correctness before timing").
 */
import {
  sampleWvdbDenseTexture,
  vdbFrameBoxSteps,
  vdbFrameDistanceFade,
  vdbFrameFroxel,
  vdbFrameGatherFroxel,
  vdbFrameInjectSlice,
  vdbFrameIntegratePrefix,
  vdbFrameIsotropicDiffusion,
  vdbFrameNoise,
  vdbFrameOctavesOff,
  vdbFrameRand3,
  vdbFrameReproject,
  vdbFrameScanColumn,
  vdbFrameShadowMarch,
  vdbFrameShadowedLightColor,
  vdbFrameShadowTotal,
  vdbFrameTwoSidedDiffusion,
  vdbFrameSliceCoord,
  vdbFrameTemporalFroxel,
  vdbFrameViewPosition,
  vdbMat4Point,
  vdbShIrradianceAt,
  vdbFrameEnvironmentIrradiance,
  vdbFrameSpectralInjectSlice,
  vdbFrameSpectralShadowMarch,
  vdbFrameSpectralShadowTotal,
  vdbFrameSpectralShadowedLight,
  vdbFrameGatherFroxelSpectral,
  type VDBFrameSpectralVolumeFroxel,
  vdbFrameAmbientIrradiance,
  vdbFrameAmbientPairTotals,
  vdbFrameAmbientVisibility,
  vdbFrameSpectralAmbientPairTotals,
  vdbFrameSpectralAmbientVisibility,
  vdbFrameAmbientDipoleMatrix,
  vdbFrameAmbientPhaseFactor,
  vdbFramePhaseLobes,
  vdbFrameMsExitFactor,
  type VDBFrameEnvironmentGpuResult,
  type VDBFrameVec2,
  type VDBFrameVec3,
  type VDBFrameVec4,
  type VDBFrameVolumeFroxel,
  type WvdbDenseVolume,
} from "../../../packages/vdb/src/tools/internal.js";

type V3 = VDBFrameVec3;
type V4 = VDBFrameVec4;

/** The terms `?mutate=` can break (each probe's spec checks one fails). */
export type TwinMutation =
  | "none"
  | "mix"
  | "phase"
  | "extinction"
  | "fade"
  | "scan-stop"
  | "temporal-clamp"
  | "coverage"
  | "taps"
  // K6.1d: the shadow march skips samples past the HDDA cell end (WGSL patch, not a twin term)
  | "skip"
  // K6.2 'frame' lighting
  | "grid-absorbance"
  | "grid-lod"
  | "diffusion"
  | "slots"
  | "sky"
  // K7.15: the twin skips the sky up / down marches although the renderer marched them
  | "sky-skip"
  | "partials"
  // K6.5 volume shadow maps and receivers; emission kernels and colour
  | "map-steps"
  | "map-far"
  | "receiver-far"
  | "receiver-layer"
  | "emission-direction"
  | "emission-color"
  | "emission-reduce"
  | "emission-probe"
  | "emission-irradiance"
  // K6.2b environment
  | "env-area"
  | "env-blur"
  | "env-sh"
  | "env-seeds"
  | "env-slot"
  | "env-grid"
  | "env-outward"
  | "env-lights"
  // K6.Q1 shadowed ambient: one pair fewer; no occlusion (V = 1)
  | "ao-pairs"
  | "ao"
  // K6.Q1a: spectral ambient pairs read as grey (the green channel's totals); K6.Q1b: the probe's sky up / down terms dropped;
  // K6.Q1c: the twins' ring turned by the frame's jitter (K6.Q1a's ring; the renderer's is fixed)
  | "ao-grey"
  | "probe-term"
  | "ao-ring"
  // K6.Q1c: the phase weight of the ambient dipole dropped (the isotropic visibility); applied to diffusion totals in mode 1
  | "ao-phase"
  | "ao-phase-ms"
  // K6.3 phase and multiple scattering
  | "mie"
  | "octaves"
  | "two-sided"
  // K7.4b-a: the transmittance twins without the internal diffusionBeam (?beam=1)
  | "beam"
  | "mlp-mip"
  | "mlp-weights"
  | "mlp-depth"
  // K6.Nb: the twin reads 'grid' reaches while the kernel runs `?mlpReach=world` (and the other way round)
  | "mlp-reach"
  // K7.4d-a: the twin reads the K6.3 chain while the kernel runs the cubic one (?mlpFeatures=cubic on non-cubic voxels)
  | "mlp-cubic"
  // K6.Nb `?mlpExtra=g`: the twin's anisotropy input off by 0.3; K6.Nb2 `?mlpExtra=phase`: its g2 input off by 0.3
  | "mlp-g"
  | "mlp-phase"
  // K7.4a spectral 'mlp': the twin feeds every channel the green channel's features and depth (a grey network)
  | "mlp-channel"
  | "ms-edge"
  | "ms-levels"
  // K6.3a: the twin reads the plain levels (offset 0) where the kernel reads the paper's (offset 1), or the reverse
  | "ms-sigma"
  | "ms-beam"
  // K7.4b-a3: the twins keep the default beam ramp (0.75)
  | "beam-ramp"
  | "ms-beam-ramp"
  // K7.4b-a4: the twins keep the ramp top 1; the kernels ignore the top code (march and lookup)
  | "beam-top"
  | "wgsl-beam-top"
  // K7.4b-a6: the twins keep the depth factor off; the kernels ignore the depth code (march, lookup)
  | "beam-depth"
  | "wgsl-beam-depth"
  | "wgsl-ms-beam-depth"
  | "wgsl-beam-ramp"
  | "wgsl-ms-beam-ramp"
  // K7.4a-3 spectral 'multi-scale': the twin feeds every channel's lookup the green channel's levels (a grey lookup)
  | "ms-channel"
  // K6.5b host occluder maps: the twin without them, the transmittance's scattered part unoccluded, one texel
  | "occluder"
  | "occluder-scattered"
  | "occluder-filter"
  // K6.4 spectral: the twin ignores the volume's extinction spectrum; swaps a slot group's entries; the resolve / composite
  // use the green alpha for every channel; grey absorption (luminance) in the spectral shadow grid
  | "spectrum"
  | "spectral-pack"
  | "spectral-alpha"
  | "spectral-absorption"
  // K6.10a: WGSL patches of the kernel under test (k6-core.ts WGSL_PATCHES), not twin terms: the twin stays exact
  | "wgsl-gather-extinction"
  | "wgsl-gather-phase"
  | "wgsl-resolve-order"
  // K6.Na: the packed MLP evaluator's input chunk turned (WGSL patch)
  | "wgsl-mlp-packed"
  // K6.Nb: the kernel's level shift dropped (feature level k reads mip level k at the 'world' reach)
  | "wgsl-mlp-reach"
  // K6.Nb: the kernel's anisotropy inputs left at 0; K6.Nb2: its third (w) only
  | "wgsl-mlp-g"
  | "wgsl-mlp-phase"
  // K7.4a: the spectral kernel's networks all read the green channel's voxel features
  | "wgsl-mlp-channel"
  // K7.4a: the spectral kernel without the network (diffusion totals, the pre-K7.4a spectral 'mlp')
  | "wgsl-mlp-spectral-off"
  // K7.4c: the twins exit the scattered light isotropically (his) while the kernel runs `?msExit=dipole|hg`; the WGSL
  // patch halves the kernel's forward lobe g (WGSL_PATCHES)
  | "ms-exit"
  | "wgsl-ms-exit"
  // K7.4a-2 `?msExit=hg-chroma`: the kernel returns the whole 'hg' factor (not its ratio to green)
  | "wgsl-ms-exit-chroma";

/** The source as the twin reads it: the `vdbSrc*` functions on the CPU (uvw already offset and wrapped). */
export interface TwinSampler {
  /** `vdbSrcTexels`: voxels across the source box. */
  texels: V3;
  /** `vdbSrcLodLevels`. */
  levels: number;
  /** The source compiles the emission channel (else `vdbFrameEmission` is 0). */
  hasEmission: boolean;
  density(uvw: V3, lod: number): number;
  /** Issue #2 step 2: `vdbSrcDensityStochastic` (sparse: one voxel at lod 0; default: `density`). */
  densityStochastic?(uvw: V3, lod: number, xi: V3): number;
  mask(uvw: V3, lod: number): number;
  albedo(uvw: V3, lod: number): V3;
  emission(uvw: V3, lod: number): number;
}

/** A dense `.wvdb` volume's sampler (`vdbDenseSource`). */
export function denseSampler(vol: WvdbDenseVolume): TwinSampler {
  return {
    texels: [...vol.dimensions] as V3,
    levels: vol.density.mip?.levels ?? 0,
    hasEmission: !!vol.emission,
    density: (uvw, lod) => sampleWvdbDenseTexture(vol.density, uvw, lod),
    mask: (uvw, lod) => (vol.mask ? sampleWvdbDenseTexture(vol.mask, uvw, lod) : 1),
    albedo: (uvw, lod) => (vol.albedo ? ([0, 1, 2].map((c) => sampleWvdbDenseTexture(vol.albedo!, uvw, lod, c)) as V3) : [1, 1, 1]),
    emission: (uvw, lod) => (vol.emission ? sampleWvdbDenseTexture(vol.emission, uvw, lod) : 0),
  };
}

/** One volume as the gather kernel sees it (the renderer's packed record, in f64). */
export interface TwinVolume {
  volume: TwinSampler;
  rect: [number, number, number, number];
  first: number;
  count: number;
  viewToLocal: ArrayLike<number>;
  localToView: ArrayLike<number>;
  worldToLocal: ArrayLike<number>;
  densityScale: number;
  densityCutoff: number;
  extinction: number;
  worldScale: number;
  absorbance: number;
  opacity: number;
  baseColor: V3;
  scatterColor: V3;
  offset: V3;
  wrap: 0 | 1 | 2;
  phase: V4;
  phaseSpectrum: V3;
  multipleScattering: number;
  lights: number;
  shadowSteps: number;
  mipmaps: boolean;
  levels: number;
  emissiveIntensity: number;
  temperatureRange: [number, number];
  /** K6.4: the extinction scale of each channel (spectral; default 1, 1, 1). */
  extinctionSpectrum?: V3;
  /** K6.10b: the volume's emission colour (t, temperature) → rgb, a LUT row or a hook's twin (default white). */
  emissionColor?: ((t: number, temperature: number) => V3) | null;
  /** Issue #2 step 2: the record index (`vi`; the stochastic filter's key). */
  index?: number;
}

/** The frame values the gather kernel reads. */
export interface TwinFrame {
  grid: V3;
  columns: number;
  range: VDBFrameVec2;
  projectionInverse: ArrayLike<number>;
  cameraWorld: ArrayLike<number>;
  jitter: number;
  fadeRadius: number;
  subSteps: number;
  ambient: V3;
  probe: V3[];
  hemi: { sky: V3; ground: V3; up: V3 }[];
  /** Packed like the uniforms: position (w kind), colour (w penumbra cos), spot (xyz target → light, w cone cos). */
  lights: { position: V4; color: V4; spot: V4 }[];
  /** K6.2b: the environment buffer (read back): its lights, or the 'outward' SH. */
  environment?: VDBFrameEnvironmentGpuResult;
  /** K6.3: octaves (count, a, b, c; count 0 off) and 'two-sided' (scene lights also march away from the light). */
  octaves?: V4;
  twoSided?: boolean;
  /** K6.5b: the host occluder visibility of light `index` (record order) at a world position. */
  occluder?: ((index: number, world: V3) => number) | null;
  /**
   * K6.Q1 shadowed ambient: the pairs' upper directions (world; [0] the sky) and each march's steps (0: the volume's);
   * K6.Q1c `phase` the dipole phase weight's mode (0 isotropic, 1 not on diffusion totals, 2 always; default 0).
   */
  ambientOcclusion?: { directions: V3[]; steps: number; phase?: 0 | 1 | 2 } | null;
  /** Issue #2 step 2: the stochastic density filter in the slice march, with the frame seed (the frame id). */
  stochastic?: { seed: number } | null;
  /** K7.4c (internal `msExit`): the exit code of the scene lights' scattered part (0 isotropic, 1 dipole, 2 hg). */
  msExit?: number;
}

const sub = (a: readonly number[], b: readonly number[]): V3 => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
const add = (a: readonly number[], b: readonly number[]): V3 => [a[0]! + b[0]!, a[1]! + b[1]!, a[2]! + b[2]!];
const scale = (a: readonly number[], s: number): V3 => [a[0]! * s, a[1]! * s, a[2]! * s];
const mul3 = (a: readonly number[], b: readonly number[]): V3 => [a[0]! * b[0]!, a[1]! * b[1]!, a[2]! * b[2]!];
const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
const len = (a: readonly number[]) => Math.hypot(a[0]!, a[1]!, a[2]!);
const norm = (a: readonly number[]): V3 => scale(a, 1 / len(a));
const mix3 = (a: readonly number[], b: readonly number[], t: number): V3 => [a[0]! + (b[0]! - a[0]!) * t, a[1]! + (b[1]! - a[1]!) * t, a[2]! + (b[2]! - a[2]!) * t];
const mat3 = (m: ArrayLike<number>, v: readonly number[]): V3 => [
  m[0]! * v[0]! + m[4]! * v[1]! + m[8]! * v[2]!,
  m[1]! * v[0]! + m[5]! * v[1]! + m[9]! * v[2]!,
  m[2]! * v[0]! + m[6]! * v[1]! + m[10]! * v[2]!,
];
const lodOf = (size: number, maxTexels: number) => Math.max(0, Math.log2(size * maxTexels));
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

function boxSegment(a: V3, b: V3): [number, number] {
  const d = sub(b, a);
  const t0 = [0, 1, 2].map((i) => (-0.5 - a[i]!) / d[i]!);
  const t1 = [0, 1, 2].map((i) => (0.5 - a[i]!) / d[i]!);
  const lo = [0, 1, 2].map((i) => Math.min(t0[i]!, t1[i]!));
  const hi = [0, 1, 2].map((i) => Math.max(t0[i]!, t1[i]!));
  return [Math.max(0, Math.max(...lo)), Math.min(1, Math.min(...hi))];
}

function boxExit(o: V3, d: V3): number {
  const far = [0, 1, 2].map((i) => Math.max((-0.5 - o[i]!) / d[i]!, (0.5 - o[i]!) / d[i]!));
  return Math.max(0, Math.min(...far));
}

const mirror = (x: number) => {
  const p = x - 2 * Math.floor(x / 2);
  return p > 1 ? 2 - p : p;
};

function gridUv(r: TwinVolume, local: V3): V3 {
  const uvw = add(add(local, [0.5, 0.5, 0.5]), r.offset);
  if (r.wrap === 2) return [mirror(uvw[0]), mirror(uvw[1]), mirror(uvw[2])];
  if (r.wrap === 1) return [uvw[0] - Math.floor(uvw[0]), uvw[1] - Math.floor(uvw[1]), uvw[2] - Math.floor(uvw[2])];
  return uvw;
}

/**
 * sampleExtinction: extinction per world unit at a local position (the WGSL `vdbFrameExtinction`); with `xi` the
 * stochastic filter's read (`vdbFrameExtinctionStochastic`, issue #2 step 2).
 */
export function extinctionAt(r: TwinVolume, local: V3, lod: number, mutate: TwinMutation = "none", xi: V3 | null = null): number {
  const vol = r.volume;
  const mask = vol.mask(add(local, [0.5, 0.5, 0.5]), lod);
  const uvw = gridUv(r, local);
  const value = (xi && vol.densityStochastic ? vol.densityStochastic(uvw, lod, xi) : vol.density(uvw, lod)) * mask;
  const e = ((value > r.densityCutoff ? value : 0) * r.densityScale * r.extinction) / r.worldScale;
  return mutate === "extinction" ? e * 1.02 : e;
}

/** Issue #2 step 2: the stochastic filter's uniforms of slice sub-step `i` (the WGSL `vdbFrameRand3(f.fragCoord, (vi << 16u) | i)`), or null. */
function sliceXi(frame: TwinFrame, r: TwinVolume, fragCoord: VDBFrameVec2, i: number): V3 | null {
  if (!frame.stochastic) return null;
  if (r.index === undefined) throw new Error("stochastic twin: the record has no index");
  return vdbFrameRand3(fragCoord, ((r.index << 16) | i) >>> 0, frame.stochastic.seed);
}

/** sampleAlbedo: base colour × the albedo channel. */
export function albedoAt(r: TwinVolume, local: V3, lod: number): V3 {
  const a = r.volume.albedo(gridUv(r, local), lod);
  return [0, 1, 2].map((c) => r.baseColor[c]! * a[c]!) as V3;
}

/** sampleEmission (white). */
export function emissionAt(r: TwinVolume, local: V3, lod: number, color: ((t: number, temperature: number) => V3) | null = null): V3 {
  const vol = r.volume;
  // the source's compiled channel (a sparse source compiles the union of its volumes' channels)
  if (!vol.hasEmission) return [0, 0, 0];
  const value = vol.emission(gridUv(r, local), lod);
  const [t0, t1] = r.temperatureRange;
  const temperature = t0 + (t1 - t0) * value;
  const power = Math.pow(temperature / Math.max(t1, 1), 4);
  // K6.5: the volume's emission colour (white without one)
  const c: V3 = temperature > 0 ? (color ? color(value, temperature) : [1, 1, 1]) : [0, 0, 0];
  return [c[0] * power * r.emissiveIntensity, c[1] * power * r.emissiveIntensity, c[2] * power * r.emissiveIntensity];
}

function march(r: TwinVolume, origin: V3, localDirection: V3, maxDistance: number, lod: number, maxTexels: number, albedo: V3, noise: number, mutate: TwinMutation, octaves: V4 = vdbFrameOctavesOff, stepCount = 0): V4 {
  if (r.absorbance <= 0 || r.shadowSteps === 0) return [1, 1, 0, 0];
  const d = norm(localDirection);
  const distance = Math.min(boxExit(origin, d), maxDistance);
  if (distance <= 0) return [1, 1, 0, 0];
  // K6.Q1: the ambient marches may take fewer steps
  const steps = stepCount > 0 ? stepCount : r.shadowSteps;
  const step = distance / steps;
  const stepLod = r.mipmaps ? Math.max(lod, lodOf(step, maxTexels)) : 0;
  const stepScale = step * len(mat3(r.localToView, d)) * r.absorbance;
  const samples: number[] = [];
  for (let k = 0; k < steps; k++) samples.push(extinctionAt(r, add(origin, scale(d, step * noise + step * k)), stepLod, mutate) * stepScale);
  return vdbFrameShadowMarch(samples, albedo, r.multipleScattering, octaves);
}

/** One volume in one froxel (the WGSL `vdbFrameVolumeFroxel`), or null when it adds nothing. */
export function volumeFroxelTwin(frame: TwinFrame, r: TwinVolume, cell: V3, mutate: TwinMutation = "none"): VDBFrameVolumeFroxel | null {
  if (cell[0] < r.rect[0] || cell[1] < r.rect[1] || cell[0] >= r.rect[2] || cell[1] >= r.rect[3] || cell[2] < r.first || cell[2] >= r.first + r.count) return null;
  const tile: VDBFrameVec2 = [cell[2] % frame.columns, Math.floor(cell[2] / frame.columns)];
  const fragCoord: VDBFrameVec2 = [tile[0] * frame.grid[0] + cell[0] + 0.5, tile[1] * frame.grid[1] + cell[1] + 0.5];
  const f = vdbFrameFroxel(frame.grid, frame.columns, frame.range, frame.projectionInverse, fragCoord);
  const localNear = vdbMat4Point(r.viewToLocal, f.viewNear);
  const localFar = vdbMat4Point(r.viewToLocal, f.viewFar);
  const seg = boxSegment(localNear, localFar);
  if (seg[0] >= seg[1]) return null;
  const segment = seg[1] - seg[0];
  const dims = r.volume.texels;
  const maxTexels = Math.max(dims[0], dims[1], dims[2]);
  const middle = (f.sliceNear + f.sliceFar) * 0.5;
  const width = len(sub(vdbFrameViewPosition(frame.projectionInverse, [f.uv[0] + 1 / frame.grid[0], f.uv[1]], middle), vdbFrameViewPosition(frame.projectionInverse, f.uv, middle)));
  const widthLod = lodOf(width / r.worldScale, maxTexels);
  const sampledLod = r.mipmaps ? Math.min(widthLod, r.levels) : 0;
  const steps = vdbFrameBoxSteps(len(sub(localFar, localNear)) * segment, maxTexels, sampledLod, frame.subSteps);
  const subStepLength = (len(sub(f.viewFar, f.viewNear)) * segment) / steps;
  const lod = Math.max(widthLod, lodOf(subStepLength / r.worldScale, maxTexels));
  const readLod = r.mipmaps ? lod : 0;
  const jitter = vdbFrameNoise(frame.jitter, fragCoord);
  const depths: number[] = [];
  for (let i = 0; i < steps; i++) {
    const t = seg[0] + segment * ((i + jitter) / steps);
    const fade = mutate === "fade" ? 1 : vdbFrameDistanceFade(frame.fadeRadius, mix3(f.viewNear, f.viewFar, t));
    depths.push(extinctionAt(r, mix3(localNear, localFar, t), readLod, mutate, sliceXi(frame, r, fragCoord, i)) * r.opacity * fade * subStepLength);
  }
  const slice = vdbFrameInjectSlice(depths, seg, jitter);
  if (!slice) return null;
  const local = mix3(localNear, localFar, slice.t);
  const view = vdbMat4Point(r.localToView, local);
  const world = vdbMat4Point(frame.cameraWorld, view);
  const rayDirection = norm(mat3(frame.cameraWorld, sub(f.viewFar, f.viewNear)));
  const shadowNoise = vdbFrameNoise(frame.jitter, [fragCoord[0] + 17, fragCoord[1] + 31]);
  const albedo = albedoAt(r, local, readLod);
  const diffusion = r.multipleScattering > 0;
  const phase: V4 = mutate === "phase" ? [0, 0, 0, 0] : mutate === "mie" ? [r.phase[0], r.phase[1], r.phase[2], 0] : r.phase;
  // K6.3: octaves (count 0: off)
  const octaves: V4 = mutate === "octaves" ? vdbFrameOctavesOff : (frame.octaves ?? vdbFrameOctavesOff);
  const outward = len(local) > 1e-4 ? norm(mat3(frame.cameraWorld, mat3(r.localToView, local))) : ([0, 1, 0] as V3);
  let irradiance: V3 = [0, 0, 0];
  // K6.Q1 shadowed ambient (ambient or hemisphere bit): the pairs replace the unshadowed ambient / probe and the
  // hemisphere lights' own marches
  const ao = frame.ambientOcclusion && r.lights & (32 | 2) ? frame.ambientOcclusion : null;
  if (r.lights & 32 && !ao) irradiance = add(add(irradiance, frame.ambient), vdbShIrradianceAt(outward, frame.probe));
  if (r.lights & 2 && !ao) {
    for (const h of frame.hemi) {
      const up = mat3(r.worldToLocal, h.up);
      const front = march(r, local, up, 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves);
      const back = march(r, local, scale(up, -1), 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves);
      const sky = diffusion ? vdbFrameIsotropicDiffusion(front[2], back[2], front[3]) : vdbFrameShadowTotal(front[1], octaves);
      const ground = diffusion ? vdbFrameIsotropicDiffusion(back[2], front[2], back[3]) : vdbFrameShadowTotal(back[1], octaves);
      irradiance = add(irradiance, add(scale(h.sky, 0.5 * sky), scale(h.ground, 0.5 * ground)));
    }
  }
  // K6.2b: the environment (light bit 1): each light marched (with diffusion the opposite march too, two-sided total),
  // their sum clamped at 0; without lights the 'outward' SH irradiance along the outward normal
  const env = frame.environment;
  if (env && env.valid && r.lights & 1) {
    const pair = (direction: V3) => {
      const front = march(r, local, direction, 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves);
      const back = diffusion ? march(r, local, scale(direction, -1), 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves) : front;
      return { front, back };
    };
    if (env.count > 0 && mutate !== "env-outward") {
      let sum: V3 = [0, 0, 0];
      for (let i = 0; i < (mutate === "env-lights" ? env.count - 1 : env.count); i++) {
        const { front, back } = pair(mat3(r.worldToLocal, env.directions[i]!));
        sum = add(sum, scale(env.colors[i]!, diffusion ? vdbFrameIsotropicDiffusion(front[2], back[2], front[3]) : vdbFrameShadowTotal(front[1], octaves)));
      }
      irradiance = add(irradiance, [Math.max(sum[0], 0), Math.max(sum[1], 0), Math.max(sum[2], 0)]);
    } else if (!(mutate === "env-outward" && env.count === 0)) {
      // K6.10a: in 'outward' mode (no lights) ?mutate=env-outward drops this term
      const { front, back } = pair(mat3(r.worldToLocal, outward));
      if (diffusion) {
        irradiance = add(irradiance, scale(vdbFrameEnvironmentIrradiance(env.sh, outward), vdbFrameIsotropicDiffusion(front[2], back[2], front[3]) * 0.5));
        irradiance = add(irradiance, scale(vdbFrameEnvironmentIrradiance(env.sh, scale(outward, -1)), vdbFrameIsotropicDiffusion(back[2], front[2], back[3]) * 0.5));
      } else irradiance = add(irradiance, scale(vdbFrameEnvironmentIrradiance(env.sh, outward), vdbFrameShadowTotal(front[1], octaves)));
    }
  }
  if (ao) {
    const dirs = mutate === "ao-pairs" ? ao.directions.slice(0, -1) : ao.directions;
    const totals = dirs.map((w) => {
      const d = mat3(r.worldToLocal, w);
      const front = march(r, local, d, 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves, ao.steps);
      const back = march(r, local, scale(d, -1), 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves, ao.steps);
      return vdbFrameAmbientPairTotals(front, back, diffusion, octaves);
    });
    const v0 = mutate === "ao" ? ([1, 1] as [number, number]) : vdbFrameAmbientVisibility(totals);
    // K6.Q1c: the dipole phase weight (the renderer's matrix is of the packed directions, ?mutate=ao-pairs or not)
    const mode = ao.phase ?? 0;
    const factor: V3 = mutate !== "ao" && mutate !== "ao-phase" && mode === 1 && (!diffusion || mutate === "ao-phase-ms") ? vdbFrameAmbientPhaseFactor(totals, dirs, vdbFrameAmbientDipoleMatrix(ao.directions), rayDirection, vdbFramePhaseLobes(r.phase, r.phaseSpectrum)) : [1, 1, 1];
    const v: [V3, V3] = [scale(factor, v0[0]), scale(factor, v0[1])];
    const hemiSky = frame.hemi.reduce<V3>((a, h) => add(a, h.sky), [0, 0, 0]);
    const hemiGround = frame.hemi.reduce<V3>((a, h) => add(a, h.ground), [0, 0, 0]);
    const sky = norm(frame.hemi[0]?.up ?? [0, 1, 0]);
    if (r.lights & 32) irradiance = add(irradiance, vdbFrameAmbientIrradiance({ ambient: frame.ambient, hemiSky: [0, 0, 0], hemiGround: [0, 0, 0], probe: mutate === "probe-term" ? null : frame.probe, sky }, v));
    if (r.lights & 2) irradiance = add(irradiance, vdbFrameAmbientIrradiance({ ambient: [0, 0, 0], hemiSky, hemiGround, sky }, v));
  }
  for (const [index, l] of frame.lights.entries()) {
    const isDirectional = l.position[3] < 1.5;
    const isSpot = l.position[3] > 2.5;
    const bit = isDirectional ? 8 : isSpot ? 4 : 16;
    const toLightWorld = sub(l.position, world);
    // K6.5b: the occluder visibility at the lit position scales both terms (the march stops at the occluder)
    const spot = (isSpot ? smoothstep(l.spot[3], l.color[3], dot(norm(toLightWorld), l.spot)) : 1) * (frame.occluder ? frame.occluder(index, world) : 1);
    if (!(r.lights & bit) || spot <= 0) continue;
    const toLight = sub(vdbMat4Point(r.worldToLocal, l.position), local);
    const direction = isDirectional ? mat3(r.worldToLocal, l.position) : toLight;
    const maxDistance = isDirectional ? 1e6 : len(toLight);
    const lightDirection = isDirectional ? ([l.position[0], l.position[1], l.position[2]] as V3) : norm(toLightWorld);
    const s = march(r, local, direction, maxDistance, lod, maxTexels, albedo, shadowNoise, mutate, octaves);
    // K6.3 two-sided: the slab between the light side and the far side (a march away from the light)
    if (frame.twoSided && mutate !== "two-sided") s[1] = vdbFrameTwoSidedDiffusion(s[0], s[2], s[3], march(r, local, scale(direction, -1), 1e6, lod, maxTexels, albedo, shadowNoise, mutate, octaves)[2]);
    let light = vdbFrameShadowedLightColor(phase, r.phaseSpectrum, octaves, rayDirection, lightDirection, [s[0], s[1]]);
    // K7.4c: the scattered part (total − direct) × its exit factor of each channel (luminance albedo)
    const exitCode = mutate === "ms-exit" ? 0 : (frame.msExit ?? 0);
    if (exitCode > 0 && !(octaves[0] > 0)) {
      const lum = Math.min(1, Math.max(0, albedo[0] * 0.2126 + albedo[1] * 0.7152 + albedo[2] * 0.0722));
      const e = vdbFrameMsExitFactor(exitCode, phase, r.phaseSpectrum, dot(rayDirection, lightDirection), [s[0], s[0], s[0]], [s[1] - s[0], s[1] - s[0], s[1] - s[0]], [lum, lum, lum]);
      light = add(light, scale(add(e, [-1, -1, -1]), s[1] - s[0]));
    }
    irradiance = add(irradiance, scale(mul3([l.color[0], l.color[1], l.color[2]], light), spot));
  }
  const lit = scale(mul3(albedo, irradiance), 1 / Math.PI);
  const radiance = add([Math.max(r.scatterColor[0], lit[0]), Math.max(r.scatterColor[1], lit[1]), Math.max(r.scatterColor[2], lit[2])], emissionAt(r, local, readLod, r.emissionColor ?? null));
  return { radiance, alpha: slice.alpha };
}

/** K6.4: one volume in one froxel, spectral (the WGSL spectral `vdbFrameVolumeFroxel`), or null when it adds nothing. */
export function volumeFroxelSpectralTwin(frame: TwinFrame, r: TwinVolume, cell: V3, mutate: TwinMutation = "none"): VDBFrameSpectralVolumeFroxel | null {
  if (cell[0] < r.rect[0] || cell[1] < r.rect[1] || cell[0] >= r.rect[2] || cell[1] >= r.rect[3] || cell[2] < r.first || cell[2] >= r.first + r.count) return null;
  const spectrum: V3 = mutate === "spectrum" ? [1, 1, 1] : (r.extinctionSpectrum ?? [1, 1, 1]);
  const tile: VDBFrameVec2 = [cell[2] % frame.columns, Math.floor(cell[2] / frame.columns)];
  const fragCoord: VDBFrameVec2 = [tile[0] * frame.grid[0] + cell[0] + 0.5, tile[1] * frame.grid[1] + cell[1] + 0.5];
  const f = vdbFrameFroxel(frame.grid, frame.columns, frame.range, frame.projectionInverse, fragCoord);
  const localNear = vdbMat4Point(r.viewToLocal, f.viewNear);
  const localFar = vdbMat4Point(r.viewToLocal, f.viewFar);
  const seg = boxSegment(localNear, localFar);
  if (seg[0] >= seg[1]) return null;
  const segment = seg[1] - seg[0];
  const dims = r.volume.texels;
  const maxTexels = Math.max(dims[0], dims[1], dims[2]);
  const middle = (f.sliceNear + f.sliceFar) * 0.5;
  const width = len(sub(vdbFrameViewPosition(frame.projectionInverse, [f.uv[0] + 1 / frame.grid[0], f.uv[1]], middle), vdbFrameViewPosition(frame.projectionInverse, f.uv, middle)));
  const widthLod = lodOf(width / r.worldScale, maxTexels);
  const sampledLod = r.mipmaps ? Math.min(widthLod, r.levels) : 0;
  const steps = vdbFrameBoxSteps(len(sub(localFar, localNear)) * segment, maxTexels, sampledLod, frame.subSteps);
  const subStepLength = (len(sub(f.viewFar, f.viewNear)) * segment) / steps;
  const lod = Math.max(widthLod, lodOf(subStepLength / r.worldScale, maxTexels));
  const readLod = r.mipmaps ? lod : 0;
  const jitter = vdbFrameNoise(frame.jitter, fragCoord);
  const depths: number[] = [];
  for (let i = 0; i < steps; i++) {
    const t = seg[0] + segment * ((i + jitter) / steps);
    depths.push(extinctionAt(r, mix3(localNear, localFar, t), readLod, mutate, sliceXi(frame, r, fragCoord, i)) * r.opacity * vdbFrameDistanceFade(frame.fadeRadius, mix3(f.viewNear, f.viewFar, t)) * subStepLength);
  }
  const slice = vdbFrameSpectralInjectSlice(depths, spectrum, seg, jitter);
  if (!slice) return null;
  const local = mix3(localNear, localFar, slice.t);
  const view = vdbMat4Point(r.localToView, local);
  const world = vdbMat4Point(frame.cameraWorld, view);
  const rayDirection = norm(mat3(frame.cameraWorld, sub(f.viewFar, f.viewNear)));
  const shadowNoise = vdbFrameNoise(frame.jitter, [fragCoord[0] + 17, fragCoord[1] + 31]);
  const albedo = albedoAt(r, local, readLod);
  const diffusion = r.multipleScattering > 0;
  const octaves: V4 = mutate === "octaves" ? vdbFrameOctavesOff : (frame.octaves ?? vdbFrameOctavesOff);
  const iso = (fz: V3, bz: V3, fw: V3): V3 => [0, 1, 2].map((c) => vdbFrameIsotropicDiffusion(fz[c]!, bz[c]!, fw[c]!)) as V3;
  const total = (y: V3) => vdbFrameSpectralShadowTotal(y, octaves, albedo);
  const none = () => ({ x: [1, 1, 1] as V3, y: [1, 1, 1] as V3, z: [0, 0, 0] as V3, w: [0, 0, 0] as V3 });
  const march = (origin: V3, localDirection: V3, maxDistance: number, stepCount = 0) => {
    if (r.absorbance <= 0 || r.shadowSteps === 0) return none();
    const d = norm(localDirection);
    const distance = Math.min(boxExit(origin, d), maxDistance);
    if (distance <= 0) return none();
    // K6.Q1a: the ambient marches may take fewer steps
    const steps = stepCount > 0 ? stepCount : r.shadowSteps;
    const step = distance / steps;
    const stepLod = r.mipmaps ? Math.max(lod, lodOf(step, maxTexels)) : 0;
    const stepScale = step * len(mat3(r.localToView, d)) * r.absorbance;
    const samples: number[] = [];
    for (let k = 0; k < steps; k++) samples.push(extinctionAt(r, add(origin, scale(d, step * shadowNoise + step * k)), stepLod, mutate) * stepScale);
    return vdbFrameSpectralShadowMarch(samples, spectrum, albedo, r.multipleScattering, octaves);
  };
  const outward = len(local) > 1e-4 ? norm(mat3(frame.cameraWorld, mat3(r.localToView, local))) : ([0, 1, 0] as V3);
  let irradiance: V3 = [0, 0, 0];
  // K6.Q1a shadowed ambient (ambient or hemisphere bit), per channel: the pairs replace the unshadowed ambient / probe
  // and the hemisphere lights' own marches
  const ao = frame.ambientOcclusion && r.lights & (32 | 2) ? frame.ambientOcclusion : null;
  if (r.lights & 32 && !ao) irradiance = add(add(irradiance, frame.ambient), vdbShIrradianceAt(outward, frame.probe));
  if (r.lights & 2 && !ao) {
    for (const h of frame.hemi) {
      const up = mat3(r.worldToLocal, h.up);
      const front = march(local, up, 1e6);
      const back = march(local, scale(up, -1), 1e6);
      const sky = diffusion ? iso(front.z, back.z, front.w) : total(front.y);
      const ground = diffusion ? iso(back.z, front.z, back.w) : total(back.y);
      irradiance = add(irradiance, add(mul3(h.sky, scale(sky, 0.5)), mul3(h.ground, scale(ground, 0.5))));
    }
  }
  const env = frame.environment;
  if (env && env.valid && r.lights & 1) {
    if (env.count > 0) {
      let sum: V3 = [0, 0, 0];
      for (let i = 0; i < env.count; i++) {
        const dir = mat3(r.worldToLocal, env.directions[i]!);
        const front = march(local, dir, 1e6);
        const t = diffusion ? iso(front.z, march(local, scale(dir, -1), 1e6).z, front.w) : total(front.y);
        sum = add(sum, mul3(env.colors[i]!, t));
      }
      irradiance = add(irradiance, [Math.max(sum[0], 0), Math.max(sum[1], 0), Math.max(sum[2], 0)]);
    } else {
      const dir = mat3(r.worldToLocal, outward);
      const front = march(local, dir, 1e6);
      if (diffusion) {
        const back = march(local, scale(dir, -1), 1e6);
        irradiance = add(irradiance, mul3(vdbFrameEnvironmentIrradiance(env.sh, outward), scale(iso(front.z, back.z, front.w), 0.5)));
        irradiance = add(irradiance, mul3(vdbFrameEnvironmentIrradiance(env.sh, scale(outward, -1)), scale(iso(back.z, front.z, back.w), 0.5)));
      } else irradiance = add(irradiance, mul3(vdbFrameEnvironmentIrradiance(env.sh, outward), total(front.y)));
    }
  }
  if (ao) {
    const dirs = mutate === "ao-pairs" ? ao.directions.slice(0, -1) : ao.directions;
    const totals = dirs.map((w) => {
      const d = mat3(r.worldToLocal, w);
      // ?mutate=ao-grey: the grey pair totals (the green channel) in every channel
      const front = march(local, d, 1e6, ao.steps);
      const back = march(local, scale(d, -1), 1e6, ao.steps);
      const t = vdbFrameSpectralAmbientPairTotals(front, back, diffusion, octaves, albedo);
      return mutate === "ao-grey" ? ([[t[0][1], t[0][1], t[0][1]], [t[1][1], t[1][1], t[1][1]]] as [V3, V3]) : t;
    });
    const v0: [V3, V3] = mutate === "ao" ? [[1, 1, 1], [1, 1, 1]] : vdbFrameSpectralAmbientVisibility(totals);
    // K6.Q1c: the dipole phase weight per channel
    const mode = ao.phase ?? 0;
    const factor: V3 = mutate !== "ao" && mutate !== "ao-phase" && mode === 1 && (!diffusion || mutate === "ao-phase-ms") ? vdbFrameAmbientPhaseFactor(totals, dirs, vdbFrameAmbientDipoleMatrix(ao.directions), rayDirection, vdbFramePhaseLobes(r.phase, r.phaseSpectrum)) : [1, 1, 1];
    const v: [V3, V3] = [mul3(factor, v0[0]), mul3(factor, v0[1])];
    const hemiSky = frame.hemi.reduce<V3>((a, h) => add(a, h.sky), [0, 0, 0]);
    const hemiGround = frame.hemi.reduce<V3>((a, h) => add(a, h.ground), [0, 0, 0]);
    const sky = norm(frame.hemi[0]?.up ?? [0, 1, 0]);
    if (r.lights & 32) irradiance = add(irradiance, vdbFrameAmbientIrradiance({ ambient: frame.ambient, hemiSky: [0, 0, 0], hemiGround: [0, 0, 0], probe: mutate === "probe-term" ? null : frame.probe, sky }, v));
    if (r.lights & 2) irradiance = add(irradiance, vdbFrameAmbientIrradiance({ ambient: [0, 0, 0], hemiSky, hemiGround, sky }, v));
  }
  for (const [index, l] of frame.lights.entries()) {
    const isDirectional = l.position[3] < 1.5;
    const isSpot = l.position[3] > 2.5;
    const bit = isDirectional ? 8 : isSpot ? 4 : 16;
    const toLightWorld = sub(l.position, world);
    const spot = (isSpot ? smoothstep(l.spot[3], l.color[3], dot(norm(toLightWorld), l.spot)) : 1) * (frame.occluder ? frame.occluder(index, world) : 1);
    if (!(r.lights & bit) || spot <= 0) continue;
    const toLight = sub(vdbMat4Point(r.worldToLocal, l.position), local);
    const direction = isDirectional ? mat3(r.worldToLocal, l.position) : toLight;
    const maxDistance = isDirectional ? 1e6 : len(toLight);
    const lightDirection = isDirectional ? ([l.position[0], l.position[1], l.position[2]] as V3) : norm(toLightWorld);
    const s = march(local, direction, maxDistance);
    if (frame.twoSided && mutate !== "two-sided") {
      const back = march(local, scale(direction, -1), 1e6);
      s.y = [0, 1, 2].map((c) => vdbFrameTwoSidedDiffusion(s.x[c]!, s.z[c]!, s.w[c]!, back.z[c]!)) as V3;
    }
    // K7.4c: the scattered part (total − direct) × its exit factor of each channel
    const exitCode = mutate === "ms-exit" ? 0 : (frame.msExit ?? 0);
    if (exitCode > 0 && !(octaves[0] > 0)) {
      const scattered = sub(s.y, s.x);
      const e = vdbFrameMsExitFactor(exitCode, r.phase, r.phaseSpectrum, dot(rayDirection, lightDirection), s.x, scattered, albedo);
      s.y = add(s.x, mul3(scattered, e));
    }
    const light = vdbFrameSpectralShadowedLight(r.phase, r.phaseSpectrum, octaves, rayDirection, lightDirection, { x: s.x, y: s.y }, albedo);
    irradiance = add(irradiance, scale(mul3([l.color[0], l.color[1], l.color[2]], light), spot));
  }
  const lit = scale(mul3(albedo, irradiance), 1 / Math.PI);
  const radiance = add([Math.max(r.scatterColor[0], lit[0]), Math.max(r.scatterColor[1], lit[1]), Math.max(r.scatterColor[2], lit[2])], emissionAt(r, local, readLod, r.emissionColor ?? null));
  return { radiance, alpha: slice.alpha };
}

/** K6.4: the spectral gather's (scatter, scatterAlpha) texels at `cell`: (L·α rgb, α green), (α red, α blue, 0, α green). */
export function gatherSpectralTwin(frame: TwinFrame, records: readonly TwinVolume[], cell: V3, mutate: TwinMutation = "none"): { scatter: V4; alpha: V4 } {
  const lit: VDBFrameSpectralVolumeFroxel[] = [];
  for (const r of records) {
    const v = volumeFroxelSpectralTwin(frame, r, cell, mutate);
    if (v) lit.push(v);
  }
  if (mutate === "mix") {
    // K6.11 mutation: the order-dependent premultiplied "over" blend (deleted as a mode, D35) instead of the mixture
    const color: V3 = [0, 0, 0];
    const alpha: V3 = [0, 0, 0];
    for (const v of lit) {
      for (let c = 0; c < 3; c++) {
        const k = 1 - v.alpha[c]!;
        color[c] = v.radiance[c]! * v.alpha[c]! + color[c]! * k;
        alpha[c] = v.alpha[c]! + alpha[c]! * k;
      }
    }
    return { scatter: [color[0], color[1], color[2], alpha[1]], alpha: [alpha[0], alpha[2], 0, alpha[1]] };
  }
  const g = vdbFrameGatherFroxelSpectral(lit);
  return { scatter: [g.color[0], g.color[1], g.color[2], g.alpha[1]], alpha: [g.alpha[0], g.alpha[2], 0, g.alpha[1]] };
}

/** The gather kernel's scatter texel at `cell`: every volume in record order, combined. */
export function gatherTwin(frame: TwinFrame, records: readonly TwinVolume[], cell: V3, mutate: TwinMutation = "none"): V4 {
  const lit: VDBFrameVolumeFroxel[] = [];
  for (const r of records) {
    const v = volumeFroxelTwin(frame, r, cell, mutate);
    if (v) lit.push(v);
  }
  if (mutate === "mix") {
    // K6.11 mutation: the order-dependent premultiplied "over" blend (deleted as a mode, D35) instead of the mixture
    const out: V4 = [0, 0, 0, 0];
    for (const v of lit) {
      const k = 1 - v.alpha;
      for (let c = 0; c < 3; c++) out[c] = v.radiance[c]! * v.alpha + out[c]! * k;
      out[3] = v.alpha + out[3] * k;
    }
    return out;
  }
  return vdbFrameGatherFroxel(lit);
}

/** The resolve kernel for one column: (prefix boundaries, history′ per slice). */
export function resolveTwin(o: {
  column: readonly V4[];
  neighbours: (z: number) => V4[];
  history: ((z: number) => V4 | null) | null;
  blend: number;
  /** K6.10b: the blend of slice z (a moving camera: the reprojection's motion blend); default `blend`. */
  blendAt?: (z: number) => number;
  inSlices: (z: number) => boolean;
  mutate?: TwinMutation;
}): { prefix: V4[]; history: V4[] } {
  const D = o.column.length;
  const resolved: V4[] = [];
  for (let z = 0; z < D; z++) {
    const current = o.column[z]!;
    if (!o.inSlices(z)) {
      resolved.push(o.history ? [0, 0, 0, 0] : current);
      continue;
    }
    const h = o.history?.(z) ?? null;
    if (!h) {
      resolved.push(current);
      continue;
    }
    const n = [...o.neighbours(z)];
    if (z > 0) n.push(o.column[z - 1]!);
    if (z + 1 < D) n.push(o.column[z + 1]!);
    const blend = o.blendAt?.(z) ?? o.blend;
    resolved.push(o.mutate === "temporal-clamp" ? (current.map((c, i) => h[i]! + (c - h[i]!) * blend) as V4) : vdbFrameTemporalFroxel(current, h, n, blend));
  }
  const prefix = vdbFrameScanColumn(resolved, o.mutate === "scan-stop" ? { stop: 0 } : {});
  return { prefix, history: resolved };
}

/** The composite at one pixel: (radiance, alpha) from the prefix column and the scene view depth. */
export function integrateTwin(boundaries: (k: number) => V4, viewDepth: number, range: VDBFrameVec2, depth: number, mutate: TwinMutation = "none"): V4 {
  const { k, c } = vdbFrameSliceCoord(viewDepth, range, depth);
  const cc = mutate === "coverage" ? Math.min(1, c * 1.1) : c;
  const r = vdbFrameIntegratePrefix(boundaries(k), boundaries(mutate === "taps" ? k : k + 1), cc);
  return [r.radiance[0], r.radiance[1], r.radiance[2], 1 - r.transmittance];
}

export { vdbFrameReproject };
