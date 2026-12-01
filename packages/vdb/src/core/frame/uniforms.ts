/**
 * Uniform structs of the core frame renderer (K6.1, design §3.1, §5.1): one field list per struct
 * generates both the WGSL struct text and the TypeScript packer, so the two cannot disagree (a unit
 * test checks the offsets against WGSL's uniform layout rules).
 *
 * Spectral (K6.4) uses `VdbFrameUniforms.spectral` (the former reserved vector), the volume's `extinctionSpectrum` and
 * the transmittance origins of 3 targets per slot group (the array grew from 16 to 48 entries, at the end of its block).
 */

import { VDB_FRAME_AMBIENT_MAX_PAIRS } from "../../tools/frame/ambient.js";

/** Field types the generator supports. Arrays take only 16-byte-aligned element types (uniform rule). */
export type VDBUniformType = "f32" | "u32" | "i32" | "vec2f" | "vec2u" | "vec3f" | "vec3u" | "vec4f" | "vec4u" | "mat4x4f";

/** One field: name, type, optional array length. */
export interface VDBUniformField {
  readonly name: string;
  readonly type: VDBUniformType;
  readonly count?: number;
}

/** A field with its byte offset. */
export interface VDBUniformSlot {
  readonly name: string;
  readonly type: VDBUniformType;
  readonly count: number;
  readonly offset: number;
  /** Bytes between array elements (the element size for one value). */
  readonly stride: number;
}

/** A generated struct: its WGSL, byte size and field offsets. */
export interface VDBUniformStruct {
  readonly name: string;
  readonly size: number;
  readonly fields: ReadonlyMap<string, VDBUniformSlot>;
  readonly wgsl: string;
}

const ALIGN: Record<VDBUniformType, number> = { f32: 4, u32: 4, i32: 4, vec2f: 8, vec2u: 8, vec3f: 16, vec3u: 16, vec4f: 16, vec4u: 16, mat4x4f: 16 };
const SIZE: Record<VDBUniformType, number> = { f32: 4, u32: 4, i32: 4, vec2f: 8, vec2u: 8, vec3f: 12, vec3u: 12, vec4f: 16, vec4u: 16, mat4x4f: 64 };
const INTEGER = new Set<VDBUniformType>(["u32", "i32", "vec2u", "vec3u", "vec4u"]);

const roundUp = (n: number, a: number) => Math.ceil(n / a) * a;

/**
 * Lays out `fields` by WGSL's uniform address-space rules and returns the struct.
 *
 * @param name The WGSL struct name.
 * @param fields The fields in order.
 * @param size A fixed byte size (padding added at the end; throws if the fields do not fit).
 */
export function vdbUniformStruct(name: string, fields: readonly VDBUniformField[], size?: number): VDBUniformStruct {
  const out = new Map<string, VDBUniformSlot>();
  const lines: string[] = [];
  let offset = 0;
  for (const f of fields) {
    const count = f.count ?? 1;
    if (f.count !== undefined && ALIGN[f.type] < 16) throw new Error(`${name}.${f.name}: uniform arrays need 16-byte elements`);
    const align = ALIGN[f.type];
    const stride = f.count !== undefined ? roundUp(SIZE[f.type], 16) : SIZE[f.type];
    offset = roundUp(offset, align);
    out.set(f.name, { name: f.name, type: f.type, count, offset, stride });
    lines.push(`  ${f.name}: ${f.count !== undefined ? `array<${f.type}, ${f.count}>` : f.type},`);
    offset += f.count !== undefined ? stride * count : SIZE[f.type];
  }
  let total = roundUp(offset, 16);
  if (size !== undefined) {
    if (total > size) throw new Error(`${name}: ${total} bytes of fields exceed the fixed ${size}`);
    let pad = 0;
    for (let at = total; at < size; at += 16) lines.push(`  pad${pad++}: vec4f,`);
    total = size;
  }
  return { name, size: total, fields: out, wgsl: `struct ${name} {\n${lines.join("\n")}\n};\n` };
}

/** A packer over one ArrayBuffer: writes fields of structs at a base offset. */
export class VDBUniformWriter {
  readonly buffer: ArrayBuffer;
  readonly f32: Float32Array;
  readonly u32: Uint32Array;
  readonly i32: Int32Array;

  constructor(bytes: number) {
    this.buffer = new ArrayBuffer(bytes);
    this.f32 = new Float32Array(this.buffer);
    this.u32 = new Uint32Array(this.buffer);
    this.i32 = new Int32Array(this.buffer);
  }

  /**
   * Writes `value` into field `name` of struct `s` at byte `base` (array fields: `value` holds all elements
   * back to back, each the type's component count; mat4x4f takes 16 numbers column-major).
   */
  set(s: VDBUniformStruct, base: number, name: string, value: number | ArrayLike<number>): void {
    const slot = s.fields.get(name);
    if (!slot) throw new Error(`${s.name} has no field ${name}`);
    const comps = SIZE[slot.type] / 4;
    const values = typeof value === "number" ? [value] : value;
    const view = slot.type === "i32" ? this.i32 : INTEGER.has(slot.type) ? this.u32 : this.f32;
    const elements = Math.min(slot.count, Math.ceil(values.length / comps));
    for (let e = 0; e < elements; e++) {
      const at = (base + slot.offset + e * slot.stride) / 4;
      for (let c = 0; c < comps; c++) {
        const v = values[e * comps + c];
        if (v !== undefined) view[at + c] = v;
      }
    }
  }

  /** Zeroes `bytes` from `base`. */
  clear(base: number, bytes: number): void {
    new Uint8Array(this.buffer, base, bytes).fill(0);
  }
}

/** Most visible volumes per update (64 KiB of 512-byte records; compat devices bind 16 KiB: 32). */
export const VDB_FRAME_MAX_VOLUMES = 128;
/** Bytes of one volume record. */
export const VDB_FRAME_VOLUME_BYTES = 512;
/** Dynamic-offset stride of the group records (`minUniformBufferOffsetAlignment` ≤ 256). */
export const VDB_FRAME_GROUP_STRIDE = 256;
/** Most scene lights (his `frameMaxLights`). */
export const VDB_FRAME_MAX_LIGHTS = 16;
/** Most hemisphere lights (his `frameMaxHemisphereLights`). */
export const VDB_FRAME_MAX_HEMISPHERE_LIGHTS = 4;
/** Most shadow grid cascades (his `frameMaxShadowCascades`). */
export const VDB_FRAME_MAX_CASCADES = 4;
/** Light slots of the 'frame' transmittance (his `frameShadowLightSlots`). */
export const VDB_FRAME_SHADOW_SLOTS = 6;
/** K6.4: spectral slot groups (his `frameSpectralGroupCount`): group 0 sky + slot 0, group g slots 2g − 1, 2g. */
export const VDB_FRAME_SPECTRAL_GROUPS = 4;
/**
 * K6.Q1d: where the pairs' dipole targets sit in `transmittanceOrigin` (after every slot-group entry): grey cascade c at
 * [48 + c], spectral channel k of cascade c at [48 + 3c + k]. Allocated only while a gather reads them
 * (K6.Q1d-a, `vdbFrameDipoleTargetsWanted`).
 */
export const VDB_FRAME_DIPOLE_ORIGIN = 3 * VDB_FRAME_SPECTRAL_GROUPS * VDB_FRAME_MAX_CASCADES;
/** K6.5b: host occluder maps bound per kernel (fixed slots; placeholders fill the empty ones). */
export const VDB_FRAME_MAX_OCCLUDERS = 4;
/** K6.5b: layers per occluder map (cascades or a cube's 6 faces). */
export const VDB_FRAME_OCCLUDER_LAYERS = 6;

/** Group 0 binding 0: camera, froxel layout, areas, jitter, fade, temporal and composite values. */
export const VDB_FRAME_UNIFORMS = vdbUniformStruct("VdbFrameUniforms", [
  // view → world; the inverse projection reconstructs the froxel rays and the composite's view depth
  { name: "cameraWorld", type: "mat4x4f" },
  { name: "projectionInverse", type: "mat4x4f" },
  // temporal: the previous frame's world → view, projection and froxel range
  { name: "previousView", type: "mat4x4f" },
  { name: "previousProjection", type: "mat4x4f" },
  // W, H, D and his atlas columns (the noise's virtual atlas coordinate)
  { name: "grid", type: "vec4f" },
  // near, far of the slices; previous near, far
  { name: "range", type: "vec4f" },
  // this frame's froxel area: rect cells (x0, y0, x1, y1), slices (first, end)
  { name: "areaRect", type: "vec4f" },
  { name: "areaSlices", type: "vec4f" },
  // the dispatch box: origin x, y and size w, h in cells (the union of this area and what was written before)
  { name: "dispatchBox", type: "vec4u" },
  // jitter (< 0: off), fade radius (0: off), temporal blend, use history (0/1)
  { name: "jitterFade", type: "vec4f" },
  // sub-steps, temporal on, composite flags (bit 0 reversed depth, bit 1 orthographic), spare
  { name: "flags", type: "vec4u" },
  // composite: screen size in pixels, clamp colours (0/1), spare
  { name: "screen", type: "vec4f" },
  // composite: the camera's near and far (three's depth → view Z), spare
  { name: "camera", type: "vec4f" },
  // K6.3: octaves (count, a, b, c)
  { name: "octaves", type: "vec4f" },
  // K6.4: spectral (0/1), spectral slot groups in use (1–4; the transmittance stack holds 3 per group and cascade); K7.4c: the
  // scattered light's exit (internal msExit: 0 isotropic, 1 dipole, 2 hg, 3 hg-chroma); K7.4b-a: w the internal diffusionBeam (0/1)
  { name: "spectral", type: "vec4f" },
  // K6.2 'frame' lighting: the world shadow grid cascades (his createGridUniforms; xyz, w unused)
  { name: "gridMin", type: "vec4f", count: VDB_FRAME_MAX_CASCADES },
  { name: "gridSize", type: "vec4f", count: VDB_FRAME_MAX_CASCADES },
  { name: "gridVoxel", type: "vec4f", count: VDB_FRAME_MAX_CASCADES },
  // cascade count, resolution R (voxels per side), his grid atlas columns (the noise coordinate), scene shadow slots
  { name: "gridLayout", type: "vec4f" },
  // texel origin of cascade c in the shadow grid stack (a stacked 3D texture, design §3.2)
  { name: "shadowOrigin", type: "vec4f", count: VDB_FRAME_MAX_CASCADES },
  // texel origin of transmittance target k of cascade c, at [4c + k], in the transmittance stack; K6.4 spectral: target k
  // of slot group g of cascade c at [3 (g C + c) + k] (C the cascade count); K6.Q1d: the dipole targets from
  // VDB_FRAME_DIPOLE_ORIGIN (grey [48 + c], spectral [48 + 3c + k])
  { name: "transmittanceOrigin", type: "vec4f", count: VDB_FRAME_DIPOLE_ORIGIN + 3 * VDB_FRAME_MAX_CASCADES },
  // multiple scattering (1 − g or 0), two-sided (0/1; K6.3), use shadows (0/1), diffusion (0/1)
  { name: "lighting", type: "vec4f" },
  // the renderer's 'frame' phase (forward g, back g, back weight, Lorenz-Mie mode) and its spectrum (red, blue g scale, flag)
  { name: "framePhase", type: "vec4f" },
  { name: "framePhaseSpectrum", type: "vec4f" },
  // K6.2b: environment slot in use (0/1), first environment-grid light (= the slot flag), the environment grid holds
  // this frame's lights (0/1), an environment is given (0/1)
  { name: "environment", type: "vec4f" },
]);

/** Group 0 binding 1: the scene lights (his light uniforms), in slot order directional, point, spot. */
export const VDB_FRAME_LIGHTS = vdbUniformStruct("VdbFrameLights", [
  // ambient rgb, hemisphere count
  { name: "ambient", type: "vec4f" },
  // scene light count, K6.5b occluder maps bound (0: occlusion off), K6.Q1 shadowed-ambient direction pairs (0: off),
  // K6.Q1 'volume' march steps of each ambient direction (0: the volume's shadow steps)
  { name: "counts", type: "vec4u" },
  // light probe SH9 (rgb in xyz)
  { name: "probe", type: "vec4f", count: 9 },
  { name: "hemiSky", type: "vec4f", count: VDB_FRAME_MAX_HEMISPHERE_LIGHTS },
  { name: "hemiGround", type: "vec4f", count: VDB_FRAME_MAX_HEMISPHERE_LIGHTS },
  { name: "hemiUp", type: "vec4f", count: VDB_FRAME_MAX_HEMISPHERE_LIGHTS },
  // his records: position (w 1 directional: xyz toward the light, 2 point, 3 spot), colour (w penumbra cos),
  // spot (xyz target → light, w cone cos), falloff (distance, decay, K6.5b occluder slot + 1 (0: none))
  { name: "position", type: "vec4f", count: VDB_FRAME_MAX_LIGHTS },
  { name: "color", type: "vec4f", count: VDB_FRAME_MAX_LIGHTS },
  { name: "spot", type: "vec4f", count: VDB_FRAME_MAX_LIGHTS },
  { name: "falloff", type: "vec4f", count: VDB_FRAME_MAX_LIGHTS },
  // K6.2 'frame' lighting: the sky direction (his frameSkyDirection: the first hemisphere light's up, else +y) and the
  // sums of every hemisphere light's sky and ground colours (his frameHemiSkyColor / frameHemiGroundColor). K7.15: sky.w
  // 1 when something reads the sky up / down transmittance (ambient-class light, the 'outward' environment), else 0 (the
  // transmittance pass skips those marches; the AO pairs march them anyway)
  { name: "sky", type: "vec4f" },
  { name: "hemiSkySum", type: "vec4f" },
  { name: "hemiGroundSum", type: "vec4f" },
  // K6.5b occluder maps (slot k): layers, bias, reversed depth (0/1), nearest filter (0/1)
  { name: "occluderInfo", type: "vec4f", count: VDB_FRAME_MAX_OCCLUDERS },
  // the view-projection of layer l of slot k at [6k + l] (column-major, WebGPU depth)
  { name: "occluderMatrix", type: "mat4x4f", count: VDB_FRAME_MAX_OCCLUDERS * VDB_FRAME_OCCLUDER_LAYERS },
  // K6.Q1: the upper direction of each shadowed-ambient pair (world, unit; [0] the sky direction; tools/frame
  // vdbFrameAmbientDirections)
  { name: "ambientDirections", type: "vec4f", count: VDB_FRAME_AMBIENT_MAX_PAIRS },
  // K6.Q1c: the rows of M+ / 2 of the pairs' dipole fit (xyz; tools/frame vdbFrameAmbientDipoleMatrix); [0].w the phase
  // weight's mode (internal `ambientPhase`: 0 'isotropic', 1 'dipole' (not on diffusion totals)); K6.Q1d / K6.Q1d-a:
  // [1].w 1 while 'frame' lighting's stack holds the dipole targets and a gather reads them (the transmittance pass
  // stores b, the gather weights the non-diffusion visibilities), else 0
  { name: "ambientDipole", type: "vec4f", count: 3 },
]);

/** One volume record (512 B) in the `VdbFrameVolumes` array (group 1). */
export const VDB_FRAME_VOLUME = vdbUniformStruct(
  "VdbFrameVolume",
  [
    { name: "viewToLocal", type: "mat4x4f" },
    { name: "localToView", type: "mat4x4f" },
    { name: "worldToLocal", type: "mat4x4f" },
    // the volume's froxel rect (cells) and slices
    { name: "rect", type: "vec4f" },
    // first slice, slice count, source slot v, lights bitmask
    { name: "slices", type: "vec4u" },
    // scatter colour, opacity
    { name: "scatterOpacity", type: "vec4f" },
    // base colour (albedo), extinction
    { name: "baseExtinction", type: "vec4f" },
    // offset3D, wrap (0 clamp, 1 repeat, 2 mirror) as f32
    { name: "offsetWrap", type: "vec4f" },
    // (forward g, back g, back weight, Lorenz-Mie mode)
    { name: "phase", type: "vec4f" },
    // (red g scale, blue g scale, flag), multiple scattering (1 − g, or 0)
    { name: "phaseSpectrumMs", type: "vec4f" },
    // densityScale (normalized), densityCutoff, worldScale, absorbance
    { name: "density", type: "vec4f" },
    // emissiveIntensity, temperature min, max, lod levels the read may use (mipmaps ? levels : 0)
    { name: "emission", type: "vec4f" },
    // shadow steps, mipmaps (0/1), hdda (0/1), K6.5 emission colour code (bits 0-1: 0 white, 1 LUT row, 2 user hook; bits 2+: row)
    { name: "march", type: "vec4u" },
    // K6.4: extinction spectrum (rgb), spare
    { name: "extinctionSpectrum", type: "vec4f" },
  ],
  VDB_FRAME_VOLUME_BYTES,
);

/** One source group's record (group 1, dynamic offset, {@link VDB_FRAME_GROUP_STRIDE}). */
export const VDB_FRAME_GROUP = vdbUniformStruct("VdbFrameGroup", [
  // first volume record, count, role (bit 0 first group, bit 1 last group), group index
  { name: "range", type: "vec4u" },
  // K6.2: the group's shadow casters (first record, count, role among the caster groups, caster group index)
  { name: "casters", type: "vec4u" },
]);

/** Most environment lights in the environment buffer (his `frameMaxEnvironmentLights`). */
export const VDB_FRAME_MAX_ENVIRONMENT_LIGHTS = 12;

/**
 * Group 0 binding 3 (K6.2b): the environment buffer. `envReduce` writes it as storage; every later kernel binds it as
 * a uniform (design §3.1, §3.5). No CPU readback.
 */
export const VDB_FRAME_ENVIRONMENT = vdbUniformStruct("VdbFrameEnvironment", [
  // light count, mode (0 'outward', 1 'directional', 2 'spherical-harmonics'), valid (an environment with finite,
  // positive energy: 0/1), spare
  { name: "info", type: "vec4u" },
  // SH9 radiance coefficients of the environment × intensity (three's basis; irradiance by vdbFrameEnvIrradiance)
  { name: "sh", type: "vec4f", count: 9 },
  // the lights: world direction toward the light, colour (his energy / 4 × intensity)
  { name: "direction", type: "vec4f", count: VDB_FRAME_MAX_ENVIRONMENT_LIGHTS },
  { name: "color", type: "vec4f", count: VDB_FRAME_MAX_ENVIRONMENT_LIGHTS },
]);

/** Group 0 binding 0 of the environment kernels (`envPrefilter`, `envBlur`, `envReduce`; K6.2b). */
export const VDB_FRAME_ENV_PARAMS = vdbUniformStruct("VdbFrameEnvParams", [
  // the rows of R (world → map; a rotation, or a rotation with a reflection)
  { name: "rotation", type: "vec4f", count: 3 },
  // source width, height, projection (0 equirect, 1 cube), cube sub-samples per axis
  { name: "source", type: "vec4u" },
  // mode code, environmentSamples, environmentShOrder, pairs (0/1)
  { name: "settings", type: "vec4f" },
  // intensity, spare
  { name: "scale", type: "vec4f" },
]);

/**
 * The WGSL of the frame structs and the group-0 bindings every frame kernel declares; `environment` adds the
 * environment buffer (binding 3; the layout always has it).
 */
export function vdbFrameUniformsWgsl(maxVolumes = VDB_FRAME_MAX_VOLUMES, o: { environment?: boolean } = {}): string {
  const env = o.environment ? `${VDB_FRAME_ENVIRONMENT.wgsl}@group(0) @binding(3) var<uniform> vdbFrameEnv: VdbFrameEnvironment;\n` : "";
  return `${VDB_FRAME_UNIFORMS.wgsl}${VDB_FRAME_LIGHTS.wgsl}${VDB_FRAME_VOLUME.wgsl}struct VdbFrameVolumes {
  v: array<VdbFrameVolume, ${maxVolumes}>,
};
${VDB_FRAME_GROUP.wgsl}@group(0) @binding(0) var<uniform> vdbFrame: VdbFrameUniforms;
@group(0) @binding(1) var<uniform> vdbFrameLights: VdbFrameLights;
@group(0) @binding(2) var vdbFrameLinear: sampler;
${env}`;
}
