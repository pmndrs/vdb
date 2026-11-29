// Portions derived from mjurczyk/openvdb (MIT), commit 75e7345 (v0.26.0):
//   src/three-openvdb/frame/webgpu/frameShaderChunks.js L834–1028 (createVolumeNodes: sampleMipAtlas,
//   sampleMipmapped, sample3D, sampleOptional), src/three-openvdb/frame/core/FrameVolume.js L14–22 and
//   src/three-openvdb/frame/webgpu/FrameRenderer.js L483–487 (texture setup: linear filter, clamp to edge,
//   no GPU mipmaps), src/three-openvdb/frame/webgpu/frameMipmaps.js L183–189 (mip atlas texture).
// Copyright (c) mjurczyk/openvdb contributors. Licensed under the MIT License (see THIRD_PARTY_NOTICES.md).
// Changes: TSL → WGSL, raw WebGPU upload; mip level count from textureDimensions instead of a uniform.
// Divergences: DIVERGES.md V23–V25.

/**
 * `vdbDenseSource(device, volume)`: the dense `.wvdb` volume source on raw
 * WebGPU (K3.0, R1 §4.2). It uploads the bytes `wvdbDenseVolume` (tools) built,
 * as his renderer does: one 3D texture per channel (`r8unorm` density, mask and
 * emission; `rgba8unorm` albedo) plus a CPU box mip atlas per channel, sampled
 * with hardware trilinear (linear min/mag, clamp to edge, no GPU mipmaps).
 *
 * D10 says kernels need no textures; that holds for the sparse source. A
 * kernel compiled against a dense source binds textures, by the host's choice.
 *
 * K4.22: a volume from `wvdbDensePartialVolume` (a `.wvdb` LOD still streaming) carries a `fill` on its
 * textures: the bricks stored but not decoded yet, and the coarser LOD to upsample there. The source fills them
 * on the GPU (`dense-fill.ts`: one compute pass, its own submit) and builds the mip atlas from the result; the
 * CPU twin (`wvdbDenseResolve`) gives the same bytes and is the fallback (`fill: 'cpu'`, or a texture too large
 * for one storage binding).
 */

import { VDBError } from "../errors.js";
import { VDBRetireQueue } from "../frame/resources.js";
import type { VDBSlot } from "../types.js";
import type { WvdbDenseTexture, WvdbDenseVolume } from "../../tools/wvdb/dense.js";
import { wvdbDenseResolveTexture } from "../../tools/wvdb/partial.js";
import { VDBDenseFiller, vdbDenseFillFits, vdbDenseFillLayout } from "./dense-fill.js";
import type { VDBVolumeChannels, VDBVolumeSlot, VDBVolumeSource, VDBVolumeSourceWgslInternalOptions, VDBVolumeSourceWgslOptions } from "./types.js";

/** `GPUTextureUsage.TEXTURE_BINDING | COPY_DST | COPY_SRC` (0x04 | 0x02 | 0x01); the globals do not exist in Node. */
const TEXTURE_USAGE = 0x04 | 0x02 | 0x01;
/** `GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE`. */
const STAGE_FRAGMENT_COMPUTE = 0x2 | 0x4;

type ChannelName = "density" | "mask" | "albedo" | "emission";
const CHANNELS: readonly ChannelName[] = ["density", "mask", "albedo", "emission"];
const CAP: Record<ChannelName, string> = { density: "Density", mask: "Mask", albedo: "Albedo", emission: "Emission" };

/** Options of {@link vdbDenseSource}. */
export interface VDBDenseSourceOptions {
  /** Label prefix of the GPU objects. */
  label?: string;
  /**
   * K4.22: where a partial LOD's pending bricks (`WvdbDenseTexture.fill`) are filled: `'gpu'` (default, a compute
   * kernel) or `'cpu'` (`wvdbDenseResolve`, then an upload). Both give the same bytes; a texture whose fill buffer
   * would pass the device's storage binding or buffer size limit is filled on the CPU anyway.
   */
  fill?: "gpu" | "cpu";
}

interface Uploaded {
  map: GPUTexture;
  mip: GPUTexture | null;
}

/** K4.22 probes: each source's live textures (core internal, `vdbDenseSourceTextures`). */
const liveTextures = new WeakMap<object, () => Partial<Record<ChannelName, Uploaded>>>();

/**
 * @internal The textures a dense source holds now, per channel (`map`, and `mip` the atlas): for probes that read
 * them back (they have `COPY_SRC`). Null for an object that is not a dense source.
 */
export function vdbDenseSourceTextures(source: object): Partial<Record<ChannelName, { map: GPUTexture; mip: GPUTexture | null }>> | null {
  return liveTextures.get(source)?.() ?? null;
}

const bad = (message: string) => new VDBError("VDB_BAD_OPTION", message);

function create(device: GPUDevice, dims: readonly number[], format: GPUTextureFormat, label: string): GPUTexture {
  const [w, h, d] = dims as [number, number, number];
  return device.createTexture({ label, size: [w, h, d], dimension: "3d", format, usage: TEXTURE_USAGE });
}

function write(device: GPUDevice, texture: GPUTexture, data: Uint8Array<ArrayBuffer>, dims: readonly number[], texelBytes: number, label: string): void {
  const [w, h, d] = dims as [number, number, number];
  if (data.byteLength !== w * h * d * texelBytes) {
    throw bad(`vdbDenseSource: ${label} has ${data.byteLength} bytes, expected ${w}x${h}x${d}x${texelBytes}`);
  }
  // writeTexture has no 256-byte row alignment rule (only buffer copies do); FrameVolume uses unpackAlignment 1.
  device.queue.writeTexture({ texture }, data, { bytesPerRow: w * texelBytes, rowsPerImage: h }, [w, h, d]);
}

function createChannel(device: GPUDevice, tex: WvdbDenseTexture, label: string): Uploaded {
  const map = create(device, tex.dimensions, tex.format, `${label}`);
  const mip = tex.mip ? create(device, tex.mip.dimensions, tex.format, `${label} mip atlas`) : null;
  return { map, mip };
}

function present(volume: WvdbDenseVolume): Record<ChannelName, WvdbDenseTexture | null> {
  return { density: volume.density, mask: volume.mask, albedo: volume.albedo, emission: volume.emission };
}

function checkSlot(slot: VDBSlot, where: string): VDBSlot {
  if (!slot || !Number.isInteger(slot.group) || slot.group < 0 || !Number.isInteger(slot.firstBinding) || slot.firstBinding < 0) {
    throw bad(`${where}: slot must be { group, firstBinding } with non-negative integers, got ${JSON.stringify(slot)}.`);
  }
  return slot;
}

/** WGSL for one channel's sample function (his sampleMipmapped / sampleMipAtlas, L838–877). */
function channelWgsl(name: ChannelName, hasMip: boolean): string {
  const C = CAP[name];
  const map = `vdbSrc${C}Map`;
  if (!hasMip) {
    return `fn vdbSrcSample${C}(uvw: vec3f, lod: f32) -> vec4f {\n  return textureSampleLevel(${map}, vdbSrcSampler, uvw, 0.0);\n}\n`;
  }
  const mip = `vdbSrc${C}Mip`;
  return `fn vdbSrcMipAtlas${C}(level: f32, uvw: vec3f) -> vec4f {
  let texels = vec3f(textureDimensions(${map}));
  let atlas = vec3f(textureDimensions(${mip}));
  let size = max(vec3f(1.0), ceil(texels / exp2(level)));
  let offset = atlas.x - atlas.x / exp2(level - 1.0);
  let texel = clamp(uvw * size, vec3f(0.5), size - 0.5);
  return textureSampleLevel(${mip}, vdbSrcSampler, vec3f(texel.x + offset, texel.y, texel.z) / atlas, 0.0);
}
fn vdbSrcSample${C}(uvw: vec3f, lod: f32) -> vec4f {
  let level = min(lod, vdbSrcLevelCount(textureDimensions(${map})));
  if (level <= 0.0) {
    return textureSampleLevel(${map}, vdbSrcSampler, uvw, 0.0);
  }
  let level0 = floor(level);
  var low: vec4f;
  if (level0 < 0.5) {
    low = textureSampleLevel(${map}, vdbSrcSampler, uvw, 0.0);
  } else {
    low = vdbSrcMipAtlas${C}(level0, uvw);
  }
  let high = vdbSrcMipAtlas${C}(min(level0 + 1.0, vdbSrcLevelCount(textureDimensions(${map}))), uvw);
  return mix(low, high, level - level0);
}
`;
}

class DenseSource implements VDBVolumeSource, VDBVolumeSlot {
  readonly kind = "dense" as const;
  /** A dense source is its own volume slot (K6 design §2.1): `source` is itself, `v` = 0. */
  get source(): VDBVolumeSource {
    return this;
  }
  readonly v = 0;
  texels: [number, number, number];
  lodLevels: number;
  readonly channels: VDBVolumeChannels;
  stats: { meanNonZero: number; max: number; activeVoxels: number };
  /** Local unit box → uvw: translate by 0.5 (column-major). */
  readonly boxToSource = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0.5, 1]);
  version = 0;
  /** K4.22: every `replace` (same size included) bumps it: the content changed (`VDBVolumeSourceInfo.revision`). */
  revision = 0;
  readonly #device: GPUDevice;
  readonly #label: string;
  #volume: WvdbDenseVolume;
  #textures: Partial<Record<ChannelName, Uploaded>> = {};
  #sampler: GPUSampler;
  #disposed = false;
  readonly #retire = new VDBRetireQueue();
  readonly #fillMode: "gpu" | "cpu";
  /** K4.22: one GPU filler per channel while that channel's LOD streams in. */
  readonly #fillers = new Map<ChannelName, VDBDenseFiller>();
  /** K4.22: channel fills done on the GPU and on the CPU (for tests and probes). */
  readonly fills = { gpu: 0, cpu: 0 };

  constructor(device: GPUDevice, volume: WvdbDenseVolume, o: VDBDenseSourceOptions) {
    this.#device = device;
    this.#label = o.label ?? "vdb dense source";
    if (o.fill !== undefined && o.fill !== "gpu" && o.fill !== "cpu") throw bad(`vdbDenseSource: fill must be 'gpu' or 'cpu', got ${JSON.stringify(o.fill)}.`);
    this.#fillMode = o.fill ?? "gpu";
    liveTextures.set(this, () => ({ ...this.#textures }));
    this.#volume = volume;
    this.channels = { mask: !!volume.mask, albedo: !!volume.albedo, emission: !!volume.emission };
    // FrameRenderer.js L483–487 + Data3DTexture defaults: linear, clamp to edge, no mipmaps.
    this.#sampler = device.createSampler({
      label: `${this.#label} sampler`,
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge",
    });
    this.texels = [...volume.dimensions] as [number, number, number];
    this.lodLevels = volume.density.mip?.levels ?? 0;
    this.stats = { meanNonZero: volume.meanDensity, max: volume.maxDensity, activeVoxels: volume.activeTexels };
    this.#upload(volume);
  }

  #upload(volume: WvdbDenseVolume): void {
    const textures = present(volume);
    for (const name of CHANNELS) {
      const tex = textures[name];
      if (!tex) continue;
      const up = createChannel(this.#device, tex, `${this.#label} ${name}`);
      this.#textures[name] = up;
      this.#write(name, tex, up);
    }
  }

  /** Writes a channel's texels and atlas; K4.22: a texture with pending bricks is filled first (GPU or CPU). */
  #write(name: ChannelName, tex: WvdbDenseTexture, up: Uploaded): void {
    const label = `${this.#label} ${name}`;
    let t = tex;
    if (tex.fill && tex.fill.count > 0) {
      if (this.#fillMode === "gpu" && vdbDenseFillFits(this.#device, vdbDenseFillLayout(tex))) {
        let filler = this.#fillers.get(name);
        if (!filler) this.#fillers.set(name, (filler = new VDBDenseFiller(this.#device, label)));
        for (const b of filler.fill(up.map, up.mip, tex)) this.#retire.retireAfterTask(b);
        this.fills.gpu++;
        return;
      }
      t = wvdbDenseResolveTexture(tex);
      this.fills.cpu++;
    }
    write(this.#device, up.map, t.data, t.dimensions, t.texelBytes, label);
    if (t.mip && up.mip) write(this.#device, up.mip, t.mip.data, t.mip.dimensions, t.texelBytes, `${label} mip atlas`);
  }

  /** Retires the GPU fillers of channels that have no pending bricks in `volume` (their LOD is complete). */
  #releaseFillers(volume: WvdbDenseVolume): void {
    const textures = present(volume);
    for (const [name, filler] of this.#fillers) {
      const tex = textures[name];
      if (tex?.fill && tex.fill.count > 0) continue;
      for (const b of filler.release()) this.#retire.retireAfterTask(b);
      this.#fillers.delete(name);
    }
  }

  /**
   * K6.10a: a replaced texture may be named by passes the host recorded but has not submitted yet (a `replace` between
   * the frame's `update(encoder)` and `queue.submit`), so it is destroyed in a later task (the retire queue's rule).
   * `dispose()` destroys at once.
   */
  #retireTextures(): void {
    for (const t of Object.values(this.#textures)) {
      this.#retire.retireAfterTask(t.map);
      this.#retire.retireAfterTask(t.mip);
    }
    this.#textures = {};
  }

  #check(): void {
    if (this.#disposed) throw new VDBError("VDB_DISPOSED", "vdbDenseSource: the source was disposed; create a new one.");
  }

  /** The textures as uploaded (for tests and adapters). */
  get volume(): WvdbDenseVolume {
    return this.#volume;
  }

  /**
   * Swap in another LOD (or frame) of the same grids. The channel set and mip
   * presence must match; a size change makes new textures and bumps `version`
   * (rebuild bind groups; the WGSL does not change). The replaced textures are
   * destroyed in a later task (K6.10a): passes recorded with them before the
   * call stay valid when the host submits in the same task.
   */
  replace(volume: WvdbDenseVolume): void {
    this.#check();
    const now = present(this.#volume);
    const next = present(volume);
    for (const name of CHANNELS) {
      if (!!now[name] !== !!next[name] || !!now[name]?.mip !== !!next[name]?.mip) {
        throw bad(`vdbDenseSource.replace: the ${name} channel or its mip atlas appears or disappears; create a new source (the WGSL differs).`);
      }
    }
    const sameSize = (a: WvdbDenseTexture | null, b: WvdbDenseTexture | null) =>
      !a || !b || (a.dimensions.every((v, i) => v === b.dimensions[i]) && (!a.mip || a.mip.dimensions.every((v, i) => v === b.mip!.dimensions[i])));
    this.#releaseFillers(volume);
    if (CHANNELS.every((n) => sameSize(now[n], next[n]))) {
      for (const name of CHANNELS) {
        const tex = next[name];
        const up = this.#textures[name];
        if (!tex || !up) continue;
        this.#write(name, tex, up);
      }
    } else {
      this.#retireTextures();
      this.#upload(volume);
      this.version++;
    }
    this.#volume = volume;
    this.revision++;
    this.texels = [...volume.dimensions] as [number, number, number];
    this.lodLevels = volume.density.mip?.levels ?? 0;
    this.stats = { meanNonZero: volume.meanDensity, max: volume.maxDensity, activeVoxels: volume.activeTexels };
  }

  /** Bindings in order: sampler, then per present channel its texture and its mip atlas. */
  #bindings(slot: VDBSlot): { name: string; binding: number; kind: "sampler" | "texture"; texture?: GPUTexture }[] {
    let b = slot.firstBinding;
    const out: { name: string; binding: number; kind: "sampler" | "texture"; texture?: GPUTexture }[] = [
      { name: "vdbSrcSampler", binding: b++, kind: "sampler" },
    ];
    for (const name of CHANNELS) {
      const t = this.#textures[name];
      if (!t) continue;
      out.push({ name: `vdbSrc${CAP[name]}Map`, binding: b++, kind: "texture", texture: t.map });
      if (t.mip) out.push({ name: `vdbSrc${CAP[name]}Mip`, binding: b++, kind: "texture", texture: t.mip });
    }
    return out;
  }

  wgsl(o: VDBVolumeSourceWgslOptions): string {
    this.#check();
    const slot = checkSlot(o.slot, "vdbDenseSource.wgsl");
    if (o.profile !== "sample" && o.profile !== "march") throw bad(`vdbDenseSource.wgsl: profile must be 'sample' or 'march', got ${JSON.stringify(o.profile)}.`);
    const on = (name: Exclude<ChannelName, "density">) => this.channels[name] && o.channels?.[name] !== false;
    const lines: string[] = [`// vdbDenseSource: dense .wvdb volume source (K3.0). ${this.#label}`];
    for (const b of this.#bindings(slot)) {
      lines.push(`@group(${slot.group}) @binding(${b.binding}) var ${b.name}: ${b.kind === "sampler" ? "sampler" : "texture_3d<f32>"};`);
    }
    lines.push(`
// frameMipmaps.js getMipLevelCount: ceil(log2(max side)), exactly, in integers.
fn vdbSrcLevelCount(dims: vec3u) -> f32 {
  let m = max(max(dims.x, dims.y), max(dims.z, 1u));
  if (m <= 1u) {
    return 0.0;
  }
  return f32(32u - countLeadingZeros(m - 1u));
}
`);
    const sampled: ChannelName[] = ["density", ...(["mask", "albedo", "emission"] as const).filter(on)];
    for (const name of sampled) lines.push(channelWgsl(name, !!this.#textures[name]?.mip));
    lines.push(`fn vdbSrcDensity(v: u32, uvw: vec3f, lod: f32) -> f32 {
  return vdbSrcSampleDensity(uvw, lod).r;
}
fn vdbSrcMask(v: u32, uvw: vec3f, lod: f32) -> f32 {
  return ${on("mask") ? "vdbSrcSampleMask(uvw, lod).r" : "1.0"};
}
fn vdbSrcAlbedo(v: u32, uvw: vec3f, lod: f32) -> vec3f {
  return ${on("albedo") ? "vdbSrcSampleAlbedo(uvw, lod).rgb" : "vec3f(1.0)"};
}
fn vdbSrcEmission(v: u32, uvw: vec3f, lod: f32) -> f32 {
  return ${on("emission") ? "vdbSrcSampleEmission(uvw, lod).r" : "0.0"};
}
fn vdbSrcTexels(v: u32) -> vec3f {
  return vec3f(textureDimensions(vdbSrcDensityMap));
}
fn vdbSrcLodLevels(v: u32) -> f32 {
  return ${this.#textures.density?.mip ? "vdbSrcLevelCount(textureDimensions(vdbSrcDensityMap))" : "0.0"};
}
`);
    if ((o as VDBVolumeSourceWgslInternalOptions).stochastic) {
      // Issue #2: hardware trilinear is already one fetch; the stochastic form is the deterministic one.
      lines.push(`fn vdbSrcDensityStochastic(v: u32, uvw: vec3f, lod: f32, xi: vec3f) -> f32 {
  return vdbSrcDensity(v, uvw, lod);
}`);
    }
    if (o.profile === "march") {
      // Dense: no empty-space structure; the march steps everywhere (R1 §4.2). K4.22a: vdbSrcMaxIn is the r8unorm bound
      // (every texel and every filtered sample is <= 1), not stats.max: baked into the WGSL, a max that moved with each
      // partial LOD page rebuilt every frame kernel (demo 16: 7 builds at LOD 1's first page). stats.max stays on the CPU.
      lines.push(`fn vdbSrcSkipEmpty(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32) -> f32 {
  return t0;
}
fn vdbSrcSkipSpan(v: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, lod: f32, cutoff: f32) -> vec2f {
  return vec2f(t0, 1e30);
}
fn vdbSrcMaxIn(v: u32, uvwMin: vec3f, uvwMax: vec3f) -> f32 {
  return 1.0;
}
`);
    }
    return lines.join("\n");
  }

  layoutEntries(slot: VDBSlot, visibility: GPUShaderStageFlags = STAGE_FRAGMENT_COMPUTE): GPUBindGroupLayoutEntry[] {
    this.#check();
    checkSlot(slot, "vdbDenseSource.layoutEntries");
    return this.#bindings(slot).map((b) =>
      b.kind === "sampler"
        ? { binding: b.binding, visibility, sampler: { type: "filtering" } }
        : { binding: b.binding, visibility, texture: { sampleType: "float", viewDimension: "3d" } },
    );
  }

  bindEntries(slot: VDBSlot): GPUBindGroupEntry[] {
    this.#check();
    checkSlot(slot, "vdbDenseSource.bindEntries");
    return this.#bindings(slot).map((b) => ({
      binding: b.binding,
      resource: b.kind === "sampler" ? this.#sampler : b.texture!.createView({ dimension: "3d" }),
    }));
  }

  dispose(): void {
    if (this.#disposed) return;
    for (const filler of this.#fillers.values()) for (const b of filler.release()) this.#retire.retireAfterTask(b);
    this.#fillers.clear();
    this.#retireTextures();
    this.#retire.drain();
    this.#disposed = true;
  }
}

/** A dense source with `replace` (LOD swap). */
export type VDBDenseSource = VDBVolumeSource & VDBVolumeSlot & {
  readonly kind: "dense";
  readonly volume: WvdbDenseVolume;
  /**
   * Swap in another LOD or frame. K4.22: a partial LOD (`wvdbDensePartialVolume`) is filled before the upload
   * (its pending bricks upsampled from the coarser LOD, on the GPU by default; see {@link VDBDenseSourceOptions}).
   */
  replace(volume: WvdbDenseVolume): void;
  /** K4.22: how many channel fills ran on the GPU and on the CPU (partial LODs). */
  readonly fills: { readonly gpu: number; readonly cpu: number };
  /** K4.22: bumps on every `replace` (the content changed; `version` only when the textures are new). */
  readonly revision: number;
};

/**
 * Upload a dense `.wvdb` volume (`wvdbDenseVolume` from `@pmndrs/vdb/tools`) on
 * the host's device. The source owns its textures and sampler; `dispose()` frees
 * the textures (samplers have no destroy).
 *
 * @param device The host's `GPUDevice`; the source creates its textures on it.
 * @param volume The decoded `.wvdb` level (`wvdbDenseVolume`).
 * @param o Options ({@link VDBDenseSourceOptions}).
 */
export function vdbDenseSource(device: GPUDevice, volume: WvdbDenseVolume, o: VDBDenseSourceOptions = {}): VDBDenseSource {
  if (!device || typeof (device as { createTexture?: unknown }).createTexture !== "function") {
    throw new VDBError("VDB_UNSUPPORTED_DEVICE", "vdbDenseSource: pass the host's GPUDevice.");
  }
  if (!volume || volume.kind !== "dense" || !volume.density) {
    throw bad("vdbDenseSource: pass a dense volume from wvdbDenseVolume() (@pmndrs/vdb/tools).");
  }
  return new DenseSource(device, volume, o);
}
