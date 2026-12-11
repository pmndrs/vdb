/**
 * K7.15 / K7.16 / K7.16a on the fake device (no kernels run): the frame renderer's 'frame' sky march flag (lights uniform
 * `sky.w`, the transmittance signature), the textures it frees when a feature is turned off (his VDB-167 / VDB-168) and
 * the froxel textures it frees when no volume is in view (K7.16a). Each toggle counts the live textures the renderer
 * made: off retires them (destroyed two updates later, in a later task: K6.10a), on makes them again, empty, and the
 * passes that fill them draw again (their signatures reset).
 */

import { describe, expect, it } from "vitest";
import { computeFake } from "../fake-compute.js";
import { FakeBuffer } from "../fake-gpu.js";
import { vdbDenseSource } from "../../../src/core/source/dense.js";
import { VDB_FRAME_LIGHTS, VDB_FRAME_UNIFORMS, vdbCreateFrameRenderer, vdbFrameDensityStochastic, vdbFrameRendererGrid, vdbFrameRendererScattering, vdbFrameRendererTextures, type VDBFrameInternalSettings, type VDBFrameLight, type VDBFrameRenderer, type VDBFrameSettings } from "../../../src/core/frame/index.js";
import { VDB_FRAME_RELEASE_UPDATES } from "../../../src/core/frame/resources.js";
import { vdbFrameSpectralTransmittanceVoxel3d, vdbFrameTransmittanceVoxel3d, type VDBFrameGridLayout } from "../../../src/tools/internal.js";

interface FakeTexture {
  label: string;
  width: number;
  height: number;
  depthOrArrayLayers: number;
  mipLevelCount: number;
  dimension: string;
  format: string;
  usage: number;
  destroyed: boolean;
  createView(): object;
  destroy(): void;
}

/** The compute fake plus textures (live set), a sampler, writeTexture and an ArrayBuffer-aware writeBuffer. */
function frameFake() {
  const { fake, device } = computeFake();
  const live = new Set<FakeTexture>();
  const f = fake as unknown as Record<string, unknown>;
  f.createTexture = (d: GPUTextureDescriptor) => {
    const size = d.size as number[] | GPUExtent3DDict;
    const [width, height, depth] = Array.isArray(size) ? [size[0]!, size[1] ?? 1, size[2] ?? 1] : [size.width, size.height ?? 1, size.depthOrArrayLayers ?? 1];
    const t: FakeTexture = {
      label: d.label ?? "",
      width,
      height,
      depthOrArrayLayers: depth,
      mipLevelCount: d.mipLevelCount ?? 1,
      // K7.4a-3: K7.3's chain checks its source texture
      dimension: d.dimension ?? "2d",
      format: d.format,
      usage: d.usage,
      destroyed: false,
      createView: () => ({}),
      destroy() {
        this.destroyed = true;
        live.delete(t);
      },
    };
    live.add(t);
    return t;
  };
  f.createSampler = () => ({});
  f.features = new Set<string>();
  // K7.4a-3: K7.3's chain copies its packed levels into the texture
  (Object.getPrototypeOf(device.createCommandEncoder()) as Record<string, unknown>).copyBufferToTexture ??= () => {};
  const q = fake.queue as unknown as Record<string, unknown>;
  q.writeTexture = () => {};
  // the renderer writes whole ArrayBuffers (the shared fake reads `data.buffer`, Traps)
  q.writeBuffer = (buffer: FakeBuffer, offset: number, data: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) => {
    const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const n = size ?? bytes.byteLength - dataOffset;
    buffer.data.set(bytes.subarray(dataOffset, dataOffset + n), offset);
  };
  const labels = () => [...live].map((t) => t.label.replace(/^vdb frame /, "")).sort();
  return { fake, device, live, labels };
}

/** A dense 8³ source on its own stub device (its textures are not the renderer's). */
function denseSource() {
  const stub = { createTexture: (d: GPUTextureDescriptor) => ({ ...d, createView: () => ({}), destroy() {} }), createSampler: () => ({}), queue: { writeTexture() {} } } as unknown as GPUDevice;
  const tex = { data: new Uint8Array(512).fill(100), dimensions: [8, 8, 8], format: "r8unorm", texelBytes: 1, mip: null };
  return vdbDenseSource(stub, { kind: "dense", normalize: "clamp01", lod: 0, dimensions: [8, 8, 8], bbox: null, density: tex, mask: null, albedo: null, emission: null, densityStats: { sum: 1, count: 1 }, densityStatsSource: "texels", meanDensity: 0.4, maxDensity: 0.4, activeTexels: 512, gridNames: { density: "density" } } as never);
}

/** A camera at the origin looking down −z (WebGPU depth) and a unit box at z = −3, x offset `x`. */
const VIEW = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function perspective(fovy: number, aspect: number, near: number, far: number): number[] {
  const f = 1 / Math.tan(fovy / 2);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
}
const box = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, -3, 1];
const SUN: VDBFrameLight = { id: 1, kind: "directional", direction: [-0.3, -1, -0.2], color: [1, 1, 1] };
const POINT: VDBFrameLight = { id: 2, kind: "point", position: [1, 2, -2], color: [1, 1, 1], distance: 0, decay: 2 };
const SPOT: VDBFrameLight = { id: 3, kind: "spot", position: [-1, 2, -2], direction: [0.3, -1, 0], color: [1, 1, 1], distance: 0, decay: 2, cosAngle: 0.8, cosPenumbra: 0.9 };

function setup(settings: Partial<VDBFrameSettings & VDBFrameInternalSettings> = {}) {
  const gpu = frameFake();
  const renderer = vdbCreateFrameRenderer(gpu.device, { settings: { width: 16, height: 16, depth: 8, shadowResolution: 16, shadowCascades: 1, jitter: false, ...settings } });
  const a = renderer.addVolume(denseSource(), { matrixWorld: box(0) });
  let frameId = 0;
  const update = (lights: readonly VDBFrameLight[] = [SUN]) => {
    const enc = gpu.device.createCommandEncoder();
    const u = renderer.update(enc, { frameId: frameId++, camera: { view: VIEW, projection: perspective(1, 1, 0.1, 100), near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [64, 64], canvas: [64, 64] }, lights });
    gpu.device.queue.submit([enc.finish()]);
    return u;
  };
  /** n updates, then the later task in which the retire queue destroys what came due. */
  const run = async (n: number, lights?: readonly VDBFrameLight[]) => {
    for (let i = 0; i < n; i++) update(lights);
    await new Promise((r) => setTimeout(r, 0));
  };
  return { ...gpu, renderer, a, update, run };
}

const grid = (r: VDBFrameRenderer) => vdbFrameRendererGrid(r)?.textures ?? null;

describe("K7.16 the frame renderer frees the textures of features turned off (his VDB-168)", () => {
  it("temporal off frees the froxel history at the next update; on makes it again (no history the first frame)", async () => {
    const t = setup({ lighting: "volume", temporal: true });
    await t.run(1);
    expect(t.labels().filter((l) => l.startsWith("history"))).toEqual(["history 0", "history 1"]);
    const before = vdbFrameRendererTextures(t.renderer)!.history!;
    t.renderer.settings.temporal = false;
    // retired at this update, destroyed two updates later in a later task (K6.10a)
    await t.run(1);
    expect(before.every((h) => !(h as unknown as FakeTexture).destroyed)).toBe(true);
    expect(vdbFrameRendererTextures(t.renderer)!.history).toBeNull();
    await t.run(2);
    expect(before.every((h) => (h as unknown as FakeTexture).destroyed)).toBe(true);
    expect(t.labels().filter((l) => l.startsWith("history"))).toEqual([]);
    t.renderer.settings.temporal = true;
    await t.run(1);
    const again = vdbFrameRendererTextures(t.renderer)!.history!;
    expect(again).not.toBeNull();
    expect(again[0]).not.toBe(before[0]);
    expect(t.labels().filter((l) => l.startsWith("history"))).toEqual(["history 0", "history 1"]);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  it("K6.S2a (#78): a new history pair is zeroed in its own submit, before the update's encoder is submitted", async () => {
    const t = setup({ lighting: "volume", temporal: false });
    await t.run(2);
    // log every copyBufferToTexture (its encoder and destination) and the order encoders are submitted in
    const encProto = Object.getPrototypeOf(t.device.createCommandEncoder()) as Record<string, (...a: unknown[]) => unknown>;
    const copies: { encoder: object; texture: string; z: number }[] = [];
    const submitted: object[] = [];
    const origCopy = encProto.copyBufferToTexture!;
    const origFinish = encProto.finish!;
    encProto.copyBufferToTexture = function (this: object, src: unknown, dst: { texture: FakeTexture; origin: number[] }, size: unknown) {
      copies.push({ encoder: this, texture: dst.texture.label, z: dst.origin[2]! });
      return origCopy.call(this, src, dst, size);
    };
    encProto.finish = function (this: object) {
      const cb = origFinish.call(this) as Record<string, unknown>;
      cb.__encoder = this;
      return cb;
    };
    const q = t.fake.queue as unknown as { submit: (cbs: Record<string, unknown>[]) => void };
    const origSubmit = q.submit.bind(q);
    q.submit = (cbs) => {
      for (const cb of cbs) submitted.push(cb.__encoder as object);
      origSubmit(cbs);
    };
    try {
      t.renderer.settings.temporal = true;
      t.update();
      const history = vdbFrameRendererTextures(t.renderer)!.history! as unknown as FakeTexture[];
      expect(history.every((h) => (h.usage & 0x02) !== 0)).toBe(true); // COPY_DST
      // every slice of both textures, in one encoder submitted before the update's own (the last submit)
      const init = copies.filter((c) => c.texture.includes("history"));
      expect(init.map((c) => `${c.texture}:${c.z}`).sort()).toEqual(history.flatMap((h) => Array.from({ length: h.depthOrArrayLayers }, (_, z) => `${h.label}:${z}`)).sort());
      const encoder = init[0]!.encoder;
      expect(init.every((c) => c.encoder === encoder)).toBe(true);
      expect(submitted.indexOf(encoder)).toBeGreaterThanOrEqual(0);
      expect(submitted.indexOf(encoder)).toBeLessThan(submitted.length - 1);
      // only when the pair is made: the next updates copy nothing into it
      copies.length = 0;
      t.update();
      t.update();
      expect(copies.filter((c) => c.texture.includes("history"))).toEqual([]);
    } finally {
      encProto.copyBufferToTexture = origCopy;
      encProto.finish = origFinish;
      q.submit = origSubmit;
    }
    t.renderer.dispose();
  });

  it("'volume' lighting frees the 'frame' stacks (all of the grid without castShadows); 'frame' again re-creates and redraws them", async () => {
    const t = setup({ lighting: "frame", temporal: false });
    await t.run(1);
    // the grid record is updated in place: keep its textures
    const first = { ...grid(t.renderer)! };
    expect(first.transmittance && first.environment).toBeTruthy();
    expect(t.labels()).toEqual(expect.arrayContaining(["environment grid", "shadow grid", "transmittance"]));
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 1, skipped: 0 });
    await t.run(1);
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 1, skipped: 1 });

    // 'volume' lighting with castShadows and a shadow light: the shadow grid stays (the volume shadow maps read it)
    t.renderer.settings.lighting = "volume";
    t.renderer.settings.castShadows = true;
    const shadowSun: VDBFrameLight = { ...SUN, shadow: { size: 32 } } as VDBFrameLight;
    await t.run(3, [shadowSun]);
    const volumeGrid = grid(t.renderer)!;
    expect(volumeGrid.shadow).toBe(first.shadow);
    expect(volumeGrid.transmittance).toBeNull();
    expect(volumeGrid.environment).toBeNull();
    expect((first.transmittance as unknown as FakeTexture).destroyed).toBe(true);
    expect((first.environment as unknown as FakeTexture).destroyed).toBe(true);
    expect(t.labels()).not.toContain("transmittance");
    expect(t.labels()).toContain("shadow grid");

    // without castShadows: nothing of the grid
    t.renderer.settings.castShadows = false;
    await t.run(3);
    expect(grid(t.renderer)).toBeNull();
    expect((first.shadow as unknown as FakeTexture).destroyed).toBe(true);
    expect(t.labels().filter((l) => /grid|transmittance/.test(l))).toEqual([]);

    // 'frame' again: new, empty textures, drawn again (not skipped)
    t.renderer.settings.lighting = "frame";
    const stats = { ...t.renderer.redrawStats.transmittance };
    const density = { ...t.renderer.redrawStats.shadowDensity };
    await t.run(1);
    const again = grid(t.renderer)!;
    expect(again.shadow).not.toBe(first.shadow);
    expect(again.transmittance).not.toBeNull();
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(stats.drawn + 1);
    expect(t.renderer.redrawStats.shadowDensity.drawn).toBe(density.drawn + 1);
    expect(t.renderer.redrawStats.environmentGrid.skipped + t.renderer.redrawStats.environmentGrid.drawn).toBe(0); // no environment
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  it("spectral slot groups grow at once and shrink after VDB_FRAME_RELEASE_UPDATES updates that need fewer", async () => {
    const t = setup({ lighting: "frame", temporal: false, spectral: true });
    // three scene lights: slots 0–2 → groups 0 (sky, slot 0) and 1 (slots 1, 2)
    await t.run(1, [SUN, POINT, SPOT]);
    const big = { ...grid(t.renderer)! };
    expect(big.groups).toBe(2);
    // one light needs one group: kept for VDB_FRAME_RELEASE_UPDATES − 1 updates
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1, [SUN]);
    expect(grid(t.renderer)!.groups).toBe(2);
    expect(grid(t.renderer)!.transmittance).toBe(big.transmittance);
    // a need for more in between restarts the count
    await t.run(1, [SUN, POINT, SPOT]);
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1, [SUN]);
    expect(grid(t.renderer)!.groups).toBe(2);
    const drawn = t.renderer.redrawStats.transmittance.drawn;
    await t.run(1, [SUN]);
    const small = grid(t.renderer)!;
    expect(small.groups).toBe(1);
    expect(small.transmittance).not.toBe(big.transmittance);
    // only the stack: the shadow grid is the same (not drawn again); the transmittance draws again
    expect(small.shadow).toBe(big.shadow);
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
    expect(small.transmittanceLayout.size[0] * small.transmittanceLayout.size[1] * small.transmittanceLayout.size[2]).toBeLessThan(big.transmittanceLayout.size[0] * big.transmittanceLayout.size[1] * big.transmittanceLayout.size[2]);
    await t.run(2, [SUN]);
    expect((big.transmittance as unknown as FakeTexture).destroyed).toBe(true);
    // more again: at once
    await t.run(1, [SUN, POINT, SPOT]);
    expect(grid(t.renderer)!.groups).toBe(2);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  it("multi-group partials (froxels and grid) go after VDB_FRAME_RELEASE_UPDATES updates with one source group", async () => {
    const t = setup({ lighting: "frame", temporal: false });
    const b = t.renderer.addVolume(denseSource(), { matrixWorld: box(0.3) });
    await t.run(1);
    const froxelPartials = vdbFrameRendererTextures(t.renderer)!.partials;
    const gridPartials = grid(t.renderer)!.partials;
    expect(froxelPartials).not.toBeNull();
    expect(gridPartials).not.toBeNull();
    b.remove();
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1);
    expect(vdbFrameRendererTextures(t.renderer)!.partials).toBe(froxelPartials);
    expect(grid(t.renderer)!.partials).toBe(gridPartials);
    await t.run(3);
    expect(vdbFrameRendererTextures(t.renderer)!.partials).toBeNull();
    expect(grid(t.renderer)!.partials).toBeNull();
    expect((froxelPartials as unknown as FakeTexture).destroyed).toBe(true);
    expect((gridPartials as unknown as FakeTexture).destroyed).toBe(true);
    expect(t.labels().filter((l) => l.includes("partials"))).toEqual([]);
    t.renderer.dispose();
  });

  it("the 'neural' feature mips go when the multiple scattering mode changes, and come back drawn", async () => {
    const t = setup({ lighting: "frame", temporal: false, multipleScattering: "neural" });
    await t.run(1);
    const mips = vdbFrameRendererScattering(t.renderer).mips;
    expect(mips).not.toBeNull();
    t.renderer.settings.multipleScattering = true;
    await t.run(3);
    expect(vdbFrameRendererScattering(t.renderer).mips).toBeNull();
    expect((mips as unknown as FakeTexture).destroyed).toBe(true);
    t.renderer.settings.multipleScattering = "neural";
    const drawn = t.renderer.redrawStats.transmittance.drawn;
    await t.run(1);
    expect(vdbFrameRendererScattering(t.renderer).mips).not.toBeNull();
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  // K7.4d-a (#66): `mlpFeatures: 'cubic'` on a last cascade with non-cubic voxels makes the cubic chain (mip 0 = level 0,
  // R >> e texels per axis); on cubic voxels, or with 'voxel', the K6.3 chain (a cube of R / 2 texels)
  it("K7.4d-a: the cubic feature chain's texture follows the last cascade's voxel aspect; the setting swaps the chain and redraws", async () => {
    const flat = [1, 0, 0, 0, 0, 0.2, 0, 0, 0, 0, 1, 0, 0, 0, -3, 1];
    const sc = (t: ReturnType<typeof setup>) => vdbFrameRendererScattering(t.renderer);
    const dims = (m: GPUTexture | null) => [m!.width, m!.height, m!.depthOrArrayLayers, m!.mipLevelCount];
    // a unit box: cubic voxels, so 'cubic' is the K6.3 chain
    const cube = setup({ lighting: "frame", temporal: false, multipleScattering: "neural", mlpFeatures: "cubic" });
    await cube.run(1);
    expect(sc(cube).reduce).toEqual([0, 0, 0]);
    expect(dims(sc(cube).mips)).toEqual([8, 8, 8, 4]);
    cube.renderer.dispose();
    // a flat box (y a fifth): voxels (h, h/8, h)
    const t = setup({ lighting: "frame", temporal: false, multipleScattering: "neural" });
    t.a.params.matrixWorld = flat;
    await t.run(1);
    const voxel = vdbFrameRendererGrid(t.renderer)!.gridVoxel[0]!;
    expect(voxel[1]).toBe(voxel[0]! / 8);
    expect(sc(t).reduce).toEqual([0, 0, 0]);
    const k63 = sc(t).mips;
    expect(dims(k63)).toEqual([8, 8, 8, 4]);
    const drawn = t.renderer.redrawStats.transmittance.drawn;
    (t.renderer.settings as VDBFrameInternalSettings).mlpFeatures = "cubic";
    await t.run(3);
    expect(sc(t).reduce).toEqual([0, 3, 0]);
    const cubic = sc(t).mips;
    expect(dims(cubic)).toEqual([16, 2, 16, 5]);
    expect((k63 as unknown as FakeTexture).destroyed).toBe(true);
    // one redraw for the new chain, none after it (a static scene keeps its chain)
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
    await t.run(3);
    expect(sc(t).mips).toBe(cubic);
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
    // spectral: both chains
    t.renderer.settings.spectral = true;
    await t.run(2);
    expect(dims(sc(t).mips)).toEqual([16, 2, 16, 5]);
    expect(dims(sc(t).absorptionMips)).toEqual([16, 2, 16, 5]);
    // back to 'voxel': the K6.3 chain again
    t.renderer.settings.spectral = false;
    (t.renderer.settings as VDBFrameInternalSettings).mlpFeatures = "voxel";
    await t.run(2);
    expect(sc(t).reduce).toEqual([0, 0, 0]);
    expect(dims(sc(t).mips)).toEqual([8, 8, 8, 4]);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  // K7.4a-3: K7.16's release kept the scattered-light mips for grey media only, so spectral 'neural' (K7.4a) made new
  // mips every update and redrew the transmittance of a static scene each frame; spectral 'multi-scale' keeps both chains
  it.each(["neural", "multi-scale"] as const)("spectral '%s' keeps its mips across updates of a static scene (the transmittance draws once)", async (mode) => {
    const t = setup({ lighting: "frame", temporal: false, spectral: true, multipleScattering: mode });
    await t.run(1);
    const sc = () => vdbFrameRendererScattering(t.renderer);
    const before = mode === "neural" ? [sc().mips, sc().absorptionMips] : [sc().multiScale, sc().multiScaleAbsorption];
    expect(before.every((x) => x)).toBe(true);
    const drawn = t.renderer.redrawStats.transmittance.drawn;
    await t.run(4);
    const after = mode === "neural" ? [sc().mips, sc().absorptionMips] : [sc().multiScale, sc().multiScaleAbsorption];
    after.forEach((x, i) => expect(x).toBe(before[i]));
    expect(before.some((x) => (x as unknown as FakeTexture).destroyed)).toBe(false);
    expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn);
    // a grey medium in the same mode drops the absorption chain
    t.renderer.settings.spectral = false;
    await t.run(3);
    expect(mode === "neural" ? sc().absorptionMips : sc().multiScaleAbsorption).toBeNull();
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });
});

/** The froxel textures' labels (the grid's partials are "grid partials"). */
const FROXEL_LABELS = /^(scatter|integrated|history \d|partials|scatter alpha|integrated alpha)$/;
const froxelLabels = (t: ReturnType<typeof setup>) => t.labels().filter((l) => FROXEL_LABELS.test(l));
/** The frame uniforms' `jitterFade.w`: 1 when the resolve reads the history. */
const usesHistory = (t: ReturnType<typeof setup>) => {
  const u = t.fake.buffers.find((b) => b.label === "vdb frame uniforms")!;
  return new Float32Array(u.data.buffer, VDB_FRAME_UNIFORMS.fields.get("jitterFade")!.offset, 4)[3];
};
/** Behind the camera (z = +3): clipped away, no froxel work. */
const BEHIND = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 3, 1];

describe("K7.16a the froxel textures go after VDB_FRAME_RELEASE_UPDATES updates without a volume in view", () => {
  it.each([
    ["grey", false, ["history 0", "history 1", "integrated", "partials", "scatter"]],
    ["spectral", true, ["history 0", "history 1", "integrated", "integrated alpha", "partials", "scatter", "scatter alpha"]],
  ] as const)("%s: every froxel texture is retired at the 120th update out of view, and made again (empty, no history) when a volume is back", async (_name, spectral, labels) => {
    const t = setup({ lighting: "volume", temporal: true, spectral });
    // two sources: the multi-group partials exist too
    const b = t.renderer.addVolume(denseSource(), { matrixWorld: box(0.3) });
    await t.run(2);
    expect(froxelLabels(t)).toEqual([...labels]);
    expect(usesHistory(t)).toBe(1);
    const before = { ...vdbFrameRendererTextures(t.renderer)! };
    const all = [before.scatter, before.integrated, ...before.history!, before.partials!, ...(before.spectral ? [before.spectral.scatterAlpha, before.spectral.integratedAlpha] : [])] as unknown as FakeTexture[];
    expect(all).toHaveLength(labels.length);
    const version = t.renderer.outputs.version;

    // out of view: kept for VDB_FRAME_RELEASE_UPDATES − 1 updates (the outputs still name them, as before K7.16a)
    t.a.params.matrixWorld = BEHIND;
    b.params.matrixWorld = BEHIND;
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1);
    expect(vdbFrameRendererTextures(t.renderer)!.integrated).toBe(before.integrated);
    expect(t.renderer.outputs.froxels!.integrated).toBe(before.integrated);
    expect(t.update().recorded).toBe(false); // the 120th
    expect(vdbFrameRendererTextures(t.renderer)).toBeNull();
    expect(t.renderer.outputs.froxels).toBeNull();
    expect(t.renderer.outputs.version).toBe(version + 1);
    // retired, not destroyed yet (two updates later, in a later task: K6.10a)
    await new Promise((r) => setTimeout(r, 0));
    expect(all.every((x) => !x.destroyed)).toBe(true);
    await t.run(2);
    expect(all.every((x) => x.destroyed)).toBe(true);
    expect(froxelLabels(t)).toEqual([]);
    // more updates out of view: nothing to free, nothing made
    await t.run(VDB_FRAME_RELEASE_UPDATES + 5);
    expect(froxelLabels(t)).toEqual([]);
    expect(t.renderer.outputs.version).toBe(version + 1);

    // back in view: new, empty textures; the first frame reads no history, the next does
    t.a.params.matrixWorld = box(0);
    b.params.matrixWorld = box(0.3);
    const u = t.update();
    expect(u.recorded).toBe(true);
    expect(u.volumes).toBe(2);
    const again = vdbFrameRendererTextures(t.renderer)!;
    expect(again.integrated).not.toBe(before.integrated);
    expect(t.renderer.outputs.froxels!.integrated).toBe(again.integrated);
    expect(t.renderer.outputs.version).toBe(version + 2);
    expect(froxelLabels(t)).toEqual([...labels]);
    expect(usesHistory(t)).toBe(0);
    t.update();
    expect(usesHistory(t)).toBe(1);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  it("an update with a volume in view restarts the count", async () => {
    const t = setup({ lighting: "volume", temporal: false });
    await t.run(1);
    const integrated = vdbFrameRendererTextures(t.renderer)!.integrated;
    t.a.params.matrixWorld = BEHIND;
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1);
    t.a.params.matrixWorld = box(0);
    await t.run(1);
    t.a.params.matrixWorld = BEHIND;
    await t.run(VDB_FRAME_RELEASE_UPDATES - 1);
    expect(vdbFrameRendererTextures(t.renderer)?.integrated).toBe(integrated);
    expect(t.renderer.outputs.froxels?.integrated).toBe(integrated);
    await t.run(3);
    expect(vdbFrameRendererTextures(t.renderer)).toBeNull();
    expect((integrated as unknown as FakeTexture).destroyed).toBe(true);
    t.renderer.dispose();
  });

  it("visible = false is no froxel work; a caster out of view keeps the shadow grid and its volume shadow map", async () => {
    const t = setup({ lighting: "frame", temporal: false, castShadows: true });
    const shadowSun: VDBFrameLight = { ...SUN, shadow: { size: 32 } } as VDBFrameLight;
    await t.run(1, [shadowSun]);
    const shadow = grid(t.renderer)!.shadow;
    const integrated = vdbFrameRendererTextures(t.renderer)!.integrated;
    expect(t.renderer.outputs.volumeShadows.size).toBe(1);
    // not drawn, still a caster: the grid and the volume shadow map keep drawing, the froxels go
    t.a.visible = false;
    await t.run(VDB_FRAME_RELEASE_UPDATES + 2, [shadowSun]);
    expect(vdbFrameRendererTextures(t.renderer)).toBeNull();
    expect((integrated as unknown as FakeTexture).destroyed).toBe(true);
    expect(froxelLabels(t)).toEqual([]);
    expect(grid(t.renderer)!.shadow).toBe(shadow);
    expect((shadow as unknown as FakeTexture).destroyed).toBe(false);
    expect(t.renderer.outputs.volumeShadows.size).toBe(1);
    t.a.visible = true;
    await t.run(1, [shadowSun]);
    expect(froxelLabels(t)).toEqual(["integrated", "scatter"]);
    expect(grid(t.renderer)!.shadow).toBe(shadow);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });
});

describe("K6.Q1d-a the 'frame' dipole targets exist only while a gather reads them (D41)", () => {
  const AMBIENT: VDBFrameLight = { id: 9, kind: "ambient", color: [0.1, 0.1, 0.1] };
  const HEMI: VDBFrameLight = { id: 10, kind: "hemisphere", sky: [0.3, 0.3, 0.3], ground: [0.1, 0.1, 0.1], up: [0, 1, 0] };
  /** `ambientDipole[1].w`: 1 while the transmittance pass writes the targets and the gathers read them. */
  const frameMode = (t: ReturnType<typeof setup>) => {
    const lights = t.fake.buffers.find((b) => b.label === "vdb frame lights")!;
    return new Float32Array(lights.data.buffer, VDB_FRAME_LIGHTS.fields.get("ambientDipole")!.offset, 12)[7];
  };
  const targets = (t: ReturnType<typeof setup>) => grid(t.renderer)!.transmittanceLayout.origins.length;
  const destroyed = (texture: GPUTexture | null) => (texture as unknown as FakeTexture).destroyed;

  it("keeps its targets: a static scene that reads them draws the transmittance once and never re-creates the stack", async () => {
    const t = setup({ lighting: "frame", temporal: false, multipleScattering: false });
    await t.run(1, [SUN, AMBIENT]);
    const first = { ...grid(t.renderer)! };
    expect(first.dipole).toBe(true);
    expect(targets(t)).toBe(5);
    expect(frameMode(t)).toBe(1);
    const made = t.live.size;
    await t.run(VDB_FRAME_RELEASE_UPDATES + 10, [SUN, AMBIENT]);
    expect(grid(t.renderer)!.transmittance).toBe(first.transmittance);
    expect(t.live.size).toBe(made);
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 1, skipped: VDB_FRAME_RELEASE_UPDATES + 10 });
    // 'octaves' reads them too: the same stack (the mode is in the signature: one redraw)
    t.renderer.settings.multipleScattering = "octaves";
    await t.run(3, [SUN, AMBIENT]);
    expect(grid(t.renderer)!.transmittance).toBe(first.transmittance);
    expect(grid(t.renderer)!.dipole).toBe(true);
    expect(frameMode(t)).toBe(1);
    t.renderer.dispose();
    expect(t.live.size).toBe(0);
  });

  it("the default scene ('neural') never has them: the stack is the isotropic setting's", async () => {
    const t = setup({ lighting: "frame", temporal: false });
    const iso = setup({ lighting: "frame", temporal: false, ambientPhase: "isotropic" });
    expect((t.renderer.settings as VDBFrameInternalSettings).ambientPhase).toBe("dipole");
    await t.run(3, [SUN, AMBIENT, HEMI]);
    await iso.run(3, [SUN, AMBIENT, HEMI]);
    expect(grid(t.renderer)!.dipole).toBe(false);
    expect(targets(t)).toBe(4);
    expect(frameMode(t)).toBe(0);
    expect(grid(t.renderer)!.transmittanceLayout).toEqual(grid(iso.renderer)!.transmittanceLayout);
    expect(t.labels()).toEqual(iso.labels());
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 1, skipped: 2 });
    t.renderer.dispose();
    iso.renderer.dispose();
  });

  for (const spectral of [false, true]) {
    const base = spectral ? 3 : 4; // one slot group when spectral (one scene light)
    const extra = spectral ? 3 : 1;
    it(`frees them when unread${spectral ? " (spectral: 3 targets)" : ""}: a setting at the next update, the lights after VDB_FRAME_RELEASE_UPDATES; back at once`, async () => {
      const t = setup({ lighting: "frame", temporal: false, multipleScattering: false, spectral });
      const lit = [SUN, AMBIENT];
      await t.run(1, lit);
      let held = { ...grid(t.renderer)! };
      expect(held.dipole).toBe(true);
      expect(targets(t)).toBe(base + extra);

      /** A setting stops the reads: the stack without the targets at the next update, the old one destroyed, one redraw. */
      const off = async (set: () => void, restore: () => void) => {
        set();
        const drawn = t.renderer.redrawStats.transmittance.drawn;
        await t.run(1, lit);
        const g = { ...grid(t.renderer)! };
        expect(g.dipole).toBe(false);
        expect(targets(t)).toBe(base);
        expect(frameMode(t)).toBe(0);
        expect(g.transmittance).not.toBe(held.transmittance);
        expect(g.shadow).toBe(held.shadow);
        await t.run(3, lit);
        expect(destroyed(held.transmittance)).toBe(true);
        // a static scene without the targets: drawn once, the stack kept
        expect(grid(t.renderer)!.transmittance).toBe(g.transmittance);
        expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
        // back on: the targets at once, a new stack, drawn again
        restore();
        await t.run(1, lit);
        const again = { ...grid(t.renderer)! };
        expect(again.dipole).toBe(true);
        expect(targets(t)).toBe(base + extra);
        expect(frameMode(t)).toBe(1);
        expect(again.transmittance).not.toBe(g.transmittance);
        expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 2);
        await t.run(3, lit);
        expect(destroyed(g.transmittance)).toBe(true);
        expect(grid(t.renderer)!.transmittance).toBe(again.transmittance);
        expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 2);
        held = again;
      };
      const s = t.renderer.settings as VDBFrameInternalSettings;
      await off(() => (s.multipleScattering = "neural"), () => (s.multipleScattering = false));
      await off(() => (s.multipleScattering = true), () => (s.multipleScattering = "octaves"));
      await off(() => (s.ambientOcclusion = false), () => (s.ambientOcclusion = true));
      await off(() => (s.ambientPhase = "isotropic"), () => (s.ambientPhase = "dipole"));

      // no distant light: nothing reads or writes them (mode 0), but the stack stays VDB_FRAME_RELEASE_UPDATES − 1 updates
      await t.run(VDB_FRAME_RELEASE_UPDATES - 1, [SUN]);
      expect(frameMode(t)).toBe(0);
      expect(grid(t.renderer)!.dipole).toBe(true);
      expect(grid(t.renderer)!.transmittance).toBe(held.transmittance);
      // a light that comes back restarts the count (and reads the kept targets: no new stack)
      await t.run(1, lit);
      expect(frameMode(t)).toBe(1);
      expect(grid(t.renderer)!.transmittance).toBe(held.transmittance);
      await t.run(VDB_FRAME_RELEASE_UPDATES - 1, [SUN]);
      expect(grid(t.renderer)!.dipole).toBe(true);
      const drawn = t.renderer.redrawStats.transmittance.drawn;
      await t.run(1, [SUN]);
      expect(grid(t.renderer)!.dipole).toBe(false);
      expect(targets(t)).toBe(base);
      expect(grid(t.renderer)!.transmittance).not.toBe(held.transmittance);
      expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
      await t.run(3, [SUN]);
      expect(destroyed(held.transmittance)).toBe(true);
      expect(t.renderer.redrawStats.transmittance.drawn).toBe(drawn + 1);
      // a hemisphere light is distant light too: at once
      await t.run(1, [SUN, HEMI]);
      expect(grid(t.renderer)!.dipole).toBe(true);
      expect(targets(t)).toBe(base + extra);

      // 'volume' lighting: no stack at all, and no targets when 'frame' comes back under 'neural'
      s.lighting = "volume";
      await t.run(1, [SUN, HEMI]);
      expect(grid(t.renderer)).toBeNull();
      s.lighting = "frame";
      s.multipleScattering = "neural";
      await t.run(1, [SUN, HEMI]);
      expect(grid(t.renderer)!.dipole).toBe(false);
      expect(targets(t)).toBe(base);
      await t.run(3, [SUN, HEMI]);
      t.renderer.dispose();
      expect(t.live.size).toBe(0);
    });
  }
});

describe("K7.15 the sky up / down marches only when something reads them (his VDB-167)", () => {
  const skyW = (t: ReturnType<typeof setup>) => {
    const lights = t.fake.buffers.find((b) => b.label === "vdb frame lights")!;
    return new Float32Array(lights.data.buffer, VDB_FRAME_LIGHTS.fields.get("sky")!.offset, 4)[3];
  };

  it("sky.w is 1 with a probe, hemisphere light, AO pairs over ambient light or the 'outward' environment, else 0", async () => {
    const t = setup({ lighting: "frame", temporal: false, ambientOcclusion: false });
    const ambient: VDBFrameLight = { id: 9, kind: "ambient", color: [0.1, 0.1, 0.1] };
    const hemi: VDBFrameLight = { id: 10, kind: "hemisphere", sky: [0.3, 0.3, 0.3], ground: [0.1, 0.1, 0.1], up: [0, 1, 0] };
    const probe: VDBFrameLight = { id: 11, kind: "probe", sh: Array.from({ length: 27 }, (_, i) => (i < 3 ? 0.1 : 0)) };
    t.update([SUN]);
    expect(skyW(t)).toBe(0);
    t.update([SUN, ambient]); // ambient without AO is unshadowed: nothing reads the sky entries
    expect(skyW(t)).toBe(0);
    t.update([SUN, hemi]);
    expect(skyW(t)).toBe(1);
    t.update([SUN, probe]);
    expect(skyW(t)).toBe(1);
    t.renderer.settings.ambientOcclusion = true;
    t.update([SUN, ambient]); // pair 0 is the sky marches
    expect(skyW(t)).toBe(1);
    t.update([SUN]);
    expect(skyW(t)).toBe(0);
    t.renderer.dispose();
  });

  it("the flag is in the transmittance signature: a light that reads the sky redraws, the same lights skip", async () => {
    const t = setup({ lighting: "frame", temporal: false, ambientOcclusion: false });
    const hemi: VDBFrameLight = { id: 10, kind: "hemisphere", sky: [0, 0, 0], ground: [0, 0, 0], up: [0, 1, 0] };
    t.update([SUN]);
    t.update([SUN]);
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 1, skipped: 1 });
    // a black hemisphere light changes no other signature value (its colours are not in it): only the march flag
    t.update([SUN, hemi]);
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 2, skipped: 1 });
    t.update([SUN, hemi]);
    expect(t.renderer.redrawStats.transmittance).toEqual({ drawn: 2, skipped: 2 });
    t.renderer.dispose();
  });

  it("the twins: skipped sky entries are 1 (diffusion, single scattering, spectral), the slots unchanged; AO pairs march anyway", () => {
    const R = 4;
    const layout: VDBFrameGridLayout = { count: 1, resolution: R, columns: 1, atlasSize: [1, 1], gridMin: [[-1, -1, -1]], gridSize: [[2, 2, 2]], gridVoxel: [[0.5, 0.5, 0.5]] };
    const gridAt = (_c: number, uvw: readonly number[]): [number, number] => [1.5 + uvw[0]! + 0.5 * uvw[1]!, 0.3];
    const lights = [[0.3, 1, 0.2, 1]] as never;
    for (const ms of [0, 0.4]) {
      const on = vdbFrameTransmittanceVoxel3d(gridAt, layout, 0, [1, 2, 1], lights, [0, 1, 0], ms, -1);
      const off = vdbFrameTransmittanceVoxel3d(gridAt, layout, 0, [1, 2, 1], lights, [0, 1, 0], ms, -1, null, { skyMarch: false });
      expect(on[0][0]).toBeLessThan(1);
      expect([off[0][0], off[0][1]]).toEqual([1, 1]);
      expect([off[0][2], off[0][3], ...off[1], ...off[2], ...off[3]]).toEqual([on[0][2], on[0][3], ...on[1], ...on[2], ...on[3]]);
      const pairs = vdbFrameTransmittanceVoxel3d(gridAt, layout, 0, [1, 2, 1], lights, [0, 1, 0], ms, -1, null, { skyMarch: false, ambientDirections: [[0, 1, 0]] });
      expect(pairs[0][0]).toBe(on[0][0]);
      const spectralAt = (_c: number, uvw: readonly number[]) => ({ extinction: [1.5 + uvw[0]!, 1.2, 0.9] as [number, number, number], absorption: [0.2, 0.2, 0.2] as [number, number, number] });
      const son = vdbFrameSpectralTransmittanceVoxel3d(spectralAt, layout, 0, [1, 2, 1], lights, [0, 1, 0], ms, -1, 0);
      const soff = vdbFrameSpectralTransmittanceVoxel3d(spectralAt, layout, 0, [1, 2, 1], lights, [0, 1, 0], ms, -1, 0, { skyMarch: false });
      expect(son[0][0]).toBeLessThan(1);
      expect([...soff[0], soff[1][0], soff[1][1]]).toEqual([1, 1, 1, 1, 1, 1]);
      expect([soff[1][2], soff[1][3], ...soff[2]]).toEqual([son[1][2], son[1][3], ...son[2]]);
    }
  });
});

describe("#4 (D49): the density filter defaults to stochastic while temporal is on", () => {
  it("resolves 'auto' from temporal; an explicit value wins", () => {
    expect(vdbFrameDensityStochastic({ temporal: true })).toBe(true);
    expect(vdbFrameDensityStochastic({ temporal: false })).toBe(false);
    expect(vdbFrameDensityStochastic({ temporal: true, densityFilter: "auto" })).toBe(true);
    expect(vdbFrameDensityStochastic({ temporal: false, densityFilter: "auto" })).toBe(false);
    expect(vdbFrameDensityStochastic({ temporal: true, densityFilter: "trilinear" })).toBe(false);
    expect(vdbFrameDensityStochastic({ temporal: false, densityFilter: "stochastic" })).toBe(true);
  });

  /** The gather pipelines' labels one update builds with these settings (defaults otherwise). */
  function gathers(settings: Partial<VDBFrameSettings & VDBFrameInternalSettings>): string[] {
    const t = setup(settings);
    const labels: string[] = [];
    const f = t.fake as unknown as Record<string, (d: GPUComputePipelineDescriptor) => unknown>;
    const make = f.createComputePipeline!.bind(f);
    f.createComputePipeline = (d) => {
      labels.push(d.label ?? "");
      return make(d);
    };
    t.update();
    t.renderer.dispose();
    return labels.filter((l) => l.startsWith("vdb frame gather"));
  }

  it.each([
    ["defaults (temporal on)", {}, true],
    ["temporal off", { temporal: false }, false],
    ["explicit trilinear, temporal on", { temporal: true, densityFilter: "trilinear" as const }, false],
    ["explicit stochastic, temporal off", { temporal: false, densityFilter: "stochastic" as const }, true],
  ])("%s", (_, settings, stochastic) => {
    const g = gathers({ lighting: "volume", ...settings });
    expect(g.length).toBeGreaterThan(0);
    expect(g.every((l) => l.includes("stochastic density") === stochastic)).toBe(true);
  });
});

// #84: the update's timestamp writes ride on its own compute passes (empty bracket passes read 0 on Chrome 159)
describe("update timestampWrites (#84)", () => {
  const querySet = { label: "qs" } as unknown as GPUQuerySet;
  function recordPasses(t: ReturnType<typeof setup>, run: () => void, timestamps: { beginningOfPassWriteIndex?: number; endOfPassWriteIndex?: number } | null) {
    void timestamps;
    const proto = Object.getPrototypeOf(t.device.createCommandEncoder()) as Record<string, (...a: unknown[]) => unknown>;
    const orig = proto.beginComputePass!;
    const seen: (GPUComputePassDescriptor | undefined)[] = [];
    proto.beginComputePass = function (this: object, desc?: GPUComputePassDescriptor) {
      seen.push(desc);
      return orig.call(this, desc);
    };
    try {
      run();
    } finally {
      proto.beginComputePass = orig;
    }
    return seen;
  }
  const frameOf = (t: ReturnType<typeof setup>, options: object) => {
    const enc = t.device.createCommandEncoder();
    t.renderer.update(enc, { frameId: 0, camera: { view: VIEW, projection: perspective(1, 1, 0.1, 100), near: 0.1, far: 100, id: 1 }, viewport: { drawingBuffer: [64, 64], canvas: [64, 64] }, lights: [SUN] }, options);
  };

  it("writes begin on the first kernel pass and end on every kernel pass (no empty bracket passes)", () => {
    const t = setup();
    const ts = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const seen = recordPasses(t, () => frameOf(t, { timestampWrites: ts }), ts);
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((d) => !/ (begin|end)$/.test(d?.label ?? ""))).toBe(true);
    expect(seen[0]!.timestampWrites).toEqual({ querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
    for (const d of seen.slice(1)) expect(d!.timestampWrites).toEqual({ querySet, endOfPassWriteIndex: 1 });
    t.renderer.dispose();
  });

  it("an end-only bracket writes no beginning", () => {
    const t = setup();
    const seen = recordPasses(t, () => frameOf(t, { timestampWrites: { querySet, endOfPassWriteIndex: 3 } }), null);
    for (const d of seen) expect(d!.timestampWrites).toEqual({ querySet, endOfPassWriteIndex: 3 });
    t.renderer.dispose();
  });

  it("no timestampWrites leaves the passes untouched", () => {
    const t = setup();
    const seen = recordPasses(t, () => frameOf(t, {}), null);
    expect(seen.length).toBeGreaterThan(0);
    for (const d of seen) expect(d!.timestampWrites).toBeUndefined();
    t.renderer.dispose();
  });

  it("an update with no kernel pass falls back to the two empty bracket passes", () => {
    const t = setup();
    t.update(); // textures exist now
    const ts = { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const seen = recordPasses(t, () => frameOf(t, { froxels: false, timestampWrites: ts }), ts);
    expect(seen.map((d) => d!.timestampWrites)).toEqual([
      { querySet, beginningOfPassWriteIndex: 0 },
      { querySet, endOfPassWriteIndex: 1 },
    ]);
    t.renderer.dispose();
  });
});
