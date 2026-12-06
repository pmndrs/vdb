/**
 * K3.2f: the core sparse source's brick cache (`brickCache: 'f32' | 'f16'`, internal) on the recording fake device:
 * off is the K6.7 source byte for byte; on, the WGSL and the group-2 layout gain the pages, marks and atlas (and the
 * f16 sampler); the page table follows the marks the sampler leaves (written here into the marks buffer by hand, as
 * the GPU would), with the fill jobs, evictions, image changes and layout changes. K3.2f-e: which frame kernels
 * read and mark (`brickKernels`), the per-kernel mark sections (`brickMarkStats`) and their counters. Kernels do not
 * run on the fake: the GPU parity probe is e2e/k3-brick.spec.ts, the allocator's own tests
 * test/tools/brick-cache.test.ts. K4.22a-c3: a partial source's fill jobs, its fallback-change invalidation and its
 * partial fill and miss WGSL. K3.2f-e1: per-volume admission (an overflowing volume's header closes; probes, waits,
 * hysteresis; image, layout and fallback changes).
 */
import { beforeEach, describe, expect, it } from "vitest";
import { VDBGridPool } from "../../src/core/index.js";
import {
  sparseSourceWgsl,
  vdbBrickFillWgsl,
  vdbFrameEmissionDirectionSpec,
  vdbFrameGatherSpec,
  vdbFrameGridDensitySpec,
  vdbSparseBrickCache,
  vdbSparseBrickCacheInfo,
  vdbSparseSetFallback,
  vdbSparseSource,
  type VDBSparseSource,
  type VDBSparseSourceInternalOptions,
  type VDBSparseSourceWgslInternalOptions,
} from "../../src/core/internal.js";
import { vdbBrickConstantWordOf, vdbBrickOrigin, vdbBrickPageLayout, vdbBuildFromDense } from "../../src/tools/internal.js";
import { computeFake, type FakePass } from "./fake-compute.js";
import { FakeBuffer, FakeDevice } from "./fake-gpu.js";
import { wgslNameProblems } from "./wgsl-names.js";

type Vec3 = [number, number, number];

interface FakeTexture {
  label: string;
  width: number;
  height: number;
  depthOrArrayLayers: number;
  format: string;
  usage: number;
  destroyed: boolean;
  destroy(): void;
  createView(): { texture: FakeTexture };
}

let fake: FakeDevice;
let device: GPUDevice;
let passes: FakePass[];
let textures: FakeTexture[];
let buffers: FakeBuffer[];
let ops: { kind: string; detail: unknown }[];
let pool: VDBGridPool;

function brickFake() {
  const c = computeFake();
  const f = c.fake as unknown as Record<string, unknown>;
  const texs: FakeTexture[] = [];
  const bufs: FakeBuffer[] = [];
  const log: { kind: string; detail: unknown }[] = [];
  f.createTexture = (d: GPUTextureDescriptor) => {
    const size = d.size as number[];
    const t: FakeTexture = {
      label: d.label ?? "",
      width: size[0]!,
      height: size[1] ?? 1,
      depthOrArrayLayers: size[2] ?? 1,
      format: d.format,
      usage: d.usage,
      destroyed: false,
      destroy() {
        this.destroyed = true;
      },
      createView() {
        return { texture: this };
      },
    };
    texs.push(t);
    return t;
  };
  f.createSampler = (d: GPUSamplerDescriptor) => ({ ...d });
  const create = c.fake.createBuffer.bind(c.fake);
  f.createBuffer = (d: { size: number; usage: number; label?: string }) => {
    const b = create(d);
    bufs.push(b);
    return b;
  };
  const encProto = Object.getPrototypeOf(c.fake.createCommandEncoder()) as Record<string, unknown>;
  // A clear lands at submit after the copies recorded before it (the fake's queue order): a copy from zeros.
  encProto.clearBuffer = function (this: { copies: unknown[] }, buffer: FakeBuffer, offset = 0, size = buffer.size - offset) {
    const zeros = { data: new Uint8Array(size), destroyed: false, invalid: false };
    this.copies.push({ kind: "copy", src: zeros, srcOffset: 0, dst: buffer, dstOffset: offset, size });
    log.push({ kind: "clear", detail: buffer.label });
  };
  encProto.copyBufferToTexture = (src: unknown, dst: { texture: FakeTexture; origin?: unknown }, size: number[]) => log.push({ kind: "copyBufferToTexture", detail: { src, origin: dst.origin, size } });
  encProto.copyTextureToTexture = (src: { texture: FakeTexture }, dst: { texture: FakeTexture }, size: number[]) => log.push({ kind: "copyTextureToTexture", detail: { from: src.texture.depthOrArrayLayers, to: dst.texture.depthOrArrayLayers, size } });
  return { ...c, textures: texs, buffers: bufs, ops: log };
}

beforeEach(async () => {
  ({ fake, device, passes, textures, buffers, ops } = brickFake());
  pool = await VDBGridPool.create(device, { initialBytes: 64 << 10 });
});

const STATS = { meanNonZero: 0.5, max: 1, activeVoxels: 10 };

function image(dims: Vec3, origin: Vec3, seed = 1): Uint32Array {
  const values = new Float32Array(dims[0] * dims[1] * dims[2]).map((_, i) => 0.1 + (((i * 7919 + seed * 104729) % 97) / 97) * 0.9);
  return vdbBuildFromDense(values, dims, { origin });
}

function frame(source: VDBSparseSource) {
  const encoder = fake.createCommandEncoder() as unknown as GPUCommandEncoder;
  pool.update(encoder);
  const u = source.update(encoder);
  fake.queue.submit([(encoder as unknown as { finish(): { copies: never[] } }).finish()]);
  return u;
}

const bricks = (s: VDBSparseSource) => vdbSparseBrickCache(s)!;
const marksBuffer = () => buffers.filter((b) => b.label.endsWith("bricks marks") && !b.destroyed).at(-1)!;
const pagesBuffer = () => buffers.filter((b) => b.label.endsWith("bricks pages") && !b.destroyed).at(-1)!;
const jobsBuffer = () => buffers.filter((b) => b.label.endsWith("bricks jobs") && !b.destroyed).at(-1)!;

/** Sets the marks of `pages` as the sampler would (atomicOr of one bit per page). */
function mark(pages: readonly number[]): void {
  const w = marksBuffer().words();
  for (const p of pages) w[p >> 5] = w[p >> 5]! | (1 << (p & 31));
}

/**
 * Runs frames until the marks set now are applied: a readback copied earlier may still be in flight (map it, apply it:
 * two frames), then the copy of these marks, its map, its apply (three more). Four frames cover both cases, each
 * followed by the readback's settle.
 */
async function cycle(source: VDBSparseSource): Promise<void> {
  for (let i = 0; i < 4; i++) {
    frame(source);
    await source.settled();
  }
}

describe("brick cache off (K3.2f)", () => {
  it("leaves the K6.7 WGSL, layout and bind entries unchanged", () => {
    const id = pool.add(image([16, 16, 16], [0, 0, 0]));
    for (const lod of ["none", "coarse-pyramid", "node-average"] as const) {
      const base = { slot: { group: 2, firstBinding: 0 }, profile: "march" as const, lod, channels: { mask: true, albedo: true, emission: true }, fastTrilinear: true, cacheAccessor: true, clamp01: false, skipEmpty: true, maxVolumes: 64 };
      const plain = sparseSourceWgsl(base);
      expect(plain).not.toMatch(/Brick/);
      const off = vdbSparseSource(pool, { lod, types: ["float"], brickCache: "off" } as VDBSparseSourceInternalOptions);
      const none = vdbSparseSource(pool, { lod, types: ["float"] });
      expect(off.wgsl({ slot: base.slot, profile: "march" })).toBe(none.wgsl({ slot: base.slot, profile: "march" }));
      expect(off.layoutEntries(base.slot)).toEqual(none.layoutEntries(base.slot));
      expect(vdbSparseBrickCacheInfo(off)).toBeNull();
      off.volume({ density: id }, { stats: STATS });
      frame(off);
      expect(buffers.some((b) => b.label.includes("bricks"))).toBe(false);
    }
  });
});

describe("brick cache WGSL and bindings (K3.2f)", () => {
  it("declares the pages, marks and atlas (f16: its sampler) after the source's bindings, matching layout and bind entries", () => {
    pool.add(image([16, 16, 16], [0, 0, 0]));
    const s2 = { group: 2, firstBinding: 3 };
    for (const lod of ["none", "coarse-pyramid", "node-average"] as const) {
      for (const brickCache of ["f32", "f16"] as const) {
        const source = vdbSparseSource(pool, { lod, types: ["float"], brickCache } as VDBSparseSourceInternalOptions);
        const wgsl = source.moduleWgsl(s2) + source.wgsl({ slot: s2, profile: "march" });
        const where = `${lod} ${brickCache}`;
        expect(wgslNameProblems(wgsl), where).toEqual([]);
        expect(wgsl.includes("`"), where).toBe(false);
        const declared = [...wgsl.matchAll(/@group\((\d+)\) @binding\((\d+)\)/g)].map((m) => `${m[1]}:${m[2]}`).sort();
        const layout = source.layoutEntries(s2);
        expect(layout.map((e) => `2:${e.binding}`).sort(), where).toEqual(declared);
        expect(source.bindEntries(s2).map((e) => e.binding), where).toEqual(layout.map((e) => e.binding));
        const first = lod === "coarse-pyramid" ? 7 : 5;
        expect(layout.slice(-(brickCache === "f16" ? 4 : 3)).map((e) => e.binding), where).toEqual(brickCache === "f16" ? [first, first + 1, first + 2, first + 3] : [first, first + 1, first + 2]);
        expect(layout.find((e) => e.binding === first)?.buffer?.type).toBe("read-only-storage");
        expect(layout.find((e) => e.binding === first + 1)?.buffer?.type).toBe("storage");
        expect(layout.find((e) => e.binding === first + 2)?.texture?.sampleType).toBe(brickCache === "f32" ? "unfilterable-float" : "float");
        // The level-0 density goes through the cache; the aux channels and the stochastic read keep the tree.
        expect(wgsl).toContain("fn vdbSrcBrickLevel0(v: u32, g: u32, p: vec3f) -> f32");
        expect(wgsl).toMatch(/vdbSrcBrickLevel0\(v, g, p\)/);
        expect(wgsl.match(/vdbSrcBrickLevel0\(/g)!.length, where).toBe(2);
        if (brickCache === "f32") expect(wgsl.match(/textureLoad\(vdbSrcBrickAtlas/g)!.length).toBe(8);
        else expect(wgsl.match(/textureSampleLevel\(vdbSrcBrickAtlas/g)!.length).toBe(1);
        source.dispose();
      }
    }
  });

  it("the fill kernels read through vdbReadValue and write the atlas (f32) or 256-byte staging rows (f16)", () => {
    const f32 = vdbBrickFillWgsl("f32", ["float", "fp8"]);
    expect(f32).toContain("texture_storage_3d<r32float, write>");
    expect(f32).toMatch(/textureStore\(brickOut, o \+ l, vec4f\(vdbReadValue\(&acc, origin \+ vec3i\(l\)\)/);
    const f16 = vdbBrickFillWgsl("f16", ["float"]);
    expect(f16).toContain("fn brickHalf(v: f32) -> u32");
    expect(f16).toContain("brickOut[wid.x * 5184u + row * 64u + w]");
  });

  it("rejects bad options", () => {
    expect(() => vdbSparseSource(pool, { brickCache: "f8" } as unknown as VDBSparseSourceInternalOptions)).toThrow(/brickCache/);
    expect(() => vdbSparseSource(pool, { brickCache: "f32", brickBudget: 0 } as VDBSparseSourceInternalOptions)).toThrow(/brickBudget/);
    expect(() => vdbSparseSource(pool, { brickCache: "f32", brickCapacity: 0 } as VDBSparseSourceInternalOptions)).toThrow(/brickCapacity/);
  });
});

describe("brick cache page table (K3.2f)", () => {
  it("lays out a header per slot and the pages of each volume; marked pages get bricks and fill jobs", async () => {
    const a = pool.add(image([20, 20, 20], [-5, 0, 3]));
    const b = pool.add(image([9, 9, 9], [0, 0, 0], 2));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32" } as VDBSparseSourceInternalOptions);
    const va = source.volume({ density: a }, { stats: STATS });
    const vb = source.volume({ density: b }, { stats: STATS });
    frame(source);
    const cache = bricks(source);
    const la = vdbBrickPageLayout(va.indexBox);
    const lb = vdbBrickPageLayout(vb.indexBox);
    expect(cache.region(0)).toEqual({ base: 0, layout: la, gridId: a });
    expect(cache.region(1)).toEqual({ base: la.count, layout: lb, gridId: b });
    const head = pagesBuffer().words();
    expect([...head.subarray(0, 8)]).toEqual([0, ...la.dims, la.count, ...lb.dims]);
    expect(head[8]).toBe(0xffffffff); // slot 2: no volume
    // Marks of a few pages (global numbers), then the copy / map / apply cycle.
    const marked = [0, 5, la.count + 1];
    mark(marked);
    await cycle(source);
    const info = vdbSparseBrickCacheInfo(source)!;
    expect(info.marked).toBe(3);
    expect(info.misses).toBe(3);
    expect(info.fillsLast).toBe(3);
    expect(info.resident).toBe(3);
    const words = pagesBuffer().words();
    const H = cache.headerWords;
    expect([words[H + 0], words[H + 5], words[H + la.count + 1]]).toEqual([1, 2, 3]);
    expect(words[H + 1]).toBe(0);
    // One fill pass of 3 workgroups, its jobs: (origin, slot), (grid, 0, 0, 0).
    const fill = passes.filter((p) => p.pipeline.entry === "vdbBrickFillCs");
    expect(fill.length).toBe(1);
    expect(fill[0]!.dispatch).toEqual([3]);
    const jobs = new Int32Array(jobsBuffer().data.buffer, 0, 24);
    expect([...jobs.subarray(0, 8)]).toEqual([...vdbBrickOrigin(la, 0), 0, a, 0, 0, 0]);
    expect([...jobs.subarray(8, 16)]).toEqual([...vdbBrickOrigin(la, 5), 1, a, 0, 0, 0]);
    expect([...jobs.subarray(16, 24)]).toEqual([...vdbBrickOrigin(lb, 1), 2, b, 0, 0, 0]);
    // The marks were copied out, then cleared (copy before clear in the encoder).
    expect(ops.filter((o) => o.kind === "clear").length).toBeGreaterThan(0);
    expect([...marksBuffer().words()].every((w) => w === 0)).toBe(true);
    // Marked again: resident, no new fills.
    mark(marked);
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.fillsLast).toBe(0);
    expect(vdbSparseBrickCacheInfo(source)!.misses).toBe(0);
    expect(passes.filter((p) => p.pipeline.entry === "vdbBrickFillCs").length).toBe(1);
  });

  it("evicts the least recently marked brick when full, and zeroes its page", async () => {
    const a = pool.add(image([24, 8, 8], [0, 0, 0]));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickCapacity: 2 } as VDBSparseSourceInternalOptions);
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    mark([0, 1]);
    await cycle(source);
    mark([1]);
    await cycle(source);
    mark([2]);
    await cycle(source);
    const info = vdbSparseBrickCacheInfo(source)!;
    expect(info.capacity).toBe(2);
    expect(info.evictions).toBe(1);
    const H = bricks(source).headerWords;
    const w = pagesBuffer().words();
    expect([w[H], w[H + 1], w[H + 2]]).toEqual([0, 2, 1]); // page 0 lost slot 0 to page 2
  });

  it("overflows instead of evicting bricks marked in the same window; the budget caps fills per update", async () => {
    const a = pool.add(image([32, 8, 8], [0, 0, 0]));
    // K3.2f-e1: without admission (4 marked pages would not fit 3 bricks: the volume would be denied).
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f16", brickCapacity: 3, brickBudget: 2, brickAdmission: false } as VDBSparseSourceInternalOptions);
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    mark([0, 1, 2, 3]);
    await cycle(source);
    let info = vdbSparseBrickCacheInfo(source)!;
    expect([info.fillsLast, info.overflow, info.resident]).toEqual([2, 2, 2]);
    // f16: one copyBufferToTexture per brick, 256-byte rows
    const copies = ops.filter((o) => o.kind === "copyBufferToTexture").map((o) => o.detail as { src: { bytesPerRow: number; rowsPerImage: number; offset: number }; size: number[] });
    expect(copies.length).toBe(2);
    expect(copies.map((c) => [c.src.bytesPerRow, c.src.rowsPerImage, c.src.offset, ...c.size])).toEqual([
      [256, 9, 0, 9, 9, 9],
      [256, 9, 20736, 9, 9, 9],
    ]);
    mark([0, 1, 2, 3]);
    await cycle(source);
    info = vdbSparseBrickCacheInfo(source)!;
    expect([info.fillsLast, info.overflow, info.resident, info.evictions]).toEqual([1, 1, 3, 0]);
  });

  it("drops a volume's bricks when its image changes, keeps the others', and refills on the next marks", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const b = pool.add(image([16, 8, 8], [0, 0, 0], 3));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32" } as VDBSparseSourceInternalOptions);
    source.volume({ density: a }, { stats: STATS });
    source.volume({ density: b }, { stats: STATS });
    frame(source);
    mark([0, 1, 2, 3]);
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(4);
    pool.replace(a, image([16, 8, 8], [0, 0, 0], 9));
    frame(source);
    const H = bricks(source).headerWords;
    const w = pagesBuffer().words();
    expect([w[H], w[H + 1], w[H + 2], w[H + 3]]).toEqual([0, 0, 3, 4]);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(2);
    mark([0, 1]);
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(4);
    expect(pagesBuffer().words()[H]).not.toBe(0);
  });

  it("a layout change moves kept volumes' pages with their bricks and discards marks of the old numbering", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const b = pool.add(image([24, 8, 8], [0, 0, 0], 3));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32" } as VDBSparseSourceInternalOptions);
    const va = source.volume({ density: a }, { stats: STATS });
    source.volume({ density: b }, { stats: STATS });
    frame(source);
    mark([0, 2, 4]); // a's page 0; b's pages 0 and 2 (global 2, 4)
    await cycle(source);
    const before = vdbSparseBrickCacheInfo(source)!;
    expect(before.resident).toBe(3);
    const marksBefore = marksBuffer();
    va.remove();
    mark([1]); // in flight under the old numbering: must not be applied
    frame(source);
    const cache = bricks(source);
    expect(cache.region(1)!.base).toBe(0);
    expect(marksBuffer()).not.toBe(marksBefore);
    const H = cache.headerWords;
    const w = pagesBuffer().words();
    expect([...w.subarray(0, 4)]).toEqual([0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff]);
    expect([...w.subarray(4, 8)]).toEqual([0, 3, 1, 1]);
    expect([w[H], w[H + 1], w[H + 2]]).toEqual([2, 0, 3]); // b's bricks kept their slots, at b's new base 0
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(2);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(1);
  });

  it("grows the atlas by layers (copying the old one) up to its capacity, and gives volumes past pagesMax no pages", async () => {
    const a = pool.add(image([64, 40, 64], [0, 0, 0])); // 8 x 5 x 8 = 320 pages
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickBudget: 400 } as VDBSparseSourceInternalOptions);
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    const atlas0 = bricks(source).atlas;
    expect([atlas0.width, atlas0.height, atlas0.depthOrArrayLayers]).toEqual([144, 144, 9]);
    mark(Array.from({ length: 150 }, (_, i) => i));
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.capacity).toBe(256);
    mark(Array.from({ length: 150 }, (_, i) => 150 + i));
    await cycle(source);
    const info = vdbSparseBrickCacheInfo(source)!;
    expect(info.capacity).toBe(512);
    expect(info.resident).toBe(300);
    expect(ops.filter((o) => o.kind === "copyTextureToTexture").map((o) => o.detail)).toEqual([{ from: 9, to: 18, size: [144, 144, 9] }]);
    expect(atlas0.destroyed || textures.includes(atlas0)).toBe(true);
    const small = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickPagesMax: 10 } as VDBSparseSourceInternalOptions);
    small.volume({ density: a }, { stats: STATS });
    frame(small);
    expect(vdbSparseBrickCacheInfo(small)!.volumesWithoutPages).toBe(1);
    expect(bricks(small).region(0)!.base).toBe(-1);
  });
});

/** K3.2f's level-0 read (marks, then the brick, else the tree): the 'all' WGSL keeps this text byte for byte. */
const K32F_LEVEL0 = `        let page = h.x + c.x + (c.y + c.z * h.z) * h.y;
        let bit = 1u << (page & 31u);
        if (atomicLoad(&vdbSrcBrickMarks[page >> 5u]) & bit) == 0u {
            atomicOr(&vdbSrcBrickMarks[page >> 5u], bit);
        }
        let e = vdbSrcBrickPages[256u + page];
        if e != 0u {
            return vdbSrcBrickSample(e - 1u, p);
        }
    }
    return vdbSrcLevel0(g, p);`;

describe("brick cache kernels (K3.2f-e)", () => {
  const slot = { group: 2, firstBinding: 0 };
  const level0 = (wgsl: string) => wgsl.slice(wgsl.indexOf("fn vdbSrcBrickLevel0"), wgsl.indexOf("\n}", wgsl.indexOf("fn vdbSrcBrickLevel0")) + 2);
  const kernelWgsl = (source: VDBSparseSource, brickKernel?: "gather" | "grid" | "emission") =>
    source.wgsl({ slot, profile: "march", ...(brickKernel ? { brickKernel } : {}) } as VDBSparseSourceWgslInternalOptions);

  it("'all' without stats is the K3.2f WGSL for every kernel; the frame specs name their kernel", () => {
    const a = pool.add(image([16, 16, 16], [0, 0, 0]));
    const e = pool.add(image([16, 16, 16], [0, 0, 0], 4));
    for (const brickCache of ["f32", "f16"] as const) {
      const source = vdbSparseSource(pool, { lod: "coarse-pyramid", types: ["float"], brickCache } as VDBSparseSourceInternalOptions);
      source.volume({ density: a, emission: e }, { stats: STATS });
      const base = kernelWgsl(source);
      expect(base).toContain(K32F_LEVEL0);
      for (const k of ["gather", "grid", "emission"] as const) expect(kernelWgsl(source, k)).toBe(base);
      // The specs: the gather, grid density and emission direction kernels each carry the source's (same) text.
      for (const spec of [vdbFrameGatherSpec(source, { multi: false, lighting: "frame" }), vdbFrameGridDensitySpec(source, { multi: false }), vdbFrameEmissionDirectionSpec(source, {})]) {
        expect(spec.code).toContain(K32F_LEVEL0);
      }
      source.dispose();
    }
  });

  it("'gather-marks': only the gather marks, every kernel reads bricks; 'gather-only': the others read the tree", () => {
    const a = pool.add(image([16, 16, 16], [0, 0, 0]));
    const e = pool.add(image([16, 16, 16], [0, 0, 0], 4));
    const marks = (w: string) => (level0(w).match(/atomicOr\(/g) ?? []).length;
    const reads = (w: string) => (level0(w).match(/vdbSrcBrickSample\(/g) ?? []).length;
    for (const brickKernels of ["gather-marks", "gather-only"] as const) {
      const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickKernels } as VDBSparseSourceInternalOptions);
      source.volume({ density: a, emission: e }, { stats: STATS });
      const gather = vdbFrameGatherSpec(source, { multi: false, lighting: "frame" }).code;
      const grid = vdbFrameGridDensitySpec(source, { multi: false }).code;
      const emission = vdbFrameEmissionDirectionSpec(source, {}).code;
      expect([marks(gather), reads(gather)], brickKernels).toEqual([1, 1]);
      expect(gather).toContain(K32F_LEVEL0);
      const other = brickKernels === "gather-marks" ? [0, 1] : [0, 0];
      expect([marks(grid), reads(grid)], brickKernels).toEqual(other);
      expect([marks(emission), reads(emission)], brickKernels).toEqual(other);
      if (brickKernels === "gather-only") expect(level0(grid)).toBe("fn vdbSrcBrickLevel0(v: u32, g: u32, p: vec3f) -> f32 {\n    return vdbSrcLevel0(g, p);\n}");
      // One group-2 layout for every kernel (the bind group is shared), names clean.
      expect(wgslNameProblems(source.moduleWgsl(slot) + kernelWgsl(source, "grid"))).toEqual([]);
      expect(() => kernelWgsl(source, "slice" as never)).toThrow(/brickKernel/);
      source.dispose();
    }
    expect(() => vdbSparseSource(pool, { brickCache: "f32", brickKernels: "grid" } as unknown as VDBSparseSourceInternalOptions)).toThrow(/brickKernels/);
    expect(() => vdbSparseSource(pool, { brickCache: "f32", brickMarkStats: 1 } as unknown as VDBSparseSourceInternalOptions)).toThrow(/brickMarkStats/);
    // Off: the kernel name changes nothing (the K6.7 text).
    const off = vdbSparseSource(pool, { lod: "none", types: ["float"] });
    expect(kernelWgsl(off, "grid")).toBe(kernelWgsl(off));
  });

  /** Sets the marks of `pages` in `section` of a stats marks buffer (3 sections), as the kernel of that section would. */
  function markIn(section: number, pages: readonly number[]): void {
    const b = marksBuffer();
    const w = b.words();
    const sectionWords = b.size / 4 / 3;
    for (const p of pages) w[section * sectionWords + (p >> 5)] = w[section * sectionWords + (p >> 5)]! | (1 << (p & 31));
  }

  it("brickMarkStats: one marks section per kernel at the WGSL's address, counted per kernel; the policy picks which take bricks", async () => {
    const a = pool.add(image([40, 40, 40], [0, 0, 0])); // 5³ = 125 pages: 4 words, 16 bytes a section
    for (const brickKernels of ["all", "gather-marks"] as const) {
      const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickKernels, brickMarkStats: true } as VDBSparseSourceInternalOptions);
      source.volume({ density: a }, { stats: STATS });
      // The WGSL: each kernel its section of three, split by arrayLength.
      const words = ["gather", "grid", "emission"].map((k, i) => {
        const w = level0(kernelWgsl(source, k as "gather"));
        expect(w, k).toContain(`let word = ${i}u * (arrayLength(&vdbSrcBrickMarks) / 3u) + (page >> 5u);`);
        return (w.match(/atomicOr\(&vdbSrcBrickMarks\[word\], bit\)/g) ?? []).length;
      });
      expect(words).toEqual([1, 1, 1]);
      frame(source);
      expect(marksBuffer().size).toBe(3 * 16);
      const gather = [0, 1, 2, 64];
      const grid = [1, 2, 3, 100, 124];
      const emission = [2, 64, 5];
      markIn(0, gather);
      markIn(1, grid);
      markIn(2, emission);
      await cycle(source);
      const info = vdbSparseBrickCacheInfo(source)!;
      const km = info.kernelMarks!;
      expect(info.kernels).toBe(brickKernels);
      expect(km.union).toBe(8); // 0, 1, 2, 3, 5, 64, 100, 124
      expect([km.gather.marked, km.grid.marked, km.emission.marked]).toEqual([4, 5, 3]);
      expect([km.gather.markedPeak, km.grid.markedPeak, km.emission.markedPeak, km.unionPeak]).toEqual([4, 5, 3, 8]);
      expect([km.gather.only, km.grid.only, km.emission.only]).toEqual([1, 3, 1]); // 0 | 3, 100, 124 | 5
      expect([km.gather.misses, km.grid.misses, km.emission.misses]).toEqual([4, 5, 3]);
      if (brickKernels === "all") {
        expect([info.marked, info.resident, km.gather.fillsLast, km.grid.fillsLast, km.emission.fillsLast]).toEqual([8, 8, 4, 5, 3]);
      } else {
        // Only the gather's pages take bricks: the grid's other pages keep reading the tree.
        expect([info.marked, info.resident, km.gather.fillsLast, km.grid.fillsLast, km.emission.fillsLast]).toEqual([4, 4, 4, 2, 2]);
        const H = bricks(source).headerWords;
        const t = pagesBuffer().words();
        expect([0, 1, 2, 64].every((p) => t[H + p] !== 0)).toBe(true);
        expect([3, 5, 100, 124].every((p) => t[H + p] === 0)).toBe(true);
      }
      // Same marks again: the policy's pages hit; the grid's own pages still miss under 'gather-marks'.
      markIn(0, gather);
      markIn(1, grid);
      markIn(2, emission);
      await cycle(source);
      const again = vdbSparseBrickCacheInfo(source)!.kernelMarks!;
      expect([again.gather.misses, again.grid.misses, again.emission.misses]).toEqual(brickKernels === "all" ? [0, 0, 0] : [0, 3, 1]);
      expect(again.gather.fills).toBe(4);
      // A window without the grid's and emission's marks (their grids not redrawn): the peaks keep their working sets.
      markIn(0, gather);
      await cycle(source);
      const quiet = vdbSparseBrickCacheInfo(source)!.kernelMarks!;
      expect([quiet.grid.marked, quiet.grid.markedPeak, quiet.emission.markedPeak, quiet.union, quiet.unionPeak]).toEqual([0, 5, 3, 4, 8]);
      source.dispose();
    }
    // Without stats: one section, no per-kernel counters.
    const plain = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickKernels: "gather-marks" } as VDBSparseSourceInternalOptions);
    plain.volume({ density: a }, { stats: STATS });
    frame(plain);
    expect(marksBuffer().size).toBe(16);
    expect(vdbSparseBrickCacheInfo(plain)!.kernelMarks).toBeNull();
  });
});

describe("brick cache with partial grids (K4.22a-c3)", () => {
  const partialSource = (mode: "f32" | "f16" = "f32") =>
    vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: mode, partial: true } as VDBSparseSourceInternalOptions);
  const fills = () => passes.filter((p) => p.pipeline.entry === "vdbBrickFillCs");

  it("the default fill and source WGSL do not move; a partial source fills with the partial kernel and misses through the partial rule", () => {
    // Pinned K3.2f texts (82d3eae): the partial variant is a separate kernel.
    expect(vdbBrickFillWgsl("f32", ["float"])).not.toContain("vdbLeafAddress");
    expect(vdbBrickFillWgsl("f16", ["float"])).not.toContain("brickArrived");
    const f32 = vdbBrickFillWgsl("f32", ["float"], true);
    expect(f32).toContain("fn vdbLeafAddress(");
    expect(f32).toMatch(/for \(var k = 0u; k < 8u; k\+\+\) \{\n {8}let a = vdbLeafAddress\(acc, origin \+ vec3i\(vec3u\(k & 1u, \(k >> 1u\) & 1u, k >> 2u\) \* 8u\)\);/);
    expect(f32).toContain("if a != 0u && a >= arrived {");
    expect(f32).toContain("return vdbSample(accP, vdbWorldToIndex(pg, vdbIndexToWorld(g, vec3f(ijk))));");
    expect(f32).toContain("textureStore(brickOut, o + l, vec4f(brickValue(&acc, &accP, full, g, pg, origin + vec3i(l)), 0.0, 0.0, 0.0));");
    const f16 = vdbBrickFillWgsl("f16", ["float"], true);
    expect(f16).toContain("hi = brickHalf(brickValue(&acc, &accP, full, g, pg, ijk + vec3i(1, 0, 0)));");
    expect(wgslNameProblems(f32)).toEqual([]);
    expect(wgslNameProblems(f16)).toEqual([]);
    const base: VDBSparseSourceWgslInternalOptions = { slot: { group: 2, firstBinding: 0 }, profile: "march" };
    const plain = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32" } as VDBSparseSourceInternalOptions).wgsl(base);
    expect(plain).not.toContain("vdbSrcPartialLevel0");
    const partial = partialSource().wgsl(base);
    // The miss (a page without a brick) reads the partial rule, never the bare tree.
    const fn = partial.slice(partial.indexOf("fn vdbSrcBrickLevel0("));
    expect(fn.slice(0, fn.indexOf("\n}") + 2)).toMatch(/\n {4}return vdbSrcPartialLevel0\(v, g, p\);\n\}$/);
    for (const kernels of ["gather-only"] as const) {
      const src = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", brickKernels: kernels, partial: true } as VDBSparseSourceInternalOptions);
      const grid = src.wgsl({ ...base, brickKernel: "grid" } as VDBSparseSourceWgslInternalOptions);
      expect(grid).toMatch(/fn vdbSrcBrickLevel0\(v: u32, g: u32, p: vec3f\) -> f32 \{\n {4}return vdbSrcPartialLevel0\(v, g, p\);/);
    }
  });

  it("fill jobs carry the preview and arrived; a fallback change drops the volume's bricks, which refill under the new one", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const preview = pool.add(image([8, 4, 4], [0, 0, 0], 5));
    const b = pool.add(image([16, 8, 8], [0, 0, 0], 3));
    const source = partialSource();
    source.volume({ density: a }, { stats: STATS });
    source.volume({ density: b }, { stats: STATS });
    vdbSparseSetFallback(source, 0, { grid: preview, arrived: 4000 });
    frame(source);
    mark([0, 1, 2, 3]);
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(4);
    expect(fills()[0]!.pipeline.code).toContain("fn brickArrived(");
    let jobs = new Int32Array(jobsBuffer().data.buffer, 0, 32);
    expect([...jobs.subarray(4, 8)]).toEqual([a, preview, 4000, 0]);
    expect([...jobs.subarray(28, 32)]).toEqual([b, -1, 0, 0]); // no fallback: the full grid
    // More bytes arrived: the volume's two bricks go (one of them may hold preview data), the other volume's stay.
    vdbSparseSetFallback(source, 0, { grid: preview, arrived: 9000 });
    frame(source);
    const H = bricks(source).headerWords;
    let w = pagesBuffer().words();
    expect([w[H], w[H + 1], w[H + 2], w[H + 3]]).toEqual([0, 0, 3, 4]);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(2);
    mark([0, 1]);
    await cycle(source);
    jobs = new Int32Array(jobsBuffer().data.buffer, 0, 16);
    expect([...jobs.subarray(4, 8)]).toEqual([a, preview, 9000, 0]);
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(4);
    // The same fallback again: nothing dropped. Cleared: dropped, refilled from the full grid.
    vdbSparseSetFallback(source, 0, { grid: preview, arrived: 9000 });
    frame(source);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(2);
    vdbSparseSetFallback(source, 0, null);
    frame(source);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(4);
    mark([0]);
    await cycle(source);
    jobs = new Int32Array(jobsBuffer().data.buffer, 0, 8);
    expect([...jobs.subarray(4, 8)]).toEqual([a, -1, 0, 0]);
    // A new preview image drops them too (its texels are in the bricks).
    vdbSparseSetFallback(source, 0, { grid: preview, arrived: 9000 });
    frame(source);
    mark([0, 1]);
    await cycle(source);
    const before = vdbSparseBrickCacheInfo(source)!.dropped;
    pool.replace(preview, image([8, 4, 4], [0, 0, 0], 6));
    frame(source);
    expect(vdbSparseBrickCacheInfo(source)!.dropped).toBe(before + 2);
    w = pagesBuffer().words();
    expect([w[H], w[H + 1]]).toEqual([0, 0]);
  });

  it("fills nothing for a volume whose preview is not resident (its misses read the partial rule)", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const preview = pool.add(image([8, 4, 4], [0, 0, 0], 5));
    const source = partialSource();
    source.volume({ density: a }, { stats: STATS });
    vdbSparseSetFallback(source, 0, { grid: preview, arrived: 4000 });
    frame(source);
    pool.remove(preview);
    frame(source);
    mark([0, 1]);
    await cycle(source);
    expect(vdbSparseBrickCacheInfo(source)!.resident).toBe(0);
    expect(fills().length).toBe(0);
  });

  it("a plain source's jobs and fill kernel are the K3.2f ones", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32" } as VDBSparseSourceInternalOptions);
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    mark([0]);
    await cycle(source);
    expect(fills()[0]!.pipeline.code).toBe(vdbBrickFillWgsl("f32", ["float"]));
    expect([...new Int32Array(jobsBuffer().data.buffer, 0, 8).subarray(4, 8)]).toEqual([a, 0, 0, 0]);
  });
});

describe("constant pages (K3.2f-d)", () => {
  const slot = { group: 2, firstBinding: 0 };
  const fills = () => passes.filter((p) => p.pipeline.entry === "vdbBrickFillCs");
  const constantsBuffer = () => buffers.filter((b) => b.label.endsWith("bricks constants") && !b.destroyed).at(-1)!;
  const bitsOf = (v: number) => new Uint32Array(new Float32Array([v]).buffer)[0]!;
  const opts = (extra: object = {}) => ({ lod: "none", types: ["float"], brickCache: "f32", ...extra }) as VDBSparseSourceInternalOptions;

  it("off: the source WGSL and the fill are the K3.2f ones; the option needs f32 and no partial", () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const off = vdbSparseSource(pool, opts());
    off.volume({ density: a }, { stats: STATS });
    const on = vdbSparseSource(pool, opts({ brickConstant: true }));
    on.volume({ density: a }, { stats: STATS });
    const plain = off.wgsl({ slot, profile: "march" });
    const flagged = on.wgsl({ slot, profile: "march" });
    expect(plain).not.toContain("0x80000000u");
    expect(flagged).toContain("return bitcast<f32>(e << 1u);");
    expect(flagged.replace(/\n {12}\/\/ K3\.2f-d[^\n]*\n {12}if \(e & 0x80000000u\) != 0u \{\n {16}return bitcast<f32>\(e << 1u\);\n {12}\}/, "")).toBe(plain);
    expect(vdbBrickFillWgsl("f32", ["float"], false, false)).toBe(vdbBrickFillWgsl("f32", ["float"]));
    expect(() => vdbSparseSource(pool, opts({ brickCache: "f16", brickConstant: true }))).toThrow(/f32/);
    expect(() => vdbSparseSource(pool, opts({ brickConstant: 1 }))).toThrow(/boolean/);
  });

  it("a page the fill found constant gives its slot back and reads its page word; marked again it takes no brick", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const source = vdbSparseSource(pool, opts({ brickConstant: true }));
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    const H = bricks(source).headerWords;
    mark([0, 1]);
    for (let i = 0; i < 6 && fills().length === 0; i++) {
      frame(source);
      await source.settled();
    }
    expect(fills().length).toBe(1);
    expect(fills()[0]!.pipeline.code).toBe(vdbBrickFillWgsl("f32", ["float"], false, true));
    expect([pagesBuffer().words()[H], pagesBuffer().words()[H + 1]]).toEqual([1, 2]);
    // The GPU's result: job 0 (page 0) is constant 0.5, job 1 is not.
    const word = vdbBrickConstantWordOf(bitsOf(0.5));
    constantsBuffer().words().set([word, 0]);
    for (let i = 0; i < 4; i++) {
      frame(source);
      await source.settled();
    }
    let info = vdbSparseBrickCacheInfo(source)!;
    expect(info.constant).toBe(1);
    expect(info.constantFreed).toBe(1);
    expect(info.resident).toBe(1);
    expect([pagesBuffer().words()[H], pagesBuffer().words()[H + 1]]).toEqual([word, 2]);
    // Marked again: page 0 takes no brick (no fill), page 1 keeps its own.
    mark([0, 1]);
    await cycle(source);
    info = vdbSparseBrickCacheInfo(source)!;
    expect(info.misses).toBe(0);
    expect(fills().length).toBe(1);
    // An image change drops the constant page with the bricks.
    pool.replace(a, image([16, 8, 8], [0, 0, 0], 9));
    frame(source);
    expect([pagesBuffer().words()[H], pagesBuffer().words()[H + 1]]).toEqual([0, 0]);
    expect(vdbSparseBrickCacheInfo(source)!.constant).toBe(0);
  });

  it("results that land after the image changed are dropped (stale)", async () => {
    const a = pool.add(image([16, 8, 8], [0, 0, 0]));
    const source = vdbSparseSource(pool, opts({ brickConstant: true }));
    source.volume({ density: a }, { stats: STATS });
    frame(source);
    const H = bricks(source).headerWords;
    mark([0]);
    for (let i = 0; i < 6 && fills().length === 0; i++) {
      frame(source);
      await source.settled();
    }
    constantsBuffer().words().set([vdbBrickConstantWordOf(bitsOf(0.5))]);
    pool.replace(a, image([16, 8, 8], [0, 0, 0], 9));
    for (let i = 0; i < 4; i++) {
      frame(source);
      await source.settled();
    }
    expect(vdbSparseBrickCacheInfo(source)!.constant).toBe(0);
    expect(pagesBuffer().words()[H]).toBe(0);
  });
});

describe("brick cache admission (K3.2f-e1)", () => {
  const NO = 0xffffffff;
  const source = (extra: Partial<VDBSparseSourceInternalOptions> = {}) =>
    vdbSparseSource(pool, { lod: "none", types: ["float"], brickCache: "f32", ...extra } as VDBSparseSourceInternalOptions);
  /** `n` frames, each after marking `pages` (the sampler marks every frame it reads them), each followed by a settle. */
  async function run(s: VDBSparseSource, pages: readonly number[], n: number): Promise<void> {
    for (let i = 0; i < n; i++) {
      mark(pages);
      frame(s);
      await s.settled();
    }
  }
  const head = (v: number) => pagesBuffer().words()[4 * v];
  const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i);

  it("adds no WGSL: on or off, the source text is the same (a denied volume's header reads 'no pages')", () => {
    const base: VDBSparseSourceWgslInternalOptions = { slot: { group: 2, firstBinding: 0 }, profile: "march" };
    for (const brickCache of ["f32", "f16"] as const) {
      const on = vdbSparseSource(pool, { lod: "coarse-pyramid", types: ["float"], brickCache } as VDBSparseSourceInternalOptions);
      const off = vdbSparseSource(pool, { lod: "coarse-pyramid", types: ["float"], brickCache, brickAdmission: false } as VDBSparseSourceInternalOptions);
      expect(on.wgsl(base)).toBe(off.wgsl(base));
      expect(on.wgsl(base)).toContain("if h.x != 0xffffffffu && all(c < h.yzw) {");
    }
    expect(() => source({ brickAdmission: "yes" as unknown as boolean })).toThrow(/brickAdmission/);
  });

  it("denies a volume whose marks overflow the atlas: header closed, bricks freed; a volume that fits keeps the cache", async () => {
    const a = pool.add(image([32, 8, 8], [0, 0, 0])); // 4 pages: 0..3
    const b = pool.add(image([8, 8, 8], [0, 0, 0], 2)); // 1 page: 4
    const s = source({ brickCapacity: 3 });
    s.volume({ density: a }, { stats: STATS });
    s.volume({ density: b }, { stats: STATS });
    frame(s);
    await run(s, [0, 1, 4], 4);
    let info = vdbSparseBrickCacheInfo(s)!;
    expect([info.resident, info.admission.denied, info.admission.denials]).toEqual([3, 0, 0]);
    const cache = bricks(s);
    expect(cache.admission(0)).toEqual({ admitted: true, probing: false, pages: 2, retryAt: 0, backoff: 0 });
    // a now reads 4 pages: 1 + 4 > 3, the smaller b stays. a's two bricks go, its header closes.
    await run(s, [0, 1, 2, 3, 4], 4);
    info = vdbSparseBrickCacheInfo(s)!;
    expect(cache.admission(0)).toMatchObject({ admitted: false, probing: false, pages: 4, backoff: 16 });
    expect(cache.admission(1)).toMatchObject({ admitted: true, pages: 1 });
    expect(info.admission).toMatchObject({ enabled: true, denied: 1, deniedPages: 4, denials: 1, probes: 0 });
    expect(info.resident).toBe(1);
    expect(info.dropped).toBe(2);
    expect([head(0), head(1)]).toEqual([NO, 4]);
    const H = cache.headerWords;
    const w = pagesBuffer().words();
    expect([w[H], w[H + 1], w[H + 2], w[H + 3]]).toEqual([0, 0, 0, 0]);
    expect(w[H + 4]).not.toBe(0);
    // Marks of a that were in flight (frames before the header closed) take no bricks.
    const fillsBefore = info.fills;
    await run(s, [0, 1, 2, 4], 4);
    info = vdbSparseBrickCacheInfo(s)!;
    expect(info.fills).toBe(fillsBefore);
    expect(info.resident).toBe(1);
  });

  it("probes again after its wait; an overflowing probe doubles the wait, one that fits 7/8 of the atlas is admitted", async () => {
    const a = pool.add(image([64, 8, 8], [0, 0, 0])); // 8 pages
    const s = source({ brickCapacity: 4 });
    s.volume({ density: a }, { stats: STATS });
    frame(s);
    const cache = bricks(s);
    await run(s, range(0, 8), 4);
    expect(cache.admission(0)).toMatchObject({ admitted: false, backoff: 16 });
    // Closed: frames until the probe opens it again, about 16 updates after the denial.
    let waited = 0;
    while (!cache.admission(0)!.admitted && waited < 40) {
      await run(s, [], 1);
      waited++;
    }
    expect(waited).toBeGreaterThan(10);
    expect(waited).toBeLessThanOrEqual(16);
    expect(cache.admission(0)).toMatchObject({ admitted: true, probing: true });
    expect(head(0)).toBe(0);
    expect(vdbSparseBrickCacheInfo(s)!.admission.probes).toBe(1);
    // The probe still reads 8 pages: denied again, the wait doubles; nothing was filled.
    await run(s, range(0, 8), 6);
    expect(cache.admission(0)).toMatchObject({ admitted: false, probing: false, pages: 8, backoff: 32 });
    expect(vdbSparseBrickCacheInfo(s)!.fills).toBe(0);
    // Camera moved: 4 pages fit the atlas but not 7/8 of it (3): the next probe stays out.
    for (let i = 0; i < 40 && !cache.admission(0)!.admitted; i++) await run(s, [], 1);
    expect(cache.admission(0)!.probing).toBe(true);
    await run(s, range(0, 4), 6);
    expect(cache.admission(0)).toMatchObject({ admitted: false, pages: 4, backoff: 64 });
    // 3 pages: admitted, filled, the wait resets on the next denial only.
    for (let i = 0; i < 80 && !cache.admission(0)!.admitted; i++) await run(s, [], 1);
    await run(s, range(0, 3), 6);
    expect(cache.admission(0)).toMatchObject({ admitted: true, probing: false, pages: 3 });
    const info = vdbSparseBrickCacheInfo(s)!;
    expect(info.admission).toMatchObject({ denied: 0, denials: 3, probes: 3, admits: 1 });
    expect(info.resident).toBe(3);
    // Admitted, it may grow to the whole atlas (no hysteresis once in).
    await run(s, range(0, 4), 6);
    expect(cache.admission(0)).toMatchObject({ admitted: true, pages: 4 });
    expect(vdbSparseBrickCacheInfo(s)!.resident).toBe(4);
  });

  it("judges against the largest atlas, not the layers made so far: a set past one layer that fits is admitted and grows it", async () => {
    const a = pool.add(image([64, 40, 64], [0, 0, 0])); // 320 pages
    const s = source({ brickCapacity: 512, brickBudget: 400 });
    s.volume({ density: a }, { stats: STATS });
    frame(s);
    expect(vdbSparseBrickCacheInfo(s)!.capacity).toBe(256);
    await run(s, range(0, 300), 6);
    expect(bricks(s).admission(0)).toMatchObject({ admitted: true, pages: 300 });
    const info = vdbSparseBrickCacheInfo(s)!;
    expect([info.capacity, info.resident]).toEqual([512, 300]);
  });

  it("without admission an overflowing volume keeps marking and evicting (K3.2f)", async () => {
    const a = pool.add(image([64, 8, 8], [0, 0, 0]));
    const s = source({ brickCapacity: 4, brickAdmission: false });
    s.volume({ density: a }, { stats: STATS });
    frame(s);
    await run(s, range(0, 8), 8);
    const info = vdbSparseBrickCacheInfo(s)!;
    expect(head(0)).toBe(0);
    expect(info.admission).toMatchObject({ enabled: false, denied: 0, denials: 0 });
    expect(info.resident).toBe(4);
    expect(bricks(s).admission(0)).toMatchObject({ admitted: true, pages: -1 });
  });

  it("an image change keeps the denial; a layout change keeps a kept volume's, a new volume starts admitted", async () => {
    const a = pool.add(image([64, 8, 8], [0, 0, 0]));
    const b = pool.add(image([8, 8, 8], [0, 0, 0], 2));
    const s = source({ brickCapacity: 4 });
    s.volume({ density: a }, { stats: STATS });
    frame(s);
    const cache = bricks(s);
    await run(s, range(0, 8), 4);
    expect(cache.admission(0)!.admitted).toBe(false);
    pool.replace(a, image([64, 8, 8], [0, 0, 0], 7));
    frame(s);
    expect(cache.admission(0)!.admitted).toBe(false);
    expect(head(0)).toBe(NO);
    s.volume({ density: b }, { stats: STATS });
    frame(s);
    expect(cache.admission(0)!.admitted).toBe(false);
    expect(cache.admission(1)).toMatchObject({ admitted: true, pages: -1 });
    expect([head(0), head(1)]).toEqual([NO, 8]);
    await run(s, [8], 4);
    expect(vdbSparseBrickCacheInfo(s)!.resident).toBe(1);
  });

  it("partial sources: a denied volume's misses read the partial rule; a fallback change does not reopen it", async () => {
    const a = pool.add(image([64, 8, 8], [0, 0, 0]));
    const preview = pool.add(image([8, 4, 4], [0, 0, 0], 5));
    const s = source({ brickCapacity: 4, partial: true });
    s.volume({ density: a }, { stats: STATS });
    vdbSparseSetFallback(s, 0, { grid: preview, arrived: 4000 });
    frame(s);
    await run(s, range(0, 8), 4);
    expect(bricks(s).admission(0)!.admitted).toBe(false);
    vdbSparseSetFallback(s, 0, { grid: preview, arrived: 9000 });
    frame(s);
    expect(bricks(s).admission(0)!.admitted).toBe(false);
    expect(head(0)).toBe(NO);
    const w = s.wgsl({ slot: { group: 2, firstBinding: 0 }, profile: "march" });
    const fn = w.slice(w.indexOf("fn vdbSrcBrickLevel0("));
    expect(fn.slice(0, fn.indexOf("\n}") + 2)).toMatch(/\n {4}return vdbSrcPartialLevel0\(v, g, p\);\n\}$/);
  });
});
