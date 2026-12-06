/**
 * K4.22a-c2: the core sparse source's partial mode (internal option `partial: true`) on the recording fake device:
 * the record's `fallback` field (layout and table bytes), `vdbSparseSetFallback` (checks, the table write at the next
 * update, `version` vs the slot's `revision`), the WGSL and module it compiles in, and that without it the record,
 * the WGSL and the module are the ones before it byte for byte. The GPU parity is e2e/k4-partial.spec.ts.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { VDBError, VDBGridPool } from "../../src/core/index.js";
import {
  VDB_SPARSE_NO_FALLBACK,
  VDB_SPARSE_RECORD_BYTES,
  VDB_SPARSE_RECORD_FIELDS,
  packSparseRecord,
  sparseRecordBytes,
  sparseRecordFields,
  sparseRecordOffset,
  sparseRecordStructWgsl,
  sparseSourceWgsl,
  boxPyramidPartialWgsl,
  boxPyramidWgsl,
  vdbModuleWgsl,
  vdbSparseSetFallback,
  vdbSparseSource,
  type VDBSparseSource,
} from "../../src/core/internal.js";
import { computeFake } from "./fake-compute.js";
import { FakeDevice } from "./fake-gpu.js";
import { makeImage } from "./synthetic-image.js";
import { wgslNameProblems } from "./wgsl-names.js";

const code = (e: unknown) => (e instanceof VDBError ? e.code : String(e));
function expectCode(fn: () => unknown, c: string, message?: RegExp): void {
  let caught: unknown;
  try {
    fn();
  } catch (e) {
    caught = e;
  }
  expect(code(caught)).toBe(c);
  if (message) expect(String((caught as Error).message)).toMatch(message);
}

let fake: FakeDevice;
let pool: VDBGridPool;
let passes: ReturnType<typeof computeFake>["passes"];
beforeEach(async () => {
  const c = computeFake();
  fake = c.fake;
  passes = c.passes;
  pool = await VDBGridPool.create(c.device, { initialBytes: 64 << 10 });
});

function frame(source: VDBSparseSource) {
  const encoder = fake.createCommandEncoder() as unknown as GPUCommandEncoder;
  pool.update(encoder);
  const u = source.update(encoder);
  fake.queue.submit([(encoder as unknown as { finish(): { copies: never[] } }).finish()]);
  return u;
}

/** The source's table buffer (labelled "… volumes"). */
function tableWords(): Uint32Array {
  const b = (fake as unknown as { buffers: { label: string; data: Uint8Array; destroyed: boolean }[] }).buffers.filter((x) => x.label.endsWith(" volumes") && !x.destroyed).pop()!;
  return new Uint32Array(b.data.buffer, b.data.byteOffset, b.data.byteLength >> 2);
}

const STATS = { meanNonZero: 0.5, max: 1, activeVoxels: 10 };
const slot = { group: 2, firstBinding: 0 };

describe("the partial record (K4.22a-c2)", () => {
  it("appends one vec4u 'fallback' field only with partial; the K6.7 record is unchanged", () => {
    expect(VDB_SPARSE_RECORD_BYTES).toBe(224);
    expect(sparseRecordFields(false)).toBe(VDB_SPARSE_RECORD_FIELDS);
    expect(sparseRecordBytes(true)).toBe(240);
    expect(sparseRecordOffset("fallback")).toBe(224);
    expect(sparseRecordStructWgsl()).toBe(sparseRecordStructWgsl(false));
    expect(sparseRecordStructWgsl()).not.toContain("fallback");
    expect(sparseRecordStructWgsl(true)).toMatch(/\n {4}fallback: vec4u, \/\/ [^\n]*\n}$/);
    const rec = {
      ids: [1, 2, 3, 4],
      albedo: [5, 6, 7, 0],
      lod: [1, 2, 3, 4.5],
      densityMin: [-3, 0, 1],
      densitySize: [8, 8, 8],
      maskMin: [0, 0, 0],
      maskSize: [1, 1, 1],
      albedoMin: [0, 0, 0],
      albedoSize: [1, 1, 1],
      emissionMin: [0, 0, 0],
      emissionSize: [1, 1, 1],
      pyrBase: [0, 0, 0],
      pyrSize: [1, 1, 1],
      pyrMip: [0, 0, 0, 1],
    } as const;
    const plain = new ArrayBuffer(2 * 224);
    packSparseRecord(plain, 224, rec);
    const partial = new ArrayBuffer(2 * 240);
    packSparseRecord(partial, 240, { ...rec, fallback: [9, 0x80000001, 0, 0] });
    expect(new Uint8Array(partial, 240, 224)).toEqual(new Uint8Array(plain, 224, 224));
    expect([...new Uint32Array(partial, 240 + 224, 4)]).toEqual([9, 0x80000001, 0, 0]);
  });
});

/** Takes the partial pieces out of a partial source's WGSL (the K6.7 text must come back). */
function unpartial(p: string): string {
  return p
    .replace(sparseRecordStructWgsl(true), sparseRecordStructWgsl())
    .replace(/\nfn vdbSrcPartialLevel0[\s\S]*?\n}\n/, "")
    // K4.22a-c7: the skip's missing-leaf test
    .replace(", fb: vec2u) -> vec2f {", ") -> vec2f {")
    // K4.22a-c7: node-average's level-0 call site takes the slot (it calls vdbSrcPartialLevel0(v, …))
    .replace("fn vdbSrcNodeLod(v: u32, g: u32,", "fn vdbSrcNodeLod(g: u32,")
    .replace("vdbSrcNodeLod(v, g, p, l)", "vdbSrcNodeLod(g, p, l)")
    // K4.22a-c7: node-average's leaf taps read the fallback at a missing leaf's centre
    .replace("fn vdbSrcNodeAverage(v: u32, g: u32, p: vec3f, dim: u32) -> f32 {\n    let fb = vdbSrcVolumes[v].fallback;", "fn vdbSrcNodeAverage(g: u32, p: vec3f, dim: u32) -> f32 {")
    .replace(
      /\n {8}let cell = (c \+ vec3i\(vec3u\(k & 1u, \(k >> 1u\) & 1u, \(k >> 2u\) & 1u\)\) \* i32\(dim\));\n {8}n\[k\] = vdbNodeAverage\(&acc, cell, dim\);[\s\S]*?\n {12}}\n {8}}/,
      "\n        n[k] = vdbNodeAverage(&acc, $1, dim);",
    )
    .split("vdbSrcNodeAverage(v, g, ")
    .join("vdbSrcNodeAverage(g, ")
    .replace(", dilate, vdbSrcVolumes[v].fallback.xy);", ", dilate);")
    .replace(/\n {8}var missing = false;\n {8}if fb\.x[\s\S]*?\n {8}} else if dilate == 0u \{/, "\n        if dilate == 0u {")
    .split("vdbSrcPartialLevel0(v, g, ")
    .join("vdbSrcLevel0(g, ");
}

describe("partial mode WGSL and module", () => {
  const base = { slot, channels: { mask: false, albedo: false, emission: false }, clamp01: false, skipEmpty: true, maxVolumes: 8 };
  it("emits vdbSrcPartialLevel0 as the density's level 0 (no brick cache) and only then; the rest is unchanged", () => {
    for (const lod of ["none", "coarse-pyramid", "node-average"] as const) {
      for (const cacheAccessor of [true, false]) {
        for (const fastTrilinear of [true, false]) {
          const c = { ...base, lod, profile: "march" as const, cacheAccessor, fastTrilinear };
          const plain = sparseSourceWgsl(c);
          expect(sparseSourceWgsl({ ...c, partial: false })).toBe(plain);
          const p = sparseSourceWgsl({ ...c, partial: true });
          const where = `${lod} cache=${cacheAccessor} fast=${fastTrilinear}`;
          expect(plain, where).not.toMatch(/Partial|fallback|vdbLeafAddress/);
          expect(p, where).toContain("fn vdbSrcPartialLevel0(v: u32, g: u32, p: vec3f) -> f32");
          const rule = p.slice(p.indexOf("fn vdbSrcPartialLevel0("), p.indexOf("fn vdbSrcPartialLevel0(") + 1200);
          expect(rule.match(/vdbLeafAddress\(/g)?.length, `${where}: one call site (a loop)`).toBe(1);
          // K4.22a-c7: the HDDA skip has its own (one loop call site), never skipping a cell that may read a missing leaf.
          expect(p.match(/vdbLeafAddress\(/g)?.length, where).toBe(lod === "node-average" ? 3 : 2); // node-average: its leaf taps too
          expect(p, where).toContain("fn vdbSrcSkipCells(g: u32, o: vec3f, d: vec3f, t0: f32, t1: f32, cutoff: f32, dilate: u32, fb: vec2u) -> vec2f {");
          expect(p, where).toContain(`return ${fastTrilinear ? "vdbSampleFast" : "vdbSample"}(&f, vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p)));`);
          // Every level-0 density read goes through the rule; mask / albedo / emission do not.
          const density = p.slice(p.indexOf("fn vdbSrcDensity("), p.indexOf("fn vdbSrcMask("));
          expect(density.includes("vdbSrcLevel0("), where).toBe(false);
          if (lod !== "node-average") expect(density, where).toContain("vdbSrcPartialLevel0(v, g, p)");
          else expect(p.slice(p.indexOf("fn vdbSrcNodeLod("), p.indexOf("fn vdbSrcDensity(")), where).toContain("vdbSrcPartialLevel0(v, g, p)");
          expect(wgslNameProblems(p), where).toEqual([]);
          expect(p.includes("`"), where).toBe(false);
          // Taking the partial pieces out gives the K6.7 text back.
          const back = unpartial(p);
          expect(back, where).toBe(plain);
        }
      }
    }
  });

  it("K4.22a-c8: the stochastic pick and the mask / albedo / emission reads follow the rule; nothing else moves", () => {
    for (const lod of ["none", "coarse-pyramid", "node-average"] as const) {
      for (const cacheAccessor of [true, false]) {
        for (const ch of [0, 1, 2, 4, 7]) {
          for (const stochastic of [false, true]) {
            const channels = { mask: (ch & 1) !== 0, albedo: (ch & 2) !== 0, emission: (ch & 4) !== 0 };
            const c = { ...base, lod, profile: "march" as const, cacheAccessor, fastTrilinear: true, channels, stochastic };
            const plain = sparseSourceWgsl(c);
            const p = sparseSourceWgsl({ ...c, partial: true });
            const where = `${lod} cache=${cacheAccessor} channels=${ch} stochastic=${stochastic}`;
            // Without channels and the pick, the K4.22a-c7 partial text byte for byte.
            if (ch === 0 && !stochastic) expect(p, where).toBe(sparseSourceWgsl({ ...c, stochastic: undefined, partial: true }));
            expect(p.includes("fn vdbSrcChannelLevel0("), where).toBe(ch !== 0);
            expect(p.includes("fn vdbSrcPartialVoxel0("), where).toBe(stochastic);
            // Every channel read goes through vdbSrcChannelLevel0; none reads the tree directly.
            const reads = p.slice(p.indexOf("fn vdbSrcMask("), p.indexOf("fn vdbSrcTexels("));
            expect(reads.includes("vdbSrcLevel0("), where).toBe(false);
            expect(reads.match(/vdbSrcChannelLevel0\(v, /g)?.length ?? 0, where).toBe((ch & 1 ? 1 : 0) + (ch & 2 ? 1 : 0) + (ch & 4 ? 1 : 0));
            if (stochastic) {
              const pick = p.slice(p.indexOf("fn vdbSrcDensityStochastic("), p.indexOf("fn vdbSrcMask("));
              expect(pick, where).toContain("vdbSrcPartialVoxel0(v, g, p, ijk)");
              expect(pick.includes("vdbSrcVoxel0("), where).toBe(false);
              const rule = p.slice(p.indexOf("fn vdbSrcPartialVoxel0("), p.indexOf("fn vdbSrcDensityStochastic("));
              expect(rule.match(/vdbLeafAddress\(/g)?.length, `${where}: one call site (a loop)`).toBe(1);
              expect(rule, where).toContain("return vdbSrcVoxel0(g, ijk);");
            }
            expect(wgslNameProblems(p), where).toEqual([]);
            const back = unpartial(
              p
                .replace(/\n\n\/\/ K4\.22a-c8: a channel on the density's own grid[^\n]*\nfn vdbSrcChannelLevel0[\s\S]*?\n}/, "")
                .replace(/\nfn vdbSrcPartialVoxel0[\s\S]*?\n}/, "")
                .split("vdbSrcPartialVoxel0(v, g, p, ijk)")
                .join("vdbSrcVoxel0(g, ijk)")
                .split("vdbSrcChannelLevel0(v, ")
                .join("vdbSrcLevel0("),
            );
            expect(back, where).toBe(plain);
          }
        }
      }
    }
  });

  it("asks for the 'leafAddress' helper; the module emits vdbLeafAddress only when listed", () => {
    expect([...vdbSparseSource(pool, { lod: "none", skipEmpty: false, fastTrilinear: false, partial: true } as never).module.helpers]).toEqual(["leafAddress"]);
    expect([...vdbSparseSource(pool, { lod: "none", skipEmpty: false, fastTrilinear: false }).module.helpers]).toEqual([]);
    for (const profile of ["read", "sample", "march"] as const) {
      const plain = vdbModuleWgsl({ slot, types: ["float", "fpn"], profile });
      const withIt = vdbModuleWgsl({ slot, types: ["float", "fpn"], profile, helpers: ["leafAddress"] });
      expect(plain).not.toContain("vdbLeafAddress");
      expect(withIt).toContain("fn vdbLeafAddress(acc: ptr<function, VdbAccessor>, ijk: vec3i) -> u32");
      expect(withIt).toContain("vdb_readaccessor_get_dim(");
    }
    expect(() => vdbModuleWgsl({ slot, types: ["float"], profile: "sample", reader: "lean", helpers: ["leafAddress"] } as never)).toThrow(/lean/);
  });
});

describe("vdbSparseSetFallback", () => {
  it("writes fallbackGrid / arrived into the table at the next update; version stays, the slot's revision moves", () => {
    const full = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [15, 15, 15] }));
    const prev = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [7, 7, 7], voxelSize: 2, seed: 3 }));
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], partial: true } as never);
    const a = source.volume({ density: full }, { stats: STATS });
    const b = source.volume({ density: full }, { stats: STATS });
    expect(source.layoutEntries(slot).find((e) => e.buffer?.type === "uniform")?.buffer?.minBindingSize).toBe(64 * 240);
    frame(source);
    const at = (v: number) => [...tableWords().subarray((v * 240 + 224) / 4, (v * 240 + 240) / 4)];
    expect(at(0)).toEqual([VDB_SPARSE_NO_FALLBACK, 0, 0, 0]);
    expect(at(1)).toEqual([VDB_SPARSE_NO_FALLBACK, 0, 0, 0]);
    const version = source.version;
    const [ra, rb] = [a.revision, b.revision];
    vdbSparseSetFallback(source, 1, { grid: prev, arrived: 123456 });
    expect(at(1), "written at the update, not before").toEqual([VDB_SPARSE_NO_FALLBACK, 0, 0, 0]);
    expect(frame(source).rebind).toBe(false);
    expect(at(1)).toEqual([prev, 123456, 0, 0]);
    expect(at(0)).toEqual([VDB_SPARSE_NO_FALLBACK, 0, 0, 0]);
    expect(source.version).toBe(version);
    expect(b.revision).toBe(rb + 1);
    expect(a.revision).toBe(ra);
    vdbSparseSetFallback(source, 1, { grid: prev, arrived: 123456 }); // same: no change
    expect(b.revision).toBe(rb + 1);
    vdbSparseSetFallback(source, 1, { grid: prev, arrived: 2 ** 32 - 1 });
    frame(source);
    expect(at(1)).toEqual([prev, 2 ** 32 - 1, 0, 0]);
    vdbSparseSetFallback(source, 1, null);
    frame(source);
    expect(at(1)).toEqual([VDB_SPARSE_NO_FALLBACK, 0, 0, 0]);
    expect(b.revision).toBe(rb + 3);
  });

  it("checks its input: partial source, live slot, pool id, byte offset, compiled type", () => {
    const full = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [7, 7, 7] }));
    const fp8 = pool.add(makeImage({ gridType: 14, bboxMin: [0, 0, 0], bboxMax: [7, 7, 7] }));
    const plain = vdbSparseSource(pool, { lod: "none", types: ["float"] });
    plain.volume({ density: full }, { stats: STATS });
    expectCode(() => vdbSparseSetFallback(plain, 0, { grid: full, arrived: 0 }), "VDB_BAD_OPTION", /partial: true/);
    const source = vdbSparseSource(pool, { lod: "none", types: ["float"], partial: true } as never);
    source.volume({ density: full }, { stats: STATS });
    expectCode(() => vdbSparseSetFallback(source, 3, { grid: full, arrived: 0 }), "VDB_BAD_OPTION", /no volume/);
    expectCode(() => vdbSparseSetFallback(source, 0, { grid: -1, arrived: 0 }), "VDB_BAD_OPTION", /grid/);
    expectCode(() => vdbSparseSetFallback(source, 0, { grid: full, arrived: 1.5 }), "VDB_BAD_OPTION", /arrived/);
    expectCode(() => vdbSparseSetFallback(source, 0, { grid: full, arrived: 2 ** 32 }), "VDB_BAD_OPTION", /arrived/);
    expectCode(() => vdbSparseSetFallback(source, 0, { grid: fp8, arrived: 0 }), "VDB_TYPE_NOT_COMPILED");
    expectCode(() => vdbSparseSource(pool, { partial: "yes" } as never), "VDB_BAD_OPTION", /partial/);
    expect(() => vdbSparseSetFallback({} as VDBSparseSource, 0, null)).toThrow(/not a core/);
  });

  it("without partial: the table and the WGSL are the K6.7 ones byte for byte", () => {
    const full = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [7, 7, 7] }));
    const a = vdbSparseSource(pool, { lod: "none", types: ["float"] });
    const b = vdbSparseSource(pool, { lod: "none", types: ["float"], partial: false } as never);
    for (const s of [a, b]) s.volume({ density: full }, { stats: STATS });
    expect(b.wgsl({ slot, profile: "march" })).toBe(a.wgsl({ slot, profile: "march" }));
    expect(b.moduleWgsl(slot)).toBe(a.moduleWgsl(slot));
    expect(a.layoutEntries(slot).find((e) => e.buffer?.type === "uniform")?.buffer?.minBindingSize).toBe(64 * 224);
    expect(a.volumes[0]!.revision).toBe(a.volumes[0]!.version);
  });
});

describe("K4.22a-c7: a partial source's pyramids follow the fallback", () => {
  /** Word w of the pyramid's params slot 0 (fbGrid at 19, fbArrived at 23). */
  const paramWord = (w: number) => {
    const b = (fake as unknown as { buffers: { label: string; data: Uint8Array; destroyed: boolean }[] }).buffers.filter((x) => x.label.endsWith(" params") && !x.destroyed).pop()!;
    return new Uint32Array(b.data.buffer, b.data.byteOffset, b.data.byteLength >> 2)[w];
  };
  const baseCode = () => passes.filter((p) => p.pipeline.code?.includes("fn csPyrBase(")).at(-1)!.pipeline.code;
  beforeEach(() => {
    // The pyramid's textures, sampler and copies (sparse-source.test.ts's sparseFake, the parts a build needs).
    const f = fake as unknown as Record<string, unknown>;
    f.createTexture = (d: GPUTextureDescriptor) => {
      const size = d.size as number[];
      return { width: size[0]!, height: size[1] ?? 1, depthOrArrayLayers: size[2] ?? 1, format: d.format, usage: d.usage, destroy() {}, createView() {} };
    };
    f.createSampler = (d: GPUSamplerDescriptor) => ({ ...d });
    const encProto = Object.getPrototypeOf(fake.createCommandEncoder()) as Record<string, unknown>;
    encProto.clearBuffer = () => {};
    encProto.copyBufferToTexture = () => {};
  });

  it("rebuilds when the fallback is set, moves, its image changes or it is cleared; the base kernel reads pyrVoxel", () => {
    const full = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [31, 31, 15] }));
    const prev = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [15, 15, 7], voxelSize: 2, seed: 3 }));
    const source = vdbSparseSource(pool, { types: ["float"], pyramidMax: 8, partial: true } as never);
    const vol = source.volume({ density: full }, { stats: STATS });
    expect(frame(source).pyramidBuilds).toBe(1);
    expect(baseCode()).toBe(boxPyramidPartialWgsl(["float"]));
    expect(paramWord(19)).toBe(VDB_SPARSE_NO_FALLBACK);
    expect(frame(source).pyramidBuilds).toBe(0);
    vdbSparseSetFallback(source, vol.v, { grid: prev, arrived: 4096 });
    expect(frame(source).pyramidBuilds).toBe(1);
    expect([paramWord(19), paramWord(23)]).toEqual([prev, 4096]);
    expect(frame(source).pyramidBuilds).toBe(0);
    vdbSparseSetFallback(source, vol.v, { grid: prev, arrived: 8192 });
    expect(frame(source).pyramidBuilds).toBe(1);
    expect(paramWord(23)).toBe(8192);
    pool.replace(prev, makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [15, 15, 7], voxelSize: 2, seed: 4 }));
    expect(frame(source).pyramidBuilds, "the fallback's image changed").toBe(1);
    expect(frame(source).pyramidBuilds).toBe(0);
    vdbSparseSetFallback(source, vol.v, null);
    expect(frame(source).pyramidBuilds).toBe(1);
    expect(paramWord(19)).toBe(VDB_SPARSE_NO_FALLBACK);
    expect(frame(source).pyramidBuilds).toBe(0);
  });

  it("without partial: the plain kernels (boxPyramidWgsl, byte for byte) and no fallback words", () => {
    const full = pool.add(makeImage({ gridType: 1, bboxMin: [0, 0, 0], bboxMax: [31, 31, 15] }));
    const source = vdbSparseSource(pool, { types: ["float"], pyramidMax: 8 });
    source.volume({ density: full }, { stats: STATS });
    expect(frame(source).pyramidBuilds).toBe(1);
    expect(baseCode()).toBe(boxPyramidWgsl("float"));
    expect(baseCode()).not.toContain("pyrVoxel");
    expect(paramWord(19)).toBe(0);
  });

  it("the partial kernels are the plain ones with the voxel read swapped for pyrVoxel", () => {
    const p = boxPyramidPartialWgsl(["float", "fpn"]);
    expect(p.match(/pyrVoxel\(/g)?.length).toBe(2); // the definition and one call
    expect(p).toContain("fbGrid: u32,");
    expect(p).toContain("fbArrived: u32,");
    expect(p).not.toContain("pad1");
    expect(wgslNameProblems(p)).toEqual([]);
    expect(p.includes("`")).toBe(false);
  });
});
