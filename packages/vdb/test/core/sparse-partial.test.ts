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
beforeEach(async () => {
  const c = computeFake();
  fake = c.fake;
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
          expect(p.match(/vdbLeafAddress\(/g)?.length, `${where}: one call site (a loop)`).toBe(1);
          expect(p, where).toContain(`return ${fastTrilinear ? "vdbSampleFast" : "vdbSample"}(&f, vdbWorldToIndex(fb.x, vdbIndexToWorld(g, p)));`);
          // Every level-0 density read goes through the rule; mask / albedo / emission do not.
          const density = p.slice(p.indexOf("fn vdbSrcDensity("), p.indexOf("fn vdbSrcMask("));
          expect(density.includes("vdbSrcLevel0("), where).toBe(false);
          if (lod !== "node-average") expect(density, where).toContain("vdbSrcPartialLevel0(v, g, p)");
          else expect(p.slice(p.indexOf("fn vdbSrcNodeLod("), p.indexOf("fn vdbSrcDensity(")), where).toContain("vdbSrcPartialLevel0(v, g, p)");
          expect(wgslNameProblems(p), where).toEqual([]);
          expect(p.includes("`"), where).toBe(false);
          // Taking the partial pieces out gives the K6.7 text back.
          const back = p
            .replace(sparseRecordStructWgsl(true), sparseRecordStructWgsl())
            .replace(/\nfn vdbSrcPartialLevel0[\s\S]*?\n}\n/, "")
            .split("vdbSrcPartialLevel0(v, g, ")
            .join("vdbSrcLevel0(g, ");
          expect(back, where).toBe(plain);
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
