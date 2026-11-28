/**
 * P1.15: `VDBGridPool.buildMajorant`, the GPU brick-majorant builder's pool plumbing, on a recording fake whose
 * submit runs each build with the CPU twin (fake-majorant-build.ts). What this checks: the layout equals the
 * twin's, the kernel parameters (`VdbMbParams`), the range placement and record, the build following `replace`,
 * growth copies a built range, a rolled-back growth rebuilds, CPU data replaces a GPU build, the parameter buffers
 * are retired. The kernel against the twin on a real device: e2e/p1-parity.spec.ts (rows `build-*`).
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { VDBGridPool, VDBError, decodeRecord, encodeMajorantRange } from "../../src/core/internal.js";
import { MAJORANT_BUILD_FLAG, majorantBuildWgsl, packMajorantBuild } from "../../src/core/compute/majorant-build.js";
import { NvdbFile, vdbBrickMajorant, vdbBuildFromDense, type VDBBrickMajorantOptions } from "../../src/tools/index.js";
import { buildFake, decodeBuildParams, recordWords } from "./fake-majorant-build.js";
import { FakeBuffer, FakeDevice, settle } from "./fake-gpu.js";

/** A small fog block: a smooth bump in a zero border, x-major, origin `o`. */
function block(n: [number, number, number], o: [number, number, number] = [0, 0, 0], seed = 1): Uint32Array {
  const v = new Float32Array(n[0] * n[1] * n[2]);
  for (let x = 0; x < n[0]; x++)
    for (let y = 0; y < n[1]; y++)
      for (let z = 0; z < n[2]; z++) {
        const edge = Math.min(x, y, z, n[0] - 1 - x, n[1] - 1 - y, n[2] - 1 - z);
        const d = Math.hypot(x / n[0] - 0.5, y / n[1] - 0.5, z / n[2] - 0.5);
        v[(x * n[1] + y) * n[2] + z] = edge < 1 ? 0 : Math.fround(Math.max(0, 1 - 2 * d) * (1 + 0.3 * Math.sin(seed * (x + 2 * y + 3 * z))));
      }
  return vdbBuildFromDense(v, n, { origin: o });
}

/** The range bytes the twin gives (what the kernel must write). */
function twinRange(image: Uint32Array, options: VDBBrickMajorantOptions): Uint8Array {
  const m = vdbBrickMajorant(image, options);
  return new Uint8Array(encodeMajorantRange({ origin: m.origin!, dims: m.dims, data: m.data, minima: m.minima }).buffer);
}

function rangeOf(pool: VDBGridPool, id: number): Uint8Array {
  const info = pool.info(id);
  const cells = info.majorantDims!.reduce((a, b) => a * b, 1);
  const bytes = 32 + cells * 4 * (info.majorantMinima ? 2 : 1);
  return (pool.buffer as unknown as FakeBuffer).data.slice(info.majorantOffset!, info.majorantOffset! + bytes);
}

async function makePool(fake: FakeDevice, options: { initialBytes?: number; maxGrids?: number } = {}): Promise<VDBGridPool> {
  return VDBGridPool.create(fake.asGPU(), { initialBytes: options.initialBytes ?? 1 << 20, maxGrids: options.maxGrids ?? 4 });
}

const code = (f: () => unknown): string | undefined => {
  try {
    f();
  } catch (e) {
    return e instanceof VDBError ? e.code : String(e);
  }
  return undefined;
};

describe("P1.15 buildMajorant: the pool's GPU brick-majorant build", () => {
  it("lays the range out as the twin, writes the record at update and records one dispatch per staged build", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake);
    const a = pool.add(block([20, 13, 17], [-5, 3, 9]));
    const b = pool.add(block([30, 30, 9], [0, 0, 0], 3));
    pool.buildMajorant(a, { minima: true, outside: "zero" });
    pool.buildMajorant(b, { align: "pathtracer", resolution: [32, 31, 10], minima: true });
    expect(pool.info(a).majorantOnGpu).toBe(true);
    fake.updateAndSubmit(pool);
    expect(builds).toHaveLength(2);
    expect(rangeOf(pool, a)).toEqual(twinRange(block([20, 13, 17], [-5, 3, 9]), { minima: true, outside: "zero" }));
    expect(rangeOf(pool, b)).toEqual(twinRange(block([30, 30, 9], [0, 0, 0], 3), { align: "pathtracer", resolution: [32, 31, 10], minima: true }));
    // The record points at the range (flag b2, brick log2, offset, dims).
    const rec = decodeRecord(recordWords(pool.buffer as unknown as FakeBuffer, a), 0);
    const info = pool.info(a);
    expect(rec.hasBrickMajorant).toBe(true);
    expect(rec.brickLog2).toBe(3);
    expect(rec.majorantOffset).toBe(info.majorantOffset);
    expect(rec.majorantDims).toEqual(info.majorantDims);
    expect(info.majorantOrigin).toEqual(info.indexBBox.min.map((v) => v - 1));
    // Nothing staged: no dispatch.
    fake.updateAndSubmit(pool);
    expect(builds).toHaveLength(2);
  });

  it("packs VdbMbParams for every option set (zero, pathtracer, minima, brick size, bbox, range offset)", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake);
    const image = block([19, 11, 23], [2, -4, 1]);
    const cases: VDBBrickMajorantOptions[] = [
      {},
      { outside: "zero" },
      { minima: true },
      { brickLog2: 2, minima: true, outside: "zero" },
      { brickLog2: 0 },
      { brickLog2: 4, outside: "zero" },
    ];
    const id = pool.add(image);
    for (const options of cases) {
      pool.buildMajorant(id, options);
      fake.updateAndSubmit(pool);
      const p = decodeBuildParams(builds[builds.length - 1]!.params.data);
      const twin = vdbBrickMajorant(image, options);
      const info = pool.info(id);
      expect(p.grid).toBe(id);
      expect(p.origin).toEqual(twin.origin);
      expect(p.dims).toEqual(twin.dims);
      expect(p.brick).toBe(1 << (options.brickLog2 ?? 3));
      expect(p.side).toBe(p.brick + 1);
      expect(p.lo).toEqual(info.indexBBox.min);
      expect(p.hi).toEqual(info.indexBBox.max);
      expect(p.out * 4).toBe(info.majorantOffset);
      expect(p.cells).toBe(twin.data.length);
      expect(p.flags).toBe((options.outside === "zero" ? MAJORANT_BUILD_FLAG.zero : 0) | (options.minima ? MAJORANT_BUILD_FLAG.minima : 0));
      expect(rangeOf(pool, id)).toEqual(twinRange(image, options));
    }
  });

  it("splits a dispatch over two dimensions past maxComputeWorkgroupsPerDimension", () => {
    const base = { grid: 0, rangeOffset: 64, brickLog2: 3, origin: [0, 0, 0], bboxMin: [0, 0, 0], bboxMax: [1, 1, 1], resolution: [0, 0, 0], zero: false, pathtracer: false, minima: false } as const;
    expect(packMajorantBuild({ ...base, dims: [10, 10, 10] }).groups).toEqual([1000, 1]);
    const big = packMajorantBuild({ ...base, dims: [100, 100, 10] }, 4096);
    expect(big.groups).toEqual([4096, 25]);
    expect(new Uint32Array(big.params)[19]).toBe(4096);
    expect(() => packMajorantBuild({ ...base, dims: [100, 100, 100] }, 100)).toThrow(RangeError);
  });

  it("rebuilds after replace (a sequence keeps GPU bricks), in place when the new range fits", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake);
    const first = block([16, 16, 16], [0, 0, 0], 1);
    const id = pool.add(first, { capacity: 64 << 10 });
    pool.buildMajorant(id, { minima: true, outside: "zero" });
    fake.updateAndSubmit(pool);
    const offset = pool.info(id).majorantOffset;
    const next = block([14, 15, 16], [1, 0, 0], 2);
    pool.replace(id, next);
    expect(pool.info(id).majorantOnGpu).toBe(true);
    fake.updateAndSubmit(pool);
    expect(builds).toHaveLength(2);
    expect(pool.info(id).majorantOffset).toBe(offset);
    expect(rangeOf(pool, id)).toEqual(twinRange(next, { minima: true, outside: "zero" }));
    // A larger bbox needs more cells: a new range.
    const bigger = block([40, 16, 16], [0, 0, 0], 4);
    pool.replace(id, bigger);
    fake.updateAndSubmit(pool);
    expect(rangeOf(pool, id)).toEqual(twinRange(bigger, { minima: true, outside: "zero" }));
  });

  it("a replace that makes the options invalid throws before anything changes", async () => {
    const { fake } = buildFake();
    const pool = await makePool(fake);
    const id = pool.add(block([8, 8, 8]));
    pool.buildMajorant(id, { align: "pathtracer", resolution: [8, 8, 8] });
    fake.updateAndSubmit(pool);
    const rev = pool.revision;
    expect(code(() => pool.replace(id, block([12, 8, 8])))).toBe("VDB_BAD_OPTION");
    expect(pool.revision).toBe(rev);
    expect(pool.info(id).indexBBox.max[0]).toBeLessThan(8);
  });

  it("growth copies a built range (no rebuild); a CPU majorant replaces the GPU build and null clears it", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake, { initialBytes: 4096, maxGrids: 1 });
    const image = block([18, 12, 10]);
    const id = pool.add(image);
    pool.buildMajorant(id, { minima: true });
    fake.updateAndSubmit(pool);
    const want = twinRange(image, { minima: true });
    expect(rangeOf(pool, id)).toEqual(want);
    const version = pool.version;
    const other = pool.add(block([40, 40, 40], [100, 0, 0], 5)); // grows the table and the buffer
    fake.updateAndSubmit(pool);
    expect(pool.version).toBeGreaterThan(version);
    expect(builds).toHaveLength(1);
    expect(rangeOf(pool, id)).toEqual(want);
    expect(pool.info(other).hasBrickMajorant).toBe(false);
    // CPU data replaces it: no dispatch.
    const cpu = vdbBrickMajorant(image, { brickLog2: 2 });
    pool.setMajorant(id, cpu);
    fake.updateAndSubmit(pool);
    expect(builds).toHaveLength(1);
    expect(pool.info(id).majorantOnGpu).toBe(false);
    expect(rangeOf(pool, id)).toEqual(twinRange(image, { brickLog2: 2 }));
    pool.buildMajorant(id, { brickLog2: 2 });
    pool.setMajorant(id, null);
    fake.updateAndSubmit(pool);
    expect(builds).toHaveLength(1);
    expect(pool.info(id).hasBrickMajorant).toBe(false);
  });

  it("a staged build placed by a growth is built into the new buffer; a rolled-back growth builds it again", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake, { initialBytes: 4096, maxGrids: 1 });
    const image = block([24, 24, 24]);
    const id = pool.add(image); // 4 KiB cannot hold it: placed by the growth
    pool.buildMajorant(id, { outside: "zero" });
    const release = fake.holdScopes();
    fake.failCreate = () => true;
    fake.updateAndSubmit(pool); // the growth's buffer is invalid: the build is recorded into it, its submit is skipped
    expect(builds).toHaveLength(1);
    await release();
    expect(pool.lastError?.code).toBe("VDB_POOL_LIMIT");
    expect(pool.info(id).resident).toBe(false);
    fake.updateAndSubmit(pool); // grows again, writes the image and builds again
    await settle();
    expect(builds).toHaveLength(2);
    expect(rangeOf(pool, id)).toEqual(twinRange(image, { outside: "zero" }));
  });

  it("retires each build's parameter buffer like an old pool buffer (not in retiredBytes)", async () => {
    const { fake, builds } = buildFake();
    const pool = await makePool(fake);
    const id = pool.add(block([10, 10, 10]));
    pool.buildMajorant(id);
    fake.updateAndSubmit(pool);
    const params = builds[0]!.params;
    expect(pool.retiredBytes).toBe(0);
    fake.updateAndSubmit(pool);
    fake.updateAndSubmit(pool); // two updates later the pool asks the queue
    expect(params.destroyed).toBe(false);
    await fake.completeWork();
    expect(params.destroyed).toBe(true);
    pool.buildMajorant(id);
    fake.updateAndSubmit(pool);
    pool.dispose();
    expect(builds[1]!.params.destroyed).toBe(true);
  });

  it("checks options as the CPU builder (prefixed buildMajorant) and caps the GPU brick at 64", async () => {
    const { fake } = buildFake();
    const pool = await makePool(fake);
    const id = pool.add(block([8, 8, 8], [-3, 0, 0]));
    const rev = pool.revision;
    expect(() => pool.buildMajorant(id, { align: "pathtracer" })).toThrow(/\[VDB_BAD_OPTION\]: buildMajorant: align 'pathtracer' needs the grid's bbox/);
    expect(code(() => pool.buildMajorant(id, { brickLog2: 7 }))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.buildMajorant(id, { brickLog2: 11 }))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.buildMajorant(id, { outside: "inside" as never }))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.buildMajorant(99))).toBe("VDB_UNKNOWN_GRID");
    expect(pool.revision).toBe(rev);
    pool.buildMajorant(id, { brickLog2: 6 });
    fake.updateAndSubmit(pool);
    expect(pool.info(id).majorantDims).toEqual([1, 1, 1]);
  });

  it("the kernel binds one storage buffer (read-write) and reads it through the generated reader", () => {
    const wgsl = majorantBuildWgsl("fp8");
    expect(wgsl.match(/var<storage/g)).toHaveLength(1);
    expect(wgsl).toContain("var<storage, read_write> vdbMbPool: array<u32>;");
    expect(wgsl).toContain("return vdbMbPool[vdb_i];");
    expect(wgsl).not.toContain("fn vdbIsActive(");
    expect(wgsl).toContain("@compute @workgroup_size(64)\nfn vdbMajorantBuild(");
  });
});

const PRIMITIVES = fileURLToPath(new URL("../../../../fixtures/primitives/", import.meta.url));
const FIXTURES = ["box_fog", "sphere_fog", "torus_fog"].flatMap((p) => ["float", "fp8", "fpn"].map((t) => `${p}_${t}`));
const present = FIXTURES.every((n) => existsSync(`${PRIMITIVES}${n}.nvdb`));

describe.skipIf(!present)("P1.15 buildMajorant on the nine fixtures (plumbing; the kernel itself in e2e)", () => {
  it("every fixture × {support + minima, zero + minima, background} lays out and records as the twin", async () => {
    const { fake, builds } = buildFake();
    const pool = await VDBGridPool.create(fake.asGPU(), { initialBytes: 1 << 20, maxGrids: 16 });
    const images = FIXTURES.map((n) => NvdbFile.fromArrayBuffer(new Uint8Array(readFileSync(`${PRIMITIVES}${n}.nvdb`)).buffer).gridImage(0));
    const ids = images.map((img) => pool.add(img));
    for (const options of [{ minima: true }, { minima: true, outside: "zero" }, { brickLog2: 4, outside: "background" }] as VDBBrickMajorantOptions[]) {
      ids.forEach((id) => pool.buildMajorant(id, options));
      fake.updateAndSubmit(pool);
      ids.forEach((id, k) => expect(rangeOf(pool, id)).toEqual(twinRange(images[k]!, options)));
    }
    expect(builds).toHaveLength(27);
  }, 180_000); // 27 CPU twin builds at submit: slow under parallel load
});
