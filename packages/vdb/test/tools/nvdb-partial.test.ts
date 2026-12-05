// K4.22a-c1: NvdbStreamReader partial grids (internal nodes in, leaves arriving).

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  defineNumber,
  gridTypeConstantsForId,
  NvdbStreamReader,
  nodeStats,
  vdbBuildFromDense,
  vdbReadValueCpu,
  vdbReadValueF32Cpu,
  vdbTreeNodes,
  vdbQuantize,
  vdbHalfToFloat,
  vdbFloatToHalf,
  writeNvdb,
  type NvdbPartialGrid,
  type NvdbStreamGrid,
  type NvdbStreamReaderInternalOptions,
} from "../../src/tools/internal.js";

type V3 = [number, number, number];

function ball(dims: number, name: string): Uint32Array {
  const v = new Float32Array(dims ** 3);
  const c = (dims - 1) / 2;
  for (let x = 0; x < dims; x++)
    for (let y = 0; y < dims; y++)
      for (let z = 0; z < dims; z++) {
        const d = Math.hypot(x - c, y - c, z - c) / (dims / 2);
        v[(x * dims + y) * dims + z] = d < 1 ? Math.round((1 - d) * 64) / 64 : 0;
      }
  return vdbBuildFromDense(v, [dims, dims, dims], { gridName: name, origin: [-4, 3, 10] });
}

const GRID = defineNumber("PNANOVDB_GRID_SIZE");

const LOWER_BBOX = defineNumber("PNANOVDB_LOWER_OFF_BBOX_MIN");
const LOWER_MASK = defineNumber("PNANOVDB_LOWER_OFF_CHILD_MASK");

/**
 * The oracle's view of a full image of grid type `typeId`: leaves in storage order (their real addresses and sizes,
 * read from the lower nodes' child masks: an FpN leaf's size is the gap to the next), each leaf's lower node, and each
 * lower node's f32 average.
 */
function layout(full: Uint32Array, typeId = 1) {
  const c = gridTypeConstantsForId(typeId);
  const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
  const lowerStart = GRID + Number(dv.getBigUint64(GRID + 8, true));
  const lowerCount = dv.getUint32(GRID + 36, true);
  const found: { addr: number; origin: string; lower: number }[] = [];
  const lowerAve = new Map<string, number>();
  for (let i = 0; i < lowerCount; i++) {
    const a = lowerStart + i * c.lower_size;
    const lo = [0, 4, 8].map((d) => dv.getInt32(a + LOWER_BBOX + d, true) & ~127);
    lowerAve.set(lo.join(","), dv.getFloat32(a + c.lower_off_ave, true));
    for (let w = 0; w < 4096 / 32; w++) {
      let bits = dv.getUint32(a + LOWER_MASK + w * 4, true);
      while (bits !== 0) {
        const b = 31 - Math.clz32(bits & -bits);
        bits &= bits - 1;
        const n = w * 32 + b;
        const addr = a + Number(dv.getBigInt64(a + c.lower_off_table + n * c.table_stride, true));
        const org = [lo[0]! + ((n >> 8) & 15) * 8, lo[1]! + ((n >> 4) & 15) * 8, lo[2]! + (n & 15) * 8];
        found.push({ addr, origin: org.join(","), lower: a });
      }
    }
  }
  found.sort((p, q) => p.addr - q.addr);
  const leaves = found.map((f, k) => ({
    ...f,
    size: typeId === 16 ? (k + 1 < found.length ? found[k + 1]!.addr : full.byteLength) - f.addr : c.leaf_size,
  }));
  const leafIndex = new Map(leaves.map((l, k) => [l.origin, k]));
  return { leafStart: leaves[0]!.addr, leaves, leafIndex, leafCount: leaves.length, lowerAve };
}

const f16 = (x: number) => vdbHalfToFloat(vdbFloatToHalf(x));

/**
 * Every voxel of the bbox (stride `step`) reads as the full grid's, or, where its leaf is missing, as the stand-in
 * the type promises: Float / Fp4 / Fp8 / Fp16 / FpN the lower node's f32 average EXACTLY (an Fp stand-in is
 * `0 * quantum + average`), Half binary16(average) exactly (so within 2^-11 relative of it). Missing leaves have no
 * active voxel; an Fp stand-in's stats are min = max = ave = the average, dev 0.
 */
function checkPartial(e: NvdbPartialGrid, full: Uint32Array, step = 1): number {
  const typeId = new DataView(full.buffer, full.byteOffset).getUint32(defineNumber("PNANOVDB_GRID_OFF_GRID_TYPE"), true);
  const L = layout(full, typeId);
  expect(e.leafCount).toBe(L.leafCount);
  expect(e.arrived).toBe(e.leavesArrived === L.leafCount ? full.byteLength : L.leaves[e.leavesArrived]!.addr);
  const { min, max } = e.metadata.indexBBox;
  let missing = 0;
  for (let x = min[0] - 1; x <= max[0] + 1; x += step)
    for (let y = min[1] - 1; y <= max[1] + 1; y += step)
      for (let z = min[2] - 1; z <= max[2] + 1; z += step) {
        const ijk: V3 = [x, y, z];
        const got = vdbReadValueCpu(e.image, ijk);
        const k = L.leafIndex.get([x & ~7, y & ~7, z & ~7].join(","));
        if (k !== undefined && k >= e.leavesArrived) {
          missing++;
          const ave = L.lowerAve.get([x & ~127, y & ~127, z & ~127].join(","))!;
          const want = typeId === 9 ? f16(ave) : ave;
          if (typeId === 9) expect(Math.abs(want - ave)).toBeLessThanOrEqual(Math.abs(ave) * 2 ** -11 + 2 ** -25);
          if (got.value !== want || got.active || vdbReadValueF32Cpu(e.image, ijk) !== want) {
            throw new Error(`missing leaf voxel ${ijk}: ${got.value}/${got.active}, want ${want}/inactive`);
          }
        } else {
          const want = vdbReadValueCpu(full, ijk);
          if (got.value !== want.value || got.active !== want.active) {
            throw new Error(`voxel ${ijk} (leaf ${k}, ${e.leavesArrived} in): ${got.value}/${got.active}, want ${want.value}/${want.active}`);
          }
        }
      }
  // Stats of the missing leaves, read through the same reader the sampler uses.
  for (let k = e.leavesArrived; k < L.leafCount; k++) {
    const leaf = L.leaves[k]!;
    const st = nodeStats(e.image, 0, leaf.addr);
    const lo = nodeStats(full, 1, leaf.lower);
    const ave = new DataView(full.buffer, full.byteOffset).getFloat32(leaf.lower + gridTypeConstantsForId(typeId).lower_off_ave, true);
    if (typeId === 1 || typeId === 9) {
      expect([st.min, st.max]).toEqual([lo.min, lo.max]);
      // ave and stddev are f32 words copied from the lower node (Half: 84 / 88 in the leaf).
      const c = gridTypeConstantsForId(typeId);
      const ev = new DataView(e.image.buffer, e.image.byteOffset);
      const fv = new DataView(full.buffer, full.byteOffset);
      expect([ev.getFloat32(leaf.addr + c.leaf_off_ave, true), ev.getFloat32(leaf.addr + c.leaf_off_stddev, true)]).toEqual([
        fv.getFloat32(leaf.lower + c.lower_off_ave, true),
        fv.getFloat32(leaf.lower + c.lower_off_stddev, true),
      ]);
    } else {
      expect([st.min, st.max, st.ave, st.stddev]).toEqual([ave, ave, ave, 0]);
    }
  }
  return missing;
}

function stream(bytes: Uint8Array, step: number, options: NvdbStreamReaderInternalOptions = {}) {
  const events: (NvdbStreamGrid | NvdbPartialGrid)[] = [];
  const reader = new NvdbStreamReader({ partialGrids: true, onPartialGrid: (g) => events.push(g), ...options } as NvdbStreamReaderInternalOptions);
  for (let off = 0; off < bytes.length; off += step) events.push(...reader.push(bytes.subarray(off, off + step)));
  reader.end();
  return { events, reader };
}

const u8 = (a: Uint32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const same = (a: Uint32Array, b: Uint32Array) => Buffer.from(u8(a)).equals(Buffer.from(u8(b)));

const A = ball(24, "density.lod8");
const B = ball(40, "density");

/** Streams `file` one chunk at a time, checking a partial event whenever its leaf count moved. */
function runChecked(file: Uint8Array, step: number, grids: Uint32Array[], voxelStep = 1) {
  const events: (NvdbStreamGrid | NvdbPartialGrid)[] = [];
  let lastKey = "";
  let since = 0;
  let checked = 0;
  let missingSeen = 0;
  const reader = new NvdbStreamReader({
    partialGrids: true,
    onPartialGrid: (g: NvdbPartialGrid) => {
      events.push(g);
      // Check the first event of each leaf count (at a leaf boundary for small chunks) and one ~1000 bytes
      // later (mid-leaf: the straddling leaf's real bytes are in the buffer).
      const key = `${g.index}:${g.leavesArrived}`;
      if (key !== lastKey) {
        lastKey = key;
        since = 0;
      }
      since++;
      if (since === 1 || since === 1000) {
        missingSeen += checkPartial(g, grids[g.index]!, voxelStep);
        checked++;
      }
    },
  } as NvdbStreamReaderInternalOptions);
  for (let off = 0; off < file.length; off += step) events.push(...reader.push(file.subarray(off, off + step)));
  reader.end();
  return { events, checked, missingSeen };
}

describe("NvdbStreamReader partialGrids (K4.22a-c1)", () => {
  it("emits samplable partial grids byte by byte, then the exact grids (one segment)", () => {
    const file = new Uint8Array(writeNvdb([A, B]));
    const { events, checked, missingSeen } = runChecked(file, 1, [A, B]);
    const complete = events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    expect(complete.map((g) => g.index)).toEqual([0, 1]);
    expect(same(complete[0]!.image, A)).toBe(true);
    expect(same(complete[1]!.image, B)).toBe(true);
    // For each grid: the first partial event has no leaf in, every partial comes before its complete grid, and
    // the leaf count never goes down.
    for (const index of [0, 1]) {
      const at = events.findIndex((e) => !("partial" in e) && e.index === index);
      const parts = events.filter((e, i): e is NvdbPartialGrid => "partial" in e && e.index === index && i < at);
      expect(parts.length).toBeGreaterThan(0);
      expect(events.filter((e, i) => "partial" in e && e.index === index && i > at)).toHaveLength(0);
      expect(parts[0]!.leavesArrived).toBeLessThan(parts[0]!.leafCount);
      for (let i = 1; i < parts.length; i++) expect(parts[i]!.leavesArrived).toBeGreaterThanOrEqual(parts[i - 1]!.leavesArrived);
      expect(parts.at(-1)!.leavesArrived).toBe(parts[0]!.leafCount - 1);
    }
    expect(checked).toBeGreaterThan(10);
    expect(missingSeen).toBeGreaterThan(0);
  }, 120_000);

  it("works with per-grid segments and odd chunk sizes", () => {
    const file = new Uint8Array(writeNvdb([A, B], { segments: "per-grid" }));
    for (const step of [7, 4093]) {
      const { events, checked } = runChecked(file, step, [A, B], 2);
      const complete = events.filter((e): e is NvdbStreamGrid => !("partial" in e));
      expect(complete).toHaveLength(2);
      expect(same(complete[0]!.image, A)).toBe(true);
      expect(same(complete[1]!.image, B)).toBe(true);
      expect(checked).toBeGreaterThan(1);
    }
  }, 120_000);

  it("emits nothing partial by default, or when one push carries the whole grid", () => {
    const none = new Uint8Array(writeNvdb([A, B]));
    expect(stream(none, 997, { partialGrids: false }).events.some((e) => "partial" in e)).toBe(false);
    // ZIP and BLOSC emit partial events since K4.22a-c4 (nvdb-partial-codecs.test.ts).
    expect(stream(new Uint8Array(writeNvdb([A, B], { codec: "zip" })), 997, { partialGrids: false }).events.some((e) => "partial" in e)).toBe(false);
    const whole = stream(none, none.length).events;
    expect(whole.map((e) => "partial" in e)).toEqual([false, false]);
  });

  const SPHERE = fileURLToPath(new URL("../../../../fixtures/primitives/sphere_fog_float.nvdb", import.meta.url));
  const FP8 = fileURLToPath(new URL("../../../../fixtures/primitives/sphere_fog_fp8.nvdb", import.meta.url));

  it.skipIf(!existsSync(SPHERE))("streams the sphere fog fixture in 64 KiB chunks", () => {
    const file = new Uint8Array(readFileSync(SPHERE));
    // The fixture's own image, read whole once.
    const whole = stream(file, file.length).events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    const full = whole.map((g) => g.image.slice());
    const { events, checked, missingSeen } = runChecked(file, 65536, full, 5);
    const complete = events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    expect(complete.every((g, i) => same(g.image, full[i]!))).toBe(true);
    expect(checked).toBeGreaterThan(5);
    expect(missingSeen).toBeGreaterThan(0);
  }, 120_000);

});

// K4.22a-c5: stand-in leaves for Fp4 / Fp8 / Fp16 / FpN and Half.
describe("NvdbStreamReader partialGrids, quantized and Half grids (K4.22a-c5)", () => {
  const FIXTURE = (n: string) => fileURLToPath(new URL(`../../../../fixtures/primitives/${n}.nvdb`, import.meta.url));
  const DENSE = ball(40, "density");
  const modes: [string, Uint32Array, number][] = [
    ["fp4", vdbQuantize(DENSE, "fp4"), 13],
    ["fp8", vdbQuantize(DENSE, "fp8"), 14],
    ["fp16", vdbQuantize(DENSE, "fp16"), 15],
    ["fpn", vdbQuantize(DENSE, "fpn", 0.02), 16],
    ["half", vdbQuantize(DENSE, "half"), 9],
  ];

  it.each(modes)("%s: samplable at every chunk boundary, exact at the end", (_name, image) => {
    const file = new Uint8Array(writeNvdb([image]));
    const { events, checked, missingSeen } = runChecked(file, 777, [image], 2);
    expect(checked).toBeGreaterThan(5);
    expect(missingSeen).toBeGreaterThan(0);
    const complete = events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    expect(complete).toHaveLength(1);
    expect(same(complete[0]!.image, image)).toBe(true);
    const parts = events.filter((e): e is NvdbPartialGrid => "partial" in e);
    expect(parts.length).toBeGreaterThan(0);
    expect(parts[0]!.leavesArrived).toBeLessThan(parts[0]!.leafCount);
  }, 120_000);

  it("fpn: the leaves have different sizes, and a stand-in fits each slot", () => {
    const image = modes.find((m) => m[0] === "fpn")![1];
    const L = layout(image, 16);
    expect(new Set(L.leaves.map((l) => l.size)).size).toBeGreaterThan(1);
    expect(Math.min(...L.leaves.map((l) => l.size))).toBeGreaterThanOrEqual(160);
    // Byte by byte over the first leaves: the straddling leaf (any size) keeps the image samplable.
    const file = new Uint8Array(writeNvdb([image]));
    const { checked } = runChecked(file, 1, [image], 4);
    expect(checked).toBeGreaterThan(3);
  }, 120_000);

  it.each(modes)("%s: a 4093-byte stream ends byte-equal to the plain read", (_name, image) => {
    const file = new Uint8Array(writeNvdb([image]));
    const whole = stream(file, file.length).events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    const parts = stream(file, 4093).events.filter((e): e is NvdbStreamGrid => !("partial" in e));
    expect(parts).toHaveLength(1);
    expect(same(parts[0]!.image, whole[0]!.image)).toBe(true);
    expect(same(parts[0]!.image, image)).toBe(true);
  });

  for (const name of ["sphere_fog_fp8", "sphere_fog_fpn", "box_fog_fp8", "box_fog_fpn", "torus_fog_fpn"]) {
    it.skipIf(!existsSync(FIXTURE(name)))(`${name} fixture streams in 64 KiB chunks`, () => {
      const file = new Uint8Array(readFileSync(FIXTURE(name)));
      const whole = stream(file, file.length).events.filter((e): e is NvdbStreamGrid => !("partial" in e));
      const full = whole.map((g) => g.image.slice());
      const { events, checked, missingSeen } = runChecked(file, 65536, full, 7);
      const complete = events.filter((e): e is NvdbStreamGrid => !("partial" in e));
      expect(complete.every((g, i) => same(g.image, full[i]!))).toBe(true);
      expect(checked).toBeGreaterThan(1);
      expect(missingSeen).toBeGreaterThan(0);
    }, 120_000);
  }
});
