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

/** The oracle's view of a full image: leaves in storage order (vdbTreeNodes' order) and each lower node's average. */
function layout(full: Uint32Array) {
  const c = gridTypeConstantsForId(1); // FLOAT
  const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
  const leafStart = GRID + Number(dv.getBigUint64(GRID + 0, true));
  const lowerStart = GRID + Number(dv.getBigUint64(GRID + 8, true));
  const lowerCount = dv.getUint32(GRID + 36, true);
  const leafIndex = new Map<string, number>();
  let k = 0;
  for (const n of vdbTreeNodes(full, { tiles: "none" })) if (n.kind === "leaf") leafIndex.set(n.origin.join(","), k++);
  const lowerAve = new Map<string, number>();
  for (let i = 0; i < lowerCount; i++) {
    const a = lowerStart + i * c.lower_size;
    const o = [0, 4, 8].map((d) => dv.getInt32(a + d, true) & ~127);
    lowerAve.set(o.join(","), nodeStats(full, 1, a).ave);
  }
  return { leafStart, leafSize: c.leaf_size, leafIndex, leafCount: k, lowerAve };
}

/** Every voxel of the bbox (stride `step`) reads as the full grid's, or as its lower node's average where its leaf is missing. */
function checkPartial(e: NvdbPartialGrid, full: Uint32Array, step = 1): number {
  const L = layout(full);
  expect(e.leafCount).toBe(L.leafCount);
  expect(e.arrived).toBe(L.leafStart + e.leavesArrived * L.leafSize);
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
          if (got.value !== ave || got.active || vdbReadValueF32Cpu(e.image, ijk) !== ave) {
            throw new Error(`missing leaf voxel ${ijk}: ${got.value}/${got.active}, want ${ave}/inactive`);
          }
        } else {
          const want = vdbReadValueCpu(full, ijk);
          if (got.value !== want.value || got.active !== want.active) {
            throw new Error(`voxel ${ijk} (leaf ${k}, ${e.leavesArrived} in): ${got.value}/${got.active}, want ${want.value}/${want.active}`);
          }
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
      expect(parts[0]!.leavesArrived).toBe(0);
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

  it("emits nothing partial by default, for ZIP, or when one push carries the whole grid", () => {
    const none = new Uint8Array(writeNvdb([A, B]));
    expect(stream(none, 997, { partialGrids: false }).events.some((e) => "partial" in e)).toBe(false);
    expect(stream(new Uint8Array(writeNvdb([A, B], { codec: "zip" })), 997).events.some((e) => "partial" in e)).toBe(false);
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

  it.skipIf(!existsSync(FP8))("emits no partial events for an Fp8 grid (no stand-in leaf in this slice)", () => {
    const file = new Uint8Array(readFileSync(FP8));
    const { events } = stream(file, 65536);
    expect(events.some((e) => "partial" in e)).toBe(false);
    expect(events.length).toBeGreaterThan(0);
  });
});
