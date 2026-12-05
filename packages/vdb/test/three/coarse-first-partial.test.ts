/**
 * K4.22a-c6: `vdbStreamCoarseFirst`'s internal partial mode. A fake pool keeps a byte copy of the id's resident image
 * (what the GPU would hold after each `flush`), so the sequence of pool calls is checked by what it makes resident:
 * add (preview) -> add (fallback copy) -> replace (partial full grid) -> replaceRange ranges that cover exactly the
 * bytes that arrived -> the tail, the fallback cleared and removed.
 */
import { describe, expect, it } from "vitest";
import { vdbStreamCoarseFirst, type VDBCoarseFirstInternalOptions, type VDBCoarseFirstPartialEvent } from "../../src/three/internal.js";
import { vdbBuildFromDense, writeNvdb } from "../../src/tools/index.js";

function ball(dims: number, name: string, voxelSize: number): Uint32Array {
  const v = new Float32Array(dims ** 3);
  const c = (dims - 1) / 2;
  for (let x = 0; x < dims; x++)
    for (let y = 0; y < dims; y++)
      for (let z = 0; z < dims; z++) v[(x * dims + y) * dims + z] = Math.max(0, 1 - Math.hypot(x - c, y - c, z - c) / (dims / 2));
  return vdbBuildFromDense(v, [dims, dims, dims], { gridName: name, voxelSize });
}

const LOD8 = ball(8, "density.lod8", 4);
const FULL = ball(64, "density", 1);
const bytesOf = (image: Uint32Array) => new Uint8Array(image.buffer, image.byteOffset, image.byteLength);

/** A pool that records each call and keeps what a flush made resident per id. */
function fakePool(mutate: (from: number, length: number) => [number, number] = (f, l) => [f, l]) {
  const calls: string[] = [];
  const resident = new Map<number, Uint8Array>();
  const staged: (() => void)[] = [];
  let next = 3;
  return {
    calls,
    resident,
    add(image: Uint32Array, _o?: { capacity?: number; label?: string }): number {
      const id = next++;
      calls.push(`add:${id}`);
      const copy = bytesOf(image).slice();
      staged.push(() => resident.set(id, copy));
      return id;
    },
    replace(id: number, image: Uint32Array): void {
      calls.push(`replace:${id}`);
      const view = image; // held by reference until flush, like the pool
      staged.push(() => resident.set(id, bytesOf(view).slice()));
    },
    replaceRange(id: number, image: Uint32Array, offset: number, length: number): void {
      const [from, len] = mutate(offset, length);
      calls.push(`range:${id}:${offset}:${length}`);
      staged.push(() => resident.get(id)!.set(bytesOf(image).subarray(from, from + len), from));
    },
    flush(): void {
      calls.push("flush");
      for (const s of staged.splice(0)) s();
    },
    remove(id: number): void {
      calls.push(`remove:${id}`);
      resident.delete(id);
    },
  };
}

function chunked(bytes: Uint8Array, step: number) {
  let at = 0;
  return new ReadableStream<Uint8Array>(
    {
      pull(c) {
        if (at >= bytes.length) return c.close();
        c.enqueue(bytes.slice(at, at + step));
        at += step;
      },
    },
    { highWaterMark: 0 },
  );
}

async function run(mutate?: (from: number, length: number) => [number, number]) {
  const file = new Uint8Array(writeNvdb([LOD8, FULL], { codec: "none" }));
  const pool = fakePool(mutate);
  const events: VDBCoarseFirstPartialEvent[] = [];
  // The resident bytes of the id at each event, with the arrived address the host would give the source.
  const snapshots: { event: VDBCoarseFirstPartialEvent; resident: Uint8Array | null }[] = [];
  const options: VDBCoarseFirstInternalOptions = {
    partial: true,
    onPartial: (e) => {
      events.push({ ...e, range: [...e.range] });
      snapshots.push({ event: e, resident: pool.resident.get(e.id)?.slice() ?? null });
    },
  };
  const result = await vdbStreamCoarseFirst(pool, chunked(file, 9000), options);
  return { pool, events, snapshots, result, file };
}

describe("vdbStreamCoarseFirst partial mode (K4.22a-c6)", () => {
  it("adds the preview, shows the full grid at its first partial event, writes only the arrived ranges, then clears the fallback", async () => {
    const { pool, events, snapshots, result } = await run();
    const id = result.id;
    const fallback = events[0]!.fallback!.grid;

    // The call order: the preview, then (first event) a second preview copy and the whole partial image, ranges, the tail.
    expect(pool.calls[0]).toBe(`add:${id}`);
    expect(pool.calls[1]).toBe(`add:${fallback}`);
    expect(pool.calls[2]).toBe(`replace:${id}`);
    const rangeCalls = pool.calls.filter((c) => c.startsWith("range:"));
    expect(rangeCalls.length).toBeGreaterThanOrEqual(2);
    expect(pool.calls.at(-1)).toBe(`remove:${fallback}`);
    expect(pool.calls.filter((c) => c.startsWith("replace:"))).toEqual([`replace:${id}`]);

    // Events: first, several partials, complete. At least two partial events.
    expect(events[0]!.first).toBe(true);
    expect(events.filter((e) => !e.complete).length).toBeGreaterThanOrEqual(2);
    expect(events.at(-1)!.complete).toBe(true);
    expect(events.at(-1)!.fallback).toBeNull();
    expect(events.slice(0, -1).every((e) => e.fallback!.grid === fallback)).toBe(true);

    // The ranges are contiguous from the first event's `arrived` to the image's end: no byte skipped, none twice.
    const fullBytes = bytesOf(FULL);
    expect(events[0]!.range).toEqual([0, FULL.byteLength]);
    let at = events[0]!.fallback!.arrived;
    for (const e of events.slice(1)) {
      expect(e.range[0]).toBe(at);
      expect(e.range[1]).toBeGreaterThan(e.range[0]);
      at = e.range[1];
    }
    expect(at).toBe(FULL.byteLength);
    expect(events.slice(1, -1).map((e) => e.fallback!.arrived)).toEqual(events.slice(1, -1).map((e) => e.range[1]));

    // What is resident after each event: every byte below `arrived` is the full grid's; the whole image at the end.
    for (const { event, resident } of snapshots.slice(0, -1)) {
      expect(resident).not.toBeNull();
      const arrived = event.fallback!.arrived;
      expect(Buffer.compare(resident!.subarray(0, arrived), fullBytes.subarray(0, arrived))).toBe(0);
    }
    expect(Buffer.compare(snapshots.at(-1)!.resident!, fullBytes)).toBe(0);
    expect(Buffer.compare(pool.resident.get(id)!, fullBytes)).toBe(0);
    expect(pool.resident.has(fallback)).toBe(false);
    // The preview copy was the preview's bytes.
    expect(Buffer.compare(snapshots[0]!.resident!.subarray(0, 672), fullBytes.subarray(0, 672))).toBe(0);
  });

  it("is off by default: the same stream makes add, replace and no range", async () => {
    const file = new Uint8Array(writeNvdb([LOD8, FULL], { codec: "none" }));
    const pool = fakePool();
    await vdbStreamCoarseFirst(pool, chunked(file, 9000));
    expect(pool.calls.filter((c) => !c.startsWith("flush"))).toEqual(["add:3", "replace:3"]);
  });

  it("an off-by-one range leaves the resident image different from the full grid (fail-before)", async () => {
    // Mutation of the host's write: one 4-byte word short at the end of every range.
    const { pool, result } = await run((from, length) => [from, Math.max(0, length - 4)]);
    expect(Buffer.compare(pool.resident.get(result.id)!, bytesOf(FULL))).not.toBe(0);
  });

  it("partialStep merges events that advance less than the step", async () => {
    const file = new Uint8Array(writeNvdb([LOD8, FULL], { codec: "none" }));
    const pool = fakePool();
    const events: VDBCoarseFirstPartialEvent[] = [];
    const options: VDBCoarseFirstInternalOptions = { partial: true, partialStep: 1 << 30, onPartial: (e) => events.push(e) };
    await vdbStreamCoarseFirst(pool, chunked(file, 9000), options);
    // The first and the complete event only; the tail covers everything after the first.
    expect(events.map((e) => [e.first, e.complete])).toEqual([
      [true, false],
      [false, true],
    ]);
    expect(Buffer.compare(pool.resident.get(events[0]!.id)!, bytesOf(FULL))).toBe(0);
  });

  it("needs a pool with replaceRange, flush and remove", async () => {
    const file = new Uint8Array(writeNvdb([LOD8, FULL], { codec: "none" }));
    const options: VDBCoarseFirstInternalOptions = { partial: true };
    const bare = { add: () => 1, replace: () => undefined };
    await expect(vdbStreamCoarseFirst(bare, chunked(file, 9000), options)).rejects.toThrow(/replaceRange/);
  });
});
