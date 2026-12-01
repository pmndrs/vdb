// K4.22a-c1: `VDBGridPool.replaceRange` (internal) writes only the changed bytes of a grid's image.

import { beforeEach, describe, expect, it } from "vitest";
import { VDBGridPool } from "../../src/core/internal.js";
import { FakeDevice, type FakeBuffer, type FakeOp } from "./fake-gpu.js";
import { makeImage } from "./synthetic-image.js";

const fake = (pool: VDBGridPool) => pool.buffer as unknown as FakeBuffer;
const bytesOf = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const same = (a: Uint8Array, b: Uint8Array) => a.length === b.length && Buffer.from(a).equals(Buffer.from(b));
const writes = (ops: FakeOp[]) => ops.filter((o): o is Extract<FakeOp, { kind: "write" }> => o.kind === "write");
function imageInPool(pool: VDBGridPool, id: number): Uint8Array {
  const info = pool.info(id);
  return fake(pool).data.subarray(info.imageOffset!, info.imageOffset! + info.imageBytes);
}
function code(fn: () => unknown): string {
  try {
    fn();
  } catch (e) {
    return (e as { code?: string }).code ?? `untyped: ${(e as Error).message}`;
  }
  return "no error";
}
/** Overwrites words [from, to) of `image` with a new pattern. */
function scribble(image: Uint32Array, fromByte: number, toByte: number, seed: number): void {
  for (let k = fromByte / 4; k < toByte / 4; k++) image[k] = (Math.imul(k + seed, 0x9e3779b1) ^ seed) >>> 0;
}

let device: FakeDevice;
beforeEach(() => {
  device = new FakeDevice();
});

describe("VDBGridPool.replaceRange (K4.22a-c1)", () => {
  it("writes only the changed bytes in place: no allocation, same version, new imageRevision", async () => {
    const pool = await VDBGridPool.create(device.asGPU(), { initialBytes: 16384, maxGrids: 4 });
    const image = makeImage({ bytes: 4096 });
    const id = pool.add(image);
    pool.flush();
    const { version } = pool;
    const revision = pool.info(id).imageRevision;
    const buffers = device.buffers.length;
    const offset = pool.info(id).imageOffset!;

    scribble(image, 1024, 1536, 7);
    pool.replaceRange(id, image, 1024, 512);
    expect(pool.info(id).imageRevision).toBeGreaterThan(revision);
    device.log.length = 0;
    pool.flush();

    const imageWrites = writes(device.log).filter((w) => w.offset >= offset && w.offset < offset + 4096);
    expect(imageWrites.map((w) => [w.offset - offset, w.size])).toEqual([[1024, 512]]);
    expect(same(imageInPool(pool, id), bytesOf(image))).toBe(true);
    expect(pool.version).toBe(version);
    expect(device.buffers.length).toBe(buffers);
    expect(pool.info(id).resident).toBe(true);
  });

  it("queues several ranges for one update and writes each", async () => {
    const pool = await VDBGridPool.create(device.asGPU(), { initialBytes: 16384, maxGrids: 4 });
    const image = makeImage({ bytes: 4096 });
    const id = pool.add(image);
    pool.flush();
    const offset = pool.info(id).imageOffset!;
    scribble(image, 800, 832, 1);
    pool.replaceRange(id, image, 800, 32);
    scribble(image, 4000, 4096, 2);
    pool.replaceRange(id, image, 4000, 96);
    device.log.length = 0;
    pool.flush();
    const imageWrites = writes(device.log).filter((w) => w.offset >= offset && w.offset < offset + 4096);
    expect(imageWrites.map((w) => [w.offset - offset, w.size])).toEqual([
      [800, 32],
      [4000, 96],
    ]);
    expect(same(imageInPool(pool, id), bytesOf(image))).toBe(true);
  });

  it("stages the whole image while the grid is not resident yet", async () => {
    const pool = await VDBGridPool.create(device.asGPU(), { initialBytes: 16384, maxGrids: 4 });
    const image = makeImage({ bytes: 4096 });
    const id = pool.add(image);
    scribble(image, 2048, 2080, 3);
    pool.replaceRange(id, image, 2048, 32);
    device.log.length = 0;
    pool.flush();
    const offset = pool.info(id).imageOffset!;
    expect(writes(device.log).filter((w) => w.offset === offset).map((w) => w.size)).toEqual([4096]);
    expect(same(imageInPool(pool, id), bytesOf(image))).toBe(true);
  });

  it("keeps a range written in an update that also grows the buffer (the growth's copy runs after queue writes)", async () => {
    const pool = await VDBGridPool.create(device.asGPU(), { initialBytes: 8192, maxGrids: 4 });
    const a = makeImage({ bytes: 2048, seed: 1 });
    const id = pool.add(a);
    pool.flush();
    const before = pool.buffer;
    scribble(a, 1024, 2048, 9);
    pool.replaceRange(id, a, 1024, 1024);
    pool.add(makeImage({ bytes: 8192, seed: 2 })); // does not fit: this update grows
    pool.flush();
    expect(pool.buffer).not.toBe(before);
    expect(same(imageInPool(pool, id), bytesOf(a))).toBe(true);
  });

  it("rejects another image size, GridData bytes, unaligned ranges and dead ids", async () => {
    const pool = await VDBGridPool.create(device.asGPU(), { initialBytes: 16384, maxGrids: 4 });
    const image = makeImage({ bytes: 4096 });
    const id = pool.add(image);
    pool.flush();
    expect(code(() => pool.replaceRange(id, makeImage({ bytes: 2048 }), 1024, 32))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.replaceRange(id, image, 0, 32))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.replaceRange(id, image, 1026, 32))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.replaceRange(id, image, 1024, 30))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.replaceRange(id, image, 4064, 64))).toBe("VDB_BAD_OPTION");
    expect(code(() => pool.replaceRange(id + 1, image, 1024, 32))).toBe("VDB_UNKNOWN_GRID");
    expect(code(() => pool.replaceRange(id, image, 1024, 0))).toBe("no error");
  });
});
