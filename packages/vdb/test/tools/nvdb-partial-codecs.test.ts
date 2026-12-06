// K4.22a-c4: NvdbStreamReader partial grids for ZIP (incremental inflate) and BLOSC (block by block).
//
// Oracles: (1) every partial event's image equals, byte for byte, the codec-NONE twin at the same `arrived`
// (the full image's bytes before it, NvdbPartialFiller's stand-ins from it: what a NONE stream holds there);
// (2) on a sample of events every voxel of bbox + 1 reads as the full grid or as its lower node's average where
// its leaf is missing; (3) the complete grids equal the non-partial read byte for byte.

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  compressBlosc,
  defineNumber,
  gridTypeConstantsForId,
  NvdbPartialFiller,
  NvdbStreamReader,
  nvdbBloscPayload,
  vdbBuildFromDense,
  vdbFloatToHalf,
  vdbHalfToFloat,
  vdbQuantize,
  vdbReadValueCpu,
  vdbReadValueF32Cpu,
  writeNvdb,
  type NvdbPartialGrid,
  type NvdbStreamGrid,
  type NvdbStreamReaderInternalOptions,
  type WriteNvdbInternalOptions,
} from "../../src/tools/internal.js";
import { BloscFrameStream, decompressBloscInto, readBloscHeader } from "../../src/tools/vdb/blosc.js";
import { nvdbPartialSupported } from "../../src/tools/nvdb-partial.js";

type V3 = [number, number, number];
type Event = NvdbStreamGrid | NvdbPartialGrid;

const GRID = defineNumber("PNANOVDB_GRID_SIZE");
const GRID_TYPE = defineNumber("PNANOVDB_GRID_OFF_GRID_TYPE");
const LOWER_BBOX = defineNumber("PNANOVDB_LOWER_OFF_BBOX_MIN");
const LOWER_MASK = defineNumber("PNANOVDB_LOWER_OFF_CHILD_MASK");
const HALF = 9;
const FPN = 16;
const u8 = (a: Uint32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const eq = (a: Uint8Array, b: Uint8Array) => Buffer.from(a).equals(Buffer.from(b));
const isPartial = (e: Event): e is NvdbPartialGrid => "partial" in e;

function ball(dims: number, name: string, seed = 0): Uint32Array {
  const v = new Float32Array(dims ** 3);
  const c = (dims - 1) / 2;
  for (let x = 0; x < dims; x++)
    for (let y = 0; y < dims; y++)
      for (let z = 0; z < dims; z++) {
        const d = Math.hypot(x - c, y - c, z - c) / (dims / 2);
        // A little texture so compression has work to do and leaves differ.
        const n = ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ seed) & 7;
        v[(x * dims + y) * dims + z] = d < 1 ? Math.round((1 - d) * 64 + n) / 64 : 0;
      }
  return vdbBuildFromDense(v, [dims, dims, dims], { gridName: name, origin: [-4, 3, 10] });
}

const typeOf = (full: Uint32Array) => new DataView(full.buffer, full.byteOffset).getUint32(GRID_TYPE, true);

/**
 * Leaves in storage order with their REAL addresses and sizes (from the lower nodes' child tables: an FpN leaf's
 * size is the gap to the next leaf, the last runs to the grid's end), and each lower node's f32 average word.
 */
function layout(full: Uint32Array) {
  const typeId = typeOf(full);
  const c = gridTypeConstantsForId(typeId);
  const dv = new DataView(full.buffer, full.byteOffset, full.byteLength);
  const lowerStart = GRID + Number(dv.getBigUint64(GRID + 8, true));
  const lowerCount = dv.getUint32(GRID + 36, true);
  const found: { addr: number; origin: string }[] = [];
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
        found.push({ addr, origin: [lo[0]! + ((n >> 8) & 15) * 8, lo[1]! + ((n >> 4) & 15) * 8, lo[2]! + (n & 15) * 8].join(",") });
      }
    }
  }
  found.sort((p, q) => p.addr - q.addr);
  const leaves = found.map((f, k) => ({
    ...f,
    size: typeId === FPN ? (k + 1 < found.length ? found[k + 1]!.addr : full.byteLength) - f.addr : c.leaf_size,
  }));
  const last = leaves.at(-1)!;
  return {
    typeId,
    leaves,
    leafStart: leaves[0]!.addr,
    leafEnd: last.addr + last.size,
    leafIndex: new Map(leaves.map((l, k) => [l.origin, k])),
    leafCount: leaves.length,
    lowerAve,
  };
}

/** The codec-NONE twin: the full image up to `arrived`, stand-ins from there (what a NONE stream's event holds). */
function noneTwin(full: Uint32Array, arrived: number): Uint8Array {
  const b = u8(full).slice();
  b.fill(0, arrived);
  const f = NvdbPartialFiller.tryCreate(b, arrived, typeOf(full), "twin")!;
  f.fill(arrived);
  return b;
}

/** Every voxel of bbox + 1 (stride `step`) against the full grid / the lower node's average. */
function checkVoxels(e: NvdbPartialGrid, full: Uint32Array, L: ReturnType<typeof layout>, step: number): number {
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
          const lowerAve = L.lowerAve.get([x & ~127, y & ~127, z & ~127].join(","))!;
          // Stand-ins (K4.22a-c5): the lower node's f32 average, binary16 of it for Half.
          const ave = L.typeId === HALF ? vdbHalfToFloat(vdbFloatToHalf(lowerAve)) : lowerAve;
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

/** The file's grids read without partial events (one push). */
function wholeRead(file: Uint8Array): Uint32Array[] {
  const r = new NvdbStreamReader();
  const grids = r.push(file).map((g) => g.image);
  r.end();
  return grids;
}

/** Indices of the file's grids whose type has stand-in leaves (Float, Half, Fp4 / 8 / 16 / N since K4.22a-c5). */
function partialGrids(file: Uint8Array): number[] {
  return wholeRead(file).flatMap((g, i) => (nvdbPartialSupported(typeOf(g)) ? [i] : []));
}

interface Run {
  events: Event[];
  partials: number;
  twinChecked: number;
  voxelChecked: number;
  missingSeen: number;
  perGrid: Map<number, number>;
}

/**
 * Streams `file` in chunks of `step` with partial events on; checks EVERY partial event against the NONE twin
 * (bytes) and up to `voxelEvents` events per grid voxel by voxel (`voxelStep` stride).
 */
function run(file: Uint8Array, step: number, full: Uint32Array[], voxelStep: number, voxelEvents = 6): Run {
  const layouts = full.map((g) => layout(g));
  const events: Event[] = [];
  const perGrid = new Map<number, number>();
  let twinChecked = 0;
  let voxelChecked = 0;
  let missingSeen = 0;
  const lastLeaves = new Map<number, number>();
  const reader = new NvdbStreamReader({
    partialGrids: true,
    onPartialGrid: (g: NvdbPartialGrid) => {
      events.push(g);
      const L = layouts[g.index]!;
      expect(g.leafCount).toBe(L.leafCount);
      expect(g.arrived).toBe(L.leaves[g.leavesArrived]!.addr);
      expect(g.leavesArrived).toBeGreaterThanOrEqual(lastLeaves.get(g.index) ?? 0);
      lastLeaves.set(g.index, g.leavesArrived);
      if (!eq(u8(g.image), noneTwin(full[g.index]!, g.arrived))) {
        throw new Error(`grid ${g.index}: event at arrived ${g.arrived} (${g.leavesArrived} leaves) differs from the NONE twin`);
      }
      twinChecked++;
      const n = (perGrid.get(g.index) ?? 0) + 1;
      perGrid.set(g.index, n);
      // Voxel checks on the first events, then on every 8th, up to voxelEvents per grid.
      const v = (n === 1 || n % 8 === 0) && voxelChecked < voxelEvents * full.length;
      if (v) {
        missingSeen += checkVoxels(g, full[g.index]!, L, voxelStep);
        voxelChecked++;
      }
    },
  } as NvdbStreamReaderInternalOptions);
  for (let off = 0; off < file.length; off += step) events.push(...reader.push(file.subarray(off, off + step)));
  reader.end();
  const complete = events.filter((e): e is NvdbStreamGrid => !isPartial(e));
  expect(complete.length).toBe(full.length);
  for (const g of complete) expect(eq(u8(g.image), u8(full[g.index]!))).toBe(true);
  // No partial event of a grid after it completed.
  for (const g of complete) {
    const at = events.indexOf(g);
    expect(events.slice(at + 1).some((e) => isPartial(e) && e.index === g.index)).toBe(false);
  }
  return { events, partials: events.filter(isPartial).length, twinChecked, voxelChecked, missingSeen, perGrid };
}

/** A per-grid-segment BLOSC file whose grids are split into Blosc chunks of `chunkBytes` (frames of `blocksize`). */
function bloscFile(grids: Uint32Array[], chunkBytes: number, blocksize?: number): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const g of grids) {
    const one = new Uint8Array(writeNvdb([g], { codec: "blosc" }));
    const dv = new DataView(one.buffer);
    const nameSize = dv.getUint32(16 + 136, true);
    const head = one.slice(0, 16 + 176 + nameSize);
    let payload: Uint8Array;
    if (blocksize === undefined) payload = nvdbBloscPayload(u8(g), chunkBytes);
    else {
      const chunks: Uint8Array[] = [];
      const img = u8(g);
      for (let o = 0; o < img.length; o += chunkBytes) {
        const c = img.subarray(o, o + chunkBytes);
        const frame = compressBlosc(c, { clevel: 9, shuffle: true, typesize: 4, blocksize, destSize: c.length + 16 })!;
        const pre = new Uint8Array(8);
        new DataView(pre.buffer).setBigUint64(0, BigInt(frame.length), true);
        chunks.push(pre, frame);
      }
      payload = new Uint8Array(chunks.reduce((s, c) => s + c.length, 0));
      let at = 0;
      for (const c of chunks) payload.set(c, (at += c.length) - c.length);
    }
    new DataView(head.buffer).setBigUint64(16 + 8, BigInt(payload.length), true); // FileMetaData.fileSize
    parts.push(head, payload);
  }
  const out = new Uint8Array(parts.reduce((s, c) => s + c.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

const A = ball(24, "density.lod8", 1);
const B = ball(56, "density", 2);

const fixture = (rel: string) => fileURLToPath(new URL(`../../../../fixtures/${rel}`, import.meta.url));
const committed = (rel: string) => fileURLToPath(new URL(`./fixtures/${rel}`, import.meta.url));

describe("NvdbStreamReader partialGrids for ZIP (K4.22a-c4)", () => {
  it("emits partial events as the inflate output advances (7 B and 4093 B chunks, both segment layouts)", () => {
    for (const segments of ["one", "per-grid"] as const) {
      const file = new Uint8Array(writeNvdb([A, B], { codec: "zip", segments }));
      expect(eq(u8(wholeRead(file)[1]!), u8(B))).toBe(true);
      for (const step of [7, 4093]) {
        const r = run(file, step, [A, B], 2);
        // A's whole payload is a few KiB: one or two 4093-byte pushes.
        expect(r.perGrid.get(0)).toBeGreaterThan(step === 7 ? 20 : 0);
        expect(r.perGrid.get(1)).toBeGreaterThan(step === 7 ? 100 : 5);
        expect(r.missingSeen).toBeGreaterThan(0);
      }
    }
  }, 120_000);

  it("1-byte pushes: an event for every leaf, the first with none in", () => {
    const file = new Uint8Array(writeNvdb([A, B], { codec: "zip" }));
    const r = run(file, 1, [A, B], 3, 4);
    for (const index of [0, 1]) {
      const parts = r.events.filter((e): e is NvdbPartialGrid => isPartial(e) && e.index === index);
      expect(parts[0]!.leavesArrived).toBe(0);
      const counts = new Set(parts.map((p) => p.leavesArrived));
      expect(counts.size).toBe(parts[0]!.leafCount); // 0 … leafCount - 1, each seen
    }
  }, 120_000);

  it("a corrupt Adler-32 fails the grid (partial path checks it)", () => {
    const file = new Uint8Array(writeNvdb([A], { codec: "zip" }));
    file[file.length - 1]! ^= 0x5a;
    const reader = new NvdbStreamReader({ partialGrids: true, onPartialGrid: () => {} } as NvdbStreamReaderInternalOptions);
    expect(() => reader.push(file)).toThrow(/Adler-32/);
  });

  // The coarse-first parity files (written by our writer, read by native in `parity:native`): smoke's two grids
  // are FpN, procedural's previews FpN and its full grid Float (all with stand-ins since K4.22a-c5). Procedural's
  // smooth leaves compress so well (the whole file is 45 KB for 1.99 MB of images) that 4093-byte pushes carry
  // the entire leaf array: use 7 and 509.
  for (const name of ["smoke-zip", "smoke-per-grid-zip", "procedural-zip", "procedural-per-grid-zip"]) {
    const path = fixture(`parity/coarse-first/${name}.nvdb`);
    it.skipIf(!existsSync(path))(`streams the coarse-first ${name} fixture (small chunks)`, () => {
      const file = new Uint8Array(readFileSync(path));
      const full = wholeRead(file);
      const grids = partialGrids(file);
      expect(grids.length).toBe(full.length); // FpN and Float: all have stand-ins
      // Smoke's 1.4 MB FpN grid at 7 B pushes is thousands of events, each twinned on a full copy (~24 s): 509 / 4093.
      for (const step of name.startsWith("smoke") ? [509, 4093] : [7, 509]) {
        const r = run(file, step, full, 5, 3);
        // Procedural's FpN previews' leaf arrays compress to a few hundred bytes: one 509-byte push can carry most.
        for (const i of grids) expect(r.perGrid.get(i) ?? 0).toBeGreaterThan(step === 7 ? 20 : 0);
        expect(r.missingSeen).toBeGreaterThan(0);
      }
    }, 240_000);
  }
});

/**
 * Where a BLOSC file's blocks end, per grid, in decoded bytes of that grid: walks every segment (FileHeader,
 * FileMetaData + names, then each grid's u64-prefixed Blosc frames) and each frame's header.
 */
function bloscBlockEnds(file: Uint8Array): number[][] {
  const dv = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const out: number[][] = [];
  let at = 0;
  while (at < file.length) {
    const count = dv.getUint16(at + 12, true);
    at += 16;
    const sizes: number[] = [];
    for (let g = 0; g < count; g++) {
      sizes.push(Number(dv.getBigUint64(at, true)));
      at += 176 + dv.getUint32(at + 136, true);
    }
    for (const size of sizes) {
      const ends: number[] = [];
      let decoded = 0;
      while (decoded < size) {
        const n = Number(dv.getBigUint64(at, true));
        const h = readBloscHeader(file.subarray(at + 8, at + 8 + n));
        if (h.flags & 2) throw new Error("memcpy'd frame: ends are per byte");
        for (let e = h.blocksize; e < h.nbytes; e += h.blocksize) ends.push(decoded + e);
        decoded += h.nbytes;
        ends.push(decoded);
        at += 8 + n;
      }
      out.push(ends);
    }
  }
  return out;
}

/** The events a grid with stand-ins streamed block by block must give: one per block end inside its leaf array. */
function expectedBlockEvents(ends: number[], full: Uint32Array): number {
  const L = layout(full);
  // An event needs the leaf array located (filled >= leafStart) and a leaf still missing (filled < leafEnd).
  return ends.filter((e) => e >= L.leafStart && e < L.leafEnd).length;
}

/** Streams a BLOSC file and checks the partial event count of every grid with stand-ins against its block ends. */
function runBlosc(file: Uint8Array, step: number, full: Uint32Array[], voxelStep: number): Run {
  const r = run(file, step, full, voxelStep, 3);
  const ends = bloscBlockEnds(file);
  for (const i of partialGrids(file)) {
    const want = expectedBlockEvents(ends[i]!, full[i]!);
    const got = r.perGrid.get(i) ?? 0;
    // At most one event per push: byte pushes see every block end, larger ones may complete several blocks at once.
    if (step === 1) expect(got).toBe(want);
    else {
      expect(got).toBeLessThanOrEqual(want);
      expect(got).toBeGreaterThanOrEqual(Math.min(1, want));
    }
  }
  return r;
}

describe("NvdbStreamReader partialGrids for BLOSC (K4.22a-c4)", () => {
  it("our writer's file (one chunk, 1 MiB blocks): an event per block that ends inside the leaves", () => {
    const big = ball(120, "density", 3);
    const file = new Uint8Array(writeNvdb([A, big], { codec: "blosc" }));
    const full = wholeRead(file);
    expect(eq(u8(full[1]!), u8(big))).toBe(true);
    expect(bloscBlockEnds(file)[1]!.length).toBe(Math.ceil(u8(big).length / (1 << 20)));
    const r = runBlosc(file, 4093, [A, big], 7);
    expect(r.perGrid.get(1)).toBeGreaterThanOrEqual(2);
    expect(r.missingSeen).toBeGreaterThan(0);
  }, 120_000);

  it("small chunks and small blocks (7 B, 4093 B pushes): an event per block end", () => {
    const multiChunk = bloscFile([A, B], 50_000);
    const smallBlocks = bloscFile([A, B], 1 << 30, 4096);
    for (const file of [multiChunk, smallBlocks]) {
      expect(eq(u8(wholeRead(file)[1]!), u8(B))).toBe(true);
      for (const step of [1, 7, 4093]) {
        const r = runBlosc(file, step, [A, B], 2);
        expect(r.perGrid.get(1)).toBeGreaterThan(5);
        expect(r.missingSeen).toBeGreaterThan(0);
      }
    }
  }, 120_000);

  // K4.22a-c9: `bloscBlockSize` (internal writer option) gives a small grid several Blosc blocks, so FLOAT and FpN BLOSC
  // grids get at least 3 partial steps (native's 1 MiB blocks gave one and none on the sphere fog fixture). The default
  // writer bytes do not move, and the frames read back as the image.
  it("bloscBlockSize: Float and FpN grids stream in >= 3 partial steps; the default bytes are unchanged", () => {
    // Blosc blocks are at least 64 KiB, so the FpN leaf array (~0.1 MiB per 56^3) needs a larger ball for 3 steps.
    const bigB = ball(96, "density", 4);
    const fpn = vdbQuantize(bigB, "fpn", 0.02);
    const dflt = new Uint8Array(writeNvdb([A, B], { codec: "blosc" }));
    expect(eq(new Uint8Array(writeNvdb([A, B], { codec: "blosc", bloscBlockSize: 1 << 18 } as WriteNvdbInternalOptions)), dflt)).toBe(true);
    for (const full of [B, fpn]) {
      const file = new Uint8Array(writeNvdb([A, full], { codec: "blosc", bloscBlockSize: 1 << 14 } as WriteNvdbInternalOptions));
      expect(file.length).not.toBe(new Uint8Array(writeNvdb([A, full], { codec: "blosc" })).length);
      expect(eq(u8(wholeRead(file)[1]!), u8(full))).toBe(true);
      expect(bloscBlockEnds(file)[1]!.length).toBeGreaterThan(3);
      for (const step of [1, 4093]) {
        const r = runBlosc(file, step, [A, full], 2);
        expect(r.perGrid.get(1), `${typeOf(full)} step ${step}`).toBeGreaterThanOrEqual(3);
      }
    }
    expect(() => writeNvdb([A], { codec: "blosc", bloscBlockSize: 100 } as WriteNvdbInternalOptions)).toThrow(/bloscBlockSize/);
  }, 120_000);

  // FpN previews and grids (stand-ins since K4.22a-c5): an event per 1 MiB block end inside the leaves (procedural's
  // Float grid has its leaves in the last block, so none), every event byte-equal to the NONE twin.
  for (const name of ["smoke-per-grid-blosc", "procedural-per-grid-blosc"]) {
    const path = fixture(`parity/coarse-first/${name}.nvdb`);
    it.skipIf(!existsSync(path))(`streams the coarse-first ${name} fixture (4093 B chunks)`, () => {
      const file = new Uint8Array(readFileSync(path));
      runBlosc(file, 4093, wholeRead(file), 5);
    }, 240_000);
  }

  // Native NanoVDB v14 frames and NVIDIA Warp's (BloscLZ, typesize 8, a short fileSize): small grids, one block
  // each, so the check is that partial mode reads them exactly as the plain read does.
  for (const name of ["sphere_fog_blosc.nvdb", "two_grids_blosc.nvdb", "warp_sphere_blosclz.nvdb"]) {
    it(`reads the native ${name} the same with partial events on (7 B chunks)`, () => {
      const file = new Uint8Array(readFileSync(committed(`native-v14/${name}`)));
      const plain = wholeRead(file);
      const events: Event[] = [];
      const reader = new NvdbStreamReader({ partialGrids: true, onPartialGrid: (g: NvdbPartialGrid) => events.push(g) } as NvdbStreamReaderInternalOptions);
      for (let off = 0; off < file.length; off += 7) events.push(...reader.push(file.subarray(off, off + 7)));
      reader.end();
      const complete = events.filter((e): e is NvdbStreamGrid => !isPartial(e));
      expect(complete.map((g) => g.index)).toEqual(plain.map((_, i) => i));
      for (const g of complete) expect(eq(u8(g.image), u8(plain[g.index]!))).toBe(true);
      for (const e of events.filter(isPartial)) expect(eq(u8(e.image), noneTwin(plain[e.index]!, e.arrived))).toBe(true);
    });
  }
});

describe("BloscFrameStream (K4.22a-c4)", () => {
  it("decodes block by block, equal to the one-shot decode, for every split / shuffle / memcpy case", () => {
    const img = u8(B);
    const cases = [
      { shuffle: true, typesize: 4, blocksize: 4096 },
      { shuffle: false, typesize: 4, blocksize: 8192 },
      { shuffle: true, typesize: 8, blocksize: 3000 },
      { shuffle: true, typesize: 4, blocksize: 1 << 18 },
    ];
    for (const c of cases) {
      const frame = compressBlosc(img, { clevel: 9, ...c, destSize: img.length + 16 })!;
      const h = readBloscHeader(frame);
      const nblocks = Math.ceil(h.nbytes / h.blocksize);
      const ref = new Uint8Array(img.length);
      expect(decompressBloscInto(frame, ref, frame.length)).toBe(img.length);
      expect(eq(ref, img)).toBe(true);
      for (const step of [1, 7, 4093]) {
        const out = new Uint8Array(img.length);
        const s = new BloscFrameStream(out, frame.length);
        let last = 0;
        const seen: number[] = [];
        for (let avail = 0; avail < frame.length; ) {
          avail = Math.min(frame.length, avail + step);
          const d = s.push(frame, avail);
          expect(d).toBeGreaterThanOrEqual(last);
          if (d > last) {
            seen.push(d);
            // The decoded prefix is final: it already equals the image.
            if (!eq(out.subarray(0, d), img.subarray(0, d))) throw new Error(`prefix ${d} differs (${JSON.stringify(c)}, step ${step})`);
          }
          last = d;
        }
        expect(s.done).toBe(true);
        expect(eq(out, img)).toBe(true);
        // Every value is a block end; byte steps see every block end.
        for (const d of seen) expect(d === h.nbytes || d % h.blocksize === 0).toBe(true);
        if (step === 1) expect(seen.length).toBe(nblocks);
      }
    }
    // A memcpy'd frame (incompressible bytes) advances byte by byte.
    let x = 0x9e3779b9;
    const noise = new Uint8Array(5000).map(() => {
      x ^= x << 13;
      x ^= x >>> 17;
      x ^= x << 5;
      return x & 255;
    });
    const raw = compressBlosc(noise, { clevel: 9, shuffle: true, typesize: 4, blocksize: 1024, destSize: noise.length + 16 })!;
    expect(readBloscHeader(raw).flags & 2).toBe(2);
    const out = new Uint8Array(noise.length);
    const s = new BloscFrameStream(out, raw.length);
    expect(s.push(raw, 116)).toBe(100);
    s.push(raw, raw.length);
    expect(eq(out, noise)).toBe(true);
  });
});
