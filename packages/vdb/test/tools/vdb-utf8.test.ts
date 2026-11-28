/**
 * K7.17: `.vdb` strings (grid names, string metadata) are UTF-8 with a latin1 fallback for bytes
 * that are not valid UTF-8 (his VDB-173, `427c734`, v0.31.0). Before K7.17 `ByteReader.string`
 * decoded latin1, so a UTF-8 name came out as mojibake and `buildFromVdb` → `writeNvdb`
 * (which encode names with `TextEncoder`) wrote it double-encoded.
 */

import { describe, expect, it } from "vitest";
import { buildFromVdb } from "../../src/tools/index.js";
import { writeNvdb } from "../../src/tools/nanovdb/write-nvdb.js";
import { NvdbFile } from "../../src/tools/nvdb-file.js";
import { ByteReader } from "../../src/tools/vdb/byte-reader.js";
import { readMetadataMap } from "../../src/tools/vdb/metadata.js";
import { parseVdb } from "../../src/tools/vdb/index.js";
import { type SynthSpec, Writer, writeSyntheticVdb } from "./synthetic-vdb.js";

const utf8 = (s: string): Uint8Array => new TextEncoder().encode(s);
/** The synthetic writer stores one byte per char code: pass raw bytes as a "binary string". */
const asBinary = (bytes: Uint8Array): string => String.fromCharCode(...bytes);

function spec(nameBytes: Uint8Array): SynthSpec {
  const values = new Float32Array(512);
  values[0] = 0.5;
  const valueMask = new Uint32Array(16);
  valueMask[0] = 1;
  return {
    fileVersion: 222,
    name: asBinary(nameBytes),
    background: 0,
    rootTiles: [],
    uppers: [{ origin: [0, 0, 0], tiles: [], lowers: [{ origin: [0, 0, 0], tiles: [], leaves: [{ origin: [0, 0, 0], values, valueMask }] }] }],
  };
}

function indexOf(hay: Uint8Array, needle: Uint8Array, from = 0): number {
  outer: for (let i = from; i + needle.length <= hay.length; i++) {
    for (let j = 0; j < needle.length; j++) if (hay[i + j] !== needle[j]) continue outer;
    return i;
  }
  return -1;
}

describe("K7.17 .vdb strings are UTF-8", () => {
  it("reads a UTF-8 grid name and writes the same bytes into the .nvdb", () => {
    const name = "dichte_ü";
    const bytes = utf8(name);
    expect(bytes.length).toBe(9); // ü is two bytes
    const grid = parseVdb(writeSyntheticVdb(spec(bytes))).grids[0]!;
    expect(grid.name).toBe(name);

    const image = buildFromVdb(grid);
    const file = new Uint8Array(writeNvdb([image]));
    // GridData.gridName (offset 40 of the image) and the FileMetaData name hold the source bytes, NUL-terminated.
    const imageBytes = new Uint8Array(image.buffer, image.byteOffset, image.byteLength);
    expect([...imageBytes.subarray(40, 40 + bytes.length + 1)]).toEqual([...bytes, 0]);
    const first = indexOf(file, bytes);
    expect(first).toBeGreaterThan(0);
    expect(indexOf(file, bytes, first + 1)).toBeGreaterThan(first); // metadata name, then the grid's own
    expect(indexOf(file, utf8(asBinary(bytes)))).toBe(-1); // never double-encoded (c3 83 c2 bc)
    expect(NvdbFile.fromArrayBuffer(file.buffer).grids[0]!.name).toBe(name);
  });

  it("keeps a name that is not valid UTF-8 (latin1 fallback, one char per byte)", () => {
    const bytes = new Uint8Array([0x64, 0x69, 0x63, 0x68, 0x74, 0x65, 0x5f, 0xfc]); // "dichte_" + latin1 ü
    const grid = parseVdb(writeSyntheticVdb(spec(bytes))).grids[0]!;
    expect(grid.name).toBe("dichte_ü");
  });

  it("decodes string metadata as UTF-8 and keeps ASCII and other values as before", () => {
    const w = new Writer();
    const value = utf8("Grüße 雲");
    w.u32(2);
    w.string("class");
    w.string("string");
    w.u32(10);
    w.raw(utf8("fog volume"));
    w.string(asBinary(utf8("notiz_ü")));
    w.string("string");
    w.u32(value.length);
    w.raw(value);
    const map = readMetadataMap(new ByteReader(w.bytes()));
    expect(map["class"]).toBe("fog volume");
    expect(map["notiz_ü"]).toBe("Grüße 雲");
  });

  it("decodes a hostile 64 MiB string that is invalid only at its last byte in linear time", () => {
    const n = 64 << 20;
    const buf = new ArrayBuffer(4 + n);
    new DataView(buf).setUint32(0, n, true);
    const raw = new Uint8Array(buf, 4);
    raw.fill(0x78);
    raw[n - 1] = 0xff; // invalid UTF-8: the fatal decode fails at the end, then the latin1 path runs
    const t = performance.now();
    const s = new ByteReader(buf).string();
    const ms = performance.now() - t;
    expect(s.length).toBe(n);
    expect(s.charCodeAt(n - 1)).toBe(0xff);
    // Native UTF-8 pass + chunked latin1 (~0.3 s at 64 MiB on an M-series Mac); a per-byte loop took ~3.3 s.
    expect(ms).toBeLessThan(10_000);
  });
});
