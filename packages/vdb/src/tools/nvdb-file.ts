/**
 * `.nvdb` loader — Phase 1 (docs/archive/v1/PLAN.md), implementing the `NvdbFile`
 * contract from docs/archive/v1/SPEC.md §2.2: parse a `.nvdb` file (or a raw NanoVDB
 * grid buffer) into GPU-ready grid images — "a valid NanoVDB grid image in
 * a flat u32 buffer" (SPEC §1).
 *
 * Ground truth for every byte offset below is the C++ that wrote the test
 * fixtures:
 *   - fixtures/downloads/openvdb-sparse/nanovdb/nanovdb/io/IO.h
 *     (FileHeader/FileMetaData layout, Segment/Codec framing)
 *   - fixtures/downloads/openvdb-sparse/nanovdb/nanovdb/NanoVDB.h
 *     (magic numbers, Version packing, GridType/GridClass enums, GridData)
 *   - vendor/stride-tables.json (extracted PNanoVDB.h defines: GridData,
 *     TreeData and RootData offsets, ABI 32.11.0; unchanged since 32.9.1)
 *
 * ## `.nvdb` "segment" format (FileHeader magic `NanoVDB0`/`NanoVDB2`)
 *
 *     FileHeader (16B), [FileMetaData (176B), gridName (nameSize B)] x gridCount,
 *     [grid data (compressed per codec)] x gridCount
 *
 * A file is one or more such segments back to back (`io::Segment::write`
 * writes the header and every grid's metadata before the grids;
 * `writeGrids` writes one segment per GridHandle). With one grid per segment
 * the layout is FileHeader, FileMetaData, name, grid data.
 *
 * FileHeader (`struct FileHeader`, IO.h/NanoVDB.h, 16 bytes):
 *
 *   field      | offset | size | type
 *   -----------|--------|------|------
 *   magic      | 0      | 8    | u64 (ASCII "NanoVDB0"/"NanoVDB2")
 *   version    | 8      | 4    | u32 (major<<21 | minor<<10 | patch)
 *   gridCount  | 12     | 2    | u16
 *   codec      | 14     | 2    | u16 (0=NONE, 1=ZIP, 2=BLOSC)
 *
 * FileMetaData (`struct FileMetaData`, NanoVDB.h, 176 bytes):
 *
 *   field           | offset | size | type
 *   ----------------|--------|------|------
 *   gridSize        | 0      | 8    | u64 (decompressed grid image bytes)
 *   fileSize        | 8      | 8    | u64 (on-disk bytes incl. codec framing)
 *   nameKey         | 16     | 8    | u64 (io::stringHash(gridName))
 *   voxelCount      | 24     | 8    | u64 (active voxel count)
 *   gridType        | 32     | 4    | u32 (GridType enum)
 *   gridClass       | 36     | 4    | u32 (GridClass enum)
 *   worldBBox.min   | 40     | 24   | f64 x3
 *   worldBBox.max   | 64     | 24   | f64 x3
 *   indexBBox.min   | 88     | 12   | i32 x3
 *   indexBBox.max   | 100    | 12   | i32 x3
 *   voxelSize       | 112    | 24   | f64 x3
 *   nameSize        | 136    | 4    | u32 (grid name bytes, incl. NUL)
 *   nodeCount[4]    | 140    | 16   | u32 x4 (unused by this loader)
 *   tileCount[3]    | 156    | 12   | u32 x3 (unused by this loader)
 *   codec           | 168    | 2    | u16 (mirrors FileHeader.codec)
 *   blindDataCount  | 170    | 2    | u16 (unused by this loader)
 *   version         | 172    | 4    | u32
 *                                    total: 176 bytes
 *
 * ## ZIP on-disk framing (`io::Internal::write`/`read`, IO.h)
 *
 * Per grid: an 8-byte little-endian u64 giving the *compressed* byte count,
 * followed by that many bytes of zlib-format (RFC 1950) compressed data —
 * i.e. exactly what C's `compress()`/`uncompress()` (and fflate's
 * `zlibSync`/`unzlibSync`) produce/consume. The decompressed length must
 * equal the grid's `gridSize` field.
 *
 * ## BLOSC on-disk framing (K7.C; `io::Internal::write`/`read`, IO.h @ v14.0.0)
 *
 * Per grid: one or more chunks, each an 8-byte LE u64 compressed size and one
 * Blosc1 frame, until the frames' uncompressed bytes add up to `gridSize`.
 * NanoVDB splits at 1 GiB (`MAX_SIZE`) and writes LZ4 frames (byte shuffle,
 * typesize 4, 256 KiB blocks); NVIDIA Warp writes one BloscLZ frame per grid
 * (python-blosc defaults), which NanoVDB 14 reads too. We accept any chunking
 * whose sizes add up (DIVERGES V69). Frames decode with `tools/vdb/blosc.ts`.
 *
 * ## Raw grid buffer format (magic `NanoVDB1`, no FileHeader)
 *
 * The buffer starts directly with `GridData` (672 bytes, layout below, from
 * vendor/stride-tables.json), immediately followed by `TreeData` (64 bytes)
 * and then the rest of the tree. Multiple grids may be concatenated
 * (`GridData.mGridCount` grids total); each grid's byte length is its own
 * `mGridSize` field, so grids are found by walking `mGridSize` forward.
 * Raw buffers are always uncompressed.
 */

import { unzlibSync } from "fflate";
import { NvdbFormatError, VDBToolsError, VDBUnsupportedError } from "./errors.js";
import { BLOSC_HEADER_SIZE, decompressBloscInto } from "./vdb/blosc.js";

export { NvdbFormatError } from "./errors.js";

/** `.nvdb` FileHeader size in bytes (magic + version + grid count + codec). */
export const FILE_HEADER_SIZE = 16;

/** Per-grid FileMetaData size in bytes (excluding the trailing grid name). */
export const FILE_METADATA_SIZE = 176;

/** GridData block size in bytes (start of every NanoVDB grid image). */
export const GRID_DATA_SIZE = 672;

/**
 * NanoVDB 8-byte magic strings: `NanoVDB0` = legacy file header / grid,
 * `NanoVDB1` = raw grid buffer, `NanoVDB2` = current file header. Sniffed
 * by `NvdbFile.fromArrayBuffer`.
 */
export const MAGIC_ASCII = ["NanoVDB0", "NanoVDB1", "NanoVDB2"] as const;

/** `.nvdb` file codecs: all three are read (ZIP through fflate, BLOSC LZ4/BloscLZ since K7.C). */
export const NvdbCodec = {
  NONE: 0,
  ZIP: 1,
  BLOSC: 2,
} as const;
export type NvdbCodec = (typeof NvdbCodec)[keyof typeof NvdbCodec];

/** Grid types targeted for v1 (FogVolume rendering); Half (NanoVDB 13.2 raw binary16) since K7.H. */
export const NVDB_SUPPORTED_GRID_TYPES = ["Float", "Fp4", "Fp8", "Fp16", "FpN", "Half"] as const;

/**
 * The pool / WGSL module type name of a `.nvdb` grid type (P1.17): the file's metadata spells NanoVDB's
 * `GridType` names (`'Float'`, `'Fp8'`, `'FpN'`, `'Half'`), a `VDBGridPool`, `vdbModuleWgsl({ types })` and
 * `vdbQuantize` take them in lower case (`'float'`, `'fp8'`, `'fpn'`, `'half'`).
 *
 * @param gridType A grid's metadata, or its `gridType` string.
 * @returns The lower-case name, or `null` for a type the pool does not hold (`'Vec3f'`, `'Double'`, ...).
 */
export function nvdbPoolType(gridType: string | { gridType: string }): "float" | "fp4" | "fp8" | "fp16" | "fpn" | "half" | null {
  const name = typeof gridType === "string" ? gridType : gridType.gridType;
  return SUPPORTED_GRID_TYPES_SET.includes(name) ? (name.toLowerCase() as "float" | "fp4" | "fp8" | "fp16" | "fpn" | "half") : null;
}

/** What a `.nvdb` file's metadata says about one grid. */
export interface NvdbGridMetadata {
  /** The grid's name: what the builders call `gridName` (`vdbBuildFromDense({ gridName })`, `VDBBuiltGrid.gridName`). */
  name: string;
  /**
   * Grid value type, spelled as NanoVDB's `GridType` (`'Float'`, `'Fp8'`, `'FpN'`, `'Half'`, ...). Pools and WGSL
   * modules take the lower-case names (`'float'`, `'fp8'`, ...): {@link nvdbPoolType} converts.
   */
  gridType: string;
  /** Grid class name (`'FogVolume'`, `'LevelSet'`, ...). */
  gridClass: string;
  /** World-space box (its max is one voxel beyond the max voxel's centre). */
  worldBBox: { min: [number, number, number]; max: [number, number, number] };
  /** Inclusive index-space box of the active voxels. */
  indexBBox: { min: [number, number, number]; max: [number, number, number] };
  /** Voxel size per axis, in world units. */
  voxelSize: [number, number, number];
  /** Active voxel count. */
  voxelCount: number;
  /** Size of the decoded grid image in bytes. */
  gridByteSize: number;
}

// ---------------------------------------------------------------------------
// FileHeader / FileMetaData byte offsets (see module doc comment for the
// full field table; these are the raw numbers used below).
// ---------------------------------------------------------------------------

const FILE_HEADER_OFF_VERSION = 8;
const FILE_HEADER_OFF_GRID_COUNT = 12;
const FILE_HEADER_OFF_CODEC = 14;

const META_OFF_GRID_SIZE = 0;
const META_OFF_FILE_SIZE = 8;
const META_OFF_VOXEL_COUNT = 24;
const META_OFF_GRID_TYPE = 32;
const META_OFF_GRID_CLASS = 36;
const META_OFF_WORLD_BBOX_MIN = 40;
const META_OFF_WORLD_BBOX_MAX = 64;
const META_OFF_INDEX_BBOX_MIN = 88;
const META_OFF_INDEX_BBOX_MAX = 100;
const META_OFF_VOXEL_SIZE = 112;
const META_OFF_NAME_SIZE = 136;

// ---------------------------------------------------------------------------
// GridData / TreeData / RootData byte offsets, for the raw-grid-buffer path
// (magic `NanoVDB1`). Values are the PNanoVDB.h defines baked into
// vendor/stride-tables.json.
// ---------------------------------------------------------------------------

const GRID_OFF_VERSION = 16;
const GRID_OFF_GRID_INDEX = 24;
const GRID_OFF_GRID_COUNT = 28;
const GRID_OFF_GRID_SIZE = 32;
const GRID_OFF_GRID_NAME = 40;
const GRID_NAME_MAX = 256; // GridData::MaxNameSize
const GRID_OFF_WORLD_BBOX = 560;
const GRID_OFF_VOXEL_SIZE = 608;
const GRID_OFF_GRID_CLASS = 632;
const GRID_OFF_GRID_TYPE = 636;

const TREE_SIZE = 64;
const TREE_OFF_NODE_OFFSET_ROOT = 24;
const TREE_OFF_VOXEL_COUNT = 56;

const ROOT_OFF_BBOX_MIN = 0;
const ROOT_OFF_BBOX_MAX = 12;
const ROOT_BASE_SIZE = 28;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

export function requireBytes(buffer: ArrayBuffer, minLength: number, what: string): void {
  if (buffer.byteLength < minLength) {
    throw new NvdbFormatError(
      `NvdbFile: truncated buffer while reading ${what} ` +
        `(need ${minLength} bytes, buffer has ${buffer.byteLength})`,
    );
  }
}

/**
 * `gridSize` is read off a u64 (FileMetaData.gridSize / mGridSize); most of
 * the u64 range does not fit in a JS `number` without loss of precision. A
 * corrupt or malicious file can set that u64 to something outside
 * `Number.isSafeInteger` range, which would otherwise silently corrupt the
 * arithmetic used to slice/allocate the grid image (Finding 2). Guard it
 * before it's used for anything.
 */
export function assertSafeGridSize(gridSize: number, context: string): void {
  if (!Number.isSafeInteger(gridSize) || gridSize < 0) {
    throw new NvdbFormatError(
      `NvdbFile: ${context} has an unrepresentable gridSize (${gridSize}) — the on-disk u64 does not fit ` +
        `in a safe JS integer, so the file is corrupt or malicious.`,
    );
  }
}

/**
 * Cross-checks FileMetaData's declared `gridSize` (what the loader used to
 * slice/decompress the grid image) against the grid image's own internal
 * `GridData.mGridSize` (u64 at byte offset 32 of every grid image, see
 * NanoVDB.h). A file whose metadata lies (truncation, corruption, or a
 * malicious re-encode) would otherwise yield a silently short/long image and
 * silently wrong voxels downstream — Finding 1 from the T2 verification
 * pass. `gridBytes` must be at least `GRID_OFF_GRID_SIZE + 8` bytes for the
 * field to be readable; anything shorter is itself proof of a mismatch.
 */
function checkInternalGridSize(gridBytes: Uint8Array, expectedGridSize: number, i: number, name: string): void {
  if (gridBytes.byteLength < GRID_OFF_GRID_SIZE + 8) {
    throw new NvdbFormatError(
      `NvdbFile: grid #${i} ("${name}") image is only ${gridBytes.byteLength} bytes — too short to contain ` +
        `a GridData header, so its internal mGridSize can't be verified against FileMetaData.gridSize ` +
        `(${expectedGridSize}). The file is corrupt or truncated.`,
    );
  }
  const view = new DataView(gridBytes.buffer, gridBytes.byteOffset, gridBytes.byteLength);
  const internalGridSize = Number(view.getBigUint64(GRID_OFF_GRID_SIZE, true));
  if (internalGridSize !== expectedGridSize) {
    throw new NvdbFormatError(
      `NvdbFile: grid #${i} ("${name}")'s FileMetaData.gridSize (${expectedGridSize}) does not match its ` +
        `own internal GridData.mGridSize (${internalGridSize}) — the file's metadata is inconsistent with its ` +
        `grid data (truncated or corrupted); refusing to load a possibly-wrong grid image.`,
    );
  }
}

export function readMagic(buffer: ArrayBuffer, offset: number): string {
  const bytes = new Uint8Array(buffer, offset, 8);
  return String.fromCharCode(...bytes);
}

export function decodeCString(bytes: Uint8Array): string {
  let end = bytes.indexOf(0);
  if (end < 0) end = bytes.length;
  return new TextDecoder().decode(bytes.subarray(0, end));
}

/** Packed NanoVDB `Version`: major<<21 | minor<<10 | patch. */
interface ParsedVersion {
  major: number;
  minor: number;
  patch: number;
}

function parseVersion(raw: number): ParsedVersion {
  return {
    major: (raw >>> 21) & 0x7ff,
    minor: (raw >>> 10) & 0x7ff,
    patch: raw & 0x3ff,
  };
}

function formatVersion(v: ParsedVersion): string {
  return `${v.major}.${v.minor}.${v.patch}`;
}

/** ABI major version this loader targets (vendor/stride-tables.json `$meta.abi` = "32.11.0"). */
const NANOVDB_MAJOR_VERSION = 32;

/**
 * NanoVDB's own rule (`Version::isCompatible`): only the major version must match; a minor
 * version bump keeps the grid layout (NanoVDB 32.11 of OpenVDB v14 included). A different
 * major is a layout this loader can't read, so it fails before any field is trusted (K7.C).
 */
export function checkVersion(raw: number): ParsedVersion {
  const v = parseVersion(raw);
  if (v.major !== NANOVDB_MAJOR_VERSION) {
    const when = v.major > NANOVDB_MAJOR_VERSION ? "a newer" : "an older";
    throw new VDBUnsupportedError(
      `NvdbFile: incompatible NanoVDB version ${formatVersion(v)}, written by ${when} NanoVDB ` +
        `(this loader reads NanoVDB ${NANOVDB_MAJOR_VERSION}.x, the grid ABI of OpenVDB 10 to 14). ` +
        `Re-export the file with a NanoVDB whose major version is ${NANOVDB_MAJOR_VERSION}.`,
    );
  }
  return v;
}

// GridType enum names (NanoVDB.h `enum class GridType`), indexed by id.
// 21/22 are retired (IndexMask/OnIndexMask) and kept only as placeholders.
const GRID_TYPE_NAMES: readonly string[] = [
  "Unknown",
  "Float",
  "Double",
  "Int16",
  "Int32",
  "Int64",
  "Vec3f",
  "Vec3d",
  "Mask",
  "Half",
  "UInt32",
  "Boolean",
  "RGBA8",
  "Fp4",
  "Fp8",
  "Fp16",
  "FpN",
  "Vec4f",
  "Vec4d",
  "Index",
  "OnIndex",
  "Retired21",
  "Retired22",
  "PointIndex",
  "Vec3u8",
  "Vec3u16",
  "UInt8",
  "End",
];

// GridClass enum names (NanoVDB.h `enum class GridClass`), indexed by id.
const GRID_CLASS_NAMES: readonly string[] = [
  "Unknown",
  "LevelSet",
  "FogVolume",
  "Staggered",
  "PointIndex",
  "PointData",
  "Topology",
  "VoxelVolume",
  "IndexGrid",
  "TensorGrid",
  "VoxelBVH",
  "End",
];

export function gridTypeName(id: number): string {
  return GRID_TYPE_NAMES[id] ?? `Unknown(${id})`;
}

export function gridClassName(id: number): string {
  return GRID_CLASS_NAMES[id] ?? `Unknown(${id})`;
}

const SUPPORTED_GRID_TYPES_SET: readonly string[] = NVDB_SUPPORTED_GRID_TYPES;

export function validateGridType(gridType: string, gridName: string): void {
  if (!SUPPORTED_GRID_TYPES_SET.includes(gridType)) {
    throw new VDBUnsupportedError(
      `NvdbFile: grid "${gridName}" is a ${gridType} grid, which this loader does not ` +
        `support — v1 only handles FogVolume grids of type ${NVDB_SUPPORTED_GRID_TYPES.join("/")}. ` +
        `Re-export as float/fp4/fp8/fp16/fpn/half, e.g. \`nanovdb_convert --fp8 in.vdb out.nvdb\`.`,
    );
  }
}

/** Zero-copy u32 view when the input is already 4-byte aligned; a copy otherwise. */
function u32View(bytes: Uint8Array): Uint32Array {
  if (bytes.byteOffset % 4 === 0 && bytes.byteLength % 4 === 0) {
    return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  const copy = bytes.slice(); // fresh ArrayBuffer, byteOffset 0
  return new Uint32Array(copy.buffer, copy.byteOffset, copy.byteLength / 4);
}

export interface ParsedFileMetaData {
  gridSize: number;
  /** On-disk bytes of the grid's data including codec framing (FileMetaData.fileSize). */
  fileSize: number;
  voxelCount: number;
  gridTypeId: number;
  gridClassId: number;
  worldBBox: NvdbGridMetadata["worldBBox"];
  indexBBox: NvdbGridMetadata["indexBBox"];
  voxelSize: [number, number, number];
  nameSize: number;
}

export function readFileMetaData(view: DataView, offset: number): ParsedFileMetaData {
  const gridSize = Number(view.getBigUint64(offset + META_OFF_GRID_SIZE, true));
  const fileSize = Number(view.getBigUint64(offset + META_OFF_FILE_SIZE, true));
  const voxelCount = Number(view.getBigUint64(offset + META_OFF_VOXEL_COUNT, true));
  const gridTypeId = view.getUint32(offset + META_OFF_GRID_TYPE, true);
  const gridClassId = view.getUint32(offset + META_OFF_GRID_CLASS, true);
  const worldBBox = {
    min: [
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MIN, true),
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MIN + 8, true),
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MIN + 16, true),
    ] as [number, number, number],
    max: [
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MAX, true),
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MAX + 8, true),
      view.getFloat64(offset + META_OFF_WORLD_BBOX_MAX + 16, true),
    ] as [number, number, number],
  };
  const indexBBox = {
    min: [
      view.getInt32(offset + META_OFF_INDEX_BBOX_MIN, true),
      view.getInt32(offset + META_OFF_INDEX_BBOX_MIN + 4, true),
      view.getInt32(offset + META_OFF_INDEX_BBOX_MIN + 8, true),
    ] as [number, number, number],
    max: [
      view.getInt32(offset + META_OFF_INDEX_BBOX_MAX, true),
      view.getInt32(offset + META_OFF_INDEX_BBOX_MAX + 4, true),
      view.getInt32(offset + META_OFF_INDEX_BBOX_MAX + 8, true),
    ] as [number, number, number],
  };
  const voxelSize: [number, number, number] = [
    view.getFloat64(offset + META_OFF_VOXEL_SIZE, true),
    view.getFloat64(offset + META_OFF_VOXEL_SIZE + 8, true),
    view.getFloat64(offset + META_OFF_VOXEL_SIZE + 16, true),
  ];
  const nameSize = view.getUint32(offset + META_OFF_NAME_SIZE, true);
  return { gridSize, fileSize, voxelCount, gridTypeId, gridClassId, worldBBox, indexBBox, voxelSize, nameSize };
}

export interface GridRecord {
  metadata: NvdbGridMetadata;
  image: Uint32Array;
}

// ---------------------------------------------------------------------------
// Segment format: FileHeader + [FileMetaData, gridName] x N + [grid data] x N,
// one or more segments per file (io::Segment, IO.h)
// ---------------------------------------------------------------------------

/** Native file magics a segment's FileHeader may carry. */
export function isFileHeaderMagic(magic: string): boolean {
  return magic === "NanoVDB2" || magic === "NanoVDB0";
}

/** Checks a FileHeader's version and codec; returns its grid count and codec. */
export function readFileHeader(view: DataView, offset: number): { gridCount: number; codec: NvdbCodec } {
  checkVersion(view.getUint32(offset + FILE_HEADER_OFF_VERSION, true));
  const gridCount = view.getUint16(offset + FILE_HEADER_OFF_GRID_COUNT, true);
  const codec = view.getUint16(offset + FILE_HEADER_OFF_CODEC, true);
  if (codec !== NvdbCodec.NONE && codec !== NvdbCodec.ZIP && codec !== NvdbCodec.BLOSC) {
    throw new NvdbFormatError(
      `NvdbFile: unknown codec value ${codec} in FileHeader (NanoVDB writes 0 NONE, 1 ZIP or 2 BLOSC; ` +
        "`nanovdb_convert -z/--zip` or `-b/--blosc`).",
    );
  }
  return { gridCount, codec: codec as NvdbCodec };
}

/**
 * The most a Blosc1 frame from a NanoVDB or Warp writer can expand: LZ4 and BloscLZ add at most
 * 255 output bytes per input byte (a run-length byte), so a grid larger than this many times the
 * bytes left in the file can't be in it. Checked before the grid is allocated.
 */
export const BLOSC_MAX_EXPANSION = 256;

/**
 * Largest stored size of a BLOSC chunk that decodes to at most `remaining` bytes: c-blosc stores a
 * frame raw (memcpy'd, `nbytes` + 16 header bytes) when compressing would not fit in that, and
 * every writer (`nanovdb_blosc_compress_ctx`, python-blosc) sizes the output so.
 */
export function bloscChunkBound(remaining: number): number {
  return remaining + BLOSC_HEADER_SIZE;
}

/** Checks a BLOSC chunk's u64 size prefix against what the grid still needs. */
export function checkBloscChunkSize(size: number, remaining: number, i: number, name: string): void {
  if (!Number.isSafeInteger(size) || size < BLOSC_HEADER_SIZE || size > bloscChunkBound(remaining)) {
    throw new NvdbFormatError(
      `NvdbFile: BLOSC grid #${i} ("${name}") has a ${size}-byte chunk, but a chunk holds a ${BLOSC_HEADER_SIZE}-byte ` +
        `Blosc header and at most ${bloscChunkBound(remaining)} bytes for the ${remaining} bytes the grid still needs.`,
    );
  }
}

/** Strips the class prefix from an inner tools error's message, to rethrow it in `.nvdb` terms. */
function innerMessage(err: Error): string {
  return err.message.replace(/^@pmndrs\/vdb\/tools \[[A-Z_]+\]: (malformed \.vdb: |not supported: )?/, "");
}

/**
 * Decodes one BLOSC chunk (a whole Blosc1 frame) into the start of `dest` (the grid bytes still
 * missing) and returns how many bytes it wrote. As NanoVDB (`count < 1` is a read error), an empty
 * chunk is rejected; a frame claiming more than `dest` holds fails before decoding.
 */
export function decodeBloscChunk(frame: Uint8Array, dest: Uint8Array, i: number, name: string): number {
  const n = withBloscErrors(() => decompressBloscInto(frame, dest, frame.length), i, name);
  if (n < 1) {
    throw new NvdbFormatError(`NvdbFile: BLOSC grid #${i} ("${name}") has a chunk that decodes to 0 bytes.`);
  }
  return n;
}

/**
 * Runs a Blosc decode of grid `i` and rethrows its errors in `.nvdb` terms: `VDBUnsupportedError` for an
 * unsupported frame, `NvdbFormatError` for a malformed one (K4.22a-c4 shares it with the per-block decoder).
 */
export function withBloscErrors<T>(decode: () => T, i: number, name: string): T {
  try {
    return decode();
  } catch (err) {
    if (err instanceof VDBUnsupportedError) {
      throw new VDBUnsupportedError(`NvdbFile: BLOSC grid #${i} ("${name}"): ${innerMessage(err)}`);
    }
    if (err instanceof VDBToolsError || err instanceof RangeError) {
      throw new NvdbFormatError(`NvdbFile: BLOSC grid #${i} ("${name}"): ${innerMessage(err)}`);
    }
    throw err;
  }
}

/**
 * The 1032:1 bound of {@link inflateZipGrid}: deflate cannot expand more, so a larger `gridSize` for a
 * `compressedSize`-byte payload is a lie, rejected before the grid is allocated.
 */
export function checkZipExpansion(compressedSize: number, gridSize: number, i: number, name: string): void {
  if (gridSize > compressedSize * 1032 + 64) {
    throw new NvdbFormatError(
      `NvdbFile: ZIP grid #${i} ("${name}") declares ${gridSize} bytes but its ${compressedSize}-byte payload ` +
        `cannot inflate to more than ${compressedSize * 1032 + 64} (deflate expands at most 1032:1) — the file's metadata is untrustworthy.`,
    );
  }
}

/**
 * Reads a BLOSC grid's chunks from `src` at `offset` until they hold `gridSize` bytes; returns the
 * image and the offset after its last chunk.
 */
function readBloscGrid(
  src: Uint8Array,
  offset: number,
  gridSize: number,
  i: number,
  name: string,
): { bytes: Uint8Array; end: number } {
  const available = src.length - offset;
  if (gridSize > available * BLOSC_MAX_EXPANSION + 1024) {
    throw new NvdbFormatError(
      `NvdbFile: BLOSC grid #${i} ("${name}") declares ${gridSize} bytes, but the ${available} bytes left in the file ` +
        `can't decode to more than ${available * BLOSC_MAX_EXPANSION + 1024} (Blosc expands at most ${BLOSC_MAX_EXPANSION}:1).`,
    );
  }
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const out = new Uint8Array(gridSize);
  let filled = 0;
  while (filled < gridSize) {
    if (offset + 8 > src.length) {
      throw new NvdbFormatError(`NvdbFile: truncated buffer while reading a BLOSC chunk size for grid #${i} ("${name}")`);
    }
    const size = Number(view.getBigUint64(offset, true));
    offset += 8;
    checkBloscChunkSize(size, gridSize - filled, i, name);
    if (offset + size > src.length) {
      throw new NvdbFormatError(
        `NvdbFile: truncated buffer while reading a ${size}-byte BLOSC chunk of grid #${i} ("${name}") ` +
          `(${src.length - offset} bytes left)`,
      );
    }
    filled += decodeBloscChunk(src.subarray(offset, offset + size), out.subarray(filled), i, name);
    offset += size;
  }
  return { bytes: out, end: offset };
}

/**
 * Inflates one ZIP grid payload into exactly `gridSize` bytes, bounded
 * (Finding 2): a zip-bomb would otherwise inflate fully in memory before any
 * size check runs. fflate's `out` option makes inflate() write into a fixed
 * buffer and *truncate* rather than grow past it, so the output is
 * allocated at gridSize + 1 bytes: a well-formed payload lands at exactly
 * `gridSize` bytes, an oversized one is clamped to gridSize + 1 and rejected.
 */
export function inflateZipGrid(compressed: Uint8Array, gridSize: number, i: number, name: string): Uint8Array {
  // Cap the declared size before allocating: deflate cannot expand more than 1032:1, so a gridSize beyond
  // that bound for this payload is a lie (a tiny file declaring a huge grid would otherwise allocate it).
  checkZipExpansion(compressed.byteLength, gridSize, i, name);
  const outBound = new Uint8Array(gridSize + 1);
  let decompressed: Uint8Array;
  try {
    decompressed = unzlibSync(compressed, { out: outBound });
  } catch (err) {
    throw new NvdbFormatError(`NvdbFile: failed to inflate ZIP-compressed grid #${i} ("${name}"): ${(err as Error).message}`);
  }
  if (decompressed.byteLength === outBound.length) {
    throw new NvdbFormatError(
      `NvdbFile: ZIP-decompressed grid #${i} ("${name}") exceeds its declared gridSize of ` +
        `${gridSize} bytes (decompression is bounded to gridSize + 1 bytes to avoid unbounded memory ` +
        `use on a corrupt or malicious file) — the file's metadata is untrustworthy.`,
    );
  }
  if (decompressed.byteLength !== gridSize) {
    throw new NvdbFormatError(
      `NvdbFile: ZIP-decompressed grid #${i} ("${name}") is ${decompressed.byteLength} ` +
        `bytes, expected ${gridSize}`,
    );
  }
  return decompressed;
}

/**
 * NVIDIA Warp's `Volume.save_to_nvdb` leaves FileMetaData's `indexBBox` and `voxelCount` zero
 * (and its `fileSize` excludes the codec's 8-byte size prefix). When both are zero, the image's
 * own RootData bbox and TreeData voxel count stand in for them (K7.C; DIVERGES V69).
 */
function metadataFromImage(meta: ParsedFileMetaData, gridBytes: Uint8Array): Pick<ParsedFileMetaData, "indexBBox" | "voxelCount"> {
  const zeroBox = [...meta.indexBBox.min, ...meta.indexBBox.max].every((c) => c === 0);
  if (!zeroBox || meta.voxelCount !== 0) return meta;
  const view = new DataView(gridBytes.buffer, gridBytes.byteOffset, gridBytes.byteLength);
  const treeOffset = GRID_DATA_SIZE;
  if (treeOffset + TREE_SIZE > gridBytes.byteLength) return meta;
  const rootOffset = treeOffset + Number(view.getBigUint64(treeOffset + TREE_OFF_NODE_OFFSET_ROOT, true));
  if (!Number.isSafeInteger(rootOffset) || rootOffset + ROOT_BASE_SIZE > gridBytes.byteLength) return meta;
  const vec = (at: number): [number, number, number] => [
    view.getInt32(at, true),
    view.getInt32(at + 4, true),
    view.getInt32(at + 8, true),
  ];
  return {
    indexBBox: { min: vec(rootOffset + ROOT_OFF_BBOX_MIN), max: vec(rootOffset + ROOT_OFF_BBOX_MAX) },
    voxelCount: Number(view.getBigUint64(treeOffset + TREE_OFF_VOXEL_COUNT, true)),
  };
}

/** Runs the shared checks on a decoded grid image and builds its record. */
export function finishGridRecord(meta: ParsedFileMetaData, name: string, i: number, gridBytes: Uint8Array): GridRecord {
  checkInternalGridSize(gridBytes, meta.gridSize, i, name);
  const gridType = gridTypeName(meta.gridTypeId);
  const gridClass = gridClassName(meta.gridClassId);
  validateGridType(gridType, name);
  const { indexBBox, voxelCount } = metadataFromImage(meta, gridBytes);
  return {
    metadata: {
      name,
      gridType,
      gridClass,
      worldBBox: meta.worldBBox,
      indexBBox,
      voxelSize: meta.voxelSize,
      voxelCount,
      gridByteSize: meta.gridSize,
    },
    image: u32View(gridBytes),
  };
}

/**
 * A segment is a FileHeader, then every grid's FileMetaData + name, then every
 * grid's data in the same order (`Segment::write` writes the header and all
 * metadata, then `Internal::write` writes each grid). A file is one or more
 * segments back to back (`writeGrids` writes one per GridHandle); grids are
 * numbered across segments. With one grid per segment the layout is
 * FileHeader, FileMetaData, name, grid data.
 */
function parseSegments(buffer: ArrayBuffer): GridRecord[] {
  const view = new DataView(buffer);
  const records: GridRecord[] = [];
  let offset = 0;

  do {
    requireBytes(buffer, offset + FILE_HEADER_SIZE, "FileHeader");
    if (offset > 0 && !isFileHeaderMagic(readMagic(buffer, offset))) {
      throw new NvdbFormatError(
        `NvdbFile: the ${buffer.byteLength - offset} bytes after byte ${offset} are not another segment ` +
          `(magic "${readMagic(buffer, offset)}"); the file is corrupt.`,
      );
    }
    const { gridCount, codec } = readFileHeader(view, offset);
    offset += FILE_HEADER_SIZE;

    const first = records.length;
    const metas: { meta: ParsedFileMetaData; name: string }[] = [];
    for (let k = 0; k < gridCount; k++) {
      const i = first + k;
      requireBytes(buffer, offset + FILE_METADATA_SIZE, `FileMetaData for grid #${i}`);
      const meta = readFileMetaData(view, offset);
      offset += FILE_METADATA_SIZE;
      requireBytes(buffer, offset + meta.nameSize, `grid name for grid #${i}`);
      const name = decodeCString(new Uint8Array(buffer, offset, meta.nameSize));
      offset += meta.nameSize;
      assertSafeGridSize(meta.gridSize, `grid #${i} ("${name}")'s FileMetaData.gridSize`);
      metas.push({ meta, name });
    }

    for (let k = 0; k < gridCount; k++) {
      const i = first + k;
      const { meta, name } = metas[k]!;
      let gridBytes: Uint8Array;
      if (codec === NvdbCodec.NONE) {
        requireBytes(buffer, offset + meta.gridSize, `grid data for grid #${i} ("${name}")`);
        gridBytes = new Uint8Array(buffer, offset, meta.gridSize);
        offset += meta.gridSize;
      } else if (codec === NvdbCodec.BLOSC) {
        const { bytes, end } = readBloscGrid(new Uint8Array(buffer), offset, meta.gridSize, i, name);
        gridBytes = bytes;
        offset = end;
      } else {
        // Codec.ZIP: 8-byte LE compressed-size prefix, then that many bytes of
        // zlib (RFC 1950) compressed data (io::Internal::write/read, IO.h).
        requireBytes(buffer, offset + 8, `ZIP size prefix for grid #${i} ("${name}")`);
        const compressedSize = Number(view.getBigUint64(offset, true));
        offset += 8;
        requireBytes(buffer, offset + compressedSize, `ZIP payload for grid #${i} ("${name}")`);
        gridBytes = inflateZipGrid(new Uint8Array(buffer, offset, compressedSize), meta.gridSize, i, name);
        offset += compressedSize;
      }
      records.push(finishGridRecord(meta, name, i, gridBytes));
    }
  } while (offset < buffer.byteLength);

  return records;
}

// ---------------------------------------------------------------------------
// Raw grid buffer format: GridData [+ TreeData + ...] x N, no FileHeader
// ---------------------------------------------------------------------------

function parseRawGridBuffer(buffer: ArrayBuffer): GridRecord[] {
  const view = new DataView(buffer);
  const records: GridRecord[] = [];

  let offset = 0;
  let index = 0;
  let expectedCount: number | undefined;

  while (offset < buffer.byteLength) {
    requireBytes(buffer, offset + GRID_DATA_SIZE, `GridData for grid #${index}`);
    const magic = readMagic(buffer, offset);
    if (magic !== "NanoVDB1" && magic !== "NanoVDB0") {
      throw new NvdbFormatError(`NvdbFile: expected a grid magic at byte ${offset}, found "${magic}"`);
    }
    checkVersion(view.getUint32(offset + GRID_OFF_VERSION, true));

    const gridCount = view.getUint32(offset + GRID_OFF_GRID_COUNT, true);
    expectedCount ??= gridCount;
    void view.getUint32(offset + GRID_OFF_GRID_INDEX, true); // mGridIndex, unused

    // K7.C: the grid-size walk is NanoVDB's own (`GridHandle::read`), which sums and skips by
    // mGridSize unchecked (the overflow class OpenVDB 13.2 fixed for segments). Each size must
    // be a safe integer that holds at least GridData + TreeData and fits in the buffer, so the
    // walk always moves forward and ends within the buffer.
    const gridSize = Number(view.getBigUint64(offset + GRID_OFF_GRID_SIZE, true));
    assertSafeGridSize(gridSize, `raw grid #${index}'s GridData.mGridSize`);
    if (gridSize < GRID_DATA_SIZE + TREE_SIZE) {
      throw new NvdbFormatError(
        `NvdbFile: raw grid #${index} declares mGridSize ${gridSize}, smaller than its ${GRID_DATA_SIZE + TREE_SIZE}-byte ` +
          `GridData + TreeData headers; the buffer is corrupt.`,
      );
    }
    requireBytes(buffer, offset + gridSize, `grid image for grid #${index}`);

    const name = decodeCString(new Uint8Array(buffer, offset + GRID_OFF_GRID_NAME, GRID_NAME_MAX));

    const gridTypeId = view.getUint32(offset + GRID_OFF_GRID_TYPE, true);
    const gridClassId = view.getUint32(offset + GRID_OFF_GRID_CLASS, true);
    const worldBBox = {
      min: [
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX, true),
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX + 8, true),
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX + 16, true),
      ] as [number, number, number],
      max: [
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX + 24, true),
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX + 32, true),
        view.getFloat64(offset + GRID_OFF_WORLD_BBOX + 40, true),
      ] as [number, number, number],
    };
    const voxelSize: [number, number, number] = [
      view.getFloat64(offset + GRID_OFF_VOXEL_SIZE, true),
      view.getFloat64(offset + GRID_OFF_VOXEL_SIZE + 8, true),
      view.getFloat64(offset + GRID_OFF_VOXEL_SIZE + 16, true),
    ];

    const treeOffset = offset + GRID_DATA_SIZE;
    requireBytes(buffer, treeOffset + TREE_SIZE, `TreeData for grid #${index}`);
    const voxelCount = Number(view.getBigUint64(treeOffset + TREE_OFF_VOXEL_COUNT, true));
    const nodeOffsetRoot = Number(view.getBigUint64(treeOffset + TREE_OFF_NODE_OFFSET_ROOT, true));
    const rootOffset = treeOffset + nodeOffsetRoot;
    requireBytes(buffer, rootOffset + ROOT_BASE_SIZE, `RootData bbox for grid #${index}`);
    const indexBBox = {
      min: [
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MIN, true),
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MIN + 4, true),
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MIN + 8, true),
      ] as [number, number, number],
      max: [
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MAX, true),
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MAX + 4, true),
        view.getInt32(rootOffset + ROOT_OFF_BBOX_MAX + 8, true),
      ] as [number, number, number],
    };

    const gridType = gridTypeName(gridTypeId);
    const gridClass = gridClassName(gridClassId);
    validateGridType(gridType, name);

    const gridBytes = new Uint8Array(buffer, offset, gridSize);
    records.push({
      metadata: {
        name,
        gridType,
        gridClass,
        worldBBox,
        indexBBox,
        voxelSize,
        voxelCount,
        gridByteSize: gridSize,
      },
      image: u32View(gridBytes),
    });

    offset += gridSize;
    index += 1;
    if (expectedCount !== undefined && index >= expectedCount) break;
  }

  return records;
}

// ---------------------------------------------------------------------------
// Top-level format sniff + public API
// ---------------------------------------------------------------------------

function sniffFormat(buffer: ArrayBuffer): "segment" | "raw" {
  requireBytes(buffer, 8, "the NanoVDB magic");
  const magic = readMagic(buffer, 0);
  // "NanoVDB0" is genuinely ambiguous pre-v32.6 (used for both FileHeader and
  // raw GridData); we treat it as a (legacy) FileHeader, matching the plain
  // reading "legacy files use NanoVDB0" — none of our fixtures exercise this.
  if (magic === "NanoVDB2" || magic === "NanoVDB0") return "segment";
  if (magic === "NanoVDB1") return "raw";
  throw new NvdbFormatError(
    `NvdbFile: unrecognized magic "${magic}" at byte 0 (expected one of ` +
      `${MAGIC_ASCII.join(", ")}) — this does not look like a NanoVDB file.`,
  );
}

/**
 * Parses a `.nvdb` file (or raw grid buffer) and exposes GPU-ready grid
 * images as flat u32 views — "a valid NanoVDB grid image in a flat u32
 * buffer" is the single contract between the CPU and GPU halves (SPEC §1).
 */
export class NvdbFile {
  private readonly records: readonly GridRecord[];
  private readonly sourceBuffer: ArrayBuffer;

  /**
   * @param sourceBuffer The parsed file's bytes.
   * @param records The parsed grid records.
   */
  private constructor(sourceBuffer: ArrayBuffer, records: readonly GridRecord[]) {
    this.sourceBuffer = sourceBuffer;
    this.records = records;
  }

  /**
   * Fetches and parses a `.nvdb` file.
   *
   * @param url The file's URL; a non-OK response throws.
   */
  static async fromURL(url: string | URL): Promise<NvdbFile> {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(
        `NvdbFile.fromURL: failed to fetch ${String(url)} (${response.status} ${response.statusText})`,
      );
    }
    const buffer = await response.arrayBuffer();
    return NvdbFile.fromArrayBuffer(buffer);
  }

  /**
   * Parses a `.nvdb` file (or raw grid buffer) already in memory.
   *
   * @param buffer The file's bytes; throws `NvdbFormatError` when malformed.
   */
  static fromArrayBuffer(buffer: ArrayBuffer): NvdbFile {
    const format = sniffFormat(buffer);
    const records = format === "segment" ? parseSegments(buffer) : parseRawGridBuffer(buffer);
    return new NvdbFile(buffer, records);
  }

  /** The metadata of every grid in the file, in file order. */
  get grids(): readonly NvdbGridMetadata[] {
    return this.records.map((r) => r.metadata);
  }

  /** Zero-copy u32 view of grid `i`'s image where the codec/alignment allows it. */
  gridImage(i: number): Uint32Array {
    return this.getRecord(i, "gridImage").image;
  }

  /**
   * True when `gridImage(i)` is a zero-copy view into the buffer originally
   * passed to `fromArrayBuffer`/`fromURL`. False when a copy was required —
   * either ZIP decompression, or a codec-NONE grid segment that landed on a
   * non-4-byte-aligned offset (grid data follows a variable-length name, so
   * alignment isn't guaranteed).
   */
  isGridImageZeroCopy(i: number): boolean {
    return this.getRecord(i, "isGridImageZeroCopy").image.buffer === this.sourceBuffer;
  }

  private getRecord(i: number, caller: string): GridRecord {
    const record = this.records[i];
    if (!record) {
      throw new VDBToolsError("VDB_BAD_OPTION", `NvdbFile.${caller}: index ${i} out of range (file has ${this.records.length} grid(s))`);
    }
    return record;
  }
}
