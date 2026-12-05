/**
 * `NvdbStreamReader` (K4.16): read a `.nvdb` file from pushed bytes and emit
 * each grid as soon as its data is complete, so a coarse preview written first
 * (docs/dev/design/K4-5-coarse-first.md, option a) can be drawn while the full
 * grid is still downloading.
 *
 *     const reader = new NvdbStreamReader();
 *     for await (const chunk of response.body) for (const g of reader.push(chunk)) show(g);
 *     reader.end(); // throws if the stream stopped mid-grid
 *
 * The framing is NanoVDB's `io::Segment` (IO.h; see `nvdb-file.ts`): a 16-byte
 * FileHeader, then a 176-byte FileMetaData + name per grid, then each grid's
 * data (the image for codec NONE; a u64 size + zlib stream for codec ZIP; one
 * or more u64 size + Blosc1 frame chunks for codec BLOSC, K7.C). A file is one
 * or more segments. Every size the reader allocates is declared up front, so it
 * checks each one before allocating:
 *
 * - `gridSize` must be a safe integer, at least a GridData header, and at most
 *   `maxGridBytes` (default 1 GiB);
 * - a ZIP payload must be at most zlib's `compressBound(gridSize)` (+64), and
 *   inflates into gridSize + 1 bytes at most (`inflateZipGrid`);
 * - a BLOSC chunk must be at most the grid bytes still missing + its 16-byte
 *   header (`bloscChunkBound`), and decodes straight into the grid's buffer,
 *   never past it;
 * - a grid name is at most `maxNameBytes` (default 64 KiB).
 *
 * Memory: the reader holds the current segment's metadata and the grid it is
 * filling, never the whole file. Emitted images are handed off (a fresh buffer
 * per grid, 4-byte aligned, so `image` is a zero-copy `Uint32Array`).
 *
 * Errors are `NvdbFormatError` (a `VDBToolsError`) for malformed or
 * truncated data and `VDBUnsupportedError` for valid data out of scope (a raw
 * `NanoVDB1` grid buffer, another NanoVDB major version, unsupported grid
 * types or Blosc codecs). After an error the reader is failed: every later
 * `push` rethrows it.
 */

import { NvdbFormatError, VDBToolsError, VDBUnsupportedError } from "./errors.js";
import {
  NvdbCodec,
  FILE_HEADER_SIZE,
  FILE_METADATA_SIZE,
  GRID_DATA_SIZE,
  assertSafeGridSize,
  checkBloscChunkSize,
  checkZipExpansion,
  decodeBloscChunk,
  decodeCString,
  finishGridRecord,
  gridClassName,
  gridTypeName,
  inflateZipGrid,
  isFileHeaderMagic,
  readFileHeader,
  readFileMetaData,
  validateGridType,
  withBloscErrors,
  type NvdbGridMetadata,
  type ParsedFileMetaData,
} from "./nvdb-file.js";
import { NvdbPartialFiller, nvdbPartialHeaderBytes, nvdbPartialSupported } from "./nvdb-partial.js";
import { ZlibInflateStream } from "./vdb/inflate.js";
import { BloscFrameStream } from "./vdb/blosc.js";

export { NvdbFormatError };

/** Options of {@link NvdbStreamReader} and {@link readNvdbStream}. */
export interface NvdbStreamReaderOptions {
  /** Largest `gridSize` (decoded image bytes) the reader allocates. Default 1 GiB. */
  maxGridBytes?: number;
  /** Largest grid name (FileMetaData.nameSize). Default 64 KiB. */
  maxNameBytes?: number;
  /**
   * The whole stream's size in bytes when the caller knows it (a Response's
   * Content-Length: see {@link nvdbResponseLength}). Takes precedence over the
   * size derived from the grids' FileMetaData.
   */
  bytesTotal?: number;
  /** Called after every `push` with the progress so far (not inside the push's error handling). */
  onProgress?: (progress: NvdbProgress) => void;
}

/** Download progress of an {@link NvdbStreamReader}. */
export interface NvdbProgress {
  /** File bytes pushed so far (what the reader consumed; decoded bytes if the transport decompresses). */
  bytesReceived: number;
  /**
   * The expected total, or null while unknown: the `bytesTotal` option when
   * given, else the end of the latest segment whose FileMetaData have all
   * arrived (header + every grid's metadata, name and `fileSize`). That is
   * exact for a one-segment file and a lower bound while a later segment is
   * still ahead. Null until the first segment's metadata is in.
   */
  bytesTotal: number | null;
  /** Grids emitted so far. */
  gridsEmitted: number;
}

/**
 * The byte length of a `fetch` Response's body when the header says so: its
 * Content-Length, unless a Content-Encoding makes the (decoded) bytes the
 * reader sees differ from it. Null when unknown.
 */
export function nvdbResponseLength(response: { headers: { get(name: string): string | null } }): number | null {
  const encoding = response.headers.get("content-encoding");
  if (encoding !== null && encoding.trim() !== "" && encoding.trim().toLowerCase() !== "identity") return null;
  const raw = response.headers.get("content-length");
  if (raw === null || !/^\d+$/.test(raw.trim())) return null;
  const n = Number(raw);
  return Number.isSafeInteger(n) ? n : null;
}

/** One grid, emitted by {@link NvdbStreamReader.push} as soon as its data is complete. */
export interface NvdbStreamGrid {
  /** Grid number in the file (counted across segments). */
  index: number;
  /** The grid's metadata from the file's FileMetaData. */
  metadata: NvdbGridMetadata;
  /** The decoded grid image (zero-copy view of a buffer of its own). */
  image: Uint32Array;
  /** File bytes pushed when this grid completed (the end of its data). */
  bytesReceived: number;
  /** The expected file size when this grid completed, or null if unknown (see {@link NvdbProgress.bytesTotal}). */
  bytesTotal: number | null;
  /** The preview level from a `<name>.lod<N>` name, or null for a full grid. */
  lod: number | null;
  /** The name without its `.lod<N>` suffix (the full grid's name). */
  baseName: string;
}

/**
 * A grid whose internal nodes are in but whose leaves are not all in yet
 * (K4.22a-c1, internal): see {@link NvdbStreamReaderInternalOptions.partialGrids}.
 */
export interface NvdbPartialGrid {
  partial: true;
  /** Grid number in the file (counted across segments). */
  index: number;
  /** The grid's metadata from its FileMetaData (GridData's own fields not yet checked). */
  metadata: NvdbGridMetadata;
  /**
   * The grid's full-size image, samplable now: leaves below `arrived` are the
   * real ones, every later leaf is a stand-in with its lower node's average in
   * every voxel, its lower node's stats and no active voxel. A LIVE view of
   * the reader's buffer: the next `push` writes into it; copy what you keep.
   */
  image: Uint32Array;
  /** Byte address of the first leaf that has not fully arrived (bytes from here are stand-ins). */
  arrived: number;
  /** Leaves fully in, of `leafCount`. */
  leavesArrived: number;
  leafCount: number;
  /** File bytes pushed when the event was made. */
  bytesReceived: number;
  bytesTotal: number | null;
  lod: number | null;
  baseName: string;
}

/** Internal options of {@link NvdbStreamReader} (K4.22a-c1; not on the public type). */
export interface NvdbStreamReaderInternalOptions extends NvdbStreamReaderOptions {
  /**
   * Emit {@link NvdbPartialGrid} events through `onPartialGrid`: at the end of a
   * `push` that left a FLOAT grid with its internal nodes in, some leaves missing
   * and more of it decoded than at the last event, one event for that grid (the
   * push's complete grids still come back from `push`). Every codec: NONE as
   * bytes arrive, ZIP as the incremental inflate's output advances (K4.22a-c4:
   * with this option ZIP grids decode through `ZlibInflateStream`, which also
   * checks the Adler-32), BLOSC as each Blosc block of a chunk completes. Other
   * grid types emit no partial events.
   */
  partialGrids?: boolean;
  /** Receives partial grids; called before `push` returns. */
  onPartialGrid?: (grid: NvdbPartialGrid) => void;
}

const DEFAULT_MAX_GRID_BYTES = 1 << 30;
const DEFAULT_MAX_NAME_BYTES = 1 << 16;
const ZIP_PREFIX = 8;

/** zlib's `compressBound` (the largest `compress()` output for `n` input bytes), plus slack. */
function zipBound(n: number): number {
  return n + Math.floor(n / 4096) + Math.floor(n / 16384) + Math.floor(n / 33554432) + 13 + 64;
}

const LOD_SUFFIX = /^(.*)\.lod(\d+)$/;

/**
 * The preview name for `name` at `resolution`: `<name>.lod<resolution>` (K4.5).
 *
 * @param name The full grid's name.
 * @param resolution Preview resolution, a positive integer.
 */
export function nvdbLodName(name: string, resolution: number): string {
  if (!Number.isInteger(resolution) || resolution < 1) {
    throw new VDBToolsError("VDB_BAD_OPTION", `nvdbLodName: resolution must be a positive integer, got ${resolution}`);
  }
  return `${name}.lod${resolution}`;
}

/** Splits a `<name>.lod<N>` preview name; a full grid's name gives `lod: null`. */
export function parseNvdbLodName(name: string): { baseName: string; lod: number | null } {
  const m = LOD_SUFFIX.exec(name);
  return m ? { baseName: m[1]!, lod: Number(m[2]) } : { baseName: name, lod: null };
}

type Phase = "header" | "meta" | "name" | "zipPrefix" | "grid" | "bloscPrefix" | "bloscChunk";

interface PendingGrid {
  meta: ParsedFileMetaData;
  name: string;
}

/**
 * Push-based `.nvdb` reader: `push(chunk)` returns the grids that chunk
 * completed. Call `end()` when the stream ends to detect truncation.
 */
export class NvdbStreamReader {
  readonly #maxGridBytes: number;
  readonly #maxNameBytes: number;
  readonly #onProgress: ((progress: NvdbProgress) => void) | undefined;
  readonly #declaredTotal: number | null;
  #segmentStart = 0;
  #knownEnd: number | null = null;

  /** Small fixed-size fields (FileHeader, FileMetaData, ZIP prefix) and names. */
  #scratch = new Uint8Array(FILE_METADATA_SIZE);
  /** The buffer being filled (scratch or a grid payload) and how far. */
  #target: Uint8Array;
  #filled = 0;

  #phase: Phase = "header";
  #codec: NvdbCodec = NvdbCodec.NONE;
  #segmentGrids = 0;
  #pending: PendingGrid[] = [];
  #nextMeta: ParsedFileMetaData | null = null;
  #gridInSegment = 0;
  #received = 0;
  /** BLOSC (and ZIP with partial events): the grid image being decoded into, and how much of it is decoded. */
  #gridBuffer: Uint8Array | null = null;
  #gridFilled = 0;
  /** ZIP with partial events: the incremental inflate of the current grid's payload (K4.22a-c4). */
  #inflater: ZlibInflateStream | null = null;
  /** BLOSC with partial events: the current chunk's block-by-block decoder and where its output starts. */
  #bloscFrame: BloscFrameStream | null = null;
  #chunkStart = 0;
  /** Decoded bytes of the current grid at its last partial event (-1: none yet). */
  #lastPartial = -1;
  #segments = 0;
  #emitted = 0;
  #failed: Error | null = null;
  readonly #grids: NvdbGridMetadata[] = [];
  readonly #onPartial: ((grid: NvdbPartialGrid) => void) | null;
  /** Codec NONE + partialGrids: the stand-in leaf filler of the grid being filled. */
  #filler: NvdbPartialFiller | null = null;
  /** No partial events for the current grid (unsupported type or no leaves). */
  #noPartial = false;

  /** @param options Size limits, a known total size and a progress callback. */
  constructor(options: NvdbStreamReaderOptions = {}) {
    const internal = options as NvdbStreamReaderInternalOptions;
    this.#onPartial = internal.partialGrids && internal.onPartialGrid ? internal.onPartialGrid : null;
    this.#maxGridBytes = options.maxGridBytes ?? DEFAULT_MAX_GRID_BYTES;
    this.#maxNameBytes = options.maxNameBytes ?? DEFAULT_MAX_NAME_BYTES;
    if (!Number.isSafeInteger(this.#maxGridBytes) || this.#maxGridBytes < GRID_DATA_SIZE) {
      throw new VDBToolsError("VDB_BAD_OPTION", `NvdbStreamReader: maxGridBytes must be an integer >= ${GRID_DATA_SIZE}`);
    }
    if (!Number.isSafeInteger(this.#maxNameBytes) || this.#maxNameBytes < 1) {
      throw new VDBToolsError("VDB_BAD_OPTION", "NvdbStreamReader: maxNameBytes must be a positive integer");
    }
    this.#onProgress = options.onProgress;
    this.#declaredTotal = options.bytesTotal ?? null;
    if (this.#declaredTotal !== null && (!Number.isSafeInteger(this.#declaredTotal) || this.#declaredTotal < 0)) {
      throw new VDBToolsError("VDB_BAD_OPTION", "NvdbStreamReader: bytesTotal must be a non-negative integer");
    }
    this.#target = this.#scratch.subarray(0, FILE_HEADER_SIZE);
  }

  /** The expected file size in bytes, or null while unknown (see {@link NvdbProgress.bytesTotal}). */
  get bytesTotal(): number | null {
    return this.#declaredTotal ?? this.#knownEnd;
  }

  /** Progress so far. */
  get progress(): NvdbProgress {
    return { bytesReceived: this.#received, bytesTotal: this.bytesTotal, gridsEmitted: this.#emitted };
  }

  /** File bytes pushed so far. */
  get bytesReceived(): number {
    return this.#received;
  }

  /** Grids emitted so far. */
  get gridsEmitted(): number {
    return this.#emitted;
  }

  /**
   * Metadata of every grid whose FileMetaData has arrived, in file order,
   * including grids whose data has not (a segment lists all its grids before
   * any data, so the full grid's `gridByteSize` is known before its preview
   * is emitted). Names are as stored; see {@link parseNvdbLodName}.
   */
  get grids(): readonly NvdbGridMetadata[] {
    return this.#grids;
  }

  /** True between segments: every grid announced so far has been emitted. */
  get atBoundary(): boolean {
    return this.#phase === "header" && this.#filled === 0 && this.#segments > 0;
  }

  /** Pushes the next bytes of the file; returns the grids they completed, in order. */
  push(chunk: Uint8Array): NvdbStreamGrid[] {
    if (this.#failed) throw this.#failed;
    const out: NvdbStreamGrid[] = [];
    let partial: NvdbPartialGrid | null = null;
    try {
      let at = 0;
      while (at < chunk.byteLength) {
        this.#filler?.restore();
        const take = Math.min(chunk.byteLength - at, this.#target.byteLength - this.#filled);
        this.#target.set(chunk.subarray(at, at + take), this.#filled);
        this.#filled += take;
        at += take;
        this.#received += take;
        if (this.#filled === this.#target.byteLength) this.#advance(out);
        else if (take > 0) this.#decodeSome();
      }
      // A zero-length target (an empty name) completes without bytes.
      while (this.#target.byteLength === 0 && this.#filled === 0 && this.#phase !== "header") this.#advance(out);
      if (this.#onPartial && chunk.byteLength > 0) partial = this.#partialEvent();
    } catch (err) {
      this.#failed = err instanceof VDBToolsError ? err : new NvdbFormatError((err as Error).message);
      throw this.#failed;
    }
    if (partial) this.#onPartial!(partial);
    if (this.#onProgress && chunk.byteLength > 0) this.#onProgress(this.progress);
    return out;
  }

  /** Decodes what a payload that is not complete yet allows (ZIP and BLOSC with partial events, K4.22a-c4). */
  #decodeSome(): void {
    if (this.#phase === "grid" && this.#inflater) {
      this.#gridFilled = this.#inflate(false);
    } else if (this.#phase === "bloscChunk" && this.#bloscFrame) {
      const { name } = this.#pending[this.#gridInSegment]!;
      const index = this.#segmentFirst() + this.#gridInSegment;
      const frame = this.#bloscFrame;
      this.#gridFilled = this.#chunkStart + withBloscErrors(() => frame.push(this.#target, this.#filled), index, name);
    }
  }

  /** Feeds the ZIP payload bytes in so far to the inflater; `last`: they are all in, so the stream must be complete. */
  #inflate(last: boolean): number {
    const { name } = this.#pending[this.#gridInSegment]!;
    const index = this.#segmentFirst() + this.#gridInSegment;
    const z = this.#inflater!;
    try {
      const n = z.push(this.#target, this.#filled);
      if (last) z.finish();
      return n;
    } catch (err) {
      throw new NvdbFormatError(`NvdbFile: failed to inflate ZIP-compressed grid #${index} ("${name}"): ${(err as Error).message}`);
    }
  }

  /** The partial event of the grid being filled, or null (K4.22a-c1; ZIP and BLOSC since K4.22a-c4). */
  #partialEvent(): NvdbPartialGrid | null {
    if (this.#noPartial) return null;
    let buffer: Uint8Array;
    let filled: number;
    if (this.#phase === "grid" && this.#codec === NvdbCodec.NONE) {
      buffer = this.#target;
      filled = this.#filled;
    } else if ((this.#phase === "grid" && this.#inflater) || ((this.#phase === "bloscPrefix" || this.#phase === "bloscChunk") && this.#gridBuffer)) {
      buffer = this.#gridBuffer!;
      filled = this.#gridFilled;
    } else return null;
    if (filled === this.#lastPartial) return null;
    const index = this.#segmentFirst() + this.#gridInSegment;
    const { meta, name } = this.#pending[this.#gridInSegment]!;
    if (!this.#filler) {
      if (filled < nvdbPartialHeaderBytes()) return null;
      const label = `grid #${index} ("${name}")`;
      // A grid type without stand-in leaves, or no leaves: never partial. Otherwise wait for the leaf array.
      if (!nvdbPartialSupported(meta.gridTypeId)) {
        this.#noPartial = true;
        return null;
      }
      this.#filler = NvdbPartialFiller.tryCreate(buffer, filled, meta.gridTypeId, label);
      if (!this.#filler) return null;
    }
    const { arrived, leavesArrived } = this.#filler.fill(filled);
    this.#lastPartial = filled;
    if (leavesArrived === this.#filler.leafCount) return null;
    const { baseName, lod } = parseNvdbLodName(name);
    const t = buffer;
    return {
      partial: true,
      index,
      metadata: this.#grids[index]!,
      image: new Uint32Array(t.buffer, t.byteOffset, t.byteLength >>> 2),
      arrived,
      leavesArrived,
      leafCount: this.#filler.leafCount,
      bytesReceived: this.#received,
      bytesTotal: this.bytesTotal,
      lod,
      baseName,
    };
  }

  /** Declares the end of the stream; throws `NvdbFormatError` if it stopped inside a segment. */
  end(): void {
    if (this.#failed) throw this.#failed;
    if (this.atBoundary) return;
    this.#failed = new NvdbFormatError(
      `the stream ended after ${this.#received} bytes, in the ${this.#describe()}; the file is truncated.`,
    );
    throw this.#failed;
  }

  #describe(): string {
    const grid = this.#segmentFirst() + this.#gridInSegment;
    switch (this.#phase) {
      case "header":
        return `FileHeader, ${this.#filled} of ${FILE_HEADER_SIZE} bytes`;
      case "meta":
        return `FileMetaData of grid #${this.#grids.length}, ${this.#filled} of ${FILE_METADATA_SIZE} bytes`;
      case "name":
        return `name of grid #${this.#grids.length}`;
      case "zipPrefix":
        return `ZIP size prefix of grid #${grid}`;
      case "bloscPrefix":
        return `BLOSC chunk size of grid #${grid}, ${this.#gridFilled} of ${this.#gridBuffer?.byteLength ?? 0} bytes decoded`;
      case "bloscChunk":
        return `BLOSC chunk of grid #${grid}, ${this.#filled} of ${this.#target.byteLength} bytes`;
      case "grid":
        return `data of grid #${grid}, ${this.#filled} of ${this.#target.byteLength} bytes`;
    }
  }

  #segmentFirst(): number {
    return this.#grids.length - this.#segmentGrids;
  }

  #expect(phase: Phase, target: Uint8Array): void {
    this.#phase = phase;
    this.#target = target;
    this.#filled = 0;
  }

  #advance(out: NvdbStreamGrid[]): void {
    switch (this.#phase) {
      case "header": {
        const magic = String.fromCharCode(...this.#scratch.subarray(0, 8));
        if (!isFileHeaderMagic(magic)) {
          if (magic === "NanoVDB1") {
            throw new VDBUnsupportedError(
              ".nvdb stream: this is a raw NanoVDB grid buffer (magic NanoVDB1), not a segment file; read it whole with NvdbFile.fromArrayBuffer.",
            );
          }
          throw new NvdbFormatError(
            `expected a NanoVDB FileHeader (magic NanoVDB2 or NanoVDB0) at byte ${this.#received - FILE_HEADER_SIZE}, found "${magic.replace(/[^\x20-\x7e]/g, "?")}".`,
          );
        }
        const view = new DataView(this.#scratch.buffer, 0, FILE_HEADER_SIZE);
        const header = readFileHeader(view, 0);
        if (header.gridCount === 0) throw new NvdbFormatError(`segment #${this.#segments} declares 0 grids.`);
        this.#codec = header.codec;
        this.#segmentGrids = header.gridCount;
        this.#segments++;
        this.#segmentStart = this.#received - FILE_HEADER_SIZE;
        this.#pending = [];
        this.#gridInSegment = 0;
        this.#expect("meta", this.#scratch.subarray(0, FILE_METADATA_SIZE));
        return;
      }
      case "meta": {
        const i = this.#grids.length;
        const meta = readFileMetaData(new DataView(this.#scratch.buffer, 0, FILE_METADATA_SIZE), 0);
        assertSafeGridSize(meta.gridSize, `grid #${i}'s FileMetaData.gridSize`);
        if (meta.gridSize < GRID_DATA_SIZE) {
          throw new NvdbFormatError(`grid #${i} declares gridSize ${meta.gridSize}, smaller than a ${GRID_DATA_SIZE}-byte GridData header.`);
        }
        if (meta.gridSize > this.#maxGridBytes) {
          throw new NvdbFormatError(
            `grid #${i} declares gridSize ${meta.gridSize} bytes, over maxGridBytes (${this.#maxGridBytes}); raise the option if the file is trusted.`,
          );
        }
        if (meta.nameSize > this.#maxNameBytes) {
          throw new NvdbFormatError(`grid #${i} declares a ${meta.nameSize}-byte name, over maxNameBytes (${this.#maxNameBytes}).`);
        }
        this.#nextMeta = meta;
        this.#expect("name", meta.nameSize <= this.#scratch.byteLength ? this.#scratch.subarray(0, meta.nameSize) : new Uint8Array(meta.nameSize));
        return;
      }
      case "name": {
        const meta = this.#nextMeta!;
        const name = decodeCString(this.#target);
        const gridType = gridTypeName(meta.gridTypeId);
        try {
          validateGridType(gridType, name);
        } catch (err) {
          throw new VDBUnsupportedError((err as Error).message);
        }
        this.#pending.push({ meta, name });
        this.#grids.push({
          name,
          gridType,
          gridClass: gridClassName(meta.gridClassId),
          worldBBox: meta.worldBBox,
          indexBBox: meta.indexBBox,
          voxelSize: meta.voxelSize,
          voxelCount: meta.voxelCount,
          gridByteSize: meta.gridSize,
        });
        this.#nextMeta = null;
        if (this.#pending.length < this.#segmentGrids) this.#expect("meta", this.#scratch.subarray(0, FILE_METADATA_SIZE));
        else {
          let end = this.#segmentStart + FILE_HEADER_SIZE;
          for (const g of this.#pending) end += FILE_METADATA_SIZE + g.meta.nameSize + g.meta.fileSize;
          this.#knownEnd = Number.isSafeInteger(end) ? end : null;
          this.#startGrid();
        }
        return;
      }
      case "zipPrefix": {
        const { meta, name } = this.#pending[this.#gridInSegment]!;
        const size = Number(new DataView(this.#scratch.buffer, 0, ZIP_PREFIX).getBigUint64(0, true));
        const bound = zipBound(meta.gridSize);
        if (!Number.isSafeInteger(size) || size < 1 || size > bound) {
          throw new NvdbFormatError(
            `grid #${this.#segmentFirst() + this.#gridInSegment} ("${name}") declares a ${size}-byte ZIP payload for a ` +
              `${meta.gridSize}-byte grid (zlib's bound is ${bound}).`,
          );
        }
        if (this.#onPartial) {
          // Partial events: inflate as the payload arrives, into the grid's own buffer (K4.22a-c4).
          checkZipExpansion(size, meta.gridSize, this.#segmentFirst() + this.#gridInSegment, name);
          this.#gridBuffer = new Uint8Array(meta.gridSize);
          this.#gridFilled = 0;
          this.#inflater = new ZlibInflateStream(this.#gridBuffer);
        }
        this.#expect("grid", new Uint8Array(size));
        return;
      }
      case "bloscPrefix": {
        const { name } = this.#pending[this.#gridInSegment]!;
        const index = this.#segmentFirst() + this.#gridInSegment;
        const size = Number(new DataView(this.#scratch.buffer, 0, ZIP_PREFIX).getBigUint64(0, true));
        checkBloscChunkSize(size, this.#gridBuffer!.byteLength - this.#gridFilled, index, name);
        if (this.#onPartial) {
          // Partial events: decode the chunk block by block as it arrives (K4.22a-c4).
          this.#chunkStart = this.#gridFilled;
          this.#bloscFrame = new BloscFrameStream(this.#gridBuffer!.subarray(this.#gridFilled), size);
        }
        this.#expect("bloscChunk", new Uint8Array(size));
        return;
      }
      case "bloscChunk": {
        const { name } = this.#pending[this.#gridInSegment]!;
        const index = this.#segmentFirst() + this.#gridInSegment;
        const grid = this.#gridBuffer!;
        const frame = this.#bloscFrame;
        if (frame) {
          // The whole frame is in: every block decodes (the checks of decodeBloscChunk, block by block).
          const n = withBloscErrors(() => frame.push(this.#target, this.#filled), index, name);
          if (!frame.done) throw new NvdbFormatError(`NvdbFile: BLOSC grid #${index} ("${name}") has a chunk whose blocks do not all decode.`);
          if (n < 1) throw new NvdbFormatError(`NvdbFile: BLOSC grid #${index} ("${name}") has a chunk that decodes to 0 bytes.`);
          this.#bloscFrame = null;
          this.#gridFilled = this.#chunkStart + n;
        } else this.#gridFilled += decodeBloscChunk(this.#target, grid.subarray(this.#gridFilled), index, name);
        if (this.#gridFilled < grid.byteLength) {
          this.#expect("bloscPrefix", this.#scratch.subarray(0, ZIP_PREFIX));
          return;
        }
        this.#gridBuffer = null;
        this.#finishGrid(out, grid);
        return;
      }
      case "grid": {
        const { meta, name } = this.#pending[this.#gridInSegment]!;
        const index = this.#segmentFirst() + this.#gridInSegment;
        if (this.#inflater) {
          this.#inflate(true);
          const grid = this.#gridBuffer!;
          this.#inflater = null;
          this.#gridBuffer = null;
          this.#finishGrid(out, grid);
          return;
        }
        this.#finishGrid(out, this.#codec === NvdbCodec.ZIP ? inflateZipGrid(this.#target, meta.gridSize, index, name) : this.#target);
        return;
      }
    }
  }

  /** Emits the current grid from its decoded image and moves to the next grid or segment. */
  #finishGrid(out: NvdbStreamGrid[], bytes: Uint8Array): void {
    const k = this.#gridInSegment;
    const index = this.#segmentFirst() + k;
    const { meta, name } = this.#pending[k]!;
    this.#filler = null;
    const record = finishGridRecord(meta, name, index, bytes);
    this.#grids[index] = record.metadata;
    const { baseName, lod } = parseNvdbLodName(name);
    out.push({ index, metadata: record.metadata, image: record.image, bytesReceived: this.#received, bytesTotal: this.bytesTotal, lod, baseName });
    this.#emitted++;
    this.#gridInSegment++;
    if (this.#gridInSegment < this.#segmentGrids) this.#startGrid();
    else {
      this.#pending = [];
      this.#expect("header", this.#scratch.subarray(0, FILE_HEADER_SIZE));
    }
  }

  #startGrid(): void {
    const { meta } = this.#pending[this.#gridInSegment]!;
    this.#filler = null;
    this.#noPartial = false;
    this.#lastPartial = -1;
    this.#inflater = null;
    this.#bloscFrame = null;
    this.#gridBuffer = null;
    if (this.#codec === NvdbCodec.ZIP) this.#expect("zipPrefix", this.#scratch.subarray(0, ZIP_PREFIX));
    else if (this.#codec === NvdbCodec.BLOSC) {
      // gridSize was checked against maxGridBytes with its FileMetaData; chunks decode into this.
      this.#gridBuffer = new Uint8Array(meta.gridSize);
      this.#gridFilled = 0;
      this.#expect("bloscPrefix", this.#scratch.subarray(0, ZIP_PREFIX));
    } else this.#expect("grid", new Uint8Array(meta.gridSize));
  }
}

/** What {@link readNvdbStream} reads: a `fetch` Response (its Content-Length feeds `bytesTotal`), its body, or chunks. */
export type NvdbStreamSource =
  | { body: ReadableStream<Uint8Array> | null; headers: { get(name: string): string | null } }
  | ReadableStream<Uint8Array>
  | AsyncIterable<Uint8Array>;

function isResponse(source: NvdbStreamSource): source is Extract<NvdbStreamSource, { headers: unknown }> {
  return typeof (source as { headers?: unknown }).headers === "object" && "body" in source;
}

/**
 * Reads a byte stream (a `fetch` Response or body, or any async iterable of chunks) through
 * an {@link NvdbStreamReader}, yielding each grid as it completes. Stops
 * reading (and cancels the stream) when the consumer breaks out of the loop.
 *
 * @param source A `Response`, a response body, or an async iterable of byte chunks.
 * @param options Size limits, a known total size and a progress callback.
 */
export async function* readNvdbStream(
  source: NvdbStreamSource,
  options: NvdbStreamReaderOptions = {},
): AsyncGenerator<NvdbStreamGrid, void, undefined> {
  if (isResponse(source)) {
    const len = nvdbResponseLength(source);
    if (source.body === null) throw new NvdbFormatError("readNvdbStream: the response has no body.");
    options = len !== null && options.bytesTotal === undefined ? { ...options, bytesTotal: len } : options;
    source = source.body;
  }
  const reader = new NvdbStreamReader(options);
  if (typeof (source as ReadableStream<Uint8Array>).getReader === "function") {
    const r = (source as ReadableStream<Uint8Array>).getReader();
    let finished = false;
    try {
      for (;;) {
        const { done, value } = await r.read();
        if (done) break;
        yield* reader.push(value);
      }
      finished = true;
      reader.end();
    } finally {
      if (!finished) await r.cancel().catch(() => undefined);
      r.releaseLock();
    }
    return;
  }
  for await (const chunk of source as AsyncIterable<Uint8Array>) yield* reader.push(chunk);
  reader.end();
}
