/**
 * `vdbStreamCoarseFirst` (K4.16): stream a coarse-first `.nvdb`
 * (`vdbBakeCoarseFirst`, docs/dev/design/K4-5-coarse-first.md option a) into one
 * pool id. The preview is added as soon as its bytes are in, with the full
 * grid's size reserved, and each finer grid replaces it in place:
 *
 *     const res = await fetch(url);
 *     const { id } = await vdbStreamCoarseFirst(pool, res, {
 *       onGrid: (e) => { if (e.final) console.log("full grid"); },
 *     });
 *
 *   1. `id = pool.add(preview, { capacity })`, where `capacity` is the largest
 *      grid of the family announced so far (a segment lists every grid's
 *      FileMetaData before any data, so the full grid's size is known);
 *   2. `pool.replace(id, finer)` for each finer grid, the full grid last.
 *
 * A file baked with `segments: 'per-grid'` (K7.12) announces each grid only
 * when its segment starts: the preview is added with its own size (the full
 * grid's `replace` then moves it to a larger range), and until the full grid's
 * segment starts `voxelRatio` is 1 and `types` lists only the grids seen.
 * Make a `VDBGridNode` with every type you bake, or bake the default layout.
 *
 * The id, its bind-group slot and any instance transform stay. Each image's
 * own Map places it, and a preview covers the full grid's world box, so the
 * world placement is unchanged. Things the caller re-derives after a swap
 * (the `onGrid` callback is the place, or the opt-in `bind` option, which does these
 * three steps for you after every swap):
 * - `replace` drops a brick majorant: call `pool.setMajorant` again;
 * - a `VDBVolumeMaterial` with an explicit `densityScale` (extinction per
 *   index voxel): a preview with k-times larger voxels has 1/k the optical
 *   depth at the same value, so scale it by `voxelRatio` while a preview
 *   shows, and back to 1 at `final`. A material on its defaults needs nothing
 *   (EX1a): its `opticalDepth` is relative to the grid's index box and mean
 *   density, both of which it reads again after the swap;
 * - the proxy mesh: a new `vdbProxyGeometry(pool.info(id))` (the preview's
 *   box is the full box grown to whole preview voxels).
 *
 * Into the froxel renderer (G16a): at the first event make the `VDBGridNode`
 * with `types: event.types` (every grid type of the family) and the sparse
 * source with `followImage: true`; the source re-reads its boxes after each
 * swap and the `VDBFrameVolume` follows, with no new node, source, volume or
 * shader. Froxels integrate in world space: no `voxelRatio` scale there.
 *
 * Without `bind` it touches only `pool.add` / `pool.replace`, so it works with
 * any `VDBGridPool` host. It lives in `./three` because `tools` may not import
 * the core (D20).
 */

import type * as THREE from "three";

import { VDBError } from "../core/errors.js";
import type { VDBBrickMajorant } from "../core/index.js";
import { VDB_GRID_TYPE_NAMES, type VDBGridTypeName } from "../core/types.js";
import { vdbProxyGeometry, type VDBProxyGridInfo } from "./material.js";
import { nvdbResponseLength } from "../tools/nvdb-stream.js";
import {
  NvdbStreamReader,
  parseNvdbLodName,
  type NvdbGridMetadata,
  type NvdbProgress,
  type NvdbStreamGrid,
  type NvdbStreamReaderOptions,
} from "../tools/index.js";
import type { NvdbPartialGrid, NvdbStreamReaderInternalOptions } from "../tools/nvdb-stream.js";

/** The part of a `VDBGridPool` the loader uses. */
export interface VDBCoarseFirstPoolLike {
  /**
   * Stages a grid image and returns its pool id (`VDBGridPool.add`).
   *
   * @param image The grid image.
   * @param options Reserved capacity and label.
   */
  add(image: Uint32Array, options?: { capacity?: number; label?: string }): number;
  /**
   * Stages a new image for grid `id` (`VDBGridPool.replace`).
   *
   * @param id The grid's pool id.
   * @param image The new grid image.
   */
  replace(id: number, image: Uint32Array): void;
}

/** The extra pool calls `bind` makes (a `VDBGridPool` has them all). */
export interface VDBCoarseFirstBindPoolLike {
  /** Writes the staged changes to the GPU (`VDBGridPool.flush`). */
  flush(): void;
  /** Reports a grid's index box and transform (`VDBGridPool.info`). */
  info(id: number): VDBProxyGridInfo;
  /**
   * Sets or clears a grid's brick-majorant bounds (`VDBGridPool.setMajorant`).
   *
   * @param id The grid's pool id.
   * @param majorant The brick bounds, or `null` to clear them.
   */
  setMajorant(id: number, majorant: VDBBrickMajorant | null): void;
}

/**
 * What to keep in step with the pool id after each swap (K5.4c). Every member is optional; the fields are read at
 * each swap, so they may be assigned later (for example in `onGrid`, once the first grid exists).
 */
export interface VDBCoarseFirstBind {
  /**
   * A material to scale: `material.densityScale.value = base * event.voxelRatio`, so a preview with k-times larger
   * voxels keeps the full grid's optical depth and the full grid gets `base` back. `base` is `densityScale` below,
   * else the material's value the first time `bind` is applied to it. A `VDBVolumeMaterial` on its defaults has
   * `densityScale` 0 (its `opticalDepth` follows the grid by itself), so it stays 0: nothing to scale.
   */
  material?: { densityScale: { value: number } };
  /** The base density scale for `material`. Default: the material's current value at the first swap. */
  densityScale?: number;
  /** A proxy mesh: its geometry is replaced (and the old one disposed) with `vdbProxyGeometry(pool.info(id))`. */
  mesh?: { geometry: THREE.BufferGeometry };
  /** `vdbProxyGeometry` padding for `mesh` (default 0). */
  proxyPad?: number;
  /** A `VDBGridNode`: `pool.flush()` then `grids.update()`, so its shaders see the swapped grid. */
  grids?: { update(): void };
  /**
   * Brick majorant for the grid just shown (`replace` drops the old one). Return `null` / `undefined` to leave the grid
   * without one, e.g. for a preview.
   */
  majorant?: (event: VDBCoarseFirstEvent) => VDBBrickMajorant | null | undefined;
}

/** What a coarse-first stream delivers. */
export type VDBCoarseFirstSource = Response | ReadableStream<Uint8Array> | AsyncIterable<Uint8Array>;

/** One grid shown in the pool. */
export interface VDBCoarseFirstEvent {
  /** The pool id (the same for every grid of the family). */
  id: number;
  /** The grid as the stream reader emitted it (`lod` is null for the full grid). */
  grid: NvdbStreamGrid;
  /** True for the full grid: the last swap. */
  final: boolean;
  /** `'add'` for the first grid shown, `'replace'` after. */
  action: "add" | "replace";
  /** File bytes received when the grid was shown (decoded bytes; see the e2e for compressed counts). */
  bytesReceived: number;
  /** Expected file size when the grid was shown, or null if unknown (K4.20; see `NvdbProgress.bytesTotal`). */
  bytesTotal: number | null;
  /**
   * This grid's voxel size over the full grid's (x axis): 1 for the full grid, > 1 for a preview. 1 while the full
   * grid is not announced yet (a `segments: 'per-grid'` file, K7.12).
   */
  voxelRatio: number;
  /**
   * G16a: the grid types of the family's grids announced so far (a one-segment file lists every grid's metadata
   * before any data, so this holds the full grid's type from the first event on; a per-grid-segment file, K7.12, adds
   * each grid's type when its segment starts), in `VDB_GRID_TYPE_NAMES` order (`float, fp4, fp8, fp16, fpn, half`, not
   * alphabetical), each once. A `VDBGridNode` made with `types: event.types` decodes the
   * preview and the full grid with one module (a baked FpN preview and an Fp8 full grid differ), so a source made
   * with `followImage` swaps without a recompile.
   */
  types: VDBGridTypeName[];
}

/** Options of {@link vdbStreamCoarseFirst}. */
export interface VDBCoarseFirstOptions {
  /** Which family to load, by the full grid's name. Default: the first grid's family. */
  gridName?: string;
  /** Pool label for the id. Default: the full grid's name. */
  label?: string;
  /** Limits for the stream reader. */
  reader?: NvdbStreamReaderOptions;
  /**
   * Keeps a material, proxy mesh, grid node and majorant in step with each swap, before `onGrid` runs (see
   * {@link VDBCoarseFirstBind} and {@link vdbCoarseFirstApply}). Needs a pool with `flush` / `info` / `setMajorant`
   * (a `VDBGridPool`).
   */
  bind?: VDBCoarseFirstBind;
  /** Called after each `pool.add` / `pool.replace` (preview, then finer grids, then the full grid), after `bind`. */
  onGrid?: (event: VDBCoarseFirstEvent) => void;
  /** Called after every received chunk with the byte progress (K4.20). `bytesTotal` is the Response's Content-Length, else derived from the file's metadata. */
  onProgress?: (progress: NvdbProgress) => void;
  /** Aborts the read (rejects with the signal's reason; the id, if added, stays in the pool). */
  signal?: AbortSignal;
}

/** What {@link vdbStreamCoarseFirst} resolves with once the full grid is in the pool. */
export interface VDBCoarseFirstResult {
  /** The pool id the preview and every finer grid were shown in. */
  id: number;
  /** Every grid shown, in order (the preview(s), then the full grid). */
  shown: VDBCoarseFirstEvent[];
  /** File bytes received when the first grid was added. */
  firstBytes: number;
  /** File bytes received when the full grid replaced the preview. */
  fullBytes: number;
  /** Expected file size when the full grid arrived, or null if unknown. */
  bytesTotal: number | null;
}

/**
 * What the partial mode (K4.22a-c6, internal) needs of a pool beyond {@link VDBCoarseFirstPoolLike}: `replaceRange`,
 * `flush` (the reader's partial image is a live view: each event's range is written before the next push) and `remove`
 * (the preview copy the fallback reads, freed at the end). A `VDBGridPool` has them all.
 */
export interface VDBCoarseFirstPartialPoolLike {
  /** `VDBGridPool.replaceRange` (internal): stage bytes `[byteOffset, byteOffset + byteLength)` of `image`. */
  replaceRange(id: number, image: Uint32Array, byteOffset: number, byteLength: number): void;
  /** Writes the staged changes to the GPU. */
  flush(): void;
  /** Frees grid `id` (`VDBGridPool.remove`). */
  remove(id: number): void;
}

/**
 * One step of the partial mode: the full grid in the pool while its leaves stream in (K4.22a-c6, internal).
 */
export interface VDBCoarseFirstPartialEvent {
  /** The pool id of the full grid (the id every grid of the family is shown in). */
  id: number;
  /** True for the first event: the full grid (stand-in leaves in place) replaced the preview in the id. */
  first: boolean;
  /** True for the last: the full grid is whole and the fallback is gone. */
  complete: boolean;
  /**
   * The sparse source's fallback for this volume (`source.setFallback(volume, fallback)`, agent A's contract): the
   * pool id of the preview and the byte address of the first leaf that has not arrived. `null` when `complete`.
   */
  fallback: { grid: number; arrived: number } | null;
  /** Bytes `[from, to)` of the full grid's image written by this event (the whole image for the first). */
  range: [from: number, to: number];
  /** Leaves fully in, of `leafCount` (all of them when `complete`). */
  leavesArrived: number;
  leafCount: number;
  /** File bytes received when the event was made. */
  bytesReceived: number;
  bytesTotal: number | null;
}

/**
 * Internal options of {@link vdbStreamCoarseFirst} (`three/internal.ts`, K4.22a-c6): with `partial` the full grid is
 * shown while it streams. Needs a pool with `replaceRange`, `flush` and `remove`, and a codec-NONE float full grid
 * (the reader's partial events, K4.22a-c1); any other stream behaves as without it.
 *
 *   1. at the full grid's first partial event the preview is added to the pool a second time (the fallback grid), the
 *      id's image is replaced by the partial full grid (stand-in leaves) and `onPartial` gets the fallback;
 *   2. each later event writes only the bytes that became real, `pool.replaceRange(id, image, lastArrived, ...)`;
 *   3. at the complete grid the tail is written, `onPartial` gets `fallback: null`, and the fallback grid is removed.
 */
export interface VDBCoarseFirstInternalOptions extends VDBCoarseFirstOptions {
  /** Show the full grid while it streams (see above). Default false. */
  partial?: boolean;
  /**
   * Smallest advance of `arrived` (bytes) that makes an event after the first. Default 0 (every reader event). A big
   * file gets thousands of events at a small chunk size; a host that redraws per event sets a step.
   */
  partialStep?: number;
  /** Called after each partial step's pool calls (and after `flush`): wire `source.setFallback` here. */
  onPartial?: (event: VDBCoarseFirstPartialEvent) => void;
}

/** The base density scale of each bound material (the value seen at its first swap, unless `bind.densityScale` says). */
const baseScale = new WeakMap<object, number>();

/**
 * The work `bind` does after a swap, callable on its own from an async `onGrid` (or any code that shows a
 * {@link VDBCoarseFirstEvent}): majorant, proxy geometry, `pool.flush()` + `grids.update()`, density scale. It never
 * touches what `bind` leaves out.
 *
 * @param pool The pool the grid is in (with `flush`, `info` and `setMajorant` when `bind` needs them).
 * @param event The swap to follow, as passed to `onGrid`.
 * @param bind What to keep in step: material, proxy mesh, grid node, majorant.
 */
export function vdbCoarseFirstApply(
  pool: VDBCoarseFirstPoolLike & Partial<VDBCoarseFirstBindPoolLike>,
  event: VDBCoarseFirstEvent,
  bind: VDBCoarseFirstBind,
): void {
  const need = <K extends keyof VDBCoarseFirstBindPoolLike>(name: K): NonNullable<VDBCoarseFirstBindPoolLike[K]> => {
    const fn = pool[name];
    if (typeof fn !== "function") {
      throw new VDBError("VDB_BAD_OPTION", `vdbStreamCoarseFirst: \`bind\` needs a pool with ${name}() (a VDBGridPool).`);
    }
    return fn.bind(pool) as NonNullable<VDBCoarseFirstBindPoolLike[K]>;
  };
  if (bind.majorant) {
    const majorant = bind.majorant(event);
    if (majorant) need("setMajorant")(event.id, majorant);
  }
  if (bind.mesh) {
    const next = vdbProxyGeometry(need("info")(event.id), bind.proxyPad === undefined ? {} : { pad: bind.proxyPad });
    bind.mesh.geometry.dispose();
    bind.mesh.geometry = next;
  }
  if (bind.grids) {
    need("flush")();
    bind.grids.update();
  }
  const material = bind.material;
  if (material) {
    const base = bind.densityScale ?? baseScale.get(material) ?? material.densityScale.value;
    baseScale.set(material, base);
    material.densityScale.value = base * event.voxelRatio;
  }
}

const familyOf = (name: string): string => parseNvdbLodName(name).baseName;

/** Finest first: the full grid (lod null) beats any preview; a larger resolution beats a smaller. */
function finer(a: NvdbStreamGrid, b: NvdbStreamGrid | null): boolean {
  if (b === null) return true;
  if (b.lod === null) return false;
  if (a.lod === null) return true;
  return a.lod > b.lod;
}

function chunks(source: VDBCoarseFirstSource): { iterate: AsyncIterable<Uint8Array>; cancel: () => Promise<void> } {
  const stream = source instanceof Response ? source.body : source;
  if (source instanceof Response && !source.ok) {
    throw new VDBError("VDB_BAD_OPTION", `vdbStreamCoarseFirst: the response is ${source.status} ${source.statusText} (${source.url}).`);
  }
  if (stream === null) throw new VDBError("VDB_BAD_OPTION", "vdbStreamCoarseFirst: the response has no body.");
  if (typeof (stream as ReadableStream<Uint8Array>).getReader === "function") {
    const reader = (stream as ReadableStream<Uint8Array>).getReader();
    return {
      iterate: {
        async *[Symbol.asyncIterator]() {
          for (;;) {
            const { done, value } = await reader.read();
            if (done) return;
            yield value;
          }
        },
      },
      cancel: () => reader.cancel().catch(() => undefined),
    };
  }
  const iterable = stream as AsyncIterable<Uint8Array>;
  return { iterate: iterable, cancel: async () => undefined };
}

/**
 * Streams a coarse-first `.nvdb` into one pool id: `add` the first grid of the
 * family with the family's largest size reserved, then `replace` with each
 * finer grid. Resolves when the full grid is in the pool (the rest of the
 * stream is cancelled). Rejects with the reader's `NvdbFormatError` on bad
 * or truncated data.
 *
 * @param pool The pool the grid is added to and replaced in.
 * @param source A `fetch` `Response`, a byte `ReadableStream` or an async iterable of chunks.
 * @param options Family name, label, reader limits, `bind`, callbacks and an abort signal.
 */
export async function vdbStreamCoarseFirst(
  pool: VDBCoarseFirstPoolLike & Partial<VDBCoarseFirstBindPoolLike>,
  source: VDBCoarseFirstSource,
  options: VDBCoarseFirstOptions = {},
): Promise<VDBCoarseFirstResult> {
  const signal = options.signal;
  signal?.throwIfAborted();
  const internal = options as VDBCoarseFirstInternalOptions;
  const partialPool = internal.partial ? (pool as Partial<VDBCoarseFirstPartialPoolLike>) : null;
  if (partialPool && (typeof partialPool.replaceRange !== "function" || typeof partialPool.flush !== "function" || typeof partialPool.remove !== "function")) {
    throw new VDBError("VDB_BAD_OPTION", "vdbStreamCoarseFirst: `partial` needs a pool with replaceRange(), flush() and remove() (a VDBGridPool).");
  }
  const partialStep = internal.partialStep ?? 0;
  if (!Number.isInteger(partialStep) || partialStep < 0) {
    throw new VDBError("VDB_BAD_OPTION", `vdbStreamCoarseFirst: partialStep must be a non-negative integer, got ${partialStep}.`);
  }
  const wire = source instanceof Response ? nvdbResponseLength(source) : null;
  // K4.22a-c6: the partial events arrive inside `push`, before the grids it completed come back.
  let handlePartial: (grid: NvdbPartialGrid) => void = () => undefined;
  const readerOptions: NvdbStreamReaderInternalOptions = {
    ...options.reader,
    ...(wire !== null && options.reader?.bytesTotal === undefined ? { bytesTotal: wire } : {}),
    ...(options.onProgress ? { onProgress: options.onProgress } : {}),
    ...(partialPool ? { partialGrids: true, onPartialGrid: (g: NvdbPartialGrid) => handlePartial(g) } : {}),
  };
  const reader = new NvdbStreamReader(readerOptions);
  const { iterate, cancel } = chunks(source);

  let family = options.gridName ?? null;
  let id = -1;
  let current: NvdbStreamGrid | null = null;
  const shown: VDBCoarseFirstEvent[] = [];

  const familyGrids = (): NvdbGridMetadata[] => reader.grids.filter((g) => familyOf(g.name) === family);
  const fullVoxel = (grid: NvdbStreamGrid): number => {
    const full = familyGrids().find((g) => g.name === family);
    return full ? grid.metadata.voxelSize[0] / full.voxelSize[0] : 1;
  };
  // The reader accepts only the pool's scalar types (Float, Fp4, Fp8, Fp16, FpN, Half: the names in lower case).
  const familyTypes = (): VDBGridTypeName[] => {
    const names = new Set(familyGrids().map((g) => g.gridType.toLowerCase()));
    return VDB_GRID_TYPE_NAMES.filter((t) => names.has(t));
  };

  let partialState: { fallbackId: number; lastArrived: number; leavesArrived: number; leafCount: number } | null = null;
  handlePartial = (pg: NvdbPartialGrid): void => {
    // Only the full grid of the family, once a preview is shown (it is the fallback).
    if (!partialPool || id < 0 || current === null || family === null || pg.baseName !== family || pg.lod !== null) return;
    const image = pg.image;
    if (partialState === null) {
      // The preview a second time (the fallback reads it by its own id), then the partial full grid over the id.
      const fallbackId = pool.add(current.image, { label: `${options.label ?? family} (preview, fallback)` });
      pool.replace(id, image);
      partialPool.flush!();
      partialState = { fallbackId, lastArrived: pg.arrived, leavesArrived: pg.leavesArrived, leafCount: pg.leafCount };
      internal.onPartial?.({
        id,
        first: true,
        complete: false,
        fallback: { grid: fallbackId, arrived: pg.arrived },
        range: [0, image.byteLength],
        leavesArrived: pg.leavesArrived,
        leafCount: pg.leafCount,
        bytesReceived: pg.bytesReceived,
        bytesTotal: pg.bytesTotal,
      });
      return;
    }
    if (pg.arrived < partialState.lastArrived + Math.max(partialStep, 1)) return;
    const from = partialState.lastArrived & ~3;
    const to = pg.arrived;
    partialPool.replaceRange!(id, image, from, to - from);
    partialPool.flush!();
    partialState.lastArrived = to;
    partialState.leavesArrived = pg.leavesArrived;
    internal.onPartial?.({
      id,
      first: false,
      complete: false,
      fallback: { grid: partialState.fallbackId, arrived: to },
      range: [from, to],
      leavesArrived: pg.leavesArrived,
      leafCount: pg.leafCount,
      bytesReceived: pg.bytesReceived,
      bytesTotal: pg.bytesTotal,
    });
  };

  try {
    for await (const chunk of iterate) {
      signal?.throwIfAborted();
      for (const grid of reader.push(chunk)) {
        family ??= grid.baseName;
        if (grid.baseName !== family || !finer(grid, current)) continue;
        const final = grid.lod === null;
        let action: "add" | "replace";
        if (id < 0) {
          const capacity = Math.max(...familyGrids().map((g) => g.gridByteSize));
          id = pool.add(grid.image, { capacity, label: options.label ?? family });
          action = "add";
        } else if (final && partialPool && partialState !== null) {
          // The tail: the leaves after the last partial event, then the fallback goes.
          const state: NonNullable<typeof partialState> = partialState;
          const from = state.lastArrived & ~3;
          if (from < grid.image.byteLength) partialPool.replaceRange!(id, grid.image, from, grid.image.byteLength - from);
          partialPool.flush!();
          internal.onPartial?.({
            id,
            first: false,
            complete: true,
            fallback: null,
            range: [from, grid.image.byteLength],
            leavesArrived: state.leafCount,
            leafCount: state.leafCount,
            bytesReceived: grid.bytesReceived,
            bytesTotal: grid.bytesTotal,
          });
          partialPool.remove!(state.fallbackId);
          partialState = null;
          action = "replace";
        } else {
          pool.replace(id, grid.image);
          action = "replace";
        }
        current = grid;
        const event: VDBCoarseFirstEvent = { id, grid, final, action, bytesReceived: grid.bytesReceived, bytesTotal: grid.bytesTotal, voxelRatio: fullVoxel(grid), types: familyTypes() };
        shown.push(event);
        if (options.bind) vdbCoarseFirstApply(pool, event, options.bind);
        options.onGrid?.(event);
        if (final) {
          await cancel();
          return { id, shown, firstBytes: shown[0]!.bytesReceived, fullBytes: grid.bytesReceived, bytesTotal: grid.bytesTotal };
        }
      }
    }
    reader.end();
  } catch (err) {
    await cancel();
    throw err;
  }
  throw new VDBError(
    "VDB_BAD_IMAGE",
    family === null
      ? "vdbStreamCoarseFirst: the stream held no grid."
      : `vdbStreamCoarseFirst: the stream ended without the full grid "${family}" (grids: ${reader.grids.map((g) => g.name).join(", ")}).`,
  );
}
