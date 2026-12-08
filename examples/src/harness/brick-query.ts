/**
 * K3.2f: the brick-cache query of the `./three` harnesses (k3-frame, k3-timing, k6-scene, k3-frame-shadows), for the
 * k6-frames gate and the K6.T timing A/B:
 *
 * - `?brick=f32|f16` makes the sparse source with the internal `brickCache` option (default off);
 * - `?brickWarm=N` draws N frames before the harness's own ones, each followed by the core sources' settle (the marks
 *   readback lands, so the cache fills: a page read in frame k is resident from about frame k + 3). Default 6 with
 *   `?brick=`, else 0. A comparison with the cache off must use the same `brickWarm` (temporal history, AO jitter).
 * - K3.2f-e: `?brickKernels=all|gather-marks|gather-only` (which frame kernels read and mark the cache),
 *   `?brickStats=1` (`brickMarkStats`: marks counted per kernel, `kernelMarks` in the counters; the images do not
 *   change), `?brickCapacity=N` and `?brickBudget=N` (bricks; defaults: the core's).
 * - K3.2f-e1: `?brickAdmission=0|1` (per-volume admission; default the core's, on). Working-set measurements of a volume
 *   that overflows need `0`: a denied volume marks nothing after its first judged window.
 * - K3.2f-d: `?brickConstant=0|1` (constant pages share no brick; needs `?brick=f32`; default the core's, off).
 *
 * `brickCounters()` reports each core source's counters (`result.brick` in the harnesses).
 */
import { vdbSparseBrickCacheInfo, type VDBSparseBrickCounters, type VDBSparseSource } from "../../../packages/vdb/src/core/internal.js";

const params = new URLSearchParams(location.search);
const raw = params.get("brick");
if (raw !== null && raw !== "f32" && raw !== "f16" && raw !== "off") throw new Error(`?brick= must be f32, f16 or off, got ${raw}`);

/** The `?brick=` mode (null: off). */
export const BRICK: "f32" | "f16" | null = raw === "f32" || raw === "f16" ? raw : null;
/** Frames drawn before the harness's own (`?brickWarm=`). */
export const BRICK_WARM = Math.max(0, Number(params.get("brickWarm") ?? (BRICK ? 6 : 0)));

type BrickKernels = "all" | "gather-marks" | "gather-only";
const kernels = params.get("brickKernels");
if (kernels !== null && kernels !== "all" && kernels !== "gather-marks" && kernels !== "gather-only") throw new Error(`?brickKernels= must be all, gather-marks or gather-only, got ${kernels}`);
const count = (name: string): number | undefined => {
  const v = params.get(name);
  if (v === null) return undefined;
  const n = Number(v);
  if (!Number.isInteger(n) || n < 1) throw new Error(`?${name}= must be a positive integer, got ${v}`);
  return n;
};
const admission = params.get("brickAdmission");
if (admission !== null && admission !== "0" && admission !== "1") throw new Error(`?brickAdmission= must be 0 or 1, got ${admission}`);
const constant = params.get("brickConstant");
if (constant !== null && constant !== "0" && constant !== "1") throw new Error(`?brickConstant= must be 0 or 1, got ${constant}`);
const BRICK_EXTRA = {
  ...(kernels !== null ? { brickKernels: kernels as BrickKernels } : {}),
  ...(params.get("brickStats") === "1" ? { brickMarkStats: true } : {}),
  ...(count("brickCapacity") !== undefined ? { brickCapacity: count("brickCapacity")! } : {}),
  ...(count("brickBudget") !== undefined ? { brickBudget: count("brickBudget")! } : {}),
  ...(admission !== null ? { brickAdmission: admission === "1" } : {}),
  ...(constant !== null ? { brickConstant: constant === "1" } : {}),
};

const band = params.get("band");
if (band !== null && band !== "base" && band !== "narrow" && band !== "mid") throw new Error(`?band= must be base, narrow or mid, got ${band}`);

/**
 * K3.2f-e2: `?band=narrow` (the internal `pyramidBand`: 'coarse-pyramid' reads level 0 only below lod 1). Applies with
 * the cache on or off.
 */
export const PYRAMID_BAND: "base" | "narrow" | "mid" = band === "narrow" || band === "mid" ? band : "base";

/** Spread into the `./three` `vdbSparseSource` options (internal `brickCache`, K3.2f-e `brickKernels` …). */
export function brickOptions(): { brickCache?: "f32" | "f16"; brickKernels?: BrickKernels; brickMarkStats?: boolean; brickCapacity?: number; brickBudget?: number; brickAdmission?: boolean; brickConstant?: boolean; pyramidBand?: "narrow" | "mid" } {
  return { ...(BRICK ? { brickCache: BRICK, ...BRICK_EXTRA } : {}), ...(PYRAMID_BAND !== "base" ? { pyramidBand: PYRAMID_BAND } : {}) };
}

/** The part of `./three`'s `VDBFrameRenderer` the warm-up reads (the core volume of a frame volume). */
interface CoreVolumeOf {
  coreVolumeOf(volume: never): { slot: { source: unknown } } | null;
}

function coreSources(frameRenderer: CoreVolumeOf, volumes: readonly unknown[]): VDBSparseSource[] {
  const out = new Set<VDBSparseSource>();
  for (const v of volumes) {
    const s = frameRenderer.coreVolumeOf(v as never)?.slot.source as { kind?: string } | undefined;
    if (s?.kind === "sparse") out.add(s as VDBSparseSource);
  }
  return [...out];
}

/** Draws `BRICK_WARM` frames with `render` (which must submit and wait), settling the core sparse sources after each. */
export async function brickWarm(render: () => Promise<unknown>, frameRenderer: CoreVolumeOf, volumes: readonly unknown[]): Promise<number> {
  for (let i = 0; i < BRICK_WARM; i++) {
    await render();
    for (const s of coreSources(frameRenderer, volumes)) await s.settled();
  }
  return BRICK_WARM;
}

/** The brick counters of the volumes' core sparse sources (null entries: a source without the cache). */
export function brickCounters(frameRenderer: CoreVolumeOf, volumes: readonly unknown[]): { mode: string | null; warm: number; sources: (VDBSparseBrickCounters | null)[] } {
  return { mode: BRICK, warm: BRICK_WARM, sources: coreSources(frameRenderer, volumes).map((s) => vdbSparseBrickCacheInfo(s)) };
}
