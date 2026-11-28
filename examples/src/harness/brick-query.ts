/**
 * K3.2f: the brick-cache query of the `./three` harnesses (k3-frame, k3-timing, k6-scene, k3-frame-shadows), for the
 * k6-frames gate and the K6.T timing A/B:
 *
 * - `?brick=f32|f16` makes the sparse source with the internal `brickCache` option (default off);
 * - `?brickWarm=N` draws N frames before the harness's own ones, each followed by the core sources' settle (the marks
 *   readback lands, so the cache fills: a page read in frame k is resident from about frame k + 3). Default 6 with
 *   `?brick=`, else 0. A comparison with the cache off must use the same `brickWarm` (temporal history, AO jitter).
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

/** Spread into the `./three` `vdbSparseSource` options (internal `brickCache`). */
export function brickOptions(): { brickCache?: "f32" | "f16" } {
  return BRICK ? { brickCache: BRICK } : {};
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
