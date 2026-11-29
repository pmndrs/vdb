import { expect, test, type Page } from "@playwright/test";
import { collectErrors } from "./console-errors";

// K3.2f-c: the moving-camera scene of the timing harness (k3-timing `?orbit=`, examples/src/harness/k3-orbit.ts), the
// scene K3.2f-a times the brick cache's warm-up and its hit / miss divergence on. No timing is taken (D25, D38): this checks
// that the scene is deterministic and paired and that its counter report behaves, on SwiftShader with the committed CC0
// cloud (no fixtures, no skips).
//
// - The path: orbit frame n sits at 10° · min(n, 6) in the tree, brick f32 and brick f16 runs alike (a function of n,
//   not of wall time), and a still camera at 60° draws orbit frame 6's and 14's image byte for byte (no history).
// - The image: brick f32 = tree byte for byte at frames 1, 6 and 14; brick f16 within 1/255 (V198's bound on SwiftShader).
// - The counters: after `brickWarm` still frames the cache has no miss; the first frames' observations (the still
//   window) have none either; the camera's first move (frame 1) shows as misses at the first observation whose window
//   holds it (frame 4 or 5: a page read first in frame k is resident from frame k + 3 or k + 4, Traps); misses end by
//   frame 6 + 4 once the camera holds and stay 0; fills add up (Σ fills = the fills total's growth, resident follows).
// - The timed path (no `orbitCheck`): one core update per orbit frame and a GPU time per frame when the adapter has
//   timestamp-query (SwiftShader's numbers are not timings and are not read).
// - Fail-before: `?mutate=orbit-still` (the camera never moves: no miss spike), `?mutate=counters-lag` (each frame
//   reports the counters read before its update: the misses run past the hold) and `?mutate=orbit-wall` (the angle
//   follows wall time: the path and the tree image change) fail the gate.
const QUERY =
  "asset=cloud04&source=sparse&lod=none&lighting=volume&w=160&h=90&froxels=64x64x16&substeps=16&shadowSteps=16&dist=0.3&brickWarm=8&orbit=10&orbitMove=6&warmup=4&frames=10&orbitCheck=1&orbitImages=1,6,14";
const MOVE = 6;
const LAST = 14;
const IMAGES = ["1", "6", "14"];

interface Counters {
  marked: number;
  misses: number;
  overflow: number;
  fills: number;
  resident: number;
  capacity: number;
  pages: number;
  fillsTotal: number;
  evictions: number;
  observations: number;
  applied: boolean;
}
interface Frame {
  n: number;
  angle: number;
  measured: boolean;
  coreMs: number | null;
  wallMs: number | null;
  updates: number | null;
  brick: Counters | null;
}
interface Result {
  done: boolean;
  error?: string;
  timestampQuery?: boolean;
  uncaptured: string[];
  warnings: string[];
  orbit?: { before: Counters | null; frames: Frame[]; measured: { frames: number; fillsPerFrame: number | null; missesPerFrame: number | null }; images?: Record<string, string> };
}

async function run(page: Page, query: string): Promise<Result & { errors: string[] }> {
  const errors = collectErrors(page);
  await page.goto(`/src/harness/k3-timing.html?${query}`);
  await page.waitForFunction(() => (window as { __VDB_K3_TIMING__?: { done: boolean } }).__VDB_K3_TIMING__?.done === true, undefined, { timeout: 900_000 });
  const r = (await page.evaluate(() => (window as { __VDB_K3_TIMING__?: unknown }).__VDB_K3_TIMING__)) as Result;
  return { ...r, errors };
}

const bytes = (b64: string) => Buffer.from(b64, "base64");
/** Bytes differing and the largest difference of two RGBA8 images. */
function diff(a: string, b: string): { differ: number; max: number } {
  const x = bytes(a);
  const y = bytes(b);
  if (x.length !== y.length) return { differ: x.length, max: 255 };
  let differ = 0;
  let max = 0;
  for (let i = 0; i < x.length; i++) {
    const d = Math.abs(x[i]! - y[i]!);
    if (d) differ++;
    max = Math.max(max, d);
  }
  return { differ, max };
}

/** The path gate of one run: frames 1…LAST at 10° · min(n, MOVE), measured after `warmup` (4). */
function pathFailures(r: Result, name: string): string[] {
  const out: string[] = [];
  if (r.error) out.push(`${name}: error ${r.error.split("\n")[0]}`);
  const f = r.orbit?.frames ?? [];
  if (f.map((x) => x.n).join() !== Array.from({ length: LAST }, (_, i) => i + 1).join()) out.push(`${name}: frames ${f.map((x) => x.n).join()}`);
  for (const x of f) {
    if (x.angle !== 10 * Math.min(x.n, MOVE)) out.push(`${name}: frame ${x.n} at ${x.angle}°`);
    if (x.measured !== x.n > 4) out.push(`${name}: frame ${x.n} measured ${x.measured}`);
  }
  return out;
}

/** The counter gate of one brick run (see the header). */
function counterFailures(r: Result, name: string): string[] {
  const out: string[] = [];
  const before = r.orbit?.before;
  const f = r.orbit?.frames ?? [];
  if (!before) return [`${name}: no counters`];
  if (before.misses !== 0 || before.resident === 0) out.push(`${name}: not warm before the orbit (${JSON.stringify(before)})`);
  const missed = f.filter((x) => x.brick!.applied && x.brick!.misses > 0).map((x) => x.n);
  // the still window: observations applied before the first move's marks can be out
  for (const x of f) if (x.n <= 3 && x.brick!.misses !== 0) out.push(`${name}: misses at frame ${x.n} before the move's marks are out`);
  const firstApplied = f.find((x) => x.n >= 4 && x.brick!.applied)?.n;
  if (firstApplied === undefined || firstApplied > 5) out.push(`${name}: no observation applied at frame 4 or 5`);
  else if (missed[0] !== firstApplied) out.push(`${name}: the move's misses show at frame ${missed[0]}, expected ${firstApplied} (k + 3 / k + 4)`);
  // the camera holds after frame MOVE: its last new pages are applied by MOVE + 4, then no miss
  const late = missed.filter((n) => n > MOVE + 4);
  if (late.length) out.push(`${name}: misses after the camera held, at frames ${late.join()}`);
  if (!f.some((x) => x.n > MOVE + 4 && x.brick!.applied)) out.push(`${name}: no observation after the hold`);
  // fills add up, resident follows (fills − evictions), every applied miss filled (the budget and capacity suffice here)
  let sum = 0;
  for (const x of f) {
    const b = x.brick!;
    sum += b.fills;
    if (b.applied && b.fills !== b.misses - b.overflow) out.push(`${name}: frame ${x.n} fills ${b.fills}, misses ${b.misses}, overflow ${b.overflow}`);
    if (!b.applied && b.fills !== 0) out.push(`${name}: frame ${x.n} fills without an observation`);
  }
  const last = f[f.length - 1]?.brick;
  if (!last || sum !== last.fillsTotal - before.fillsTotal) out.push(`${name}: Σ fills ${sum} vs total ${last?.fillsTotal} − ${before.fillsTotal}`);
  if (!last || last.resident !== before.resident + sum - (last.evictions - before.evictions)) out.push(`${name}: resident ${last?.resident} vs ${before.resident} + ${sum} − evictions`);
  if (missed.length < 2) out.push(`${name}: the move added misses at ${missed.length} observations (want ≥ 2)`);
  return out;
}

/** The image gate of a brick run against the tree run (`maxDiff` 0: byte for byte). */
function imageFailures(r: Result, tree: Result, name: string, maxDiff: number): string[] {
  const out: string[] = [];
  for (const k of IMAGES) {
    const a = r.orbit?.images?.[k];
    const b = tree.orbit?.images?.[k];
    if (!a || !b) {
      out.push(`${name}: no image at frame ${k}`);
      continue;
    }
    const d = diff(a, b);
    if (d.max > maxDiff) out.push(`${name}: frame ${k} ${d.differ} bytes differ from the tree's, max ${d.max}`);
  }
  return out;
}

test.describe.configure({ mode: "serial", timeout: 1_200_000 });

const runs: Record<string, Result> = {};

test("K3.2f-c orbit: paired path, f32 = tree byte for byte, f16 within 1/255, counters spike on a move and settle", async ({ page }) => {
  for (const [name, brick] of [["tree", "off"], ["f32", "f32"], ["f16", "f16"]] as const) {
    const r = await run(page, `${QUERY}&brick=${brick}`);
    expect(r.errors, name).toEqual([]);
    expect(r.uncaptured, name).toEqual([]);
    expect(r.warnings, name).toEqual([]);
    runs[name] = r;
  }
  // a still camera at orbit frame 6's angle (the frames before it are never drawn)
  const still = await run(page, `${QUERY.replace("orbit=10&orbitMove=6&warmup=4&frames=10", "orbit=0&orbitStart=60&warmup=0&frames=1").replace("orbitImages=1,6,14", "orbitImages=1")}&brick=off`);
  expect(still.error).toBeUndefined();
  const summary = Object.fromEntries(
    Object.entries(runs).map(([k, r]) => [k, { before: r.orbit?.before && { resident: r.orbit.before.resident, pages: r.orbit.before.pages }, missesAt: r.orbit?.frames.filter((x) => x.brick?.applied && x.brick.misses > 0).map((x) => `${x.n}:${x.brick!.misses}`), measured: r.orbit?.measured }]),
  );
  console.log(`[k3-orbit] ${JSON.stringify(summary)}`);
  const failures = [
    ...pathFailures(runs.tree!, "tree"),
    ...pathFailures(runs.f32!, "f32"),
    ...pathFailures(runs.f16!, "f16"),
    ...counterFailures(runs.f32!, "f32"),
    ...counterFailures(runs.f16!, "f16"),
    ...imageFailures(runs.f32!, runs.tree!, "f32", 0),
    ...imageFailures(runs.f16!, runs.tree!, "f16", 1),
  ];
  for (const k of ["6", "14"]) {
    const d = diff(still.orbit!.images!["1"]!, runs.tree!.orbit!.images![k]!);
    if (d.differ) failures.push(`a still camera at 60° differs from orbit frame ${k} (${d.differ} bytes, max ${d.max})`);
  }
  expect(runs.tree!.orbit!.frames.every((x) => x.brick === null)).toBe(true);
  expect(failures).toEqual([]);
});

test("K3.2f-c orbit: the timed path records one core update and a time per frame", async ({ page }) => {
  const r = await run(page, "asset=cloud04&source=sparse&lod=none&lighting=volume&w=160&h=90&froxels=64x64x16&substeps=16&shadowSteps=16&dist=0.3&brickWarm=8&brick=f32&orbit=5&warmup=2&frames=4");
  const d = JSON.stringify({ error: r.error, timestampQuery: r.timestampQuery, measured: r.orbit?.measured, frames: r.orbit?.frames.map((x) => ({ n: x.n, updates: x.updates, core: x.coreMs !== null, wall: x.wallMs !== null })) });
  expect(r.error, d).toBeUndefined();
  expect(r.errors, d).toEqual([]);
  expect(r.uncaptured, d).toEqual([]);
  const f = r.orbit!.frames;
  expect(f.map((x) => x.n), d).toEqual([1, 2, 3, 4, 5, 6]);
  expect(r.orbit!.measured.frames, d).toBe(4);
  expect(r.orbit!.images, d).toBeUndefined();
  for (const x of f) {
    expect(x.wallMs !== null && Number.isFinite(x.wallMs), d).toBe(true);
    expect(x.brick, d).not.toBeNull();
    if (r.timestampQuery) {
      expect(x.updates, d).toBe(1);
      expect(Number.isFinite(x.coreMs) && x.coreMs! >= 0, d).toBe(true);
    } else expect(x.coreMs, d).toBeNull();
  }
});

test("K3.2f-c fail-before: a camera that never moves fails the counter gate", async ({ page }) => {
  const r = await run(page, `${QUERY}&brick=f32&mutate=orbit-still`);
  expect(r.error).toBeUndefined();
  const failures = [...pathFailures(r, "f32 still"), ...counterFailures(r, "f32 still")];
  console.log(`[k3-orbit] orbit-still: ${JSON.stringify(failures)}`);
  expect(counterFailures(r, "f32 still").length).toBeGreaterThan(0);
});

test("K3.2f-c fail-before: counters reported one frame late fail the counter gate", async ({ page }) => {
  const r = await run(page, `${QUERY}&brick=f32&mutate=counters-lag`);
  expect(r.error).toBeUndefined();
  const failures = counterFailures(r, "f32 lag");
  console.log(`[k3-orbit] counters-lag: ${JSON.stringify(failures)}`);
  expect(pathFailures(r, "f32 lag")).toEqual([]);
  expect(failures.length).toBeGreaterThan(0);
});

test("K3.2f-c fail-before: an angle from wall time fails the path and image gates", async ({ page }) => {
  // the reference tree run of the first test (run here when this test runs alone)
  const tree = runs.tree ?? (await run(page, `${QUERY}&brick=off`));
  const r = await run(page, `${QUERY}&brick=off&mutate=orbit-wall`);
  expect(r.error).toBeUndefined();
  const path = pathFailures(r, "tree wall");
  const image = imageFailures(r, tree, "tree wall", 0);
  console.log(`[k3-orbit] orbit-wall: ${path.length} path, ${image.length} image failures`);
  expect(path.length).toBeGreaterThan(0);
  expect(image.length).toBeGreaterThan(0);
});
