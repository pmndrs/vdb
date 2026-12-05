import { expect, test, type Page } from "@playwright/test";
import { existsSync } from "node:fs";

// K4.22a-c (#23) design step 5: the end-to-end stream probe (examples/src/harness/k4-partial-stream.ts). The sphere fog
// fixture (FLOAT, FpN, Fp8, Half) as a coarse-first `.nvdb` (codec NONE, ZIP, BLOSC) streamed one chunk at a time through
// `vdbStreamCoarseFirst`'s partial mode into two core sparse sources (plain and `brickCache: 'f32'`): at every partial
// event the GPU density equals the twin `nvdbPartialSampleCpu` (fed the COMPLETE grid: no stand-in may be read), the
// cached source's misses equal the plain source and its warm bricks the twin's 'brick' mode, and samples whose taps sit
// in a missing leaf read the preview (2 + F, recognisable). Each host-side mutation must fail.
const PAGE_URL = "/src/harness/k4-partial-stream.html";
const FIXTURE = "fixtures/primitives/sphere_fog_float.nvdb";

interface EventRow {
  case: string;
  first: boolean;
  complete: boolean;
  arrived: number;
  leavesArrived: number;
  leafCount: number;
  n: number;
  fallback: number;
  previewExpect: number;
  previewSeen: number;
  treeBad: number;
  maxErr: number;
  coldMisses: number;
  coldBad: number;
  hits: number;
  brickBad: number;
  missBad: number;
  warmRounds: number;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  cases: { case: string; fileBytes: number; chunk: number; leafCount: number; events: number; probed: number; merged: number }[];
  events: EventRow[];
  uncaptured: string[];
}

async function run(page: Page, query: string, timeout = 1_500_000): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K4_PARTIAL_STREAM__?: { done: boolean } }).__VDB_K4_PARTIAL_STREAM__?.done === true, undefined, { timeout });
  return (await page.evaluate(() => (window as { __VDB_K4_PARTIAL_STREAM__?: unknown }).__VDB_K4_PARTIAL_STREAM__)) as Result;
}

const bad = (e: EventRow) => e.treeBad + e.coldBad + e.brickBad + e.missBad;

test.describe.configure({ mode: "serial", timeout: 1_600_000 });
test.skip(!existsSync(FIXTURE), `${FIXTURE} is git-ignored: pnpm fixtures:bake`);

test("K4.22a-c stream probe: every partial event of NONE / ZIP / BLOSC, FLOAT / FpN / Fp8 / Half equals the twin", async ({ page }) => {
  const r = await run(page, "");
  const detail = JSON.stringify({ ...r, events: r.events.filter((e) => bad(e) > 0).slice(0, 4) }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  console.log(
    `k4-partial-stream (${r.adapter}):\n  ` +
      r.cases.map((c) => `${c.case}: ${c.fileBytes} B in ${c.chunk} B chunks, ${c.leafCount} leaves, ${c.events} events (${c.probed} probed, ${c.merged} merged)`).join("\n  ") +
      "\n  " +
      r.events
        .map((e) => `${e.case} ${e.complete ? "complete" : e.first ? "first" : "step"} ${e.leavesArrived}/${e.leafCount}: fallback ${e.fallback} seen ${e.previewSeen}, tree bad ${e.treeBad} (max ${e.maxErr.toFixed(3)}), cold misses ${e.coldMisses} bad ${e.coldBad}, hits ${e.hits} bad ${e.brickBad}, miss bad ${e.missBad}, warm ${e.warmRounds}`)
        .join("\n  "),
  );
  expect(r.cases.map((c) => c.case)).toEqual(["float-none", "float-zip", "float-blosc", "fpn-none", "fpn-zip", "fpn-blosc", "fp8-none", "half-none"]);
  for (const c of r.cases) {
    const events = r.events.filter((e) => e.case === c.case);
    // One probe per event (no two in one push). BLOSC decodes per 1 MiB Blosc block (typesize 4 x 2^18) and the
    // sphere's 8 upper nodes fill the first 2.4 MB: float-blosc has ONE partial step (at 331 of 788 leaves), fpn-blosc
    // none (its 0.45 MB of leaves sit in the last block), so only NONE / ZIP get the step gates.
    expect(c.merged, c.case).toBe(0);
    if (c.case === "fpn-blosc") {
      expect(events.length, c.case).toBe(0);
      continue;
    }
    expect(events[0]!.first, c.case).toBe(true);
    expect(events.at(-1)!.complete, c.case).toBe(true);
    expect(events.length, c.case).toBeGreaterThanOrEqual(c.case === "float-blosc" ? 2 : 6);
    // Mid-stream steps send samples to the preview, and the GPU reads the preview there.
    const mid = events.filter((e) => !e.complete);
    expect(mid.some((e) => e.fallback > 50), c.case).toBe(true);
    for (const e of mid) expect(e.previewSeen, `${c.case} ${e.leavesArrived}`).toBe(e.previewExpect);
    expect(mid.every((e) => e.previewExpect > 100), c.case).toBe(true);
    expect(events.at(-1)!.fallback, c.case).toBe(0);
  }
  expect(r.events.filter((e) => bad(e) > 0), detail).toEqual([]);
  expect(r.events.reduce((s, e) => s + e.hits, 0)).toBeGreaterThan(1000);
});

for (const mutate of ["fallback", "range", "arrived"]) {
  test(`K4.22a-c stream probe mutation '${mutate}' fails`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&cases=float-none,fpn-zip`);
    expect(r.error).toBeUndefined();
    const total = r.events.reduce((s, e) => s + bad(e), 0);
    console.log(`mutation ${mutate}: ${total} bad samples over ${r.events.length} events (${r.events.map(bad).join(" ")})`);
    expect(total).toBeGreaterThan(0);
  });
}
