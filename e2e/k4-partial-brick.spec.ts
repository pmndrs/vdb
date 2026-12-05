import { expect, test, type Page } from "@playwright/test";

// K4.22a-c3: partial NanoVDB grids through the core sparse source's brick cache (examples/src/harness/k4-partial-brick.ts)
// on raw WebGPU. A synthetic blob streamed in leaf order (stand-in leaves past `arrived`) with a preview fallback:
// at each `arrived` the first probe's misses equal the uncached partial source bit for bit, and after warming every
// resident brick's sample equals the twin `nvdbPartialSampleCpu` mode 'brick' (f32 within 1e-5, f16 within
// vdbBrickHalfBound). The refill phase moves `arrived` past every leaf without an image change: the preview bricks must
// be refilled from the full grid. Each WGSL mutation must fail. Synthetic grids only: no fixtures, no skips.
const PAGE_URL = "/src/harness/k4-partial-brick.html";

interface Stage {
  phase: string;
  mode: string;
  arrived: number;
  leavesIn: number;
  fallback: boolean;
  coldMisses: number;
  coldBad: number;
  hits: number;
  brickBad: number;
  missBad: number;
  previewBricks: number;
  apronOnly: number;
  maxErr: number;
  warmRounds: number;
  counters: { misses: number; resident: number; dropped: number };
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  stages: Stage[];
  uncaptured: string[];
}

async function run(page: Page, query: string, timeout = 900_000): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K4_PARTIAL_BRICK__?: { done: boolean } }).__VDB_K4_PARTIAL_BRICK__?.done === true, undefined, { timeout });
  return (await page.evaluate(() => (window as { __VDB_K4_PARTIAL_BRICK__?: unknown }).__VDB_K4_PARTIAL_BRICK__)) as Result;
}

const bad = (s: Stage) => s.coldBad + s.brickBad + s.missBad;

test.describe.configure({ mode: "serial", timeout: 1_000_000 });

test("K4.22a-c3 partial grids through the brick cache: misses = the partial rule, bricks = the twin, preview bricks refill", async ({ page }) => {
  const r = await run(page, "");
  const detail = JSON.stringify(r, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  console.log(
    `k4-partial-brick (${r.adapter}):\n  ` +
      r.stages
        .map((s) => `${s.phase} ${s.mode} ${s.leavesIn * 100}%: cold misses ${s.coldMisses} bad ${s.coldBad}, hits ${s.hits} bad ${s.brickBad} (max ${s.maxErr.toFixed(3)}), miss bad ${s.missBad}, preview bricks ${s.previewBricks}, apron-only ${s.apronOnly}, warm ${s.warmRounds}, dropped ${s.counters.dropped}`)
        .join("\n  "),
  );
  expect(r.stages.map((s) => `${s.phase} ${s.mode} ${s.leavesIn}`), detail).toEqual([
    ...["f32", "f16"].flatMap((m) => [0, 0.25, 0.5, 0.75, 1].map((x) => `stream ${m} ${x}`)),
    ...["f32", "f16"].flatMap((m) => [0, 1].map((x) => `refill ${m} ${x}`)),
  ]);
  for (const s of r.stages) {
    const name = `${s.phase} ${s.mode} ${s.leavesIn}`;
    expect(bad(s), `${name}\n${detail}`).toBe(0);
    // The probe saw both paths: misses on the first event (nothing resident yet), then most samples on bricks. Later
    // events drop the volume's bricks and refill the marked pages in the same update (the observation in flight).
    if (s.leavesIn === 0) expect(s.coldMisses, `${name} cold\n${detail}`).toBeGreaterThan(0.5 * 1536);
    expect(s.hits, `${name} hits\n${detail}`).toBeGreaterThan(0.9 * 1536);
    expect(s.counters.misses, `${name} misses\n${detail}`).toBe(0);
  }
  const at = (phase: string, mode: string, x: number) => r.stages.find((s) => s.phase === phase && s.mode === mode && s.leavesIn === x)!;
  // Every event after the first dropped the volume's bricks (the refill phase: with no image change).
  for (const s of r.stages.filter((x) => x.leavesIn > 0)) {
    const prev = r.stages[r.stages.indexOf(s) - 1]!;
    expect(s.counters.dropped, `${s.phase} ${s.mode} ${s.leavesIn} dropped\n${detail}`).toBeGreaterThan(prev.counters.dropped);
  }
  for (const mode of ["f32", "f16"]) {
    // Bricks from the preview while leaves are missing (and the apron rule decided some), none once complete.
    expect(at("stream", mode, 0).previewBricks, detail).toBeGreaterThan(0.5 * 1536);
    expect(r.stages.filter((s) => s.phase === "stream" && s.mode === mode).reduce((n, s) => n + s.apronOnly, 0), detail).toBeGreaterThan(0);
    expect(at("stream", mode, 1).previewBricks, detail).toBe(0);
    // Refill: the bricks over leaves were the preview's (those over tiles only read the full grid), then none (no image change).
    expect(at("refill", mode, 0).previewBricks, detail).toBeGreaterThan(0.9 * at("refill", mode, 0).hits);
    expect(at("refill", mode, 1).previewBricks, detail).toBe(0);
  }
});

// Each mutation must fail the probe.
const MUTATIONS: [string, string][] = [
  ["wgsl-partial-apron", "f32"],
  ["wgsl-partial-miss", "f32"],
  ["wgsl-partial-texel", "f16"],
];
for (const [mutate, mode] of MUTATIONS) {
  test(`K4.22a-c3 fail-before: mutation '${mutate}' fails the probe`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&mode=${mode}&phase=stream&n=768`);
    const detail = JSON.stringify({ error: r.error, stages: r.stages.map((s) => ({ leavesIn: s.leavesIn, coldBad: s.coldBad, brickBad: s.brickBad, missBad: s.missBad })) }, null, 2);
    expect(r.error, detail).toBeUndefined();
    expect(r.stages.length, detail).toBe(5);
    expect(r.stages.some((s) => bad(s) > 0), detail).toBe(true);
  });
}
