import { expect, test, type Page } from "@playwright/test";

// K4.22a-c7: a partial grid's LODs on raw WebGPU against their CPU twins (examples/src/harness/k4-partial-lod.ts):
// the coarse pyramid a partial source builds (the partial rule per voxel in the base kernel; `nvdbPartialBoxPyramidCpu`,
// ≤ 1 f16 ulp) and the HDDA skip that never skips a cell that may read a missing leaf (`nvdbPartialSkipEmptyCpu`), for a
// FLOAT full grid and its FpN quantization with a FLOAT preview (2 + the field) as the fallback, `arrived` at none, 0,
// a quarter, mid-leaf and past the last leaf; and the 'node-average' density, whose leaf taps read the preview at a missing
// leaf's centre (`nvdbPartialNodeLodCpu`). Each WGSL mutation must fail the probe.
const PAGE_URL = "/src/harness/k4-partial-lod.html";

interface Compare {
  texels: number;
  over: number;
  maxUlp: number;
  preview: number;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  pyramid: { volume: string; pyramidMax: number; step: string; rebuilt: boolean; base: Compare; atlas: Compare | null }[];
  skip: { volume: string; lod: string; step: string; rays: number; over: number; moved: number }[];
  uncaptured: string[];
}

async function run(page: Page, query = ""): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K4_PARTIAL_LOD__?: { done: boolean } }).__VDB_K4_PARTIAL_LOD__?.done === true, undefined, { timeout: 400_000 });
  return (await page.evaluate(() => (window as { __VDB_K4_PARTIAL_LOD__?: unknown }).__VDB_K4_PARTIAL_LOD__)) as Result;
}

const overOf = (r: Result) => r.pyramid.reduce((n, s) => n + s.base.over + (s.atlas?.over ?? 0), 0) + r.skip.reduce((n, s) => n + s.over, 0);

test.describe.configure({ timeout: 500_000 });

test("K4.22a-c7 partial pyramid, HDDA skip and node averages = CPU twins (FLOAT + FpN, none / 0 / a quarter / mid-leaf / past the end)", async ({ page }) => {
  const r = await run(page);
  const detail = JSON.stringify(r, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  expect(r.pyramid.length, detail).toBe(2 * 2 * 5);
  expect(r.skip.length, detail).toBe(2 * 3 * 5); // skip none, skip node-average (dilated), node-average density
  expect(overOf(r), detail).toBe(0);
  for (const s of r.pyramid) {
    expect(s.rebuilt, `${s.volume} ${s.step}`).toBe(true);
    // The preview (>= 1.5) shows in the pyramid exactly while leaves are missing.
    const missing = s.step !== "no fallback" && s.step !== "past the end";
    if (missing) expect(s.base.preview, `${s.volume} @${s.pyramidMax} ${s.step}`).toBeGreaterThan(0);
    else expect(s.base.preview, `${s.volume} @${s.pyramidMax} ${s.step}`).toBe(0);
  }
  // The missing-leaf rule moves skip spans while leaves are missing, and not otherwise.
  for (const s of r.skip) {
    const missing = s.step !== "no fallback" && s.step !== "past the end";
    if (missing) expect(s.moved, `${s.volume} ${s.lod} ${s.step}`).toBeGreaterThan(0);
    else expect(s.moved, `${s.volume} ${s.lod} ${s.step}`).toBe(0);
  }
});

for (const mutate of ["wgsl-pyr-never", "wgsl-pyr-compare", "wgsl-pyr-tile", "wgsl-pyr-affine", "wgsl-skip-never", "wgsl-skip-near", "wgsl-skip-dilate", "wgsl-na-never", "wgsl-na-centre"]) {
  test(`K4.22a-c7 fail-before: mutation '${mutate}' fails the probe`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&rays=256`);
    const detail = JSON.stringify({ error: r.error, pyramid: r.pyramid.map((s) => [s.volume, s.pyramidMax, s.step, s.base.over, s.atlas?.over]), skip: r.skip.map((s) => [s.volume, s.lod, s.step, s.over]) });
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(overOf(r), detail).toBeGreaterThan(0);
  });
}
