import { expect, test, type Page } from "@playwright/test";

// K4.22a-c2: the core sparse source's partial-grid rule (`partial: true`, no brick cache) on raw WebGPU against the
// CPU twin `nvdbPartialSampleCpu` (examples/src/harness/k4-partial.ts). Two volumes (a FLOAT full grid and its FpN
// quantization) with a coarser FLOAT preview as the fallback; `arrived` at none, 0, several leaf starts, mid-leaf and
// past the last leaf; N index positions per volume (half straddling leaf faces) through `vdbSrcPartialLevel0` and
// `vdbSrcDensity`. Moving `arrived` builds no shader module or pipeline. Each WGSL mutation must fail the probe.
const PAGE_URL = "/src/harness/k4-partial.html";

interface Stat {
  count: number;
  over: number;
  fallback: number;
  maxAbs: number;
}

interface Step {
  name: string;
  volume: string;
  arrived: number | null;
  rule: Stat;
  density: Stat;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  steps: Step[];
  builds: number;
  uncaptured: string[];
}

async function run(page: Page, query = ""): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K4_PARTIAL__?: { done: boolean } }).__VDB_K4_PARTIAL__?.done === true, undefined, { timeout: 400_000 });
  return (await page.evaluate(() => (window as { __VDB_K4_PARTIAL__?: unknown }).__VDB_K4_PARTIAL__)) as Result;
}

const overOf = (r: Result) => r.steps.reduce((n, s) => n + s.rule.over + s.density.over, 0);

test.describe.configure({ timeout: 500_000 });

for (const query of ["", "?fast=0&cache=0"]) {
  test(`K4.22a-c2 partial rule = CPU twin (FLOAT + FpN, 7 arrived values + none, 4 interior leaf starts)${query}`, async ({ page }) => {
    const r = await run(page, query);
    const detail = JSON.stringify(r, null, 2);
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(r.steps.length, detail).toBe(24);
    expect(overOf(r), detail).toBe(0);
    expect(r.builds, detail).toBe(0);
    for (const s of r.steps) expect(s.rule.count, detail).toBeGreaterThanOrEqual(1024);
    // Both paths are exercised where they should be: none and past the last leaf read only the full grid; 0, the
    // leaf starts and mid-leaf read both.
    for (const volume of ["float", "fpn"]) {
      const steps = r.steps.filter((s) => s.volume === volume);
      expect(steps[0]!.rule.fallback, detail).toBe(0); // no fallback
      expect(steps[7]!.rule.fallback, detail).toBe(0); // past the last leaf
      for (const s of steps.slice(1, 7).concat(steps.slice(8))) {
        expect(s.rule.fallback, `${volume} ${s.name}\n${detail}`).toBeGreaterThan(0);
        expect(s.rule.fallback, `${volume} ${s.name}\n${detail}`).toBeLessThan(s.rule.count);
      }
    }
  });
}

for (const mutate of ["wgsl-compare", "wgsl-tap", "wgsl-affine", "wgsl-affine-grid", "wgsl-helper-node", "wgsl-tile-arrived", "wgsl-never"]) {
  test(`K4.22a-c2 fail-before: mutation '${mutate}' fails the probe`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&n=512`);
    const detail = JSON.stringify({ error: r.error, steps: r.steps.map((s) => [s.volume, s.name, s.rule.over, s.density.over]) });
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(overOf(r), detail).toBeGreaterThan(0);
  });
}
