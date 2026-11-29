import { expect, test } from "@playwright/test";
import { collectErrors } from "./console-errors";

// EX1a (#57): a default-constructed VDBVolumeMaterial draws a lit volume on a grid of any resolution and value
// range. No fixtures: the page (examples/src/harness/volume-defaults.ts) builds a 92 x 52 x 36 fog blob whose
// values reach 0.4, renders it with `{ jitter: false }` only, then checks the shader's mapping twice:
// - twin: the frame drawn with `densityScale` = the CPU twin's extinction (`vdbVolumeMarchScales`) equals it;
// - scale: the grid replaced in place by a copy with every value x 0.25 draws the same frame (the default
//   density refers to the grid's mean, read from the pool at each render).
// Fail-before: VDB_VOLUME_DEFAULTS_MUTATE=wgsl-longest | wgsl-reference | pin (each must fail this spec).
const PAGE_URL = "/src/harness/volume-defaults.html";
const MUTATE = process.env.VDB_VOLUME_DEFAULTS_MUTATE ?? "";

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  dims?: number[];
  longest?: number;
  uniforms?: Record<string, number>;
  rootAverage?: number;
  densityReference?: number;
  checks?: { extinction: number; twinMaxDiff: number; scaleMaxDiff: number; scaleReference: number };
  stats?: { covered: number; mean: number; p05: number; p95: number; clipped: number };
  uncaptured: string[];
}

async function run(page: import("@playwright/test").Page, query: string): Promise<{ r: Result; detail: string; errors: string[] }> {
  const errors = collectErrors(page);
  await page.goto(`${PAGE_URL}?w=320&h=240&${query}`);
  await page.waitForFunction(() => (window as { __VOLUME_DEFAULTS__?: { done: boolean } }).__VOLUME_DEFAULTS__?.done === true, undefined, {
    timeout: 220_000,
  });
  const r = (await page.evaluate(() => (window as { __VOLUME_DEFAULTS__?: unknown }).__VOLUME_DEFAULTS__)) as Result;
  return { r, detail: JSON.stringify({ ...r, errors }, null, 2), errors };
}

test.describe("VDBVolumeMaterial defaults (EX1a)", () => {
  test.setTimeout(240_000);

  test("a default-constructed material draws a lit volume; the shader's mapping matches its CPU twin", async ({ page }) => {
    const { r, detail, errors } = await run(page, `checks=1${MUTATE ? `&mutate=${MUTATE}` : ""}`);
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(r.dims, detail).toEqual([92, 52, 36]);
    // Nothing but `jitter: false` was passed: the defaults under test.
    expect(r.uniforms, detail).toMatchObject({ densityScale: 0, opticalDepth: 6, shadowReach: 0.3, sunIntensity: 16, ambient: 0.15 });
    // The reference density is the grid's mean (root average), far from 1 here.
    expect(r.rootAverage!, detail).toBeGreaterThan(0.1);
    expect(r.rootAverage!, detail).toBeLessThan(0.3);
    expect(r.densityReference, detail).toBe(r.rootAverage);

    // A lit volume: the blob covers the frame's middle, with a sun side and a shadow side, not clipped.
    expect(r.stats!.covered, detail).toBeGreaterThan(8_000);
    expect(r.stats!.p95 - r.stats!.p05, detail).toBeGreaterThan(0.3);
    expect(r.stats!.clipped, detail).toBeLessThan(0.01);

    // Twin: 6 optical depths across the 92-voxel side at the mean density, as an explicit per-voxel extinction.
    expect(r.checks!.extinction, detail).toBeCloseTo(6 / (92 * r.rootAverage!), 9);
    expect(r.checks!.twinMaxDiff, detail).toBeLessThanOrEqual(2);
    // Value range: the same field at a quarter of the values draws the same frame.
    expect(r.checks!.scaleReference, detail).toBeCloseTo(r.rootAverage! / 4, 6);
    expect(r.checks!.scaleMaxDiff, detail).toBeLessThanOrEqual(2);
    expect(errors, detail).toEqual([]);
    test.info().annotations.push({
      type: "volume-defaults",
      description: `${r.adapter}: p05 ${r.stats!.p05.toFixed(3)}, p95 ${r.stats!.p95.toFixed(3)}, twin ${r.checks!.twinMaxDiff}/255, scale ${r.checks!.scaleMaxDiff}/255`,
    });
  });

  test("0.1's explicit values still draw 0.1's flat frame", async ({ page }) => {
    // What the defaults replace (extinction 40 per index voxel, sun 3, a shadow ray of stepSize steps): the measure
    // above reads it as flat, so it tells the two looks apart.
    const { r, detail, errors } = await run(page, "densityScale=40&sunIntensity=3&shadowReach=0");
    expect(r.error, detail).toBeUndefined();
    expect(r.uniforms, detail).toMatchObject({ densityScale: 40, sunIntensity: 3, shadowReach: 0 });
    expect(r.stats!.covered, detail).toBeGreaterThan(8_000);
    expect(r.stats!.p95 - r.stats!.p05, detail).toBeLessThan(0.15);
    expect(errors, detail).toEqual([]);
  });
});
