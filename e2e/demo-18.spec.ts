import { mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { collectErrors } from "./console-errors";

/**
 * Demo 18 — path-traced cloud (EX1f): a raw-WebGPU volumetric path tracer on the `majorant` profile
 * (`pool.buildMajorant`, `vdbMajorantInit` / `vdbMajorantNext`, `vdbSample`), public API only.
 *
 * Structural, no golden. Readback presentation (headless SwiftShader has no WebGPU canvas), a 64 × 36 image and the
 * committed-on-CI fog sphere, so it stays well under two minutes. `?test=1` runs the page's checks (checks.ts):
 *
 * - Beer-Lambert: ratio tracking and delta tracking along camera rays against exp(-∫ σ) from the tools' CPU sampler,
 *   with brick bounds and with the global bound;
 * - white furnace: albedo 1 under a uniform sky returns exactly the sky;
 * - bricks vs global: the same image within noise, and fewer density lookups with bricks (the point of the demo);
 * - `?mutate=majorant` (the bound halved) must FAIL the delta-tracking check: the checks can see a wrong tracker.
 *
 * Gates are statistical (CLAUDE.md "Statistical gates on batch means"): the pooled z-score of the image and a small
 * share of outliers, never a fixed k·σ per value.
 */
const DEMO = "/src/demos/18-path-traced-cloud/index.html";
const BASE = "presentation=readback&test=1&asset=sphere&panel=0";
const SHOTS = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "artifacts", "ex1f", "demo-18");

interface Agreement {
  count: number;
  meanAbsError: number;
  pooledZ: number;
  outliers: number;
}
interface Counters {
  steps: number;
  lookups: number;
  scatters: number;
  truncated: number;
}
interface State {
  ready: boolean;
  done?: boolean;
  error?: string;
  presentation: string;
  uncaptured: string[];
  info: {
    asset: string;
    gridType: string;
    bounds: string;
    hasBrickMajorant: boolean;
    majorantBuilt: boolean;
    majorantDims: number[] | null;
    size: number[];
    samples: number;
    counters: Counters | null;
    snapshot: { spread: number; mean: number[] } | null;
    checks: {
      samples: number;
      size: number[];
      beerLambert: Record<"bricks" | "global", { rays: number; ratio: Agreement; delta: Agreement; meanTransmittance: number }>;
      furnace: { mean: number; min: number; max: number; truncated: number };
      unbiased: Agreement & { meanBricks: number; meanGlobal: number };
      counters: Record<"bricks" | "global", Counters>;
    };
  };
}

test.use({ viewport: { width: 640, height: 360 } });
test.setTimeout(600_000);

async function open(page: Page, query: string, until: "done" | "ready"): Promise<State> {
  await page.goto(`${DEMO}?${query}`);
  await page.waitForFunction(
    (key) => {
      const s = (window as unknown as { __DEMO18__?: { error?: string; done?: boolean; ready?: boolean } }).__DEMO18__;
      return s?.error !== undefined || s?.[key] === true;
    },
    until,
    { timeout: 540_000 },
  );
  return (await page.evaluate(() => (window as unknown as { __DEMO18__: unknown }).__DEMO18__)) as State;
}

test.describe("demo 18 — path-traced cloud", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("the trackers match Beer-Lambert, conserve energy, and bricks equal the global bound with fewer lookups", async ({ page }) => {
    const errors = collectErrors(page);
    const state = await open(page, BASE, "done");
    mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, "sphere-readback.png") });
    const c = state.info.checks;
    console.log(`demo 18 checks: ${JSON.stringify(c)}`);
    const detail = JSON.stringify({ ...state, info: { ...state.info, snapshot: undefined } }, null, 2) + `\nerrors: ${errors.join("\n")}`;
    expect(state.error, detail).toBeUndefined();
    expect(state.presentation, detail).toBe("readback");
    expect(state.uncaptured, detail).toEqual([]);

    // the page: the sphere, GPU-built 8³ bricks, an image that is not flat
    expect(state.info.asset, detail).toBe("sphere");
    expect(state.info.bounds, detail).toBe("3");
    expect(state.info.hasBrickMajorant, detail).toBe(true);
    expect(state.info.majorantBuilt, detail).toBe(true);
    expect(state.info.majorantDims, detail).toEqual([13, 13, 13]); // ceil((101 + 2) / 8) cells per axis
    expect(state.info.snapshot!.spread, detail).toBeGreaterThan(20);

    // Beer-Lambert: both trackers, both bounds
    for (const bounds of ["bricks", "global"] as const) {
      const b = c.beerLambert[bounds];
      expect(b.rays, detail).toBeGreaterThanOrEqual(60);
      expect(b.meanTransmittance, detail).toBeGreaterThan(0.2); // the rays cross the sphere and miss it
      expect(b.meanTransmittance, detail).toBeLessThan(0.95);
      for (const tracker of ["ratio", "delta"] as const) {
        expect(Math.abs(b[tracker].pooledZ), `${bounds} ${tracker}\n${detail}`).toBeLessThan(4);
        expect(b[tracker].outliers, `${bounds} ${tracker}\n${detail}`).toBeLessThanOrEqual(0.03);
        expect(b[tracker].meanAbsError, `${bounds} ${tracker}\n${detail}`).toBeLessThan(0.05);
      }
    }

    // white furnace: every path that is not cut short returns exactly the sky
    expect(c.furnace.truncated, detail).toBeLessThan(1e-3);
    expect(Math.abs(c.furnace.mean - 1), detail).toBeLessThan(1e-3);
    expect(c.furnace.max, detail).toBeLessThanOrEqual(1 + 1e-5);

    // bricks vs global: the same expected image
    expect(Math.abs(c.unbiased.pooledZ), detail).toBeLessThan(4);
    expect(c.unbiased.outliers, detail).toBeLessThanOrEqual(0.02);
    expect(c.unbiased.meanBricks, detail).toBeGreaterThan(0.05);
    expect(Math.abs(c.unbiased.meanBricks / c.unbiased.meanGlobal - 1), detail).toBeLessThan(0.05);

    // the point of the demo: bricks step more often through their bounds and look the density up less
    expect(c.counters.bricks.steps, detail).toBeGreaterThan(c.counters.global.steps * 2);
    expect(c.counters.bricks.lookups, detail).toBeLessThan(c.counters.global.lookups * 0.9);
    expect(Math.abs(c.counters.bricks.scatters / c.counters.global.scatters - 1), detail).toBeLessThan(0.1);
    expect(errors, detail).toEqual([]);
  });

  test("fail-before: a halved bound breaks delta tracking and the checks see it", async ({ page }) => {
    const state = await open(page, `${BASE}&mutate=majorant`, "done");
    const c = state.info.checks;
    console.log(`demo 18 mutated: ${JSON.stringify({ beerLambert: c.beerLambert, unbiased: c.unbiased })}`);
    expect(state.error, JSON.stringify(state.error)).toBeUndefined();
    // too few tentative collisions: delta tracking lets too much light through
    expect(c.beerLambert.bricks.delta.pooledZ).toBeGreaterThan(6);
    expect(c.beerLambert.global.delta.pooledZ).toBeGreaterThan(6);
  });

  test("controls: the bounds switch rebuilds nothing but the bricks, the heat-map views draw", async ({ page }) => {
    await page.setViewportSize({ width: 1100, height: 620 });
    const errors = collectErrors(page);
    const state = await open(page, "presentation=readback&asset=sphere&size=64x36&spp=2", "ready");
    expect(state.error).toBeUndefined();
    expect(state.info.samples).toBe(2);
    expect(state.info.bounds).toBe("3");
    const version = (state.info as unknown as { poolVersion: number }).poolVersion;
    const bricks = state.info.counters!;

    const settle = async (expected: (i: State["info"]) => boolean): Promise<State> => {
      await expect
        .poll(async () => expected(((await page.evaluate(() => (window as unknown as { __DEMO18__: unknown }).__DEMO18__)) as State).info), { timeout: 120_000 })
        .toBe(true);
      return (await page.evaluate(() => (window as unknown as { __DEMO18__: unknown }).__DEMO18__)) as State;
    };

    // one global limit: no brick range, one step per ray, more lookups; the pool's buffer is the same object
    await page.selectOption("#ctl-bounds", "global");
    const global = await settle((i) => i.bounds === "global" && i.samples === 2);
    expect(global.info.hasBrickMajorant).toBe(false);
    expect(global.info.counters!.lookups).toBeGreaterThan(bricks.lookups);
    expect(global.info.counters!.steps).toBeLessThan(bricks.steps);
    expect((global.info as unknown as { poolVersion: number }).poolVersion).toBe(version);

    // back to bricks of another size, then a heat-map view
    await page.selectOption("#ctl-bounds", "4");
    const coarse = await settle((i) => i.bounds === "4" && i.samples === 2);
    expect(coarse.info.majorantDims).toEqual([7, 7, 7]);
    await page.selectOption("#ctl-view", "lookups");
    const heat = await settle((i) => (i as unknown as { view: string }).view === "lookups");
    await expect(page.getByTestId("stats")).toContainText("heat map");
    await expect(page.getByTestId("stats")).toContainText("density lookups");
    mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, "sphere-lookups-heat.png") });
    expect(heat.error).toBeUndefined();
    expect(heat.uncaptured).toEqual([]);
    expect(errors).toEqual([]);
  });
});
