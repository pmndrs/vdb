import { expect, test, type Page } from "@playwright/test";
import { collectErrors } from "./console-errors";

/**
 * Demo 14 — point grids. The light `sphere_points.vdb` (9,802 points) keeps the runtime low; the 9.5 M-point
 * waterfall is a hardware showcase and isn't fetched here. The sphere must decode in the worker, draw in readback
 * presentation with no WebGPU validation error, and colour, size and density changes must change the image.
 * Demo 14 loads nothing from `fixtures/gallery/`; the test runs with `?gallery=0` and without it.
 */
const DEMO = "/src/demos/14-points/index.html";
const BASE = "presentation=readback&still=1&model=sphere";

interface Snapshot {
  width: number;
  height: number;
  mean: [number, number, number];
  thumb: number[];
}

test.use({ viewport: { width: 480, height: 320 } });
test.setTimeout(240_000);

async function settle(page: Page, n = 3): Promise<Snapshot> {
  const from = await page.evaluate(() => window.__DEMO14__!.frames);
  await page.waitForFunction(([f, k]) => window.__DEMO14__!.error !== undefined || window.__DEMO14__!.frames >= f + k, [from, n] as const, { timeout: 120_000 });
  expect((await page.evaluate(() => window.__DEMO14__!)).error).toBeUndefined();
  return (await page.evaluate(() => window.__DEMO14_API__!.capture()))!;
}

const thumbDiff = (a: Snapshot, b: Snapshot): number => a.thumb.reduce((s, v, i) => s + Math.abs(v - b.thumb[i]!), 0) / a.thumb.length;

test.describe("demo 14 — point grids", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  for (const gallery of ["gallery=0", "gallery=1"]) {
    test(`sphere_points (${gallery}): decodes, draws, controls change the image, no validation errors`, async ({ page }) => {
      const errors = collectErrors(page);
      const probe = await page.request.head("/fixtures/vdb-samples/sphere_points.vdb");
      test.skip(!probe.ok(), "fixtures/vdb-samples/sphere_points.vdb missing (copied from a mjurczyk/openvdb clone)");
      await page.goto(`${DEMO}?${BASE}&${gallery}`);
      await page.waitForFunction(() => window.__DEMO14__?.error !== undefined || window.__DEMO14__?.ready === true, undefined, { timeout: 120_000 });
      const state = (await page.evaluate(() => window.__DEMO14__))!;
      const detail = () => JSON.stringify({ state, errors }, null, 2);
      expect(state.error, detail()).toBeUndefined();
      expect(state.presentation).toBe("readback");
      expect(state.info.model).toBe("sphere");
      expect(state.info.count, detail()).toBe(9_802);
      expect(state.info.drawn, detail()).toBe(9_802);

      const base = await settle(page, 1);
      expect(base.width * base.height).toBe(480 * 320);
      const covered = await page.evaluate(() => window.__DEMO14_API__!.coverage());
      expect(covered, detail()).toBeGreaterThan(480 * 320 * 0.1);
      expect(covered, detail()).toBeLessThan(480 * 320 * 0.9);

      await page.selectOption("#ctl-color", "uniform");
      const uniform = await settle(page);
      await page.locator("#ctl-size").fill("2.5");
      const big = await settle(page);
      const coveredBig = await page.evaluate(() => window.__DEMO14_API__!.coverage());
      await page.selectOption("#ctl-density", "10");
      const sparse = await settle(page);
      const drawn10 = (await page.evaluate(() => window.__DEMO14__!.info.drawn)) as number;
      const coveredSparse = await page.evaluate(() => window.__DEMO14_API__!.coverage());
      const d = { color: thumbDiff(base, uniform), size: thumbDiff(uniform, big), density: thumbDiff(big, sparse), covered, coveredBig, coveredSparse, drawn10 };
      console.log(`demo 14: ${JSON.stringify(d)}`);
      expect(d.color, detail()).toBeGreaterThan(1);
      expect(d.size, detail()).toBeGreaterThan(1);
      expect(d.density, detail()).toBeGreaterThan(1);
      expect(coveredBig, detail()).toBeGreaterThan(covered);
      // Every 10th point (981 of 9,802), each drawn larger by cbrt(10) so the sphere still reads.
      expect(drawn10).toBe(981);
      expect(coveredSparse, detail()).toBeGreaterThan(480 * 320 * 0.1);

      const after = (await page.evaluate(() => window.__DEMO14__))!;
      expect(after.uncaptured, detail()).toEqual([]);
      expect(errors, detail()).toEqual([]);
    });
  }
});

test.describe("demo 14 — .wvdb points streamed LOD by LOD (G14b)", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("sphere_points.wvdb: the coarse LOD draws before the download ends, then every point", async ({ page }) => {
    const errors = collectErrors(page);
    const probe = await page.request.head("/fixtures/generated/sphere_points.wvdb");
    test.skip(!probe.ok(), "fixtures/generated/sphere_points.wvdb missing (pnpm build && pnpm fixtures:points-wvdb)");
    // One KiB per frame: the ~100 KiB file arrives over ~100 frames, so the LODs show one after another.
    await page.goto(`${DEMO}?${BASE}&gallery=0&source=wvdb&stream=1`);
    await page.waitForFunction(() => window.__DEMO14__?.error !== undefined || window.__DEMO14__?.ready === true, undefined, { timeout: 180_000 });
    const state = (await page.evaluate(() => window.__DEMO14__))!;
    const detail = () => JSON.stringify({ state, errors }, null, 2);
    expect(state.error, detail()).toBeUndefined();
    expect(state.info.source, detail()).toBe("wvdb");
    expect(state.info.count, detail()).toBe(9_802);
    expect(state.info.drawn, detail()).toBe(9_802);
    const stream = state.info.stream as {
      total: number;
      received: number;
      events: number;
      firstDraw: { bytes: number; points: number };
      framesBeforeEnd: number;
      lods: number[];
      done: boolean;
    };
    console.log(`demo 14 wvdb: ${JSON.stringify(stream)}`);
    expect(stream.done).toBe(true);
    expect(stream.received).toBe(stream.total);
    // His §3.5 order: LOD 0 every 64th point (154), LOD 1 every 8th but those (1,072), LOD 2 the rest (8,576).
    expect(stream.lods).toEqual([154, 1_072, 8_576]);
    // The coarse LOD was drawn early and stayed on screen while the rest downloaded.
    expect(stream.firstDraw.points, detail()).toBeGreaterThan(0);
    expect(stream.firstDraw.bytes, detail()).toBeLessThan(stream.total / 4);
    expect(stream.framesBeforeEnd, detail()).toBeGreaterThan(10);
    expect(stream.events, detail()).toBeGreaterThanOrEqual(3);

    const snap = await settle(page, 1);
    expect(snap.width * snap.height).toBe(480 * 320);
    const covered = await page.evaluate(() => window.__DEMO14_API__!.coverage());
    expect(covered, detail()).toBeGreaterThan(480 * 320 * 0.1);
    expect(covered, detail()).toBeLessThan(480 * 320 * 0.9);
    const after = (await page.evaluate(() => window.__DEMO14__))!;
    expect(after.uncaptured, detail()).toEqual([]);
    expect(errors, detail()).toEqual([]);
  });
});

test.describe("demo 14 — .wvdb baked in the page (G14b-a)", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("sphere_points.vdb baked to .wvdb in a worker streams the same LODs as the bake script's file", async ({ page }) => {
    const errors = collectErrors(page);
    const probe = await page.request.head("/fixtures/vdb-samples/sphere_points.vdb");
    test.skip(!probe.ok(), "fixtures/vdb-samples/sphere_points.vdb missing (copied from a mjurczyk/openvdb clone)");
    // ?bake=1: bake in the page even where fixtures/generated/sphere_points.wvdb exists (the hosted site has none).
    await page.goto(`${DEMO}?${BASE}&gallery=0&source=wvdb&bake=1&stream=1`);
    await page.waitForFunction(() => window.__DEMO14__?.error !== undefined || window.__DEMO14__?.ready === true, undefined, { timeout: 180_000 });
    const state = (await page.evaluate(() => window.__DEMO14__))!;
    const detail = () => JSON.stringify({ state, errors }, null, 2);
    expect(state.error, detail()).toBeUndefined();
    expect(state.info.source, detail()).toBe("wvdb");
    expect(state.info.count, detail()).toBe(9_802);
    expect(state.info.drawn, detail()).toBe(9_802);
    const stream = state.info.stream as { from: string; fnv1a: number; total: number; received: number; firstDraw: { bytes: number; points: number }; framesBeforeEnd: number; lods: number[]; done: boolean };
    console.log(`demo 14 page bake: ${JSON.stringify(stream)}`);
    expect(stream.from).toBe("page-bake");
    expect(stream.done).toBe(true);
    expect(stream.received).toBe(stream.total);
    expect(stream.lods).toEqual([154, 1_072, 8_576]);
    expect(stream.firstDraw.bytes, detail()).toBeLessThan(stream.total / 4);
    expect(stream.framesBeforeEnd, detail()).toBeGreaterThan(10);
    // Same defaults as `pnpm fixtures:points-wvdb`: the page's bake equals the script's file byte for byte (when present).
    const file = await page.request.get("/fixtures/generated/sphere_points.wvdb");
    if (file.ok()) {
      const bytes = await file.body();
      let h = 0x811c9dc5;
      for (const b of bytes) h = Math.imul(h ^ b, 0x01000193) >>> 0;
      expect(stream.total).toBe(bytes.length);
      expect(stream.fnv1a).toBe(h);
    }

    const snap = await settle(page, 1);
    expect(snap.width * snap.height).toBe(480 * 320);
    const covered = await page.evaluate(() => window.__DEMO14_API__!.coverage());
    expect(covered, detail()).toBeGreaterThan(480 * 320 * 0.1);
    const after = (await page.evaluate(() => window.__DEMO14__))!;
    expect(after.uncaptured, detail()).toEqual([]);
    expect(errors, detail()).toEqual([]);
  });
});

declare global {
  interface Window {
    __DEMO14__?: { ready: boolean; error?: string; frames: number; presentation: string; uncaptured: string[]; info: Record<string, unknown> };
    __DEMO14_API__?: { capture(): Snapshot | null; coverage(): Promise<number> };
  }
}
