import { expect, test } from "@playwright/test";

// P1.18 (issue #74): a megakernel-shaped host kernel (a path loop that enters the volume code for some pixels only,
// one deferred accessor per ray segment, per-sample outputs added to an accumulator tail) gives the same accumulator
// with every cache of the lean reader, and exact background pixels. See examples/src/harness/p1-megakernel.ts.
const PAGE_URL = "/src/harness/p1-megakernel.html";
const PROBE = "/fixtures/primitives/sphere_fog_float.nvdb";

interface Row {
  total: number;
  failed: number;
  maxDelta: number;
}
interface P1Megakernel {
  done: boolean;
  error?: string;
  adapter?: string;
  runs: { cache: string; compileErrors: string[]; firstBad: string[] }[];
  rows: Record<string, Row>;
  info: { errors?: string[] };
}

test("P1 megakernel-shaped kernel: the lean caches agree bit for bit, pixels off the medium are exact", async ({ page }) => {
  test.setTimeout(300_000);
  const probe = await page.request.get(PROBE);
  test.skip(!probe.ok(), `fixtures missing (${PROBE} -> ${probe.status()})`);
  await page.goto(`${PAGE_URL}?spp=8&repeat=2`);
  await page.waitForFunction(() => (window as { __P1_MEGAKERNEL__?: { done: boolean } }).__P1_MEGAKERNEL__?.done === true, undefined, { timeout: 240_000 });
  const r = (await page.evaluate(() => (window as { __P1_MEGAKERNEL__?: unknown }).__P1_MEGAKERNEL__)) as P1Megakernel;
  const detail = JSON.stringify({ error: r.error, adapter: r.adapter, runs: r.runs, rows: r.rows, info: r.info }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.info.errors, detail).toEqual([]);
  expect(r.runs.flatMap((x) => x.compileErrors), detail).toEqual([]);
  console.log(`adapter: ${r.adapter}`);
  for (const cache of ["leaf", "lower", "lowerLeaf"]) for (const rep of [0, 1]) {
    for (const row of [`miss-${cache}-${rep}`, `medium-${cache}-${rep}`, `equal-${cache}-${rep}`]) {
      expect(r.rows[row]?.total ?? 0, `${row} ran\n${detail}`).toBeGreaterThan(1000);
      expect(r.rows[row]!.failed, `${row}\n${detail}`).toBe(0);
    }
  }
});

test("P1 megakernel-shaped kernel fail-before: a leaf cache keyed too coarsely changes the 'lowerLeaf' image", async ({ page }) => {
  test.setTimeout(300_000);
  const probe = await page.request.get(PROBE);
  test.skip(!probe.ok(), `fixtures missing (${PROBE} -> ${probe.status()})`);
  await page.goto(`${PAGE_URL}?spp=8&repeat=1&mutate=leaf-key`);
  await page.waitForFunction(() => (window as { __P1_MEGAKERNEL__?: { done: boolean } }).__P1_MEGAKERNEL__?.done === true, undefined, { timeout: 240_000 });
  const r = (await page.evaluate(() => (window as { __P1_MEGAKERNEL__?: unknown }).__P1_MEGAKERNEL__)) as P1Megakernel;
  const detail = JSON.stringify({ error: r.error, rows: r.rows }, null, 2);
  expect(r.error, detail).toBeUndefined();
  expect(r.rows["equal-lower-0"]?.failed, detail).toBe(0);
  expect(r.rows["equal-lowerLeaf-0"]?.failed ?? 0, detail).toBeGreaterThan(0);
});
