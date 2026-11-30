import { expect, test } from "@playwright/test";

// P1.16: a small run of the K3.2d sampling microbenchmark (examples/src/harness/k3-sample-bench.ts), as a check that
// every variant compiles and that the sparse variants agree, NOT as a timing: the lean variants' per-thread sums must
// equal `lean-init`'s bit for bit (one module per accessor cache, a fresh, a kept and an unchecked accessor), and the
// vendored ones `init`'s. The timing run is `node scripts/k3/time-hardware.mjs --only=bench --quiet` (TASKS P1.5a).
const PROBE = "/fixtures/vdb-samples/smoke.vdb";
const LEAN = ["lean-init", "lean-reuse", "lean-lower-init", "lean-lower-reuse", "lean-both-init", "lean-both-reuse", "lean-both-unchecked"];

interface Row {
  asset: string;
  stride: number;
  variant: string;
  mismatches: number | null;
}

test("k3-sample-bench: the lean variants agree with lean-init on smoke (counts, no timings)", async ({ page }) => {
  test.setTimeout(600_000);
  const probe = await page.request.get(PROBE);
  test.skip(!probe.ok(), `fixtures missing (${PROBE} -> ${probe.status()})`);
  await page.goto(`/src/harness/k3-sample-bench.html?assets=smoke&threads=4096&steps=8&repeat=1&strides=0.5,8&variants=init,reuse,fast-reuse,${LEAN.join(",")}`);
  await page.waitForFunction(() => (window as { __VDB_K3_SAMPLE_BENCH__?: { done: boolean } }).__VDB_K3_SAMPLE_BENCH__?.done === true, undefined, { timeout: 540_000 });
  const r = (await page.evaluate(() => (window as { __VDB_K3_SAMPLE_BENCH__?: unknown }).__VDB_K3_SAMPLE_BENCH__)) as { error?: string; rows: Row[]; uncaptured: string[] };
  const detail = JSON.stringify(r, null, 1);
  expect(r.error, detail).toBeUndefined();
  expect(r.uncaptured, detail).toEqual([]);
  for (const stride of [0.5, 8]) {
    for (const v of ["reuse", "fast-reuse", ...LEAN.slice(1)]) {
      const row = r.rows.find((x) => x.variant === v && x.stride === stride);
      expect(row, `${v} at stride ${stride} ran\n${detail}`).toBeDefined();
      expect(row!.mismatches, `${v} at stride ${stride}\n${detail}`).toBe(0);
    }
  }
});
