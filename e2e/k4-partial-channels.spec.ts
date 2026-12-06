import { expect, test, type Page } from "@playwright/test";

// K4.22a-c8: a partial source's stochastic pick and mask / albedo / emission reads on raw WebGPU against their CPU twins
// (examples/src/harness/k4-partial-channels.ts): channels on the density's own grid follow the fallback, channels on
// another grid read it whole; the pick tests the sample's cell as the trilinear rule does. Moving `arrived` builds
// nothing. Each WGSL mutation must fail the probe.
const PAGE_URL = "/src/harness/k4-partial-channels.html";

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
  stochastic: Stat;
  mask: Stat;
  albedo: Stat;
  emission: Stat;
}

interface Result {
  done: boolean;
  error?: string;
  steps: Step[];
  compiled: string[];
  builds: number;
  uncaptured: string[];
}

const KINDS = ["stochastic", "mask", "albedo", "emission"] as const;

async function run(page: Page, query = ""): Promise<Result> {
  await page.goto(`${PAGE_URL}${query}`);
  await page.waitForFunction(() => (window as { __VDB_K4_PARTIAL_CHANNELS__?: { done: boolean } }).__VDB_K4_PARTIAL_CHANNELS__?.done === true, undefined, { timeout: 400_000 });
  return (await page.evaluate(() => (window as { __VDB_K4_PARTIAL_CHANNELS__?: unknown }).__VDB_K4_PARTIAL_CHANNELS__)) as Result;
}

const overOf = (r: Result) => r.steps.reduce((n, s) => n + KINDS.reduce((m, k) => m + s[k].over, 0), 0);

// The tests are independent pages: run them side by side (each is a minute or more on SwiftShader).
test.describe.configure({ mode: "parallel", timeout: 500_000 });

/** One line per step: over / count (fallback reads) per read kind. */
const summary = (r: Result) =>
  r.steps.map((s) => `${s.volume} ${s.name}: ${KINDS.map((k) => `${k} ${s[k].over}/${s[k].count} (fb ${s[k].fallback}, max ${s[k].maxAbs.toExponential(1)})`).join(", ")}`).join("\n");

for (const query of ["", "?cache=0"]) {
  test(`K4.22a-c8 partial channels and stochastic pick = CPU twins (FLOAT + FpN, 6 arrived values + none)${query}`, async ({ page }) => {
    const r = await run(page, query);
    const detail = JSON.stringify(r, null, 2);
    console.log(`K4.22a-c8 ${query || "default"}\n${summary(r)}`);
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(r.compiled.length, detail).toBe(4);
    expect(r.steps.length, detail).toBe(14);
    expect(overOf(r), detail).toBe(0);
    expect(r.builds, detail).toBe(0);
    for (const volume of ["float", "fpn"]) {
      const steps = r.steps.filter((s) => s.volume === volume);
      for (const s of steps) for (const k of KINDS) expect(s[k].count, detail).toBeGreaterThanOrEqual(1024);
      // none and past the last leaf read only full grids; mid-stream steps read the preview where a tap is missing,
      // through the pick and through every channel on the density's own grid (float: mask, albedo r/b; fpn: albedo, emission).
      for (const k of KINDS) {
        expect(steps[0]![k].fallback, `${volume} ${k}\n${detail}`).toBe(0);
        expect(steps[6]![k].fallback, `${volume} ${k}\n${detail}`).toBe(0);
      }
      const following = volume === "float" ? (["stochastic", "mask", "albedo"] as const) : (["stochastic", "albedo", "emission"] as const);
      for (const s of steps.slice(1, 6)) {
        for (const k of following) {
          expect(s[k].fallback, `${volume} ${s.name} ${k}\n${detail}`).toBeGreaterThan(0);
          expect(s[k].fallback, `${volume} ${s.name} ${k}\n${detail}`).toBeLessThan(s[k].count);
        }
        // the channel on the other grid never reads the preview
        const whole = volume === "float" ? "emission" : "mask";
        expect(s[whole].fallback, `${volume} ${s.name} ${whole}\n${detail}`).toBe(0);
      }
    }
  });
}

for (const mutate of ["wgsl-ch-never", "wgsl-ch-always", "wgsl-st-never", "wgsl-st-voxel", "wgsl-st-standin"]) {
  test(`K4.22a-c8 fail-before: mutation '${mutate}' fails the probe`, async ({ page }) => {
    const r = await run(page, `?mutate=${mutate}&n=512`);
    console.log(`K4.22a-c8 ${mutate}: ${overOf(r)} over\n${summary(r)}`);
    const detail = JSON.stringify({ error: r.error, steps: r.steps.map((s) => [s.volume, s.name, ...KINDS.map((k) => s[k].over)]) });
    expect(r.error, detail).toBeUndefined();
    expect(r.uncaptured, detail).toEqual([]);
    expect(overOf(r), detail).toBeGreaterThan(0);
  });
}
