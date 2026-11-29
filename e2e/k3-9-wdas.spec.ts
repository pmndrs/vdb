import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
// @ts-expect-error -- plain .mjs helper shared with the scripts (no type declarations)
import { encodePng } from "../scripts/k3/png.mjs";
import { K3_PRESETS } from "../examples/src/harness/k3-presets.js";

// K3.9 (non-timing part, D25 / D38 (4)): goldens of the WDAS quarter cloud on the sparse source at the named presets
// (`examples/src/harness/k3-presets.ts`), per lighting mode, 1920 x 1080 through the harness's `?image=1` (no timing taken).
//
// The goldens under `k3-9-wdas.spec.ts-snapshots/` are Linux x86_64 SwiftShader renders (K3.9-b: the Playwright 1.61.1 noble
// image under `linux/amd64`, Rosetta-emulated on an arm64 Mac), what an ubuntu-24.04 CI runner with the fixture renders. CI has
// no WDAS fixture (git-ignored, local only), so these tests skip there. arm64 renders (macOS or Linux, byte-identical to each
// other) differ from them by 1/255 on < 100 pixels per image, well inside TOLERANCE. Re-make them with
// `bash scripts/e2e-linux-goldens.sh --platform linux/amd64 e2e/k3-9-wdas.spec.ts --workers=1 --update-snapshots=all`.
//
// Tolerance: see TOLERANCE below (measured, K3.9 handoff). `K3_9_MUTATE=shadowSteps|lighting|substeps` changes the page
// under test so the comparison must fail (the fail-before check).
//
// The ONE A/B record (preset vs reference quality, sparse vs dense) is `scripts/k3/k3-9-ab.mjs`, not this spec.
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FIXTURE = "fixtures/wdas/wdas_cloud_quarter_fp8.nvdb";
const MUTATE = process.env.K3_9_MUTATE ?? "";

/**
 * Playwright's pixel comparison (pixelmatch): `threshold` is the per-pixel colour distance (0 to 1, YIQ) a pixel may move
 * before it counts as different, `maxDiffPixels` how many such pixels are allowed. Measured run-to-run noise: none (two page
 * loads of the same URL are byte-identical, see the determinism test), so these only absorb a driver or OS rounding step.
 */
const TOLERANCE = { threshold: 0.02, maxDiffPixels: 50 };

async function render(page: Page, query: string): Promise<{ width: number; height: number; data: Uint8Array }> {
  await page.goto(`/src/harness/k3-timing.html?${query}&image=1`);
  await page.waitForFunction(() => (window as unknown as { __VDB_K3_TIMING__?: { done?: boolean } }).__VDB_K3_TIMING__?.done === true, null, { timeout: 3_600_000 });
  const r = (await page.evaluate(() => (window as unknown as { __VDB_K3_TIMING__: unknown }).__VDB_K3_TIMING__)) as { error?: string; uncaptured: string[]; width: number; height: number; rgba: string };
  expect(r.error, "harness error").toBeUndefined();
  expect(r.uncaptured, "uncaptured GPU errors").toEqual([]);
  return { width: r.width, height: r.height, data: new Uint8Array(Buffer.from(r.rgba, "base64")) };
}

function mutated(preset: string, lighting: string): string {
  let q = `preset=${preset}&lighting=${lighting}`;
  if (MUTATE === "shadowSteps") q += "&shadowSteps=2";
  else if (MUTATE === "substeps") q += "&substeps=2";
  else if (MUTATE === "lighting") q = `preset=${preset}&lighting=${lighting === "volume" ? "frame" : "volume"}`;
  return q;
}

test.describe("K3.9 WDAS goldens (sparse, 1080p)", () => {
  test.skip(!existsSync(path.join(repoRoot, FIXTURE)), `${FIXTURE} missing (git-ignored, local only)`);
  test.setTimeout(3_600_000);

  for (const preset of Object.keys(K3_PRESETS)) {
    for (const lighting of ["volume", "frame"]) {
      test(`${preset} ${lighting}`, async ({ page }) => {
        const img = await render(page, mutated(preset, lighting));
        expect([img.width, img.height]).toEqual([1920, 1080]);
        const png = Buffer.from(encodePng(img) as Uint8Array);
        expect(png).toMatchSnapshot(`wdas-${preset}-${lighting}.png`, TOLERANCE);
      });
    }
  }

  // Run-to-run noise: the same URL in two page loads (two devices, two shader builds). The tolerance above stands on this.
  for (const lighting of ["volume", "frame"]) {
    test(`determinism: k3.9-fast ${lighting}, two page loads`, async ({ page }) => {
      test.skip(!!MUTATE, "mutation run");
      const a = await render(page, `preset=k3.9-fast&lighting=${lighting}`);
      const b = await render(page, `preset=k3.9-fast&lighting=${lighting}`);
      let maxDiff = 0;
      for (let i = 0; i < a.data.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a.data[i]! - b.data[i]!));
      console.log(`[k3-9] determinism ${lighting}: max byte difference ${maxDiff}`);
      expect(maxDiff).toBe(0);
    });
  }
});
