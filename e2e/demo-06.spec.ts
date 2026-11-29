import { expect, test } from "@playwright/test";
import { collectErrors } from "./console-errors";

/**
 * Demo 06 — explorer: open a `.vdb` or `.nvdb`, look at it, save it in another form. Two deterministic navigations
 * exercise both load routes — `?sample=nvdb&presentation=readback` (NvdbFile, a fog volume) and
 * `?sample=vdb&presentation=readback` (parseVdb -> buildFromVdb, a level set drawn as a traced surface) — asserting
 * the metadata/inspect/histogram/slice panels all populated and the save paths (`saveCheck`: the `.nvdb` re-encoded
 * and read back, the level-set mesh) (`window.__DEMO06__`). One golden image pins the nvdb render
 * (leaf-bbox wireframe over the raymarched volume). The interactive test opens the page as a visitor does: a sample
 * on screen, a file picked, a file the page cannot read.
 *
 * Pages pass `presentation=readback` (no WebGPU canvas on SwiftShader). SwiftShader compiles the shader slowly (~10-20s
 * cold), and this demo adds a `gridStats` compute pass (core compute on the
 * page's `VDBGridPool` since K2.3; `histogramFrom` must be "gpu") plus a CPU tree walk
 * (leaf-bbox enumeration) and a CPU slice scan on top of demo 02's baseline
 * — so timeouts are generous.
 */
const DEMO_URL = "/src/demos/06-explorer/index.html";
const NVDB_FIXTURE = "/fixtures/primitives/sphere_fog_fp8.nvdb";
/** The sample `?sample=vdb` loads (a level set), and the fog volume the interactive page opens with. */
const LEVEL_SET_FIXTURE = "/fixtures/vdb-samples/sphere.vdb";
const VDB_FIXTURE = "/fixtures/vdb-samples/smoke.vdb";

test.use({ viewport: { width: 640, height: 480 } });
test.setTimeout(120_000);

test.describe("demo 06 — explorer", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("nvdb sample: ready with populated panels, matches the golden", async ({ page }) => {
    const fixture = await page.request.get(NVDB_FIXTURE);
    test.skip(!fixture.ok(), `fixtures missing (${NVDB_FIXTURE} -> ${fixture.status()})`);

    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });

    await page.goto(`${DEMO_URL}?test=1&sample=nvdb&presentation=readback`);
    await page.waitForFunction(() => window.__DEMO06__ !== undefined, undefined, { timeout: 100_000 });

    const state = await page.evaluate(() => window.__DEMO06__);
    const detail = JSON.stringify({ state, consoleErrors }, null, 2);

    expect(state, `window.__DEMO06__ should be set:\n${detail}`).toBeTruthy();
    expect(state!.error, `demo reported an error:\n${detail}`).toBeUndefined();
    expect(state!.ready, `demo should reach ready:\n${detail}`).toBe(true);
    expect(state!.source, `expected the .nvdb route:\n${detail}`).toBe("nvdb");
    expect(state!.grids, `one drawable grid listed:\n${detail}`).toMatchObject([{ name: "sphere_fog", type: "Fp8", gridClass: "FogVolume", skip: null }]);
    expect(state!.drawnAs, `a fog volume is marched:\n${detail}`).toBe("fog");
    // An Fp8 grid is saved as it is, Blosc-compressed, and reads back as the same grid; no mesh for fog.
    expect(state!.saveCheck, `save paths:\n${detail}`).toMatchObject({ nvdbOk: true, meshVertices: 0 });
    expect(state!.saveCheck!.nvdbBytes, `Blosc is smaller than the grid:\n${detail}`).toBeLessThan(2_846_000);
    expect(state!.voxelCount ?? 0, `voxelCount should be > 0:\n${detail}`).toBeGreaterThan(0);
    expect(state!.histogramNonEmpty, `histogram should be non-empty:\n${detail}`).toBe(true);
    expect(state!.histogramFrom, `histogram should come from the GPU gridStats pass:\n${detail}`).toBe("gpu");
    expect(state!.sliceNonEmpty, `slice should be non-empty:\n${detail}`).toBe(true);

    await expect(page).toHaveScreenshot("demo-06-nvdb.png", { maxDiffPixelRatio: 0.02 });
  });

  test("vdb sample: ready with populated panels (.vdb -> parseVdb -> buildFromVdb route)", async ({ page }) => {
    const fixture = await page.request.get(LEVEL_SET_FIXTURE);
    test.skip(!fixture.ok(), `fixtures missing (${LEVEL_SET_FIXTURE} -> ${fixture.status()})`);

    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });

    // The level-set trace compiles slowly on SwiftShader, and the page meshes the surface for `saveCheck`.
    test.setTimeout(300_000);
    await page.goto(`${DEMO_URL}?test=1&sample=vdb&presentation=readback`);
    await page.waitForFunction(() => window.__DEMO06__ !== undefined, undefined, { timeout: 270_000 });

    const state = await page.evaluate(() => window.__DEMO06__);
    const detail = JSON.stringify({ state, consoleErrors }, null, 2);

    expect(state, `window.__DEMO06__ should be set:\n${detail}`).toBeTruthy();
    expect(state!.error, `demo reported an error:\n${detail}`).toBeUndefined();
    expect(state!.ready, `demo should reach ready:\n${detail}`).toBe(true);
    expect(state!.source, `expected the .vdb route:\n${detail}`).toBe("vdb");
    // sphere.vdb is a level set: it is listed as one and traced as a surface, not marched as fog.
    expect(state!.grids, `the file's grid list:\n${detail}`).toMatchObject([{ name: "ls_sphere", type: "float", gridClass: "level set", skip: null }]);
    expect(state!.gridClass, `grid class from the image:\n${detail}`).toBe("LevelSet");
    expect(state!.drawnAs, `a level set is traced:\n${detail}`).toBe("level set");
    // Saved as Fp8 + Blosc and read back; the zero surface meshed (a closed surface: triangles = 2 * vertices - 4).
    const save = state!.saveCheck!;
    expect(save.nvdbOk, `re-encoded .nvdb reads back:\n${detail}`).toBe(true);
    expect(save.meshVertices, `mesh vertices:\n${detail}`).toBeGreaterThan(10_000);
    expect(save.meshTriangles, `closed surface:\n${detail}`).toBe(2 * save.meshVertices - 4);
    expect(save.plyBytes, `PLY size:\n${detail}`).toBeGreaterThan(save.meshVertices * 12 + save.meshTriangles * 13);
    expect(state!.voxelCount ?? 0, `voxelCount should be > 0:\n${detail}`).toBeGreaterThan(0);
    expect(state!.histogramNonEmpty, `histogram should be non-empty:\n${detail}`).toBe(true);
    expect(state!.histogramFrom, `histogram should come from the GPU gridStats pass:\n${detail}`).toBe("gpu");
    expect(state!.sliceNonEmpty, `slice should be non-empty:\n${detail}`).toBe(true);
  });

  test("interactive: opens with a sample, takes a picked file, survives a file it cannot read", async ({ page }) => {
    const fixture = await page.request.get(VDB_FIXTURE);
    test.skip(!fixture.ok(), `fixtures missing (${VDB_FIXTURE} -> ${fixture.status()})`);
    test.setTimeout(300_000);
    const errors = collectErrors(page);
    type State = NonNullable<Window["__DEMO06__"]>;
    const loaded = async (name: string): Promise<State> => {
      await expect(page.getByTestId("stats-06")).toContainText(name, { timeout: 200_000 });
      return (await page.evaluate(() => window.__DEMO06__))!;
    };

    // No query: smoke.vdb (a fog volume) is on screen without a click, with the save controls.
    await page.goto(`${DEMO_URL}?presentation=readback`);
    const smoke = await loaded("smoke.vdb (vdb)");
    expect(smoke).toMatchObject({ ready: true, source: "vdb", drawnAs: "fog", gridClass: "FogVolume" });
    await expect(page.locator("#save-nvdb")).toBeEnabled();
    await expect(page.locator("#save-mesh")).toBeDisabled();
    await expect(page.locator("#density-row")).toBeVisible();
    // The grid is drawn (the first frame compiles the fog march against this load's module).
    await page.waitForFunction(() => (window.__DEMO06__?.frames ?? 0) >= 1, undefined, { timeout: 200_000 });
    await expect(page.locator("a", { hasText: "source" })).toHaveAttribute("href", "https://github.com/pmndrs/vdb/tree/main/examples/src/demos/06-explorer");

    // The save button writes a real file: Fp8 + Blosc, far smaller than the Float grid, and it opens again here.
    await page.selectOption("#save-encoding", "fp8");
    const [download] = await Promise.all([page.waitForEvent("download"), page.click("#save-nvdb")]);
    expect(download.suggestedFilename()).toBe("smoke.fp8.nvdb");
    const saved = test.info().outputPath("smoke.fp8.nvdb");
    await download.saveAs(saved);
    await expect(page.getByTestId("save-note")).toContainText("smoke.fp8.nvdb");
    await page.setInputFiles("#file-input", saved);
    const back = await loaded("smoke.fp8.nvdb (nvdb)");
    expect(back).toMatchObject({ ready: true, source: "nvdb", drawnAs: "fog", voxelCount: smoke.voxelCount });
    expect(back.grids).toMatchObject([{ type: "Fp8", skip: null }]);

    // A file that is not a VDB: the message says so, and the grid on screen stays.
    await page.setInputFiles("#file-input", { name: "notes.vdb", mimeType: "application/octet-stream", buffer: Buffer.from("this is not a vdb file at all") });
    await expect(page.locator("#err")).toContainText("notes.vdb");
    const after = (await page.evaluate(() => window.__DEMO06__))!;
    expect(after.error).toBeUndefined();
    expect(after.ready).toBe(true);
    await expect(page.getByTestId("stats-06")).toContainText("smoke.fp8.nvdb");
    expect(errors).toEqual([]);
  });
});
