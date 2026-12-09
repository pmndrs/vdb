import { expect, test, type Page } from "@playwright/test";

/**
 * Smoke of the BUILT examples site (RELEASING.md section 4), run by `pnpm examples:smoke` against
 * `<site>/` = http://127.0.0.1:<port>/vdb/examples. Skipped without WEBVDB_EXAMPLES_SITE_URL, so the normal e2e run
 * (dev server) needs no build.
 *
 * Per demo: the page loads, reaches its ready state (the same condition as its own spec) with no `error`, logs no
 * console errors, and requests nothing outside /vdb/. A 404 is allowed only for the assets that are intentionally
 * not hosted (the waterfall): demos fall back. Since #38 (2026-11-30) the HDR skies and the Stanford bunny are hosted,
 * and since 2026-12-09 the gallery car (CarConcept), so a 404 on one of them fails.
 */
const SITE = process.env["WEBVDB_EXAMPLES_SITE_URL"];

type Ready = "defined" | "ready" | "done";
interface DemoCase {
  n: string;
  dir: string;
  query: string;
  ready: Ready;
}
const DEMOS: DemoCase[] = [
  { n: "01", dir: "01-hello-nvdb", query: "", ready: "defined" },
  { n: "02", dir: "02-cloud", query: "?fixture=primitive&presentation=readback", ready: "ready" },
  { n: "03", dir: "03-gpu-read", query: "", ready: "defined" },
  { n: "04", dir: "04-atlas-fallback", query: "?test=1&presentation=readback", ready: "defined" },
  { n: "05", dir: "05-embergen-sequence", query: "?test=1&presentation=readback", ready: "defined" },
  { n: "06", dir: "06-explorer", query: "?test=1&sample=nvdb&presentation=readback", ready: "defined" },
  { n: "07", dir: "07-builder", query: "?test=1&presentation=readback", ready: "defined" },
  { n: "08", dir: "08-webgpu-smoke", query: "?test=1&presentation=readback", ready: "ready" },
  { n: "09", dir: "09-coarse-first", query: "?test=1", ready: "ready" },
  { n: "10", dir: "10-frame-renderer", query: "?presentation=readback&quality=low&play=0", ready: "ready" },
  { n: "11", dir: "11-sky-clouds", query: "?presentation=readback&still=1&quality=low&temporal=0", ready: "ready" },
  { n: "12", dir: "12-explosion", query: "?presentation=readback&still=1&play=0&quality=low&frame=30", ready: "ready" },
  { n: "13", dir: "13-level-sets", query: "?presentation=readback&still=1&load=icosahedron,teapot&model=icosahedron", ready: "ready" },
  { n: "14", dir: "14-points", query: "?presentation=readback&still=1", ready: "ready" },
  { n: "15", dir: "15-full-res-vs-dense", query: "?presentation=readback&still=1&quality=low&temporal=0&asset=smoke", ready: "ready" },
  { n: "16", dir: "16-streaming", query: "?presentation=readback&test=1&still=1&asset=smoke&quality=low&temporal=0", ready: "done" },
  { n: "17", dir: "17-raw-webgpu", query: "?presentation=readback&still=1&quality=low", ready: "ready" },
  { n: "18", dir: "18-path-traced-cloud", query: "?presentation=readback&still=1&asset=sphere&size=96x54&spp=2", ready: "ready" },
];

/** Where each demo's "source" link points. */
const SOURCE_ROOT = "https://github.com/pmndrs/vdb/tree/main/examples/src/demos/";

/** Assets deliberately not hosted (see examples/assets.manifest.json `excluded` and the pending gallery rows). */
const ALLOWED_404 = /\/fixtures\/vdb-samples\/waterfall/;

test.skip(!SITE, "set WEBVDB_EXAMPLES_SITE_URL (pnpm examples:smoke builds the server for you)");
test.use({ viewport: { width: 480, height: 320 } });
test.setTimeout(1_000_000);

function watch(page: Page): { errors: string[]; outside: string[]; missing: string[] } {
  const seen = { errors: [] as string[], outside: [] as string[], missing: [] as string[] };
  const origin = new URL(SITE!).origin;
  page.on("request", (req) => {
    const u = new URL(req.url());
    if (u.protocol === "data:" || u.protocol === "blob:") return;
    if (u.origin !== origin || !u.pathname.startsWith("/vdb/")) seen.outside.push(req.url());
  });
  page.on("response", (res) => {
    if (res.status() < 400) return;
    const p = new URL(res.url()).pathname;
    if (res.status() === 404 && ALLOWED_404.test(p)) seen.missing.push(p);
    else seen.errors.push(`${res.status()} ${res.url()}`);
  });
  page.on("console", (msg) => {
    if (msg.type() !== "error") return;
    // The browser's own line for a response already judged above.
    if (/Failed to load resource/.test(msg.text()) && ALLOWED_404.test(msg.location().url)) return;
    seen.errors.push(`console: ${msg.text()}`);
  });
  page.on("pageerror", (err) => seen.errors.push(`pageerror: ${err.message}`));
  return seen;
}

test.describe("examples site", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("home lists every demo, links resolve under the base", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/`);
    const hrefs = await page.$$eval("a.demo, a[href$='attribution.html']", (as) => as.map((a) => (a as HTMLAnchorElement).href));
    expect(hrefs.length).toBe(DEMOS.length + 1);
    for (const href of hrefs) {
      expect(new URL(href).pathname.startsWith("/vdb/examples/"), href).toBe(true);
      expect((await page.request.get(href)).status(), href).toBe(200);
    }
    // Every demo is listed once, with a link to its source folder on GitHub and the API names it shows.
    const cards = await page.$$eval("ul.demos > li", (lis) =>
      lis.map((li) => ({
        demo: li.querySelector<HTMLAnchorElement>("a.demo")?.getAttribute("href") ?? "",
        source: li.querySelector<HTMLAnchorElement>("a.src")?.href ?? "",
        api: li.querySelectorAll(".api code").length,
        text: li.querySelector("p")?.textContent?.trim().length ?? 0,
      })),
    );
    expect(cards.map((c) => c.demo).sort()).toEqual(DEMOS.map((d) => `./src/demos/${d.dir}/index.html`).sort());
    for (const card of cards) {
      const dir = card.demo.split("/")[3]!;
      expect(card.source, dir).toBe(`${SOURCE_ROOT}${dir}`);
      expect(card.api, dir).toBeGreaterThanOrEqual(1);
      expect(card.text, dir).toBeGreaterThan(40);
    }
    // EX1d (#60): every card has its thumbnail (a hardware capture, scripts/examples-thumbnails.mjs): a lazy image with
    // its size and alt text, inside a link to the demo, and the file loads from the built site as a 640 x 360 picture.
    const thumbs = await page.$$eval("ul.demos > li", async (lis) => {
      const out = [];
      for (const li of lis) {
        const link = li.querySelector<HTMLAnchorElement>("a.thumb");
        const img = link?.querySelector<HTMLImageElement>("img") ?? null;
        const lazy = img?.getAttribute("loading") ?? "";
        let loaded = false;
        if (img) {
          img.loading = "eager";
          loaded = await img.decode().then(
            () => true,
            () => false,
          );
        }
        out.push({
          demo: li.querySelector<HTMLAnchorElement>("a.demo")?.getAttribute("href") ?? "",
          link: link?.getAttribute("href") ?? "",
          src: img?.currentSrc ?? "",
          lazy,
          width: img?.getAttribute("width") ?? "",
          height: img?.getAttribute("height") ?? "",
          alt: img?.alt ?? "",
          loaded,
          natural: [img?.naturalWidth ?? 0, img?.naturalHeight ?? 0],
        });
      }
      return out;
    });
    expect(thumbs.length).toBe(DEMOS.length);
    for (const t of thumbs) {
      expect(t.link, t.demo).toBe(t.demo);
      expect(t.loaded, `${t.demo}: ${t.src}`).toBe(true);
      expect(t.natural, t.demo).toEqual([640, 360]);
      expect([t.lazy, t.width, t.height], t.demo).toEqual(["lazy", "640", "360"]);
      expect(t.alt.length, t.demo).toBeGreaterThan(20);
      // Vite inlines the few images under 4 KiB as data URLs; the others are files of the site.
      if (t.src.startsWith("data:image/webp;base64,")) continue;
      expect(new URL(t.src).pathname.startsWith("/vdb/examples/"), t.src).toBe(true);
      const file = await page.request.get(t.src);
      expect(file.status(), t.src).toBe(200);
      expect(file.headers()["content-type"], t.src).toContain("image/webp");
      expect((await file.body()).length, t.src).toBeLessThan(64 * 1024);
    }
    expect(new Set(thumbs.map((t) => t.src)).size).toBe(DEMOS.length);
    expect(seen.errors.filter((e) => !/WebGPU/.test(e))).toEqual([]);
    expect(seen.outside).toEqual([]);
  });

  test("attribution page lists the shipped assets with licences", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/attribution.html`);
    const items = page.locator("#assets > li");
    expect(await items.count()).toBeGreaterThanOrEqual(6);
    const text = await page.locator("#assets").innerText();
    for (const needle of ["WDAS", "CC BY-SA 3.0", "CC BY-SA 4.0", "CC0 1.0", "JangaFX", "Modified"]) expect(text).toContain(needle);
    // #38: the bunny with Stanford's credit and terms, the six skies with "unknown" stated, and no car.
    for (const needle of ["courtesy of the Stanford University Computer Graphics Laboratory", "may not be used commercially", "Original source and licence unknown"]) expect(text).toContain(needle);
    expect(await page.locator("#assets > li[data-asset-group^='gallery-']").count()).toBe(6);
    expect(await page.locator("#assets > li[data-asset-group='stanford-bunny']").count()).toBe(1);
    expect(await page.locator("#assets > li[data-asset-group='gallery-car']").count()).toBe(0);
    expect(seen.errors).toEqual([]);
    expect(seen.outside).toEqual([]);
  });

  for (const demo of DEMOS) {
    test(`demo ${demo.n} loads and renders from the built site`, async ({ page }) => {
      const seen = watch(page);
      const key = `__DEMO${demo.n}__`;
      await page.goto(`${SITE}/src/demos/${demo.dir}/index.html${demo.query}`);
      const waited = page.waitForFunction(
        ([k, mode]) => {
          const s = (window as unknown as Record<string, { error?: unknown; ready?: boolean; done?: boolean } | undefined>)[k!];
          if (!s) return false;
          if (s.error !== undefined && s.error !== null && s.error !== "") return true;
          return mode === "defined" ? true : mode === "ready" ? s.ready === true : s.done === true;
        },
        [key, demo.ready] as const,
        { timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000) },
      );
      await waited.catch(async (err: unknown) => {
        const status = await page.locator("#sc-status, #sc-stats, #sc-error").allInnerTexts().catch(() => []);
        throw new Error(`demo ${demo.n} not ready: ${String(err).split("\n")[0]}\npage: ${JSON.stringify(status)}\nerrors: ${JSON.stringify(seen.errors)}`);
      });
      const state = await page.evaluate((k) => (window as unknown as Record<string, { error?: unknown; info?: Record<string, unknown> }>)[k]!, key);
      const detail = JSON.stringify({ error: state.error, errors: seen.errors, outside: seen.outside }, null, 2);
      expect(state.error ?? null, detail).toBeFalsy();
      expect(seen.errors, detail).toEqual([]);
      expect(seen.outside, detail).toEqual([]);
      const home = await page.$$eval("a", (as) => as.filter((a) => /all demos/.test(a.textContent ?? "")).map((a) => (a as HTMLAnchorElement).href));
      if (home.length) expect(home[0]).toBe(`${new URL(SITE!).origin}/vdb/examples/`);
      const source = await page.$$eval("a", (as) => as.filter((a) => (a.textContent ?? "").trim() === "source").map((a) => (a as HTMLAnchorElement).href));
      expect(source, "each demo links its source on GitHub").toEqual([`${SOURCE_ROOT}${demo.dir}`]);
      if (process.env["WEBVDB_SMOKE_SHOTS"]) await page.screenshot({ path: `${process.env["WEBVDB_SMOKE_SHOTS"]}/hosted-demo-${demo.n}.png` });
      console.log(`demo ${demo.n}: ok; intentionally missing: ${[...new Set(seen.missing)].join(", ") || "none"}`);
      if (demo.n === "14") {
        expect(state.info?.["model"]).toBe("sphere");
        const caption = await page.locator("#caption p").first().innerText();
        expect(caption).not.toMatch(/waterfall/i);
        expect(caption).toMatch(/9,802/);
      }
      // #38: the hosted demos draw under the HDR skies, not the procedural fallbacks.
      const top = state as unknown as { sky?: string; hdr?: boolean; missing?: unknown[]; available?: string[] };
      if (demo.n === "10") {
        expect(top.missing, "every scene of demo 10 is hosted").toEqual([]);
        expect(top.available).toContain("bunny");
      }
      if (demo.n === "11") expect(top.sky).toBe("hdr");
      if (demo.n === "12") {
        expect(top.sky).toBe("night");
        expect(top.missing, "only the car is not hosted").toEqual(["car.glb"]);
      }
      if (demo.n === "13") expect(state.info?.["env"]).toBe("shore");
      if (demo.n === "15") expect(top.hdr).toBe(true);
      if (demo.n === "16") expect(top.sky).toBe("sky-midday-HDR.jpg");
    });
  }

  // #38 (owner decision 2026-11-30): the Stanford bunny derivatives and the six HDR skies are hosted; the car is not.
  test("the accepted skies and bunny files are served, the pending car is not", async ({ page }) => {
    const hosted = [
      "gallery/sky-midday-HDR.jpg",
      "gallery/sky-cloudy-HDR.jpg",
      "gallery/sky-dusk-HDR.jpg",
      "gallery/sky-night-HDR.jpg",
      "gallery/shore-HDR.jpg",
      "gallery/townsquare-HDR.jpg",
      "k3/sky-midday-HDR.jpg",
      "k3/bunny_cloud.wvdb",
      "vdb-samples/bunny.vdb",
    ];
    for (const f of hosted) expect((await page.request.get(`${SITE}/fixtures/${f}`)).status(), f).toBe(200);
    for (const f of ["gallery/car.glb", "vdb-samples/bunny_cloud.vdb", "vdb-samples/waterfall_points.vdb"]) expect((await page.request.get(`${SITE}/fixtures/${f}`)).status(), f).toBe(404);
  });

  test("demo 10 draws its bunny scene from the built site", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/src/demos/10-frame-renderer/index.html?presentation=readback&quality=low&play=0&scene=bunny&sky=hdr`);
    await page.waitForFunction(
      () => {
        const s = (window as unknown as { __DEMO10__?: { error?: unknown; ready?: boolean } }).__DEMO10__;
        return !!s && ((s.error !== undefined && s.error !== null && s.error !== "") || s.ready === true);
      },
      undefined,
      { timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000) },
    );
    const state = await page.evaluate(() => (window as unknown as { __DEMO10__: { error?: unknown; scene?: string } }).__DEMO10__);
    const detail = JSON.stringify({ error: state.error, scene: state.scene, errors: seen.errors, outside: seen.outside }, null, 2);
    expect(state.error ?? null, detail).toBeFalsy();
    expect(state.scene, detail).toBe("bunny");
    expect(seen.errors, detail).toEqual([]);
    expect(seen.missing, detail).toEqual([]);
    expect(seen.outside, detail).toEqual([]);
    if (process.env["WEBVDB_SMOKE_SHOTS"]) await page.screenshot({ path: `${process.env["WEBVDB_SMOKE_SHOTS"]}/hosted-demo-10-bunny.png` });
  });

  test("demo 13 shows the bunny level set under the shore sky from the built site", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/src/demos/13-level-sets/index.html?presentation=readback&still=1&load=icosahedron,bunny&model=bunny`);
    await page.waitForFunction(
      () => {
        const s = (window as unknown as { __DEMO13__?: { error?: unknown; ready?: boolean } }).__DEMO13__;
        return !!s && ((s.error !== undefined && s.error !== null && s.error !== "") || s.ready === true);
      },
      undefined,
      { timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000) },
    );
    const state = await page.evaluate(() => (window as unknown as { __DEMO13__: { error?: unknown; info: Record<string, unknown> } }).__DEMO13__);
    const detail = JSON.stringify({ error: state.error, info: state.info, errors: seen.errors, outside: seen.outside }, null, 2);
    expect(state.error ?? null, detail).toBeFalsy();
    expect(state.info["loaded"], detail).toContain("bunny");
    expect(state.info["model"], detail).toBe("bunny");
    expect(state.info["env"], detail).toBe("shore");
    expect(seen.errors, detail).toEqual([]);
    expect(seen.missing, detail).toEqual([]);
    expect(seen.outside, detail).toEqual([]);
    if (process.env["WEBVDB_SMOKE_SHOTS"]) await page.screenshot({ path: `${process.env["WEBVDB_SMOKE_SHOTS"]}/hosted-demo-13-bunny.png` });
  });

  // The hosted set ships the baked EmberGen Fire_01 frames: the sequence demo plays them unless asked otherwise.
  test("demo 05 plays the hosted EmberGen sequence by default", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/src/demos/05-embergen-sequence/index.html?presentation=readback`);
    await page.waitForFunction(() => (window as unknown as { __DEMO05__?: unknown }).__DEMO05__ !== undefined, undefined, {
      timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000),
    });
    const state = await page.evaluate(() => (window as unknown as { __DEMO05__: { error?: unknown; ready?: boolean; source?: string; frameCount?: number } }).__DEMO05__);
    const detail = JSON.stringify({ state, errors: seen.errors, outside: seen.outside }, null, 2);
    expect(state.error ?? null, detail).toBeFalsy();
    expect(state.ready, detail).toBe(true);
    expect(state.source, detail).toMatch(/embergen\/Fire_01\/manifest\.json$/);
    expect(state.frameCount, detail).toBe(100);
    await expect(page.locator("#note")).toContainText("EmberGen");
    await expect(page.locator("#note")).not.toContainText("pnpm");
    expect(seen.errors, detail).toEqual([]);
    expect(seen.outside, detail).toEqual([]);
  });

  // The explorer opens with a sample (no blank page), lists the file's grids and offers the save paths.
  test("demo 06 opens a sample by default and a level set as a traced surface", async ({ page }) => {
    const seen = watch(page);
    type S = { error?: unknown; ready?: boolean; source?: string; drawnAs?: string; gridClass?: string; gridIndex?: number; grids?: { name: string; skip: string | null }[] };
    const ready = async (): Promise<S> => {
      await page.waitForFunction(() => (window as unknown as { __DEMO06__?: { ready?: boolean; error?: unknown } }).__DEMO06__ !== undefined, undefined, {
        timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000),
      });
      return page.evaluate(() => (window as unknown as { __DEMO06__: S }).__DEMO06__);
    };
    await page.goto(`${SITE}/src/demos/06-explorer/index.html?presentation=readback`);
    const fog = await ready();
    expect(fog.error ?? null, JSON.stringify({ fog, errors: seen.errors })).toBeFalsy();
    expect(fog).toMatchObject({ ready: true, source: "vdb", drawnAs: "fog", gridClass: "FogVolume" });
    expect(fog.grids!.length).toBeGreaterThanOrEqual(1);
    await expect(page.locator("#save-nvdb")).toBeEnabled();
    await expect(page.locator("#save-mesh")).toBeDisabled();

    await page.goto(`${SITE}/src/demos/06-explorer/index.html?presentation=readback&sample=vdb`);
    const surface = await ready();
    expect(surface.error ?? null, JSON.stringify({ surface, errors: seen.errors })).toBeFalsy();
    expect(surface).toMatchObject({ ready: true, source: "vdb", drawnAs: "level set", gridClass: "LevelSet" });
    await expect(page.locator("#save-mesh")).toBeEnabled();

    // A file with two grids (the coarse-first WDAS bake): both are listed, and the list switches between them.
    await page.goto(`${SITE}/src/demos/06-explorer/index.html?presentation=readback&sample=wdas`);
    const two = await ready();
    expect(two.error ?? null, JSON.stringify({ two, errors: seen.errors })).toBeFalsy();
    expect(two.grids!.map((g) => g.name)).toEqual(["density.lod48", "density"]);
    expect(two.gridIndex).toBe(0);
    await expect(page.locator("#grid-select")).toBeEnabled();
    await page.selectOption("#grid-select", "1");
    await page.waitForFunction(() => (window as unknown as { __DEMO06__?: { gridIndex?: number } }).__DEMO06__?.gridIndex === 1, undefined, {
      timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000),
    });
    expect(await page.evaluate(() => (window as unknown as { __DEMO06__: { voxelCount?: number } }).__DEMO06__.voxelCount)).toBe(24_063_202);
    expect(seen.errors).toEqual([]);
    expect(seen.outside).toEqual([]);
  });

  // G14b-a: the hosted site ships sphere_points.vdb but no .wvdb bake; ?source=wvdb bakes it in a worker.
  test("demo 14 ?source=wvdb bakes sphere_points in the page and streams it", async ({ page }) => {
    const seen = watch(page);
    await page.goto(`${SITE}/src/demos/14-points/index.html?presentation=readback&still=1&source=wvdb`);
    await page.waitForFunction(
      () => {
        const s = (window as unknown as { __DEMO14__?: { error?: unknown; ready?: boolean } }).__DEMO14__;
        return !!s && ((s.error !== undefined && s.error !== null && s.error !== "") || s.ready === true);
      },
      undefined,
      { timeout: Number(process.env["WEBVDB_SMOKE_TIMEOUT_MS"] ?? 900_000) },
    );
    const state = await page.evaluate(() => (window as unknown as { __DEMO14__: { error?: unknown; info: Record<string, unknown> } }).__DEMO14__);
    const detail = JSON.stringify({ error: state.error, info: state.info, errors: seen.errors, outside: seen.outside }, null, 2);
    expect(state.error ?? null, detail).toBeFalsy();
    expect(seen.errors, detail).toEqual([]);
    expect(seen.outside, detail).toEqual([]);
    expect(state.info["source"], detail).toBe("wvdb");
    expect((state.info["stream"] as { from: string; lods: number[] }).from, detail).toBe("page-bake");
    expect((state.info["stream"] as { from: string; lods: number[] }).lods, detail).toEqual([154, 1_072, 8_576]);
    expect(state.info["drawn"], detail).toBe(9_802);
  });

  for (const demo of [DEMOS[0]!, DEMOS[10]!, DEMOS[15]!]) {
    test(`demo ${demo.n} shows the no-WebGPU card without navigator.gpu`, async ({ page }) => {
      await page.addInitScript(() => Object.defineProperty(navigator, "gpu", { value: undefined, configurable: true }));
      await page.goto(`${SITE}/src/demos/${demo.dir}/index.html`);
      const card = page.getByTestId("no-webgpu");
      await expect(card).toBeVisible();
      await expect(card).toContainText("needs WebGPU");
      expect(await card.locator("a").getAttribute("href")).toBe("/vdb/examples/");
    });
  }
});
