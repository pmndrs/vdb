import { mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { collectErrors } from "./console-errors";

/**
 * Demo 18 — path-traced cloud (EX1f, EX1f-c): a raw-WebGPU volumetric path tracer on the `majorant` profile and its
 * tracking helpers (`pool.buildMajorant`, `vdbMajorantInitWorld` / `vdbMajorantInitGlobal`, `vdbDeltaTrack`,
 * `vdbRatioTrack`), public API only.
 *
 * Structural, no golden. Readback presentation (headless SwiftShader has no WebGPU canvas) and a 64 × 36 image, so
 * it stays under two minutes. `?test=1` runs the page's checks (checks.ts):
 *
 * - per volume (the fog sphere; the OpenVDB smoke and the WDAS cloud when their files are there, in the same page
 *   and the same pool): the kernel's trackers against the tools' CPU twins, track by track with the same random
 *   numbers, and against Beer-Lambert (exp(-∫ σ) from the tools' CPU sampler) per colour channel, with brick
 *   bounds and with the global bound;
 * - white furnace: albedo 1 under a uniform sky returns exactly the sky in a grey medium, and on average in a
 *   coloured one;
 * - the phase function (one lobe and two): the sampled cosine's mean and mean square, the density's integral;
 * - bricks vs global: the same image within noise, and fewer density lookups with bricks (the point of the demo);
 * - `?mutate=majorant` (the bound halved) must FAIL the delta-tracking and the twin checks.
 *
 * Gates on noisy values are statistical (CLAUDE.md "Statistical gates on batch means"): the pooled z-score of the
 * image and a small share of outliers, never a fixed k·σ per value.
 */
const DEMO = "/src/demos/18-path-traced-cloud/index.html";
const BASE = "presentation=readback&test=1&asset=sphere&panel=0";
const SHOTS = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "artifacts", "ex1f", "demo-18");
/** Volumes the first test also checks when their (git-ignored) files are served. */
const ALSO: Record<string, string> = { smoke: "/fixtures/vdb-samples/smoke.vdb", wdas: "/fixtures/wdas/wdas_cloud_quarter_fp8.nvdb" };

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
type Bounds = "bricks" | "global" | "nodeMax";
interface TrackerChecks {
  twin: Record<Bounds, { tracks: number; agree: number; hits: number; maxValueError: number; maxDistanceError: number }>;
  beerLambert: Record<Bounds, { rays: number; ratio: Agreement[]; delta: Agreement; meanTransmittance: number }>;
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
    phase: string;
    tint: string;
    view: string;
    hasBrickMajorant: boolean;
    majorantBuilt: boolean;
    majorantDims: number[] | null;
    size: number[];
    samples: number;
    counters: Counters | null;
    poolVersion: number;
    poolRevision: number;
    snapshot: { spread: number; mean: number[] } | null;
    trackers: Record<string, TrackerChecks>;
    checks: {
      samples: number;
      size: number[];
      furnace: { mean: number; min: number; max: number; truncated: number };
      furnaceColoured: { mean: number; pooledZ: number; truncated: number };
      phase: Record<"dual" | "hg", { z: number[]; means: number[]; expected: number[] }>;
      unbiased: Agreement & { meanBricks: number; meanGlobal: number };
      counters: Record<Bounds, Counters>;
    } | null;
  };
}

interface EnvironmentChecks {
  twin: { samples: number; agree: number; maxDirError: number; maxPdfError: number };
  twinMap: { samples: number; agree: number; maxDirError: number; maxPdfError: number; width: number; height: number; sunShare: number } | null;
  furnace: { mean: number; pooledZ: number; truncated: number };
}
/** EX1f-d: the hosted `.hdr` sky `?sky=map` loads (git-ignored locally; CI has none and the page bakes its sky). */
const SKY_MAP = "/fixtures/skies/kloofendal_43d_clear_puresky_1k.hdr";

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

/**
 * A slow machine on demand (CI's SwiftShader runners are several times slower than a laptop, and the controls test
 * once passed only on fast ones): `DEMO18_GPU_DELAY_MS` holds every `queue.onSubmittedWorkDone()` back by that long
 * (each frame of the demo awaits one), `DEMO18_CPU_THROTTLE` is Chrome's CPU throttling rate for the page.
 */
async function slowDown(page: Page): Promise<void> {
  const delay = Number(process.env.DEMO18_GPU_DELAY_MS ?? 0);
  if (delay > 0) {
    await page.addInitScript((ms) => {
      const proto = (globalThis as unknown as { GPUQueue?: { prototype: { onSubmittedWorkDone(): Promise<undefined> } } }).GPUQueue?.prototype;
      if (!proto) return;
      const done = proto.onSubmittedWorkDone;
      proto.onSubmittedWorkDone = async function (this: unknown) {
        await done.call(this);
        await new Promise((r) => setTimeout(r, ms));
        return undefined;
      };
    }, delay);
  }
  const rate = Number(process.env.DEMO18_CPU_THROTTLE ?? 0);
  if (rate > 1) await (await page.context().newCDPSession(page)).send("Emulation.setCPUThrottlingRate", { rate });
}

test.describe("demo 18 — path-traced cloud", () => {
  test.skip(({ browserName }) => browserName !== "chromium", "WebGPU/SwiftShader path is chromium-only");

  test("the trackers follow their CPU twins and Beer-Lambert on every volume; energy, phase and bricks vs global hold", async ({ page }) => {
    const errors = collectErrors(page);
    const also: string[] = [];
    for (const [key, url] of Object.entries(ALSO)) if ((await page.request.get(url)).ok()) also.push(key);
    const state = await open(page, `${BASE}&also=${also.join(",")}`, "done");
    mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, "sphere-readback.png") });
    const c = state.info.checks!;
    console.log(`demo 18 checks: ${JSON.stringify(c)}`);
    console.log(`demo 18 trackers: ${JSON.stringify(state.info.trackers)}`);
    const detail = JSON.stringify({ ...state, info: { ...state.info, snapshot: undefined } }, null, 2) + `\nerrors: ${errors.join("\n")}`;
    expect(state.error, detail).toBeUndefined();
    expect(state.presentation, detail).toBe("readback");
    expect(state.uncaptured, detail).toEqual([]);

    // the page: the sphere, GPU-built 8³ bricks, the default look, an image that is not flat
    expect(state.info.asset, detail).toBe("sphere");
    expect(state.info.bounds, detail).toBe("3");
    expect(state.info.phase, detail).toBe("dual");
    expect(state.info.tint, detail).toBe("grey");
    expect(state.info.hasBrickMajorant, detail).toBe(true);
    expect(state.info.majorantBuilt, detail).toBe(true);
    expect(state.info.majorantDims, detail).toEqual([13, 13, 13]); // ceil((101 + 2) / 8) cells per axis
    expect(state.info.snapshot!.spread, detail).toBeGreaterThan(20);

    // The trackers, per volume.
    expect(Object.keys(state.info.trackers).sort(), detail).toEqual(["sphere", ...also].sort());
    for (const [asset, t] of Object.entries(state.info.trackers)) {
      for (const bounds of ["bricks", "global", "nodeMax"] as const) {
        const where = `${asset} ${bounds}`;
        // twins: the same track on the CPU, draw for draw
        const twin = t.twin[bounds];
        expect(twin.tracks, `${where}\n${detail}`).toBe(384);
        expect(twin.agree, `${where}: share of tracks that agree\n${detail}`).toBeGreaterThanOrEqual(0.97);
        expect(twin.hits, `${where}: some tracks collide\n${detail}`).toBeGreaterThan(20);
        expect(twin.maxValueError, `${where}\n${detail}`).toBeLessThan(5e-4);
        expect(twin.maxDistanceError, `${where}\n${detail}`).toBeLessThan(1e-4);
        // Beer-Lambert: both trackers, every channel
        const b = t.beerLambert[bounds];
        expect(b.rays, `${where}\n${detail}`).toBeGreaterThanOrEqual(60);
        expect(b.meanTransmittance, `${where}\n${detail}`).toBeGreaterThan(0.1); // the rays cross the volume and miss it
        expect(b.meanTransmittance, `${where}\n${detail}`).toBeLessThan(0.97);
        for (const [name, a] of [...b.ratio.map((r, k) => [`ratio channel ${k}`, r] as const), ["delta", b.delta] as const]) {
          expect(Math.abs(a.pooledZ), `${where} ${name}\n${detail}`).toBeLessThan(4);
          expect(a.outliers, `${where} ${name}\n${detail}`).toBeLessThanOrEqual(0.03);
          expect(a.meanAbsError, `${where} ${name}\n${detail}`).toBeLessThan(0.05);
        }
      }
    }

    // white furnace: every path that is not cut short returns exactly the sky (grey), or the sky on average (coloured)
    expect(c.furnace.truncated, detail).toBeLessThan(1e-3);
    expect(Math.abs(c.furnace.mean - 1), detail).toBeLessThan(1e-3);
    expect(c.furnace.max, detail).toBeLessThanOrEqual(1 + 1e-5);
    expect(c.furnaceColoured.truncated, detail).toBeLessThan(1e-3);
    expect(Math.abs(c.furnaceColoured.pooledZ), detail).toBeLessThan(4);
    expect(Math.abs(c.furnaceColoured.mean - 1), detail).toBeLessThan(0.02);

    // the phase function: sampling and density agree with the lobes, one lobe and two
    for (const name of ["dual", "hg"] as const) {
      c.phase[name].z.forEach((z, k) => expect(Math.abs(z), `phase ${name} moment ${k}: ${c.phase[name].means[k]} vs ${c.phase[name].expected[k]}\n${detail}`).toBeLessThan(4));
    }
    expect(c.phase.dual.expected[0], detail).toBeCloseTo(0.58, 6); // 0.8 · 0.8 + 0.2 · (-0.3)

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

  test("environment map (EX1f-d): the kernel samples it as environment.ts does, and MIS keeps the furnace at 1", async ({ page }) => {
    const errors = collectErrors(page);
    const hosted = (await page.request.get(SKY_MAP)).ok();
    const state = await open(page, `${BASE}&sky=map`, "done");
    const env = (state.info as unknown as { environment: EnvironmentChecks }).environment;
    const skySource = (state.info as unknown as { skySource: { kind: string; url: string | null; size: number[] | null } }).skySource;
    console.log(`demo 18 environment (${hosted ? "hosted .hdr" : "no .hdr: baked"}): ${JSON.stringify({ ...env, skySource })}`);
    const detail = JSON.stringify({ env, skySource }) + `\nerrors: ${errors.join("\n")}`;
    expect(state.error, detail).toBeUndefined();
    expect(state.uncaptured, detail).toEqual([]);
    expect((state.info as unknown as { sky: string }).sky, detail).toBe("map");
    if (hosted) {
      // the page traced with the Poly Haven .hdr, and the kernel samples that real map as environment.ts does
      expect(skySource.kind, detail).toBe("file");
      expect(skySource.url, detail).toMatch(/skies\/kloofendal_43d_clear_puresky_1k\.hdr$/);
      expect(skySource.size, detail).toEqual([1024, 512]);
      expect(env.twinMap!.samples, detail).toBe(64 * 36);
      expect(env.twinMap!.agree / env.twinMap!.samples, detail).toBeGreaterThanOrEqual(0.995);
      // a visible sun: most light samples land on a handful of texels
      expect(env.twinMap!.sunShare, detail).toBeGreaterThan(0.3);
    } else {
      // without the file (CI): the procedural sky baked into a map, no error
      expect(skySource.kind, detail).toBe("baked");
      expect(env.twinMap, detail).toBeNull();
    }
    expect(state.info.snapshot!.spread, detail).toBeGreaterThan(20);
    // the twin: the same texel, radiance and density for (nearly) every draw; directions to f32 rounding
    expect(env.twin.samples, detail).toBe(64 * 36);
    expect(env.twin.agree / env.twin.samples, detail).toBeGreaterThanOrEqual(0.995);
    // white furnace under a constant map: light samples plus weighted escapes still return the map
    expect(env.furnace.truncated, detail).toBeLessThan(1e-3);
    expect(Math.abs(env.furnace.pooledZ), detail).toBeLessThan(4);
    expect(Math.abs(env.furnace.mean - 1), detail).toBeLessThan(0.02);
    expect(errors, detail).toEqual([]);
  });

  test("fail-before: an escape that ignores the MIS weight counts the map twice", async ({ page }) => {
    const state = await open(page, `${BASE}&sky=map&mutate=mis`, "done");
    const env = (state.info as unknown as { environment: EnvironmentChecks }).environment;
    console.log(`demo 18 environment mutated: ${JSON.stringify(env)}`);
    expect(state.error, JSON.stringify(state.error)).toBeUndefined();
    expect(env.furnace.pooledZ).toBeGreaterThan(6);
  });

  test("fail-before: a halved bound breaks the trackers and the checks see it", async ({ page }) => {
    const state = await open(page, `${BASE}&mutate=majorant&checks=trackers`, "done");
    const t = state.info.trackers.sphere!;
    console.log(`demo 18 mutated: ${JSON.stringify(t)}`);
    expect(state.error, JSON.stringify(state.error)).toBeUndefined();
    for (const bounds of ["bricks", "global"] as const) {
      // too few tentative collisions: delta tracking lets too much light through
      expect(t.beerLambert[bounds].delta.pooledZ, bounds).toBeGreaterThan(6);
      // and neither tracker follows its twin
      expect(t.twin[bounds].agree, bounds).toBeLessThan(0.7);
    }
  });

  test("controls: bricks or the global bound without touching the pool, colours, phase and the heat-map views", async ({ page }) => {
    await page.setViewportSize({ width: 1100, height: 620 });
    const errors = collectErrors(page);
    await slowDown(page);
    const state = await open(page, "presentation=readback&asset=sphere&size=64x36&spp=2", "ready");
    expect(state.error).toBeUndefined();
    expect(state.info.samples).toBe(2);
    expect(state.info.bounds).toBe("3");
    const { poolVersion, poolRevision } = state.info;
    const bricks = state.info.counters!;

    // Every `info` the page publishes from here on (`__DEMO18_LOG__`), so the test sees the states between its polls
    // too: a slow machine once polled an `info` that named the new bounds beside the old image's samples and bricks.
    await page.evaluate(() => {
      const w = window as unknown as { __DEMO18__: { info: Record<string, unknown> }; __DEMO18_LOG__: unknown[]; __DEMO18_ON_INFO__?: ((info: Record<string, unknown>) => void) | null };
      let info = w.__DEMO18__.info;
      w.__DEMO18_LOG__ = [];
      Object.defineProperty(w.__DEMO18__, "info", {
        enumerable: true,
        get: () => info,
        set: (next: Record<string, unknown>) => {
          info = next;
          w.__DEMO18_LOG__.push(next);
          w.__DEMO18_ON_INFO__?.(next);
        },
      });
    });

    // The state that met the condition (not a later one).
    const settle = async (expected: (i: State["info"]) => boolean): Promise<State> => {
      let met: State | undefined;
      await expect
        .poll(
          async () => {
            const s = (await page.evaluate(() => (window as unknown as { __DEMO18__: unknown }).__DEMO18__)) as State;
            if (s.error !== undefined) throw new Error(s.error);
            if (expected(s.info)) met = s;
            return met !== undefined;
          },
          { timeout: 120_000 },
        )
        .toBe(true);
      return met!;
    };

    // one global limit: one step per ray, more lookups; nothing in the pool changes (a flag in the kernel's uniform)
    await page.selectOption("#ctl-bounds", "global");
    const global = await settle((i) => i.bounds === "global" && i.samples === 2);
    expect(global.info.hasBrickMajorant).toBe(true);
    expect(global.info.counters!.lookups).toBeGreaterThan(bricks.lookups);
    expect(global.info.counters!.steps).toBeLessThan(bricks.steps);
    expect(global.info.poolVersion).toBe(poolVersion);
    expect(global.info.poolRevision).toBe(poolRevision);
    await expect(page.getByTestId("stats")).toContainText("one global limit");

    // back to bricks of another size (a rebuild on the GPU)
    await page.selectOption("#ctl-bounds", "4");
    const coarse = await settle((i) => i.bounds === "4" && i.samples === 2);
    expect(coarse.info.majorantDims).toEqual([7, 7, 7]);
    expect(coarse.info.poolVersion).toBe(poolVersion);
    await expect(page.getByTestId("stats")).toContainText("bricks of 16³ voxels, 7 × 7 × 7 of them");

    // a coloured medium, and one lobe chosen while the coloured image is still adding up (after its first sample):
    // the image starts again and still gets all its samples
    await page.evaluate(() => {
      const w = window as unknown as { __DEMO18_ON_INFO__?: ((info: Record<string, unknown>) => void) | null };
      w.__DEMO18_ON_INFO__ = (info) => {
        if (info.tint !== "warm" || info.samples !== 1) return;
        w.__DEMO18_ON_INFO__ = null;
        const select = document.querySelector<HTMLSelectElement>("#ctl-phase")!;
        select.value = "hg";
        select.dispatchEvent(new Event("change", { bubbles: true }));
      };
    });
    await page.selectOption("#ctl-tint", "warm");
    await settle((i) => i.tint === "warm" && i.phase === "hg" && i.samples === 2);

    // then a heat-map view (the same samples, drawn again)
    await page.selectOption("#ctl-view", "lookups");
    const heat = await settle((i) => i.view === "lookups");
    expect(heat.info.samples).toBe(2);
    await expect(page.getByTestId("stats")).toContainText("heat map");
    await expect(page.getByTestId("stats")).toContainText("density lookups");
    mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: path.join(SHOTS, "sphere-lookups-heat.png") });

    // another volume (when its file is served): it is traced and shown without another nudge
    if ((await page.request.get(ALSO.smoke!)).ok()) {
      await page.selectOption("#ctl-asset", "smoke");
      const smoke = await settle((i) => i.asset === "smoke" && i.samples === 2);
      expect(smoke.info.majorantBuilt).toBe(true);
    }

    // Every published `info` describes the image it comes with: the settings it names are the ones its samples were
    // traced with (a change shows with the first sample of the new image, never beside the old image's count), and
    // the bricks it names are the ones the kernel walked.
    const log = (await page.evaluate(() => (window as unknown as { __DEMO18_LOG__: unknown }).__DEMO18_LOG__)) as State["info"][];
    const settings = (i: State["info"]): string => [i.asset, i.bounds, i.tint, i.phase].join(" ");
    const brief = (i: State["info"]): string => `${settings(i)} view=${i.view} samples=${i.samples} dims=${i.majorantDims?.join("x")}`;
    const trail = log.map(brief).join("\n");
    expect(log.length, trail).toBeGreaterThan(8);
    let previous = state.info;
    for (const [k, info] of log.entries()) {
      const where = `info ${k}: ${brief(info)}\n${trail}`;
      if (settings(info) !== settings(previous)) expect(info.samples, `new settings come with a new image\n${where}`).toBe(1);
      else expect(info.samples, `the image only adds samples\n${where}`).toBeGreaterThanOrEqual(previous.samples);
      if (info.asset === "sphere" && info.bounds === "4") expect(info.majorantDims, where).toEqual([7, 7, 7]);
      if (info.asset === "sphere" && info.bounds === "3") expect(info.majorantDims, where).toEqual([13, 13, 13]);
      previous = info;
    }

    const last = (await page.evaluate(() => (window as unknown as { __DEMO18__: unknown }).__DEMO18__)) as State;
    expect(last.error).toBeUndefined();
    expect(last.uncaptured).toEqual([]);
    expect(errors).toEqual([]);
  });
});
