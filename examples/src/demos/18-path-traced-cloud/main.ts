/**
 * Demo 18 · Path-traced cloud (EX1f): a progressive volumetric path tracer on raw WebGPU, written against the
 * public API only (`@pmndrs/vdb` and `@pmndrs/vdb/tools`; examples/test/demo-18-imports.test.ts walks the graph).
 * It shows what the core gives a path tracer:
 *
 *   - one `VDBGridPool` holds the volumes (one storage buffer in the kernel, a grid id per volume);
 *   - `pool.buildMajorant(id, …)` builds, on the GPU, an upper bound of the density per brick of voxels;
 *   - a generated WGSL module with `profile: 'majorant'` and its tracking helpers gives the kernel a walk along a
 *     ray (segments, each with its bound: `vdbMajorantInitWorld`) and the two trackers on it: `vdbDeltaTrack` for
 *     the bounces and `vdbRatioTrack` for the shadow rays (shader.ts is what is left for the host to write).
 *
 * The "bounds" control swaps the bricks for the grid's one global bound (`vdbMajorantInitGlobal`: the same module,
 * the same pool, a flag in a uniform). The image stays the same; the lookups per path do not, and the heat-map
 * views and the counters in the caption show it. "Colours" gives each colour channel its own extinction: the
 * channels share one walk and one bound, the largest channel's.
 *
 * Files: shader.ts (the WGSL), tracer.ts (pipelines, bind groups, the per-frame recording), presenter.ts (canvas or
 * readback), checks.ts (`?test=1`: the trackers against the tools' CPU twins and against Beer-Lambert, a white
 * furnace, the phase function, bricks vs global).
 *
 * "Sky" (EX1f-d) swaps the procedural sky and its sun (a delta light) for an environment map with the sun in it as a
 * small disc: the kernel samples the map at each bounce and weights that light sample against the phase-sampled
 * escape by multiple importance sampling (environment.ts, environment-wgsl.ts). The maps are Radiance `.hdr` files: the
 * site hosts two CC0 Poly Haven skies (`fixtures/skies/`, examples/assets.manifest.json); without them "map" bakes the
 * procedural sky and sun into one. `?env=<url>` loads any `.hdr`.
 *
 * Query: `?asset=wdas|smoke|sphere|bunny`, `?bounds=global|4|8|16|32|64`, `?view=image|steps|lookups|nulls`,
 * `?phase=dual|hg`, `?tint=grey|warm|cool`, `?sky=gradient|map|sunset|baked`, `?env=<.hdr url>`, `?presentation=readback` (+ `?spp=N` samples before it shows,
 * `?size=WxH`), `?still=1`, `?panel=0`, `?test=1` (runs the checks into `__DEMO18__.info.checks`, on `?asset=`
 * and then on each of `?also=smoke,wdas`; `?mutate=majorant` breaks the trackers on purpose, `?mutate=mis` the
 * environment's MIS weight).
 */
import "../webgpu-gate.js";
import { fixtureUrl, HOSTED } from "../assets.js";
import { VDBGridPool, vdbCheckModule, type VDBGridInfo } from "@pmndrs/vdb";
import { NvdbFile, buildFromVdb, parseVdb, vdbValueRange } from "@pmndrs/vdb/tools";
import { MiB, PRESENTATION, STILL, fetchWithProgress, mountShowcase, params, probe, snapshotOf, type Control } from "../showcase-ui.js";
import { runChecks, runEnvironmentChecks, runTrackerChecks, type EnvironmentChecks, type TrackerChecks } from "./checks.js";
import { bakeSky, decodeRgbe, type EquirectMap } from "./environment.js";
import { createPresenter } from "./presenter.js";
import { MAX_LOOKUPS, VIEWS, type View } from "./shader.js";
import { MODULE_OPTIONS, NODE_MAX_OPTIONS, PathTracer, type PathCounters, type TraceInput, type Vec3 } from "./tracer.js";

const ui = mountShowcase({
  number: "18",
  title: "Path-traced cloud",
  blurb:
    "A small path tracer follows light through the cloud, bounce by bounce, and the picture clears up as samples add up. The library tells it how dense each brick of the cloud can be at most, so it steps over empty space and reads the cloud only where it has to. Set <b>bounds</b> to one global limit and watch the lookups per path climb. <b>Colours</b> lets the cloud dim blue or red light more than the rest.",
  stateKey: "__DEMO18__",
});
const state = ui.state;

const TEST = params.get("test") === "1";
const FOV = (40 * Math.PI) / 180;
/** The accumulation stops here (the image is as clean as an 8-bit canvas shows). */
const MAX_SAMPLES = 4096;
/** The count per path at the top of the heat-map scale. */
const HEAT_MAX = 256;

// ------------------------------------------------------------------------------------------------ volumes

interface Asset {
  key: string;
  label: string;
  url: string;
  /** Where the density slider starts: the optical depth through the volume's longest side at its peak value. */
  density: number;
  /** Not in the hosted set: offered only when the file is there. */
  local?: boolean;
}
const ASSETS: Asset[] = [
  { key: "wdas", label: "WDAS cloud", url: fixtureUrl("wdas/wdas_cloud_quarter_fp8.nvdb"), density: 150 },
  { key: "smoke", label: "OpenVDB smoke", url: fixtureUrl("vdb-samples/smoke.vdb"), density: 40 },
  { key: "sphere", label: "Fog sphere", url: fixtureUrl("primitives/sphere_fog_float.nvdb"), density: 12 },
  { key: "bunny", label: "Bunny cloud (local file)", url: fixtureUrl("vdb-samples/bunny_cloud.vdb"), density: 80, local: true },
];

/** `global`: the grid's one bound; `nodeMax`: the tree's node maxima; a number: bricks of 2^n voxels per side. */
type Bounds = "global" | "nodeMax" | "2" | "3" | "4" | "5" | "6";
const BOUNDS: { value: Bounds; label: string; query: string }[] = [
  { value: "2", label: "bricks of 4³ voxels", query: "4" },
  { value: "3", label: "bricks of 8³ voxels", query: "8" },
  { value: "4", label: "bricks of 16³ voxels", query: "16" },
  { value: "5", label: "bricks of 32³ voxels", query: "32" },
  { value: "6", label: "bricks of 64³ voxels", query: "64" },
  { value: "global", label: "one global limit", query: "global" },
  { value: "nodeMax", label: "the tree's node maxima", query: "nodes" },
];

/** The phase function: two Henyey-Greenstein lobes (the froxel renderer's default: 0.8 forward, -0.3 back at a share of 0.2), or one. */
const PHASES = { dual: { gBack: -0.3, back: 0.2 }, hg: { gBack: 0, back: 0 } } as const;
type Phase = keyof typeof PHASES;
/** Extinction per colour channel, relative to the densest one. */
const TINTS: Record<string, { label: string; rgb: Vec3 }> = {
  grey: { label: "all alike (white cloud)", rgb: [1, 1, 1] },
  warm: { label: "blue dimmed most (warm shadows)", rgb: [0.45, 0.7, 1] },
  cool: { label: "red dimmed most (cool shadows)", rgb: [1, 0.7, 0.45] },
};

/** A volume in the pool, with what the page needs to frame and scale it. */
interface Volume {
  asset: Asset;
  id: number;
  /** The NanoVDB image (kept for the CPU twin of `?test=1`). */
  image: Uint32Array;
  info: VDBGridInfo;
  /** log2 of the brick size its majorant range holds now (`null`: no bricks built yet). */
  bricks: number | null;
  center: Vec3;
  /** Its world box's longest side and diagonal. */
  side: number;
  diagonal: number;
  /** The largest density value in the grid. */
  peak: number;
}

const numberParam = (name: string, fallback: number): number => {
  const v = Number(params.get(name));
  return params.has(name) && Number.isFinite(v) ? v : fallback;
};

/**
 * The skies: the gradient with a delta sun; "map", a Radiance `.hdr` (`?env=<url>`, else the CC0 Poly Haven clear sky
 * the site hosts; without that file, the procedural sky baked into a map); "sunset", the second hosted `.hdr`;
 * "baked", the procedural sky baked into a map (its sun follows the sliders). Every map is sampled with MIS.
 */
type Sky = "gradient" | "map" | "sunset" | "baked";
const SKIES: readonly Sky[] = ["gradient", "map", "sunset", "baked"];
/** The hosted `.hdr` skies (examples/assets.manifest.json, `polyhaven-sky-*`; git-ignored `fixtures/skies/` locally). */
const SKY_FILES: Record<"map" | "sunset", { url: string; label: string }> = {
  map: { url: fixtureUrl("skies/kloofendal_43d_clear_puresky_1k.hdr"), label: "clear midday (Poly Haven, CC0)" },
  sunset: { url: fixtureUrl("skies/belfast_sunset_puresky_1k.hdr"), label: "sunset (Poly Haven, CC0)" },
};

/** The adjustable state (controls write it, the frame reads it). */
const look = {
  asset: params.get("asset") ?? "",
  bounds: (BOUNDS.find((b) => b.query === params.get("bounds"))?.value ?? "3") as Bounds,
  view: (VIEWS.includes(params.get("view") as View) ? params.get("view") : "image") as View,
  /** Optical depth through the volume's longest side at its peak density. */
  density: numberParam("density", 0), // 0: the volume's own default
  albedo: numberParam("albedo", 1),
  phase: (params.get("phase") === "hg" ? "hg" : "dual") as Phase,
  /** Anisotropy of the (forward) lobe. */
  anisotropy: numberParam("g", 0.8),
  tint: params.get("tint") && TINTS[params.get("tint")!] ? params.get("tint")! : "grey",
  /** The procedural sky with the sun as a delta light, or an environment map sampled with MIS. */
  sky: (params.has("env") ? "map" : SKIES.includes(params.get("sky") as Sky) ? params.get("sky") : "gradient") as Sky,
  sunElevation: 38,
  sunAzimuth: 140,
  bounces: numberParam("bounces", 128),
  exposure: 1,
  /** Rendered pixels per canvas pixel, per axis. */
  scale: numberParam("scale", 0.5),
};
const SUN_COLOR: Vec3 = [1.0, 0.92, 0.8];
const SUN_STRENGTH = 10;
const SKY = { zenith: [0.07, 0.17, 0.5] as Vec3, horizon: [0.38, 0.52, 0.78] as Vec3, ground: [0.1, 0.095, 0.085] as Vec3 };
/** The sun's angular radius in the baked map (a little over twice the real sun's, so a 512-wide map resolves it). */
const SUN_RADIUS = 0.012;

function sunDirection(): Vec3 {
  const e = (look.sunElevation * Math.PI) / 180;
  const a = (look.sunAzimuth * Math.PI) / 180;
  return [Math.cos(e) * Math.cos(a), Math.sin(e), Math.cos(e) * Math.sin(a)];
}

async function main(): Promise<void> {
  //* 1. The host's device, with the limits the pool may grow into, and where the frames go.
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter.");
  state.adapter = [adapter.info.vendor, adapter.info.architecture, adapter.info.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => {
    const message = (e as GPUUncapturedErrorEvent).error.message;
    state.uncaptured.push(message);
    ui.fail(`WebGPU: ${message}`);
  });
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:none;cursor:grab";
  ui.app.append(canvas);
  const presenter = createPresenter(device, canvas, PRESENTATION);

  //* 2. One pool for every volume, and the kernel compiled against it (one generated module, one binding).
  const pool = await VDBGridPool.create(device, { label: "demo-18 volumes" });
  ui.status("compiling the path tracer…", null);
  const tracer = await PathTracer.create(device, pool, presenter.format, TEST ? mutation() : undefined);

  //* The environment map: a `.hdr` (`?env=`, or a hosted sky), or the procedural sky and sun baked into one (again when
  //* the sun moves). The hosted files are optional (git-ignored locally, CI has none): probe, and bake without them.
  const envUrl = params.get("env");
  const skyUrl = (sky: "map" | "sunset"): string => (sky === "map" && envUrl ? envUrl : SKY_FILES[sky].url);
  const skyOffered = { map: Boolean(envUrl) || (await probe(SKY_FILES.map.url)), sunset: !envUrl && (await probe(SKY_FILES.sunset.url)) };
  if (look.sky === "sunset" && !skyOffered.sunset) look.sky = "map";
  const skyMaps = new Map<"map" | "sunset", EquirectMap>();
  /** Fetches and decodes a sky's `.hdr` once (nothing for a sky without a file: it bakes). */
  async function loadSky(sky: Sky): Promise<void> {
    if ((sky !== "map" && sky !== "sunset") || !skyOffered[sky] || skyMaps.has(sky)) return;
    ui.status(`loading the ${sky === "map" && envUrl ? ".hdr map" : SKY_FILES[sky].label} sky…`, null);
    const bytes = await fetchWithProgress(skyUrl(sky), (got, total) => ui.status(`loading the sky… ${MiB(got)}`, total ? got / total : null));
    skyMaps.set(sky, decodeRgbe(new Uint8Array(bytes)));
    ui.status("");
  }
  await loadSky(look.sky);
  /** The map the frame was traced with: "file" (a decoded `.hdr`), "baked" or none ("gradient"). */
  let skySource: { kind: "gradient" | "file" | "baked"; url: string | null; size: [number, number] | null } = { kind: "gradient", url: null, size: null };
  let mapKey = "";
  function syncEnvironment(): void {
    const file = look.sky === "map" || look.sky === "sunset" ? (skyMaps.get(look.sky) ?? null) : null;
    const key = look.sky === "gradient" ? "none" : file ? `file:${look.sky}` : `${look.sunElevation},${look.sunAzimuth}`;
    if (key === mapKey) return;
    mapKey = key;
    if (look.sky === "gradient") {
      tracer.setEnvironment(null);
      skySource = { kind: "gradient", url: null, size: null };
      return;
    }
    const map = file ?? bakeSky({ width: 512, height: 256, ...SKY, toSun: sunDirection(), sun: SUN_COLOR.map((c) => c * SUN_STRENGTH), sunRadius: SUN_RADIUS });
    tracer.setEnvironment(map);
    skySource = { kind: file ? "file" : "baked", url: file ? skyUrl(look.sky as "map" | "sunset") : null, size: [map.width, map.height] };
  }

  //* 3. Volumes load on demand and stay in the pool; the kernel picks one by id.
  const volumes = new Map<string, Volume>();
  async function loadVolume(asset: Asset): Promise<Volume> {
    const loaded = volumes.get(asset.key);
    if (loaded) return loaded;
    const bytes = await fetchWithProgress(asset.url, (got, total) => ui.status(`loading ${asset.label}… ${MiB(got)}`, total ? got / total : null));
    ui.status(`reading ${asset.label}…`, null);
    await new Promise((r) => setTimeout(r, 0)); // let the status line draw before the parse blocks the page
    let image: Uint32Array;
    if (asset.url.endsWith(".nvdb")) {
      image = NvdbFile.fromArrayBuffer(bytes).gridImage(0);
    } else {
      const grid = parseVdb(bytes).grids.find((g) => g.valueType === "float");
      if (!grid) throw new Error(`${asset.url}: no float grid`);
      image = buildFromVdb(grid);
    }
    // add() stages the image; the next pool.update(encoder) uploads it (and may grow the buffer).
    const id = pool.add(image, { label: asset.key });
    // The grid's one global bound. The pool's default, max(root max, background), is safe but can be loose (the fog
    // sphere stores a background of 3 that no voxel holds); vdbValueRange reads the exact one for the field the
    // kernel samples (0 outside the grid's box). It is a fair "one global limit" to compare the bricks with.
    pool.setValueMax(id, vdbValueRange(image, { outside: "zero" }).max);
    const info = pool.info(id);
    vdbCheckModule(pool, MODULE_OPTIONS); // throws if the kernel's module cannot decode this grid's type
    vdbCheckModule(pool, NODE_MAX_OPTIONS); // and the node-maxima module: it also needs the grid's statistics
    const { min, max } = info.worldBBox;
    const sides = [0, 1, 2].map((k) => max[k]! - min[k]!);
    const volume: Volume = {
      asset,
      id,
      image,
      info,
      bricks: null,
      center: [0, 1, 2].map((k) => (min[k]! + max[k]!) / 2) as Vec3,
      side: Math.max(...sides),
      diagonal: Math.hypot(...sides),
      peak: info.valueMax,
    };
    volumes.set(asset.key, volume);
    return volume;
  }

  /**
   * The bricks the walk uses, built on the GPU by the next `pool.update(encoder)` for the same `outside` as the
   * module. "One global limit" changes nothing in the pool (the bricks stay as they are): the kernel starts that
   * walk with `vdbMajorantInitGlobal`, which does not read them.
   */
  function applyBounds(volume: Volume, bounds: Bounds): void {
    const bricks = bounds === "global" || bounds === "nodeMax" ? (volume.bricks ?? 3) : Number(bounds);
    if (volume.bricks === bricks) return;
    pool.buildMajorant(volume.id, { brickLog2: bricks, outside: "zero" });
    volume.bricks = bricks;
    volume.info = pool.info(volume.id);
  }

  // The asset list: the hosted set, plus local-only files that are there.
  const offered: Asset[] = [];
  for (const asset of ASSETS) {
    if (asset.local ? !HOSTED && (await probe(asset.url)) : asset.key === look.asset || (await probe(asset.url))) offered.push(asset);
  }
  if (offered.length === 0) throw new Error("No volume found. Run pnpm fixtures:bake (the fog sphere) or pnpm fixtures:vdb-samples (the smoke).");
  if (!offered.some((a) => a.key === "wdas")) ui.note("WDAS cloud not found (fixtures/wdas/, local only): showing another volume.");
  let volume = await loadVolume(offered.find((a) => a.key === look.asset) ?? offered[0]!);
  look.asset = volume.asset.key;
  if (!(look.density > 0)) look.density = volume.asset.density;

  //* 4. Camera: an orbit around the volume.
  const orbit = { yaw: 0.5, pitch: 0.12, distance: 1, target: [0, 0, 0] as Vec3 };
  function frameVolume(v: Volume): void {
    orbit.target = [...v.center];
    orbit.distance = 1.25 * v.diagonal;
  }
  frameVolume(volume);
  if (TEST) orbit.distance = 0.8 * volume.diagonal; // closer: most rays of the checks cross the volume

  function traceInput(): TraceInput {
    const { yaw, pitch, distance, target } = orbit;
    const back: Vec3 = [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
    const eye = target.map((v, k) => v + back[k]! * distance) as Vec3;
    const forward = back.map((v) => -v) as Vec3;
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const map = look.sky !== "gradient";
    return {
      grid: volume.id,
      camera: { eye, right, up, forward, tanHalfFov: Math.tan(FOV / 2) },
      // "density" is an optical depth, so the same number looks alike on every volume, whatever its units
      sigma: TINTS[look.tint]!.rgb.map((c) => (c * look.density) / (volume.side * volume.peak)) as Vec3,
      phase: { g: look.anisotropy, ...PHASES[look.phase] },
      bounds: look.bounds === "global" || look.bounds === "nodeMax" ? look.bounds : "bricks",
      albedo: look.albedo,
      toSun: sunDirection(),
      // with the map, the sun is a disc in it (sampled with the sky), not a delta light
      sun: map ? [0, 0, 0] : (SUN_COLOR.map((c) => c * SUN_STRENGTH) as Vec3),
      sky: SKY,
      environment: map ? { intensity: 1 } : undefined,
      maxScatters: look.bounces,
    };
  }

  //* 5. The frame. One encoder: pool.update first, then the kernel that reads the pool, then the present pass.
  const fixedSize = /^(\d+)x(\d+)$/.exec(params.get("size") ?? (TEST ? "64x36" : ""));
  let restart = true; // something the image depends on changed: start the accumulation again
  let redraw = true; // only the present pass needs to run again
  let inFlight = false;
  let counters: PathCounters | null = null;
  /**
   * What the accumulated image was traced with, and the view last drawn. The caption and `__DEMO18__.info` describe
   * these, not `look`: a control can change `look` while a frame is in flight, and that frame (and its samples)
   * still belong to the old settings. The new ones show with the first sample traced with them.
   */
  const shown = { bounds: look.bounds, phase: look.phase, tint: look.tint, sky: look.sky, view: look.view, skySource };

  /** Records and submits one frame: one more sample per pixel (unless `sample` is false), then the present pass. */
  async function renderFrame(o: { sample?: boolean; present?: boolean; input?: TraceInput } = {}): Promise<void> {
    inFlight = true;
    try {
      const size = presenter.resize();
      const width = fixedSize ? Number(fixedSize[1]) : Math.max(16, Math.round(size.width * look.scale));
      const height = fixedSize ? Number(fixedSize[2]) : Math.max(16, Math.round(size.height * look.scale));
      if (width !== tracer.width || height !== tracer.height) tracer.resize(width, height);
      applyBounds(volume, look.bounds);
      if (restart) {
        tracer.reset();
        syncEnvironment();
        Object.assign(shown, { bounds: look.bounds, phase: look.phase, tint: look.tint, sky: look.sky, skySource });
      }
      restart = false;
      redraw = false;

      const input = o.input ?? traceInput();
      await tracer.prepare(input.bounds); // the node-maxima pipeline compiles the first time it is asked for
      const encoder = device.createCommandEncoder({ label: "demo-18 frame" });
      pool.update(encoder); // uploads staged grids and records the staged majorant builds
      const traced = (o.sample ?? true) && tracer.samples < MAX_SAMPLES;
      if (traced) tracer.trace(encoder, input);
      if (o.present ?? true) {
        shown.view = look.view;
        tracer.present(encoder, presenter.view(), { view: look.view, exposure: look.exposure, heatMax: HEAT_MAX });
        presenter.afterPass(encoder);
      }
      device.queue.submit([encoder.finish()]); // submitted before the next pool.update
      await device.queue.onSubmittedWorkDone();
      if (o.present ?? true) await presenter.show();
      if (traced) counters = (await tracer.counters()) ?? counters;
      if (pool.lastError) throw pool.lastError;
      state.frames++;
      describe();
    } finally {
      inFlight = false;
    }
  }

  function describe(): void {
    const info = volume.info;
    const dims = info.majorantDims;
    const side = 2 ** (volume.bricks ?? 0);
    const bounds = shown.bounds === "nodeMax" ? "the tree's node maxima (a second module, vendored reader; the bricks are not read)" : shown.bounds === "global" ? `one global limit (${info.valueMax.toPrecision(3)}; the bricks are not read)` : `bricks of ${side}³ voxels, ${dims?.join(" × ")} of them, built on the GPU`;
    const c = counters;
    state.info = {
      ...state.info,
      asset: volume.asset.key,
      gridType: info.type,
      bounds: shown.bounds,
      phase: shown.phase,
      tint: shown.tint,
      sky: shown.sky,
      skySource: shown.skySource,
      hasBrickMajorant: info.hasBrickMajorant,
      majorantBuilt: info.majorantBuilt,
      majorantDims: dims,
      size: [tracer.width, tracer.height],
      samples: tracer.samples,
      view: shown.view,
      counters: c,
      poolBytes: pool.byteLength,
      poolVersion: pool.version,
      poolRevision: pool.revision,
    };
    const scale = shown.view === "image" ? "" : `\nheat map: black is 0, white is ${HEAT_MAX} or more per path (log scale)`;
    ui.stats(
      `${state.adapter || "WebGPU"}\n` +
        `${volume.asset.label} · ${info.type} · ${MiB(pool.byteLength)} pool\n` +
        `bounds: ${bounds}\n` +
        `sky: ${shown.skySource.kind === "gradient" ? "gradient, the sun as a point light" : `environment map${shown.skySource.kind === "file" ? ` (${shown.skySource.url!.split("/").pop()}, ${shown.skySource.size!.join(" × ")})` : " (the sky and sun, baked)"}, sampled with MIS`}\n` +
        `${tracer.width} × ${tracer.height} · ${tracer.samples} samples per pixel${tracer.samples >= MAX_SAMPLES ? " (done)" : ""}\n` +
        (c
          ? `per path: ${c.steps.toFixed(1)} steps through the bounds · ${c.lookups.toFixed(1)} density lookups (${(c.lookups - c.scatters).toFixed(1)} null) · ${c.scatters.toFixed(1)} bounces` +
            (c.truncated > 0.0005 ? `\n${(c.truncated * 100).toFixed(1)} % of paths cut short (max bounces, or ${MAX_LOOKUPS} lookups)` : "")
          : "per path: …") +
        scale,
    );
  }

  //* Controls (the gallery strip). Anything the light depends on restarts the accumulation.
  const changed = (): void => void (restart = true);
  let densityControl: Control<number> | null = null;
  if (!TEST) {
    ui.select("asset", "volume", offered.map((a) => ({ value: a.key, label: a.label })), look.asset, (key) => {
      look.asset = key;
      void switchVolume(offered.find((a) => a.key === key)!);
    });
    ui.select<Bounds>("bounds", "bounds", BOUNDS, look.bounds, (v) => {
      look.bounds = v;
      changed();
    });
    ui.select<View>(
      "view",
      "show",
      [
        { value: "image", label: "the image" },
        { value: "steps", label: "steps through the bounds" },
        { value: "lookups", label: "density lookups" },
        { value: "nulls", label: "null collisions" },
      ],
      look.view,
      (v) => {
        look.view = v;
        redraw = true;
      },
    );
    densityControl = ui.range("density", "density", 2, 400, 1, look.density, (v) => ((look.density = v), changed()));
    ui.range("albedo", "albedo", 0.5, 1, 0.01, look.albedo, (v) => ((look.albedo = v), changed()));
    ui.select(
      "tint",
      "colours",
      Object.entries(TINTS).map(([value, t]) => ({ value, label: t.label })),
      look.tint,
      (v) => ((look.tint = v), changed()),
    );
    ui.select<Phase>(
      "phase",
      "scattering",
      [
        { value: "dual", label: "two lobes (forward, and a little back)" },
        { value: "hg", label: "one lobe (Henyey-Greenstein)" },
      ],
      look.phase,
      (v) => ((look.phase = v), changed()),
    );
    const skyOptions: { value: Sky; label: string }[] = [{ value: "gradient", label: "gradient and a point sun" }];
    if (envUrl) skyOptions.push({ value: "map", label: "the .hdr map (MIS)" });
    else if (skyOffered.map) skyOptions.push({ value: "map", label: `${SKY_FILES.map.label}, MIS` });
    if (skyOffered.sunset) skyOptions.push({ value: "sunset", label: `${SKY_FILES.sunset.label}, MIS` });
    // without a file "map" bakes; with one, the baked sky (its sun follows the sliders) is a choice of its own
    skyOptions.push(skyOffered.map ? { value: "baked", label: "baked sky with a sun disc (MIS)" } : { value: "map", label: "environment map with a sun disc (MIS)" });
    ui.select<Sky>("sky", "sky", skyOptions, look.sky === "baked" && !skyOffered.map ? "map" : look.sky, (v) => {
      // the frame keeps the old sky until the new map is decoded
      loadSky(v).then(
        () => ((look.sky = v), changed()),
        (e) => ui.fail(e),
      );
    });
    ui.range("anisotropy", "anisotropy", -0.5, 0.95, 0.01, look.anisotropy, (v) => ((look.anisotropy = v), changed()));
    ui.range("elevation", "sun elevation", -10, 90, 1, look.sunElevation, (v) => ((look.sunElevation = v), changed()), (v) => `${v}°`);
    ui.range("azimuth", "sun azimuth", -180, 180, 1, look.sunAzimuth, (v) => ((look.sunAzimuth = v), changed()), (v) => `${v}°`);
    ui.range("bounces", "max bounces", 1, 512, 1, look.bounces, (v) => ((look.bounces = v), changed()));
    ui.range("exposure", "exposure", 0.2, 3, 0.05, look.exposure, (v) => ((look.exposure = v), (redraw = true)));
    ui.select(
      "scale",
      "resolution",
      [
        { value: "1", label: "full" },
        { value: "0.5", label: "half" },
        { value: "0.25", label: "quarter" },
      ],
      String(look.scale),
      (v) => ((look.scale = Number(v)), changed()),
    );
  }

  let switching = false;
  /** Set by the still modes (nothing else draws there): draws what a finished switch asked for. */
  let afterSwitch = (): void => {};
  async function switchVolume(asset: Asset): Promise<void> {
    switching = true;
    try {
      while (inFlight) await new Promise((r) => requestAnimationFrame(r));
      volume = await loadVolume(asset);
      frameVolume(volume);
      look.density = asset.density;
      densityControl?.set(asset.density);
      ui.status("");
      changed();
    } finally {
      switching = false;
    }
    afterSwitch();
  }

  //* Orbit: drag to turn, wheel to zoom. A moved camera restarts the accumulation.
  if (!TEST) {
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
    });
    canvas.addEventListener("pointerup", (e) => {
      canvas.releasePointerCapture(e.pointerId);
      canvas.style.cursor = "grab";
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!canvas.hasPointerCapture(e.pointerId)) return;
      orbit.yaw -= e.movementX * 0.006;
      orbit.pitch = Math.max(-1.4, Math.min(1.4, orbit.pitch + e.movementY * 0.006));
      changed();
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        orbit.distance = Math.max(0.3 * volume.diagonal, Math.min(6 * volume.diagonal, orbit.distance * Math.exp(e.deltaY * 0.001)));
        changed();
      },
      { passive: false },
    );
    window.addEventListener("resize", changed);
  }

  //* First frame: uploads the grid (the pool grows to fit it) and builds its bricks; confirm the growth held.
  ui.status("first frame…", null);
  await renderFrame();
  await pool.settled();
  ui.status("");
  state.loading = false;

  if (TEST) {
    //* `?test=1`: the correctness checks (checks.ts), then one more image for the screenshot.
    // one sample per submit: each sample's uniforms are written to the queue
    const sample = async (input: TraceInput): Promise<PathCounters> => {
      await tracer.prepare(input.bounds);
      const encoder = device.createCommandEncoder({ label: "demo-18 check" });
      pool.update(encoder);
      tracer.trace(encoder, input);
      device.queue.submit([encoder.finish()]);
      return (await tracer.counters())!;
    };
    const samples = numberParam("checkSpp", 16);
    const only = params.get("checks") === "trackers";
    const checks = only ? null : await runChecks({ tracer, volume, base: traceInput(), samples, sample });
    // EX1f-d: the environment map's sampling twin and a furnace under a constant map (then the page's own map again)
    const environment: EnvironmentChecks | null = only ? null : await runEnvironmentChecks({ tracer, volume, base: traceInput(), samples, sample }, (m) => tracer.setEnvironment(m)!, look.sky === "map" || look.sky === "sunset" ? (skyMaps.get(look.sky) ?? null) : null);
    mapKey = "";
    syncEnvironment();
    // The trackers on every volume asked for (one kernel, one pool: the other volumes are just more grid ids).
    const trackers: Record<string, TrackerChecks> = {};
    for (const key of [volume.asset.key, ...(params.get("also") ?? "").split(",").filter(Boolean)]) {
      const asset = ASSETS.find((a) => a.key === key);
      if (!asset || trackers[key] || !(await probe(asset.url))) continue;
      const v = await loadVolume(asset);
      applyBounds(v, "3");
      frameVolume(v);
      orbit.distance = 0.8 * v.diagonal;
      const saved = volume;
      volume = v;
      trackers[key] = await runTrackerChecks({ tracer, volume: v, base: traceInput(), samples, sample });
      volume = saved;
    }
    frameVolume(volume);
    orbit.distance = 0.8 * volume.diagonal;
    ui.status("");
    restart = true;
    for (let i = 0; i < numberParam("spp", 8); i++) await renderFrame({ present: false });
    await renderFrame({ sample: false });
    state.info = { ...state.info, checks, environment, trackers, snapshot: presenter.last ? snapshotOf(presenter.last, canvas.width, canvas.height) : null };
    (state as unknown as { done: boolean }).done = true;
  } else if (PRESENTATION === "direct" && !STILL) {
    // Progressive: one sample per pixel per animation frame, until the image is done.
    const loop = (): void => {
      if (ui.error) return;
      requestAnimationFrame(loop);
      if (inFlight || switching) return;
      if (restart || redraw || tracer.samples < MAX_SAMPLES) renderFrame().catch((e) => ui.fail(e));
    };
    requestAnimationFrame(loop);
  } else {
    // A still (and readback without ?test): a few samples, shown once; again when a control changes.
    // A control that changes while this runs sets `restart` or `redraw` again: the image then starts over (and still
    // gets all its samples) or is drawn again before the loop ends.
    const spp = Math.min(numberParam("spp", 8), MAX_SAMPLES);
    const still = async (): Promise<void> => {
      if (inFlight || switching) return;
      do {
        while (restart || tracer.samples < spp) await renderFrame({ present: false });
        await renderFrame({ sample: false });
      } while (restart || redraw);
    };
    await still();
    state.info = { ...state.info, snapshot: presenter.last ? snapshotOf(presenter.last, canvas.width, canvas.height) : null };
    const again = (): void => void still().catch((e) => ui.fail(e));
    afterSwitch = again;
    ui.strip.addEventListener("input", again);
    ui.strip.addEventListener("change", again);
  }
  state.ready = true;

  //* Teardown: let submitted work finish, then free what the page and the pool allocated.
  window.addEventListener("pagehide", () => {
    void device.queue.onSubmittedWorkDone().then(() => {
      tracer.dispose();
      pool.dispose();
      presenter.dispose();
      device.destroy(); // the host made the device, so the host destroys it
    });
  });
}

/**
 * `?test=1&mutate=majorant`: halves the bound the library's trackers use (a patch of the generated module's text),
 * so tentative collisions miss real density. The e2e runs it to prove the checks can fail: delta tracking is biased
 * by any bound that is too small, and neither tracker follows its CPU twin any more.
 */
function mutation(): ((wgsl: string) => string) | undefined {
  const name = params.get("mutate");
  if (!name) return undefined;
  if (name === "mis") {
    // the escape gathers the map with weight 1 although the light samples gather it too: light counted twice
    return (wgsl) => {
      const patched = wgsl.replace("weight = misWeight(phasePdf, envPdf(d));", "weight = 1.0;");
      if (patched === wgsl) throw new Error("?mutate=mis matched nothing in the kernel");
      return patched;
    };
  }
  if (name !== "majorant") throw new Error(`unknown ?mutate=${name}`);
  return (wgsl) => {
    const patched = wgsl.replaceAll("let m = s.z * sigma;", "let m = s.z * sigma * 0.5;").replaceAll("let m = s.z * top;", "let m = s.z * top * 0.5;");
    if (patched === wgsl) throw new Error("?mutate=majorant matched nothing in the kernel");
    return patched;
  };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(v: Vec3): Vec3 {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

main().catch((e: unknown) => ui.fail(e));
