/**
 * K3.2c timing harness: one froxel-renderer configuration per page load, timed on the GPU (K6.8: the core update's
 * kernels bracketed by `passHook.timestampWrites`, three's render passes by its own timestamps; `k3-pass-timer.ts`) and
 * as a queue-synchronised frame (render, then `queue.onSubmittedWorkDone()`: v1's hardware-gate fallback,
 * docs/archive/handoffs/PHASE-3.md).
 * Driven by `scripts/k3/time-hardware.mjs` on installed Chrome; SwiftShader works too (slowly).
 *
 * `?preset=k3.9-his|k3.9-fast` (`k3-presets.ts`, K3.9) fills every parameter below that the query does not set.
 *
 * Query: `?asset=cloud04|bunny|smoke|wdas` (as k3-sparse: cloud04 and bunny are identical voxels on both
 * sources; smoke and wdas sparse at full resolution, dense a `?denseRes=` (128) bake), `?source=dense|sparse`,
 * `?lod=none|node|pyramid` (sparse), `?hdda=1|0`, `?lighting=volume|frame`, `?w=&h=` (1920x1080),
 * `?froxels=WxHxD` (his 512x512x24), `?substeps=` (32), `?shadowSteps=` (32), `?ms=0|1`, `?dist=` (camera
 * distance / box diagonal, 0.75), `?frames=` (30, measured) `?warmup=` (10), `?shadowRes=` (64), `?fast=0|1` and
 * `?cache=0|1` (K3.2d sparse level-0 sampling: `fastTrilinear`, `cacheAccessor`; default the source's defaults),
 * `?jitter=1` (K3.2f-e: the jittered frame, whose 'frame' shadow grid is redrawn every frame; default off).
 *
 * Per measured frame: a whole frame (the core's kernels: `froxelsMs`; in 'frame' lighting the signature-cached grid
 * passes are skipped in a still scene), the scene with the held froxels (`froxels = false`: composite + scene) and
 * without the volume (scene), then a whole frame timed on the queue. Medians. `?timerCheck=1`: a few frames, then the
 * timer's counters (e2e on SwiftShader; no timing taken). Results: `window.__VDB_K3_TIMING__`.
 *
 * K3.2f-c moving camera (`k3-orbit.ts`): `?orbit=<deg per frame>` turns the camera about +y through the box centre as a
 * function of the orbit frame number (never wall time), so tree / brick f32 / brick f16 runs are paired frame for frame.
 * The frames before (the two build frames, `?brickWarm=`) hold the still pose (orbit frame 0); then `?warmup=` orbit
 * frames, then `?frames=` measured ones (the camera moves through both; `?orbitMove=N` stops it after orbit frame N,
 * `?orbitStart=` turns the start pose). One frame per orbit frame (no held-froxel / scene-only frames), the core sources
 * settled after each (so the marks readback lands at the same frame in every run: a page read first in frame k is
 * resident from frame k + 3 or k + 4). Per orbit frame: the GPU ms of the core update and of three's passes, the wall
 * ms (render to queue done), and the brick counters (`result.orbit.frames`; medians over the measured frames in
 * `result.orbit.measured`). `?orbitCheck=1`: no timing; the frames as display RGBA8 at `?orbitImages=a,b,…|last`
 * (default last) for the cache on / off image gate (`e2e/k3-orbit.spec.ts`). `?mutate=orbit-still|orbit-wall|counters-lag`
 * are that spec's fail-before mutations (the camera never moves / the angle follows wall time / each frame reports the
 * counters read before its update).
 *
 * Issue #2 step 2 (K6.S2): `?density=trilinear|stochastic` (the internal `densityFilter` of the slice march) and
 * `?densityCheck=N` (no timing): the deterministic trilinear frame (jitter and temporal off), then N stochastic frames
 * without temporal reprojection (per-pixel mean and variance: the bias) and N with it (the last frame), compared in
 * linear radiance over the pixels the trilinear frame covers (`scripts/k6/stochastic-froxel-ab.mjs`).
 */
import * as THREE from "three";
import { WebGPURenderer } from "three/webgpu";
import { VDBGridPool } from "@pmndrs/vdb";
import { VDBFrameRenderer, VDBFrameVolume, VDBGridNode, vdbDenseTextures, vdbSparseSource, type VDBSparseLod, type VDBThreeVolumeSource } from "@pmndrs/vdb/three";
import { NvdbFile, buildFromVdb, nvdbToWvdb, parseVdb, readWvdb, vdbToWvdb, wvdbDenseToNvdb, wvdbDenseVolume, type WvdbDenseVolume } from "@pmndrs/vdb/tools";
import cloudWvdbUrl from "../../../packages/vdb/test/tools/fixtures/wvdb/cloud_04_variant_0000.wvdb?url";
import { installPassTimer } from "./k3-pass-timer.js";
import { brickCounters, brickOptions, brickWarm } from "./brick-query.js";
import { withPreset } from "./k3-presets.js";
import { orbitAngle, orbitPosition, parseOrbit, parseOrbitImages, type OrbitOptions } from "./k3-orbit.js";
import { vdbFrameRendererTextures } from "../../../packages/vdb/src/core/internal.js";

type Vec3 = [number, number, number];

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  /** K3.2f (`?brick=`): the brick cache's counters after the measured frames (misses 0: every level-0 read hit a brick). */
  brick?: ReturnType<typeof brickCounters>;
  timestampQuery?: boolean;
  config?: Record<string, unknown>;
  /** Median GPU ms per froxel pass (still scene: cached 'frame' grid passes skipped). */
  passesMs?: Record<string, number>;
  /** 'frame' only: median GPU ms per pass with the grid passes forced. */
  gridRedrawPassesMs?: Record<string, number>;
  froxelsMs?: number | null;
  gridRedrawMs?: number | null;
  integrateMs?: number | null;
  sceneMs?: number | null;
  /** froxels + integrate + scene (GPU, still scene). */
  gpuFrameMs?: number | null;
  /** Median wall ms of a whole frame, render to queue done (CPU encode + GPU). */
  frameWallMs?: number;
  /** Mean wall ms of `frames` back-to-back frames (throughput). */
  frameThroughputMs?: number;
  gpuBytes?: { source: number; pyramid: number; pyramidScratch: number };
  lodLevels?: number;
  setupMs?: number;
  /** `?timerCheck=1`: the pass hook's counters and the core ms of a few frames (a check that the bracket works, not a timing). */
  timerCheck?: { updates: number[]; core: (number | null)[]; render: number[] };
  /** `?image=1` (K6.1d/K6.2 A/B): the frame as display RGBA8 (base64, top row first), no timing. */
  width?: number;
  height?: number;
  rgba?: string;
  backend?: string;
  /** Issue #2 step 2 `?densityCheck=N`: the stochastic filter against the trilinear frame (see the header). */
  densityCheck?: {
    frames: number;
    pixels: number;
    /** Σ (mean of N − trilinear) luminance / Σ trilinear luminance over the covered pixels. */
    relBias: number;
    /** Σ e / √Σ σ²/N of the luminance (|z| < 4: no bias N frames can see). */
    imageZ: number;
    over4: number;
    /** Display-byte PSNR vs the trilinear frame: one stochastic frame, the mean of N, the temporal frame after N. */
    psnrSingle: number;
    psnrMean: number;
    psnrTemporal: number;
    /** The temporal frame's PSNR after 1, 2, 4, 8, … frames. */
    psnrTemporalAt: Record<string, number>;
    /** K6.S2a: the temporal frame's PSNR after every frame 1..N, and its relative luminance bias. */
    psnrTemporalCurve: number[];
    relBiasTemporalCurve: number[];
    /** K6.S2a: the filter of the N-frame loops (`?checkFilter=`). */
    filter: "trilinear" | "stochastic";
    /** K6.S2a `?checkImages=1`: PNGs (base64) of the reference and the first temporal frames. */
    images?: Record<string, string>;
    /** K6.S2a `?checkHistory=1`: Σ alpha of the scatter and the two history textures after the first temporal frame. */
    historyAfterFirst?: { scatter: number; history: number[] | null } | null;
    /** Relative RMS luminance error of one stochastic frame and of the temporal frame after N. */
    relRmsSingle: number;
    relRmsTemporal: number;
  };
  /** K3.2f-c `?orbit=`: the moving-camera run (see the header). */
  orbit?: OrbitResult;
  warnings: string[];
  uncaptured: string[];
}

/** The brick counters of one orbit frame (the first core sparse source; null: the cache is off). */
interface OrbitCounters {
  /** The last applied observation (pages marked in its two-frame window, those without a brick, those left without one). */
  marked: number;
  misses: number;
  overflow: number;
  /** Bricks filled by this frame's update (0 when no observation was applied). */
  fills: number;
  /** Pages with a brick, atlas slots now, pages of the source's volumes. */
  resident: number;
  capacity: number;
  pages: number;
  /** Totals since the source was made. */
  fillsTotal: number;
  evictions: number;
  observations: number;
  /** An observation was applied in this frame's update (`observations` moved): marked / misses / overflow are new. */
  applied: boolean;
}

interface OrbitFrame {
  /** Orbit frame number (1, 2, …) and camera angle (degrees about +y). */
  n: number;
  angle: number;
  /** In the measured frames (after `?warmup=`). */
  measured: boolean;
  /** GPU ms of the core update's kernels (null: no timestamp-query, or `?orbitCheck=1`). */
  coreMs: number | null;
  /** GPU ms of three's render passes (composite + scene). */
  renderMs: number | null;
  /** Render to `queue.onSubmittedWorkDone()` (null in `?orbitCheck=1`). */
  wallMs: number | null;
  /** Core updates the frame recorded (1: a frame the timer saw). */
  updates: number | null;
  brick: OrbitCounters | null;
}

interface OrbitResult {
  options: { deg: number; move: number | "inf"; start: number; warmup: number; frames: number; brickWarm: number; check: boolean };
  /** The brick counters after the frames before the orbit (null: cache off). */
  before: OrbitCounters | null;
  frames: OrbitFrame[];
  /** Over the measured frames: medians of the times; the cache's fills and misses per frame (misses: summed over the applied observations, per frame). */
  measured: {
    frames: number;
    coreMs: number | null;
    renderMs: number | null;
    wallMs: number | null;
    fillsPerFrame: number | null;
    missesPerFrame: number | null;
    overflowMax: number | null;
    /** Measured frames whose applied observation had misses (some level-0 reads went to the tree). */
    framesWithMisses: number | null;
  };
  /** `?orbitCheck=1`: display RGBA8 (base64, top row first) of the orbit frames `?orbitImages=` names. */
  images?: Record<string, string>;
}

declare global {
  interface Window {
    __VDB_K3_TIMING__?: Result;
  }
}

const params = withPreset(new URLSearchParams(location.search));
const ASSET = params.get("asset") ?? "cloud04";
const SOURCE = (params.get("source") ?? "sparse") as "dense" | "sparse";
const LOD_OF: Record<string, VDBSparseLod> = { none: "none", node: "node-average", pyramid: "coarse-pyramid" };
const LOD = LOD_OF[params.get("lod") ?? "pyramid"];
const HDDA = params.get("hdda") !== "0";
const LIGHTING = (params.get("lighting") ?? "volume") as "volume" | "frame";
const W = Number(params.get("w") ?? 1920);
const H = Number(params.get("h") ?? 1080);
const FROXELS = (params.get("froxels") ?? "512x512x24").split("x").map(Number);
const SUBSTEPS = Number(params.get("substeps") ?? 32);
const SHADOW_STEPS = Number(params.get("shadowSteps") ?? 32);
const FRAMES = Number(params.get("frames") ?? 30);
const WARMUP = Number(params.get("warmup") ?? 10);
const DIST = Number(params.get("dist") ?? 0.75);
const DENSE_RES = Number(params.get("denseRes") ?? 128);
// K3.2d sparse level-0 sampling: `?fast=0|1` (vdbSampleFast; default: the source's default), `?cache=0|1` (one accessor per invocation).
const FAST = params.has("fast") ? params.get("fast") !== "0" : undefined;
const CACHE = params.has("cache") ? params.get("cache") !== "0" : undefined;
const BACKGROUND = new THREE.Color(0x598eff);
// K6.1d / K6.2: `?image=1` reads one frame back instead of timing (K6.8: always the core; `?backend=` is ignored).
const IMAGE = params.get("image") === "1";
const TIMER_CHECK = params.get("timerCheck") === "1";
// Issue #2 step 2 (K6.S2): the slice march's density filter (an internal core setting) and the quality check
const DENSITY = params.get("density") === "stochastic" ? "stochastic" : "trilinear";
const DENSITY_CHECK = Number(params.get("densityCheck") ?? 0);
// K6.S2a (#78): `?checkFilter=trilinear` runs the check's N-frame loops with the trilinear filter (the temporal warm-up
// without stochastic noise: what the renderer's history does alone); default stochastic
const CHECK_FILTER = params.get("checkFilter") === "trilinear" ? "trilinear" : "stochastic";
const CHECK_IMAGES = params.get("checkImages") === "1";
// K6.S2a: `?checkHistory=1` reads back Σ alpha of the scatter and both history textures after the first temporal frame
// (the frame-1 history write; before the fix it was lost on Metal in about half the page loads)
const CHECK_HISTORY = params.get("checkHistory") === "1";
const BACKEND = "core";
// K3.2f-c: the moving camera (`k3-orbit.ts`) and its check mode / fail-before mutations
const ORBIT: OrbitOptions | null = parseOrbit(params);
const ORBIT_CHECK = params.get("orbitCheck") === "1";
const MUTATE = params.get("mutate") ?? "";
if (MUTATE && MUTATE !== "orbit-still" && MUTATE !== "orbit-wall" && MUTATE !== "counters-lag") throw new Error(`k3-timing: unknown ?mutate=${MUTATE}`);
if (ORBIT_CHECK && !ORBIT) throw new Error("k3-timing: ?orbitCheck=1 needs ?orbit=");

/** The half-float target, display RGBA8 (NoToneMapping, sRGB OETF) as base64. */
async function readImage(renderer: WebGPURenderer, rt: THREE.RenderTarget): Promise<string> {
  const raw = (await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H)) as unknown as Uint16Array;
  const stride = raw.length / H;
  const out = new Uint8Array(W * H * 4);
  const oetf = (x: number) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);
  const byte = (v: number) => Math.round(Math.min(1, Math.max(0, oetf(v))) * 255);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * stride + x * 4;
      const o = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) out[o + c] = byte(THREE.DataUtils.fromHalfFloat(raw[i + c]!));
      out[o + 3] = 255;
    }
  let s = "";
  for (let i = 0; i < out.length; i += 0x8000) s += String.fromCharCode(...out.subarray(i, i + 0x8000));
  return btoa(s);
}

/** The half-float target as linear rgb (W × H × 3, top row first). */
async function readLinear(renderer: WebGPURenderer, rt: THREE.RenderTarget): Promise<Float32Array> {
  const raw = (await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H)) as unknown as Uint16Array;
  const stride = raw.length / H;
  const out = new Float32Array(W * H * 3);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) out[(y * W + x) * 3 + c] = THREE.DataUtils.fromHalfFloat(raw[y * stride + x * 4 + c]!);
  return out;
}

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, warnings: [], uncaptured: [] };
window.__VDB_K3_TIMING__ = result;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status} (fixtures are git-ignored)`);
  return r.arrayBuffer();
}

interface Asset {
  image: Uint32Array | null;
  dense: WvdbDenseVolume | null;
  indexBox?: { min: Vec3; max: Vec3 };
  bbox?: [Vec3, Vec3];
}

async function loadAsset(): Promise<Asset> {
  const sparse = SOURCE === "sparse";
  if (ASSET === "cloud04" || ASSET === "bunny") {
    const url = ASSET === "cloud04" ? cloudWvdbUrl : "/fixtures/k3/bunny_cloud.wvdb";
    const dense = wvdbDenseVolume(readWvdb(new Uint8Array(await fetchBytes(url))), { mipmaps: true });
    const grid = sparse ? wvdbDenseToNvdb(dense) : null;
    return { image: grid?.image ?? null, dense, ...(grid ? { indexBox: grid.textureIndexBox } : {}), ...(dense.bbox ? { bbox: dense.bbox as [Vec3, Vec3] } : {}) };
  }
  if (ASSET === "smoke") {
    const file = parseVdb(await fetchBytes("/fixtures/vdb-samples/smoke.vdb"));
    if (sparse) return { image: buildFromVdb(file.grids.find((g) => g.valueType === "float")!), dense: null };
    const dense = wvdbDenseVolume(readWvdb(vdbToWvdb(file, { resolution: DENSE_RES }).bytes), { mipmaps: true });
    return { image: null, dense, ...(dense.bbox ? { bbox: dense.bbox as [Vec3, Vec3] } : {}) };
  }
  if (ASSET === "wdas") {
    const image = NvdbFile.fromArrayBuffer(await fetchBytes("/fixtures/wdas/wdas_cloud_quarter_fp8.nvdb")).gridImage(0);
    if (sparse) return { image, dense: null };
    const dense = wvdbDenseVolume(readWvdb(nvdbToWvdb(image, { resolution: DENSE_RES }).bytes), { mipmaps: true });
    return { image: null, dense, ...(dense.bbox ? { bbox: dense.bbox as [Vec3, Vec3] } : {}) };
  }
  throw new Error(`unknown ?asset=${ASSET}`);
}

const median = (v: (number | null | undefined)[]): number | null => {
  const s = v.filter((x): x is number => typeof x === "number" && Number.isFinite(x)).sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)]! : null;
};
const sum = (m: Record<string, number>) => Object.values(m).reduce((s, v) => s + v, 0);

async function main(): Promise<void> {
  root.textContent = "";
  const t0 = performance.now();
  const warn = console.warn.bind(console);
  console.warn = (...a: unknown[]) => {
    result.warnings.push(a.map(String).join(" "));
    warn(...a);
  };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(" ");
  const timestamps = adapter.features.has("timestamp-query");
  result.timestampQuery = timestamps;
  const device = await adapter.requestDevice({ requiredFeatures: timestamps ? ["timestamp-query"] : [], requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));

  const renderer = new WebGPURenderer({ device, trackTimestamp: timestamps });
  await renderer.init();
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);

  const asset = await loadAsset();
  const frameRenderer = new VDBFrameRenderer();
  result.backend = BACKEND;
  Object.assign(frameRenderer.settings, {
    width: FROXELS[0],
    height: FROXELS[1],
    depth: FROXELS[2],
    subSteps: SUBSTEPS,
    // K3.2f-e: `?jitter=1` redraws the 'frame' shadow grid every frame (its density pass then reads the source each frame)
    jitter: params.get("jitter") === "1",
    temporal: false,
    lighting: LIGHTING,
    multipleScattering: params.get("ms") !== "0",
    ambientOcclusion: params.get("ao") !== "0",
    shadowResolution: Number(params.get("shadowRes") ?? 64),
    // #29 (K7.4a-1): `?spectral=1` turns the renderer's spectral path on (the medium stays grey: same image, the cost A/B)
    spectral: params.get("spectral") === "1",
    // issue #2 step 2: an internal setting (VDBFrameInternalSettings)
    densityFilter: DENSITY,
  });

  let source: VDBThreeVolumeSource;
  let gpuBytes = { source: 0, pyramid: 0, pyramidScratch: 0 };
  if (SOURCE === "sparse") {
    if (!asset.image) throw new Error("no sparse image");
    const pool = await VDBGridPool.create(device, { label: "k3-timing" });
    const id = pool.add(asset.image);
    pool.flush();
    await pool.settled();
    const grids = new VDBGridNode(renderer, pool, { profile: "march", helpers: ["cellBoundTrilinear", "hddaCellEnd", "nodeAverage", "fastTrilinear"] });
    const s = vdbSparseSource(grids, { density: id }, {
      lod: LOD!,
      ...(FAST !== undefined ? { fastTrilinear: FAST } : {}),
      ...(CACHE !== undefined ? { cacheAccessor: CACHE } : {}),
      images: { density: asset.image },
      ...(asset.dense ? { stats: { meanNonZero: asset.dense.meanDensity, max: asset.dense.maxDensity, activeVoxels: asset.dense.activeTexels } } : {}),
      ...(asset.indexBox ? { indexBox: asset.indexBox } : {}),
      ...(asset.bbox ? { bbox: asset.bbox } : {}),
      ...brickOptions(),
    });
    source = s;
    gpuBytes = { source: s.gpuBytes.pool, pyramid: 0, pyramidScratch: 0 }; // K6.11: the LOD bytes are the core source's (demo 15)
  } else {
    if (!asset.dense) throw new Error("no dense volume");
    source = vdbDenseTextures(asset.dense);
    const t = asset.dense.density;
    gpuBytes = { source: t.data.byteLength + (t.mip?.data.byteLength ?? 0), pyramid: 0, pyramidScratch: 0 };
  }
  result.gpuBytes = gpuBytes;
  result.lodLevels = source.lodLevels;
  result.config = { preset: params.get("preset"), ...(ORBIT ? { orbit: { ...ORBIT, move: Number.isFinite(ORBIT.move) ? ORBIT.move : "inf" }, orbitCheck: ORBIT_CHECK } : {}), asset: ASSET, source: SOURCE, lod: SOURCE === "sparse" ? LOD : "dense mips", hdda: HDDA, ...(SOURCE === "sparse" ? { fastTrilinear: (source as { fastTrilinear?: boolean }).fastTrilinear, cacheAccessor: (source as { cacheAccessor?: boolean }).cacheAccessor } : {}), lighting: LIGHTING, width: W, height: H, froxels: FROXELS, subSteps: SUBSTEPS, shadowSteps: SHADOW_STEPS, frames: FRAMES, warmup: WARMUP, dist: DIST, settings: { ...frameRenderer.settings } };

  const b = asset.bbox ?? (source as { bbox?: [Vec3, Vec3] }).bbox;
  if (!b) throw new Error("no volume box");
  const bbox = new THREE.Box3(new THREE.Vector3(...b[0]), new THREE.Vector3(...b[1]));
  const center = bbox.getCenter(new THREE.Vector3());
  const diag = bbox.getSize(new THREE.Vector3()).length();
  const camera = new THREE.PerspectiveCamera(60, W / H, diag * 0.01, diag * 40);
  const offset = new THREE.Vector3(0.9, 0.35, 1.1).normalize().multiplyScalar(diag * DIST);
  camera.position.copy(center).add(offset);
  camera.lookAt(center);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  const orbitT0 = performance.now();
  /** K3.2f-c: the camera at orbit frame `n` (0: the still pose); returns the angle. */
  const setOrbitPose = (n: number, o: OrbitOptions): number => {
    // fail-before mutations of e2e/k3-orbit.spec.ts: a camera that never moves, an angle that follows wall time
    const angle = MUTATE === "orbit-still" ? o.start : MUTATE === "orbit-wall" ? o.start + (o.deg * (performance.now() - orbitT0)) / 50 : orbitAngle(n, o);
    const at = orbitPosition(n, { ...o, start: angle, deg: 0 }, [center.x, center.y, center.z], [offset.x, offset.y, offset.z]);
    camera.position.set(at[0], at[1], at[2]);
    camera.lookAt(center);
    camera.updateMatrixWorld(true);
    return angle;
  };

  const volume = new VDBFrameVolume(source, {
    frameRenderer,
    bbox: bbox.clone(),
    baseColor: "#ffffff",
    absorbance: 1.0,
    densityScale: 1.0,
    normalizeDensity: true,
    opacity: 1.0,
    extinction: Number(params.get("extinction") ?? 40),
    phase: "dual-lobe",
    phaseG: 0.8,
    phaseBackG: -0.3,
    phaseBackWeight: 0.2,
    shadowSteps: SHADOW_STEPS,
    mipmaps: true,
    hdda: HDDA,
  });
  const scene = new THREE.Scene();
  scene.background = BACKGROUND.clone();
  scene.add(volume);
  const sun = new THREE.DirectionalLight(0xffffff, 1.0);
  sun.position.set(100.0, 200.0, 100.0).add(center);
  sun.target.position.copy(center);
  scene.add(sun, sun.target);
  scene.updateMatrixWorld(true);
  const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });

  const timer = timestamps ? installPassTimer(renderer, frameRenderer, device) : null;
  const frame = () => {
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
  };
  // First frames: shader builds, the pyramid, the 'frame' grid passes.
  for (let i = 0; i < 2; i++) {
    frame();
    await device.queue.onSubmittedWorkDone();
  }
  await timer?.collect();
  // K3.2f: `?brickWarm=N` frames (the brick cache fills; a cache-off comparison draws the same frames)
  await brickWarm(async () => {
    frame();
    await device.queue.onSubmittedWorkDone();
  }, frameRenderer, [volume]);
  await timer?.collect();
  result.brick = brickCounters(frameRenderer, [volume]);
  result.setupMs = Math.round(performance.now() - t0);
  if (ORBIT) {
    await orbitRun(ORBIT);
    timer?.dispose();
    volume.dispose();
    source.dispose();
    rt.dispose();
    return;
  }
  if (IMAGE) {
    frame();
    await device.queue.onSubmittedWorkDone();
    result.width = W;
    result.height = H;
    result.rgba = await readImage(renderer, rt);
    log(`${ASSET} ${SOURCE} ${LIGHTING}: ${W}x${H} image`, "ok");
    timer?.dispose();
    volume.dispose();
    source.dispose();
    rt.dispose();
    return;
  }

  /** K3.2f-c: one frame per orbit frame, the core sources settled after each; per-frame times and brick counters. */
  async function orbitRun(o: OrbitOptions): Promise<void> {
    const sources = () => {
      const s = frameRenderer.coreVolumeOf(volume)?.slot.source as { kind?: string; settled?: () => Promise<void> } | undefined;
      return s?.kind === "sparse" && s.settled ? [s as { settled: () => Promise<void> }] : [];
    };
    const counters = (prev: OrbitCounters | null): OrbitCounters | null => {
      const c = brickCounters(frameRenderer, [volume]).sources[0];
      if (!c) return null;
      const observations = c.observations;
      const applied = prev ? observations !== prev.observations : observations > 0;
      return { marked: c.marked, misses: c.misses, overflow: c.overflow, fills: applied ? c.fillsLast : 0, resident: c.resident, capacity: c.capacity, pages: c.pages, fillsTotal: c.fills, evictions: c.evictions, observations, applied };
    };
    const total = WARMUP + FRAMES;
    const wanted = new Set(ORBIT_CHECK ? parseOrbitImages(params.get("orbitImages"), total) : []);
    const images: Record<string, string> = {};
    const before = counters(null);
    let prev = before;
    const frames: OrbitFrame[] = [];
    for (let n = 1; n <= total; n++) {
      const angle = setOrbitPose(n, o);
      // fail-before mutation: the counters read before the frame's update (the previous frame's)
      const lagged = MUTATE === "counters-lag" ? counters(prev) : null;
      const w0 = performance.now();
      frame();
      await device.queue.onSubmittedWorkDone();
      const wallMs = performance.now() - w0;
      // the marks readback lands before the next frame's update in every run (deterministic residency)
      for (const s of sources()) await s.settled();
      const t = timer && !ORBIT_CHECK ? await timer.collect() : null;
      const brick = MUTATE === "counters-lag" ? lagged : counters(prev);
      prev = brick ?? prev;
      frames.push({ n, angle, measured: n > WARMUP, coreMs: t?.core ?? null, renderMs: t ? t.render : null, wallMs: ORBIT_CHECK ? null : wallMs, updates: t ? t.updates : null, brick });
      if (wanted.has(n)) images[n] = await readImage(renderer, rt);
    }
    const m = frames.filter((f) => f.measured);
    const bricks = m.map((f) => f.brick).filter((b): b is OrbitCounters => b !== null);
    const per = (v: number) => (m.length ? +(v / m.length).toFixed(3) : null);
    result.orbit = {
      options: { deg: o.deg, move: Number.isFinite(o.move) ? o.move : "inf", start: o.start, warmup: WARMUP, frames: FRAMES, brickWarm: result.brick?.warm ?? 0, check: ORBIT_CHECK },
      before,
      frames,
      measured: {
        frames: m.length,
        coreMs: median(m.map((f) => f.coreMs)),
        renderMs: median(m.map((f) => f.renderMs)),
        wallMs: median(m.map((f) => f.wallMs)),
        fillsPerFrame: bricks.length ? per(bricks.reduce((s, b) => s + b.fills, 0)) : null,
        missesPerFrame: bricks.length ? per(bricks.reduce((s, b) => s + (b.applied ? b.misses : 0), 0)) : null,
        overflowMax: bricks.length ? Math.max(...bricks.map((b) => b.overflow)) : null,
        framesWithMisses: bricks.length ? bricks.filter((b) => b.applied && b.misses > 0).length : null,
      },
      ...(ORBIT_CHECK ? { images } : {}),
    };
    result.brick = brickCounters(frameRenderer, [volume]);
    result.width = W;
    result.height = H;
    log(`${result.adapter}: orbit ${JSON.stringify({ ...result.orbit, frames: undefined, images: undefined })}`, "ok");
  }

  if (DENSITY_CHECK > 0) {
    await densityCheck(DENSITY_CHECK);
    timer?.dispose();
    volume.dispose();
    source.dispose();
    rt.dispose();
    return;
  }

  async function densityCheck(n: number): Promise<void> {
    const settings = frameRenderer.settings as typeof frameRenderer.settings & { densityFilter: "trilinear" | "stochastic" };
    const render = async () => {
      frame();
      await device.queue.onSubmittedWorkDone();
      return readLinear(renderer, rt);
    };
    Object.assign(settings, { densityFilter: "trilinear", temporal: false, jitter: false });
    await render();
    const ref = await render();
    const bg = [BACKGROUND.r, BACKGROUND.g, BACKGROUND.b];
    const lum = (a: Float32Array, i: number) => 0.2126 * a[i]! + 0.7152 * a[i + 1]! + 0.0722 * a[i + 2]!;
    const pixels: number[] = [];
    for (let i = 0; i < ref.length; i += 3) if (Math.abs(ref[i]! - bg[0]!) + Math.abs(ref[i + 1]! - bg[1]!) + Math.abs(ref[i + 2]! - bg[2]!) > 2e-3) pixels.push(i);
    const oetf = (x: number) => Math.round(Math.min(1, Math.max(0, x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055)) * 255);
    const psnr = (a: Float32Array) => {
      let se = 0;
      for (const i of pixels) for (let c = 0; c < 3; c++) se += (oetf(a[i + c]!) - oetf(ref[i + c]!)) ** 2;
      const mse = se / Math.max(1, pixels.length * 3);
      return mse === 0 ? 99 : +(10 * Math.log10((255 * 255) / mse)).toFixed(2);
    };
    const relRms = (a: Float32Array) => {
      let se = 0;
      let s = 0;
      for (const i of pixels) {
        se += (lum(a, i) - lum(ref, i)) ** 2;
        s += lum(ref, i) ** 2;
      }
      return +Math.sqrt(se / Math.max(s, 1e-30)).toFixed(5);
    };
    // N stochastic frames, no temporal reprojection: per-pixel mean and variance (the frame id moves the seed)
    Object.assign(settings, { densityFilter: CHECK_FILTER });
    const mean = new Float64Array(ref.length);
    const sq = new Float64Array(ref.length / 3);
    let single: Float32Array | null = null;
    for (let k = 0; k < n; k++) {
      const f = await render();
      single ??= f;
      for (let i = 0; i < f.length; i++) mean[i] = mean[i]! + f[i]! / n;
      for (let i = 0; i < f.length; i += 3) sq[i / 3] = sq[i / 3]! + lum(f, i) ** 2 / n;
    }
    const meanF = Float32Array.from(mean);
    let eSum = 0;
    let vSum = 0;
    let refSum = 0;
    let over4 = 0;
    for (const i of pixels) {
      const m = lum(meanF, i);
      const v = Math.max(0, sq[i / 3]! - m * m) / Math.max(1, n - 1);
      const e = m - lum(ref, i);
      eSum += e;
      vSum += v;
      refSum += lum(ref, i);
      if (v > 0 && Math.abs(e) / Math.sqrt(v) > 4) over4++;
    }
    // N frames with temporal reprojection (his blend): the frame a viewer sees after k frames
    Object.assign(settings, { temporal: true });
    const at: Record<string, number> = {};
    const curve: number[] = [];
    const biasCurve: number[] = [];
    const relBiasOf = (a: Float32Array) => {
      let e = 0;
      let r = 0;
      for (const i of pixels) {
        e += lum(a, i) - lum(ref, i);
        r += lum(ref, i);
      }
      return +(e / Math.max(r, 1e-30)).toFixed(6);
    };
    let last: Float32Array | null = null;
    const images: Record<string, string> = {};
    const png = async (a: Float32Array) => {
      const c = new OffscreenCanvas(W, H);
      const ctx = c.getContext("2d")!;
      const img = ctx.createImageData(W, H);
      for (let p = 0; p < W * H; p++) {
        for (let ch = 0; ch < 3; ch++) img.data[p * 4 + ch] = oetf(a[p * 3 + ch]!);
        img.data[p * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      const bytes = new Uint8Array(await (await c.convertToBlob({ type: "image/png" })).arrayBuffer());
      let s = "";
      for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      return btoa(s);
    };
    if (CHECK_IMAGES) images.ref = await png(ref);
    // K6.S2a: Σ alpha of the scatter and the history textures
    const texSums = async () => {
      const t = vdbFrameRendererTextures(frameRenderer.core!);
      if (!t) return null;
      const one = async (tx: GPUTexture) => {
        const [w, h, d] = [tx.width, tx.height, tx.depthOrArrayLayers];
        const bpr = Math.ceil((w * 8) / 256) * 256;
        const buf = device.createBuffer({ size: bpr * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: tx }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: h }, [w, h, d]);
        device.queue.submit([enc.finish()]);
        await buf.mapAsync(GPUMapMode.READ);
        const u = new Uint16Array(buf.getMappedRange());
        let s = 0;
        for (let z = 0; z < d; z++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) s += THREE.DataUtils.fromHalfFloat(u[(z * h + y) * (bpr / 2) + x * 4 + 3]!);
        buf.unmap();
        buf.destroy();
        return +s.toFixed(1);
      };
      return { scatter: await one(t.scatter), history: t.history ? await Promise.all(t.history.map(one)) : null };
    };
    let historyAfterFirst: Awaited<ReturnType<typeof texSums>> = null;
    for (let k = 1; k <= n; k++) {
      last = await render();
      if (CHECK_HISTORY && k === 1) historyAfterFirst = await texSums();
      if (CHECK_IMAGES && k <= 4) images[`t${k}`] = await png(last);
      curve.push(psnr(last));
      biasCurve.push(relBiasOf(last));
      if ((k & (k - 1)) === 0 || k === n) at[k] = curve[k - 1]!;
    }
    Object.assign(settings, { densityFilter: DENSITY, temporal: false });
    result.densityCheck = {
      frames: n,
      pixels: pixels.length,
      relBias: +(eSum / Math.max(refSum, 1e-30)).toFixed(6),
      imageZ: +(eSum / Math.sqrt(Math.max(vSum, 1e-30))).toFixed(3),
      over4,
      psnrSingle: psnr(single!),
      psnrMean: psnr(meanF),
      psnrTemporal: psnr(last!),
      psnrTemporalAt: at,
      psnrTemporalCurve: curve,
      relBiasTemporalCurve: biasCurve,
      filter: CHECK_FILTER,
      ...(CHECK_IMAGES ? { images } : {}),
      ...(CHECK_HISTORY ? { historyAfterFirst } : {}),
      relRmsSingle: relRms(single!),
      relRmsTemporal: relRms(last!),
    };
    log(`density check: ${JSON.stringify(result.densityCheck)}`, "ok");
  }

  if (TIMER_CHECK) {
    const check = { updates: [] as number[], core: [] as (number | null)[], render: [] as number[] };
    // without timestamp-query: the CPU bracket alone (begin / end around each core update)
    let counted = 0;
    if (!timer) frameRenderer.passHook = { end: () => void counted++ };
    for (let f = 0; f < 3; f++) {
      frame();
      await device.queue.onSubmittedWorkDone();
      const t = timer ? await timer.collect() : { updates: counted, core: null, render: 0 };
      counted = 0;
      check.updates.push(t.updates);
      check.core.push(t.core);
      check.render.push(t.render);
    }
    result.timerCheck = check;
    log(`timer check (timestamp-query ${timestamps}): ${JSON.stringify(check)}`, "ok");
    timer?.dispose();
    volume.dispose();
    source.dispose();
    rt.dispose();
    return;
  }

  const passes: Record<string, number>[] = [];
  const redraw: Record<string, number>[] = [];
  const integrate: (number | null)[] = [];
  const sceneOnly: (number | null)[] = [];
  const wall: number[] = [];
  for (let f = 0; f < WARMUP + FRAMES; f++) {
    const keep = f >= WARMUP;
    if (timer) {
      frame();
      const t = await timer.collect();
      const p = { core: t.core ?? Number.NaN };
      frameRenderer.froxels = false;
      frame();
      frameRenderer.froxels = true;
      const held = (await timer.collect()).render;
      volume.visible = false;
      frame();
      volume.visible = true;
      const bare = (await timer.collect()).render;
      if (keep) {
        passes.push(p);
        integrate.push(held - bare);
        sceneOnly.push(bare);
      }
    }
    const w0 = performance.now();
    frame();
    await device.queue.onSubmittedWorkDone();
    if (keep) wall.push(performance.now() - w0);
    await timer?.collect();
  }
  // Throughput: frames back to back, one wait.
  const tp0 = performance.now();
  for (let f = 0; f < FRAMES; f++) frame();
  await device.queue.onSubmittedWorkDone();
  result.frameThroughputMs = (performance.now() - tp0) / FRAMES;
  await timer?.collect();
  result.brick = brickCounters(frameRenderer, [volume]);

  const medians = (rows: Record<string, number>[]) => {
    const names = new Set(rows.flatMap((r) => Object.keys(r)));
    const out: Record<string, number> = {};
    for (const n of names) out[n] = median(rows.map((r) => r[n] ?? 0))!;
    return out;
  };
  if (timer) {
    result.passesMs = medians(passes);
    result.froxelsMs = median(passes.map(sum));
    if (LIGHTING === "frame") {
      result.gridRedrawPassesMs = medians(redraw);
      result.gridRedrawMs = median(redraw.map(sum));
    }
    result.integrateMs = median(integrate);
    result.sceneMs = median(sceneOnly);
    result.gpuFrameMs = result.froxelsMs !== null && result.integrateMs !== null && result.sceneMs !== null ? result.froxelsMs + result.integrateMs + result.sceneMs : null;
  }
  result.frameWallMs = median(wall)!;
  log(`${result.adapter}: ${JSON.stringify({ ...result, config: undefined, warnings: undefined })}`, "ok");
  timer?.dispose();
  for (const w of result.warnings) log(`warning: ${w}`, "warn");
  volume.dispose();
  source.dispose();
  rt.dispose();
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
