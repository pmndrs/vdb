/**
 * K6.R1 harness: one scene of the reference report's own set (`k6-scenes.ts`: the WDAS cloud, the smoke, absorbing and
 * thin bunnies, a point light) through `./three` `VDBFrameRenderer`, read back for scripts/k6/reference-report.mjs.
 * The reference page (`k6-reference.html?case=scene`) renders the same definition.
 *
 * Query: `?scene=<name>` (K6_SCENES), `?lighting=volume|frame`, `?ms=0|1|two-sided|octaves|neural` (K6.3, core only:
 * `mlp`, `multi-scale` with `?msEdge=zero|clamp`, `?msLevels=`, K6.3a `?msSigma=his|paper`),
 * (K6.8: always the core; `?backend=` is ignored), `?w=&h=` (default 1280 × 720), `?froxels=WxHxD`
 * (default his 512x512x24), `?lod=` (sparse sources: default 'coarse-pyramid', D28), `?shadowRes=`, `?shadowSteps=`.
 * K6.Q1b: `?shadowResMax=` (the size-adaptive shadow grid), `?shadowRule=both|optical|voxels` (its internal A/B rule).
 * A spectral scene (`def.spectral`) turns the renderer's `spectral` on; K7.4: `?spectral=0|1` overrides it (a grey scene stays grey).
 * K7.4: a scene's `phaseKind` ('henyey-greenstein' for the `-hg` scenes) names the renderer's and the volume's phase.
 * K7.4d-a: `?mlpFeatures=cubic` (the cubic feature chain of 'neural' / 'mlp', internal; default 'voxel').
 * K6.Nb: `?mlpReach=grid|world` (the MLP feature reaches, internal; default 'world'), `?mlpUrl=/fixtures/<x>.tza` (another
 * network for 'neural': research weights such as scripts/k6/neural/scene-finetune.mjs's, never shipped; `&mlpExtra=g|phase`: an
 * `extra: 'g'` network, the anisotropy input).
 * K7.4c: `?msExit=isotropic|dipole|hg|hg-chroma` (K7.4a-2; the exit of the scene lights' scattered part, internal).
 * K7.4a-2: `?greyChannel=0|1|2` renders channel c of a spectral scene as a grey medium (`k6GreyChannelScene`: that channel's
 * extinction, albedo and g, spectral off); the report compares it with channel c of the spectral reference.
 * K6.Nb2 `?dumpFeatures=1` (K6.Nb-c research): after the frames, the last shadow grid cascade (extinction, absorption) and
 * the 'neural' feature mips as the kernel reads them, read back (`result.features`: base64 f32 pairs, the cascade's box and
 * voxel, the network's reach) for scripts/k6/neural/scene-finetune.mjs `refeature`. K6.Nb2-b: plus every cascade's box and the
 * first light slot's (direct, total) of the transmittance stack (`features.cascades`, grey only) for bunny-decompose.mjs.
 * Jitter and temporal reprojection off (deterministic) unless the K6.Q1b multi-frame mode asks: `?frames=N` draws N frames
 * (default 4: the warm-up) with `?jitter=1` and / or `?temporal=1`; the image is the last frame, or with `?average=K` the
 * linear mean of the last K frames (the ensemble mean of the jittered estimator). No MSAA (no meshes).
 *
 * Results: `window.__VDB_K6_SCENE__` = { done, error?, adapter, width, height, rgba (base64 RGBA8, sRGB, his background
 * 0x598eff), settings, backend, shadowGridResolution, frames, averaged, warnings, uncaptured }.
 */
import * as THREE from "three";
import { WebGPURenderer } from "three/webgpu";
import { VDBFrameRenderer, VDBFrameVolume, VDBGridNode, vdbDenseTextures, vdbSparseSource, type VDBFrameMultipleScatteringMode, type VDBSparseLod, type VDBThreeVolumeSource } from "@pmndrs/vdb/three";
import { VDBGridPool } from "@pmndrs/vdb";
import { K6_SCENES, k6GreyChannelScene, k6LoadAsset, k6SceneFrame, k6SparseBox, type K6Lighting } from "./k6-scenes.js";
import { brickCounters, brickOptions, brickWarm } from "./brick-query.js";
import { vdbFrameMlpFromTza, vdbHalfToFloat } from "../../../packages/vdb/src/tools/internal.js";
import { vdbFrameRendererGrid, vdbFrameRendererScattering } from "../../../packages/vdb/src/core/internal.js";


interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  /** K3.2f (`?brick=`): the brick cache's counters after the `?brickWarm=` frames. */
  brick?: ReturnType<typeof brickCounters>;
  scene?: string;
  width?: number;
  height?: number;
  rgba?: string;
  settings?: Record<string, unknown>;
  backend?: string;
  sourceKind?: "dense" | "sparse";
  /** K6.Q1b: the 'frame' shadow grid side the renderer used (core `shadowGridResolution`). */
  shadowGridResolution?: number;
  /** K6.Nb2 `?dumpFeatures=1`: the last cascade and the feature mips (2 floats a texel: extinction, absorption). */
  features?: {
    resolution: number;
    min: number[];
    size: number[];
    voxel: number[];
    reach: unknown;
    /** K7.4d-a: the cubic chain's per-axis reduction (0, 0, 0: the K6.3 chain, mip j is level j + 1; else mip j is level j). */
    reduce: number[];
    grid: string;
    mips: { size: number[]; data: string }[];
    /** K6.Nb2-b: each cascade's box and slot 0 as base64 f32 pairs (direct, slot 1's direct) and (total, slot 1's total). */
    cascades?: { min: number[]; size: number[]; voxel: number[]; direct: string; total: string }[];
  };
  /** K6.Q1b multi-frame mode: frames drawn, and how many the image averages (0: the last frame alone). */
  frames?: number;
  averaged?: number;
  warnings: string[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K6_SCENE__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const NAME = params.get("scene") ?? "wdas";
const W = Number(params.get("w") ?? 1280);
const H = Number(params.get("h") ?? 720);
const FROXELS = (params.get("froxels") ?? "512x512x24").split("x").map(Number);
const LIGHTING = (params.get("lighting") ?? "frame") as K6Lighting;
const parseMs = (v: string): VDBFrameMultipleScatteringMode => (v === "0" || v === "false" ? false : v === "1" || v === "true" ? true : (v as VDBFrameMultipleScatteringMode));
const MS = parseMs(params.get("ms") ?? "1");
const BACKGROUND = new THREE.Color(0x598eff);

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, warnings: [], uncaptured: [] };
window.__VDB_K6_SCENE__ = result;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

/** The target's linear RGB (half floats; rows padded). */
async function readLinear(renderer: WebGPURenderer, rt: THREE.RenderTarget): Promise<Float32Array> {
  const raw = (await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H)) as unknown as Uint16Array;
  const stride = H > 1 ? (raw.length - W * 4) / (H - 1) : W * 4;
  const out = new Float32Array(W * H * 3);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * stride + x * 4;
      for (let c = 0; c < 3; c++) out[(y * W + x) * 3 + c] = THREE.DataUtils.fromHalfFloat(raw[i + c]!);
    }
  return out;
}

/** K6.Nb2: an rgba16float 3D texture region (or mip) as (x, y) f32 pairs, x fastest, base64. K6.Nb2-b: `channels` picks
 * the two channels (default x, y). */
async function readPairs(device: GPUDevice, texture: GPUTexture, origin: readonly number[], size: readonly number[], mipLevel = 0, channels: readonly [number, number] = [0, 1]): Promise<string> {
  const [w, h, d] = size as [number, number, number];
  const bytesPerRow = Math.ceil((w * 8) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture, mipLevel, origin: { x: origin[0]!, y: origin[1]!, z: origin[2]! } }, { buffer, bytesPerRow, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([enc.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint16Array(buffer.getMappedRange());
  const out = new Float32Array(w * h * d * 2);
  for (let z = 0; z < d; z++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const at = ((z * h + y) * bytesPerRow) / 2 + x * 4;
        const i = (x + w * (y + h * z)) * 2;
        out[i] = vdbHalfToFloat(src[at + channels[0]]!);
        out[i + 1] = vdbHalfToFloat(src[at + channels[1]]!);
      }
  buffer.unmap();
  buffer.destroy();
  const bytes = new Uint8Array(out.buffer);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Linear RGB → base64 RGBA8 (sRGB). */
function encodeImage(linear: Float32Array): string {
  const out = new Uint8Array(W * H * 4);
  const oetf = (x: number) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);
  const byte = (v: number) => Math.round(Math.min(1, Math.max(0, oetf(v))) * 255);
  for (let p = 0; p < W * H; p++) {
    for (let c = 0; c < 3; c++) out[p * 4 + c] = byte(linear[p * 3 + c]!);
    out[p * 4 + 3] = 255;
  }
  let s = "";
  for (let i = 0; i < out.length; i += 0x8000) s += String.fromCharCode(...out.subarray(i, i + 0x8000));
  return btoa(s);
}

async function main(): Promise<void> {
  root.textContent = "";
  const named = K6_SCENES[NAME];
  if (!named) throw new Error(`unknown ?scene=${NAME}; known: ${Object.keys(K6_SCENES).join(", ")}`);
  // K7.4a-2 `?greyChannel=c`: channel c of a spectral scene as a grey medium
  const greyChannel = params.has("greyChannel") ? Number(params.get("greyChannel")) : -1;
  if (greyChannel >= 0 && (!named.spectral || !(greyChannel <= 2))) throw new Error(`?greyChannel=${greyChannel} needs a spectral scene and 0, 1 or 2`);
  const def = greyChannel >= 0 ? k6GreyChannelScene(named, greyChannel) : named;
  result.scene = NAME;
  const warn = console.warn.bind(console);
  console.warn = (...a: unknown[]) => {
    result.warnings.push(a.map(String).join(" "));
    warn(...a);
  };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU: no adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));

  const renderer = new WebGPURenderer({ device });
  await renderer.init();
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);

  const asset = await k6LoadAsset(def.asset);
  const frameRenderer = new VDBFrameRenderer();
  // K6.8: always the core (`?backend=` ignored). K6.3 'multi-scale' (`?msEdge=`, `?msLevels=`); K6.Q1 shadowed
  // ambient (`?ao=0|1`, default on (D35), `?aoPairs=`, `?aoSteps=`)
  const cs = frameRenderer.settings;
  if (params.has("msEdge")) Object.assign(cs, { multiScaleEdge: params.get("msEdge") === "clamp" ? "clamp" : "zero" });
  if (params.has("msLevels")) cs.multiScaleLevels = Number(params.get("msLevels"));
  // K6.3a `?msSigma=paper`: the σ = 2^k levels (an internal core setting, VDBFrameInternalSettings)
  if (params.has("msSigma")) Object.assign(cs, { multiScaleSigma: params.get("msSigma") === "paper" ? "paper" : "his" });
  // K6.Na `?mlpRuntime=packed`: the packed MLP evaluator of 'neural' / 'mlp' (an internal core setting)
  if (params.has("mlpRuntime")) Object.assign(cs, { mlpRuntime: params.get("mlpRuntime") === "packed" ? "packed" : "generic" });
  // K6.Nb `?mlpReach=world`: the MLP features at the side-64 reaches on any grid side (an internal core setting);
  // `?mlpUrl=/fixtures/<path>.tza`: another network (research weights, e.g. a per-scene fine-tune; never shipped)
  if (params.has("mlpReach")) Object.assign(cs, { mlpReach: params.get("mlpReach") === "world" ? "world" : "grid" });
  // K7.4d-a `?mlpFeatures=cubic`: the cubic feature chain of 'neural' / 'mlp' (an internal core setting)
  if (params.has("mlpFeatures")) Object.assign(cs, { mlpFeatures: params.get("mlpFeatures") === "cubic" ? "cubic" : "voxel" });
  if (params.has("mlpUrl")) frameRenderer.mlp = vdbFrameMlpFromTza(await (await fetch(params.get("mlpUrl")!)).arrayBuffer(), { name: params.get("mlpUrl")!, ...(params.get("mlpExtra") === "g" ? { extra: "g" as const } : params.get("mlpExtra") === "phase" ? { extra: "phase" as const } : {}) });
  if (params.has("ao")) cs.ambientOcclusion = params.get("ao") === "1";
  if (params.has("aoPairs")) cs.ambientOcclusionPairs = Number(params.get("aoPairs"));
  if (params.has("aoSteps")) cs.ambientOcclusionSteps = Number(params.get("aoSteps"));
  // K6.Q1b: the size-adaptive shadow grid and its internal rule (internal field)
  if (params.has("shadowResMax")) cs.shadowResolutionMax = Number(params.get("shadowResMax"));
  if (params.has("shadowRule")) Object.assign(cs, { shadowResolutionRule: params.get("shadowRule") === "voxels" ? "voxels" : params.get("shadowRule") === "optical" ? "optical" : "both" });
  // K6.Q1c / K6.Q1d-a `?aoPhase=isotropic|dipole`: the distant light's phase weight (the internal `ambientPhase`, both
  // lightings; 'dipole' is the default, D38 (1) and D41)
  if (params.has("aoPhase")) {
    Object.assign(cs, { ambientPhase: params.get("aoPhase") === "isotropic" ? "isotropic" : "dipole" });
  }
  // K7.4c `?msExit=isotropic|dipole|hg` (K7.4a-2: `|hg-chroma`): the exit of the scene lights' scattered part (internal A/B; default 'isotropic')
  if (params.has("msExit")) Object.assign(cs, { msExit: params.get("msExit") === "dipole" ? "dipole" : params.get("msExit") === "hg" ? "hg" : params.get("msExit") === "hg-chroma" ? "hg-chroma" : "isotropic" });
  // K7.4b-a `?beam=1`: the 1D diffusion total's beam term (internal diffusionBeam; default on since D45, `?beam=0` is his total)
  if (params.has("beam")) Object.assign(cs, { diffusionBeam: params.get("beam") === "1" });
  // K7.4b-a3 `?beamScale=0.5`: the beam term's strength (internal diffusionBeamScale, default 1)
  if (params.has("beamScale")) Object.assign(cs, { diffusionBeamScale: Number(params.get("beamScale")) });
  if (params.has("beamRamp")) Object.assign(cs, { diffusionBeamRamp: Number(params.get("beamRamp")) });
  if (params.has("beamTop")) Object.assign(cs, { diffusionBeamTop: Number(params.get("beamTop")) });
  if (params.has("beamThin")) Object.assign(cs, { diffusionBeamThin: Number(params.get("beamThin")) }); // K7.4b-a6
  if (params.has("beamMs")) Object.assign(cs, { diffusionBeamMs: Number(params.get("beamMs")) });
  if (params.has("beamThick")) Object.assign(cs, { diffusionBeamThick: Number(params.get("beamThick")) });
  result.backend = "core";
  Object.assign(frameRenderer.settings, {
    width: FROXELS[0],
    height: FROXELS[1],
    depth: FROXELS[2],
    jitter: params.get("jitter") === "1",
    temporal: params.get("temporal") === "1",
    lighting: LIGHTING,
    multipleScattering: MS,
    shadowResolution: Number(params.get("shadowRes") ?? 64),
    phase: def.phaseKind ?? "dual-lobe",
    phaseG: def.phase[0],
    phaseBackG: def.phase[1],
    phaseBackWeight: def.phase[2],
    // K6.Q1b: a spectral scene (his medium presets: per-channel extinction and g)
    // K7.4: `?spectral=1` turns spectral on for a grey scene too (his v0.30 default; the medium stays grey, the reference too)
    spectral: params.has("spectral") ? params.get("spectral") === "1" : !!def.spectral,
    phaseGExponent: def.spectral?.phaseGExponent ?? 0,
  });

  let source: VDBThreeVolumeSource;
  if (asset.image) {
    const pool = await VDBGridPool.create(device, { label: "k6-scene" });
    const id = pool.add(asset.image);
    pool.flush();
    await pool.settled();
    k6SparseBox(asset, pool.info(id));
    const grids = new VDBGridNode(renderer, pool, { profile: "march", helpers: ["cellBoundTrilinear", "hddaCellEnd", "nodeAverage", "fastTrilinear"] });
    source = vdbSparseSource(grids, { density: id }, {
      lod: (params.get("lod") ?? "coarse-pyramid") as VDBSparseLod,
      images: { density: asset.image },
      stats: asset.stats,
      bbox: asset.bbox,
      ...brickOptions(),
    });
    result.sourceKind = "sparse";
  } else {
    source = vdbDenseTextures(asset.dense!);
    result.sourceKind = "dense";
  }
  result.settings = { ...frameRenderer.settings };
  const frame = k6SceneFrame(def, asset, W / H, LIGHTING);
  const bbox = new THREE.Box3(new THREE.Vector3(...asset.bbox[0]), new THREE.Vector3(...asset.bbox[1]));
  const volume = new VDBFrameVolume(source, {
    frameRenderer,
    bbox,
    baseColor: new THREE.Color().setRGB(def.albedo[0], def.albedo[1], def.albedo[2], THREE.LinearSRGBColorSpace),
    angstromExponent: def.spectral?.angstromExponent ?? 0.0,
    absorbance: 1.0,
    densityScale: 1.0,
    normalizeDensity: true,
    opacity: 1.0,
    extinction: def.extinction,
    phase: def.phaseKind ?? "dual-lobe",
    phaseG: def.phase[0],
    phaseBackG: def.phase[1],
    phaseBackWeight: def.phase[2],
    phaseGExponent: def.spectral?.phaseGExponent ?? 0,
    shadowSteps: Number(params.get("shadowSteps") ?? 32),
    mipmaps: true,
  });
  const scene = new THREE.Scene();
  scene.background = BACKGROUND.clone();
  scene.add(volume);
  for (const l of frame.three) {
    const color = new THREE.Color().setRGB(l.color[0], l.color[1], l.color[2], THREE.LinearSRGBColorSpace);
    if (l.kind === "sun") {
      const sun = new THREE.DirectionalLight(color, l.intensity);
      sun.position.set(...l.position);
      sun.target.position.set(...frame.center);
      scene.add(sun, sun.target);
    } else if (l.kind === "ambient") scene.add(new THREE.AmbientLight(color, l.intensity));
    else if (l.kind === "hemisphere") {
      const ground = new THREE.Color().setRGB(l.ground![0], l.ground![1], l.ground![2], THREE.LinearSRGBColorSpace);
      const h = new THREE.HemisphereLight(color, ground, l.intensity);
      h.position.set(...l.position);
      scene.add(h);
    } else if (l.kind === "probe") {
      const sh = new THREE.SphericalHarmonics3().fromArray(l.sh!);
      scene.add(new THREE.LightProbe(sh, l.intensity));
    } else {
      const p = new THREE.PointLight(color, l.intensity, 0, l.decay);
      p.position.set(...l.position);
      scene.add(p);
    }
  }
  const camera = new THREE.PerspectiveCamera(frame.fov, W / H, frame.near, frame.far);
  camera.matrixAutoUpdate = false;
  camera.matrixWorld.fromArray(frame.cameraToWorld);
  camera.matrix.copy(camera.matrixWorld);
  camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
  camera.projectionMatrix.fromArray(frame.projection);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  scene.updateMatrixWorld(true);

  const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  const draw = () => {
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
  };
  // First frames: shader builds, the sparse pyramid, the 'frame' grid passes (redrawn only on change). K6.Q1b: `?frames=N`
  // (jitter / temporal from the query), `?average=K` averages the last K frames in linear light.
  const frames = Math.max(1, Number(params.get("frames") ?? 4));
  const average = Math.min(frames, Math.max(0, Number(params.get("average") ?? 0)));
  const sum = new Float32Array(W * H * 3);
  let image: Float32Array | null = null;
  // K3.2f: `?brickWarm=N` frames first (the brick cache fills; a cache-off comparison draws the same frames)
  await brickWarm(async () => {
    draw();
    await device.queue.onSubmittedWorkDone();
  }, frameRenderer, [volume]);
  result.brick = brickCounters(frameRenderer, [volume]);
  for (let i = 0; i < frames; i++) {
    draw();
    await device.queue.onSubmittedWorkDone();
    if (average > 0 && i >= frames - average) {
      const f = await readLinear(renderer, rt);
      for (let k = 0; k < sum.length; k++) sum[k] = sum[k]! + f[k]! / average;
    }
  }
  image = average > 0 ? sum : await readLinear(renderer, rt);
  result.width = W;
  result.height = H;
  result.frames = frames;
  result.averaged = average;
  result.shadowGridResolution = frameRenderer.core?.shadowGridResolution ?? 0;
  result.rgba = encodeImage(image);
  // K6.Nb2 `?dumpFeatures=1`: the kernel's own feature inputs (the last cascade and the 'neural' mips)
  if (params.get("dumpFeatures") === "1" && frameRenderer.core) {
    const grid = vdbFrameRendererGrid(frameRenderer.core);
    const sc = vdbFrameRendererScattering(frameRenderer.core);
    if (!grid || !sc.mips) throw new Error("dumpFeatures: no 'frame' grid or feature mips (use lighting=frame&ms=neural)");
    const last = grid.count - 1;
    const r = grid.textures.resolution;
    const mips = [];
    // K7.4d-a: the cubic chain's mips are not cubes of texels (and its mip 0 is feature level 0: `reduce` is not 0, 0, 0)
    for (let j = 0; j < sc.mips.mipLevelCount; j++) {
      const size = [Math.max(1, sc.mips.width >> j), Math.max(1, sc.mips.height >> j), Math.max(1, sc.mips.depthOrArrayLayers >> j)];
      mips.push({ size, data: await readPairs(device, sc.mips, [0, 0, 0], size, j) });
    }
    result.features = {
      resolution: r,
      min: grid.gridMin[last]!,
      size: grid.gridSize[last]!,
      voxel: grid.gridVoxel[last]!,
      reach: sc.reach,
      reduce: [...sc.reduce],
      grid: await readPairs(device, grid.textures.shadow, grid.textures.shadowLayout.origins[last]!, [r, r, r]),
      mips,
    };
    // K6.Nb2-b: every cascade's box and the first light slot's (direct, total) as the gathers read them (grey stack: target
    // 4c + 2 channel x the direct, target 4c channel z the total)
    if (grid.textures.transmittance && !grid.textures.groups) {
      const tex = grid.textures.transmittance;
      const origins = grid.textures.transmittanceLayout.origins;
      result.features.cascades = [];
      for (let c = 0; c < grid.count; c++) {
        const direct = await readPairs(device, tex, origins[4 * c + 2]!, [r, r, r], 0, [0, 1]);
        const total = await readPairs(device, tex, origins[4 * c]!, [r, r, r], 0, [2, 3]);
        result.features.cascades.push({ min: grid.gridMin[c]!, size: grid.gridSize[c]!, voxel: grid.gridVoxel[c]!, direct, total });
      }
    }
  }
  log(`${NAME} ${LIGHTING} ms ${String(MS)}: ${W}x${H}`, "ok");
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
