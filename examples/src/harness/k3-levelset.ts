/**
 * K3.7 harness (R1 §6 Step 7): level-set surfaces traced on the sparse pool (`VDBLevelSetMaterial`) and point
 * grids as sprites (`VDBPoints`), rendered offscreen and read back.
 *
 * Scenes (`?scene=`):
 * - `teapot` (default), `sphere`, `bunny`, `venus`: the level set of `/fixtures/vdb-samples/<model>.vdb`
 *   (`venus`: `/fixtures/k3/venusstatue.vdb`, copied from his clone), placed as his `levelset.js` places it
 *   (longest side 100 units, box centred at the origin), his default camera (-100, -11, 80) looking at the
 *   origin, fov 60. Renders (a) the probe passes, world normal and world hit position into a float target,
 *   compared per pixel with the CPU twin (`tools` `levelSetHit` / `levelSetNormal`) with `?twin=1`: silhouette
 *   IoU, hit distance, normal-angle error; `sphere` also against the analytic normal; (b) the shaded image
 *   (his 'sunHemi' lights, white, roughness 0.5), twice (in-page determinism).
 * - `points`: `sphere_points.vdb` through `vdbPointRenderData` as `VDBPoints` (his placement), white on black;
 *   checks the drawn count and that every point's projected centre is covered and every covered pixel lies
 *   within its sprite radius of a point. `points-color`: a synthetic 8x8 point grid with distinct colours;
 *   the pixel at each centre must be its colour.
 * - His Step 7 parity scenes, by the names of `scripts/k3/capture-reference.mjs`: `step7-*-normals`
 *   (`isolate: 'normals'`: view-space normal * 0.5 + 0.5 as the unlit colour, black background, sRGB output),
 *   `step7-sphere-points-isolated` (white points on black), and the `*-asis` scenes (INFO: his 'environment'
 *   lights are not reproduced; ours use his sun + hemisphere). 1280x720; the camera and object matrices come
 *   from `?manifest=` (default `/fixtures/k3-reference/75e7345/manifest.json`) when it has the scenario.
 *
 * K6.6 (`?backend=core`): the level-set scenes render through the core's raw pass (`vdbCreateLevelSetPass`,
 * G-buffer + shade, no three objects) and are compared with the K6.6 surface twins (`levelSetPixelUv`,
 * `levelSetViewRay`, `levelSetSurface`): the same Stats plus NDC depth and shade; `&vsThree=1` also renders
 * three's `VDBLevelSetMaterial` probe on the same device and compares the two (IoU, hits, normals). The point
 * scenes render through `vdbCreatePointPass` (analytic disc: strays judged against the disc). `sprite-probe`:
 * the sprite WGSL in a compute kernel vs the f32 twin. `?mutate=` breaks one twin term (pixel-corner,
 * ray-ortho, normal-view, depth-linear, shade-sign; sprite-half, sprite-min, sprite-w): the gate must fail.
 * K6.10b `&ortho=1` (core): an orthographic camera with his camera's pose and framing (the pass takes it from the
 * projection, as demo 17's light depth map); the twins trace orthographic rays. `?mutate=wgsl-*` patches the pass's WGSL
 * (`wgsl-ls-ortho`: the pass ignores the orthographic flag).
 *
 * Query: `?w=&h=`, `?twin=1`, `?aniso=1` (a rotated, non-uniformly scaled instance transform on top of his placement), `?timing=N` (N shaded frames, median submit-to-done ms; provisional, D25),
 * G13c-b: `&glassTiming=N&pieces=K&backdrop=render|object` times N frames of K glass pieces (`glassTimingCheck`).
 * `?maxSamples=`, `?normalStep=` (0: the trilinear cell's exact gradient, G13c-a), `?file=` (another level set or point `.vdb` under /fixtures/).
 * G13c-a: `&sparkle=4&sparkleArms=base,aa,h0,x2` (candidate arms, `sparkleArmsCheck`), `&sparkleEnv=studio|shore` (demo 13's
 * lighting), `&sparkleDiag=1` (each speck against the brute-force trace), `&sparkleImages=1`, `&sparkleShow=<arm>|ref`.
 * G13c-a1 arms: `j4` / `j16` (demo 13's jittered rest accumulation), `t<n>` (three's TRAA after n frames).
 * G13c-a1a arms: `u<n>` (`@pmndrs/upscaler` at ratio 1 with the hit's velocity; `_p` the proxy's, `_r<pct>` RCAS), and
 * `_m<c>` on `t` / `u` arms (the camera orbits c/100 degrees per frame into the still pose: a frame in motion).
 * G13c-a1b: the `u` arms and `&velocity=1` (`velocityCheck`: the MRT velocity against its CPU twin per pixel) use the library's
 * `VDBLevelSetVelocityNode`; `_v` on a `t` arm feeds three's TRAA with it.
 * Results: `window.__VDB_K3_LEVELSET__` (e2e/k3-levelset.spec.ts writes PNGs to artifacts/k3/ours-step7/).
 */
import * as THREE from "three";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";
import { HitVelocityUpscaler } from "../demos/hit-velocity-upscaler.js";
import { Mesh, PhysicalLightingModel, PMREMGenerator, RenderPipeline, WebGPURenderer } from "three/webgpu";
import * as TSL from "three/tsl";
import { VDBGridPool } from "@pmndrs/vdb";
import { VDBGridNode, VDBLevelSetMaterial, VDBLevelSetPhysicalMaterial, VDBLevelSetVelocityNode, VDBPoints, vdbProxyGeometry, type VDBTslNode } from "@pmndrs/vdb/three";
import { vdbLevelSetShadowTint, vdbLevelSetVelocityCpu, type VDBLevelSetShadowTintInputs } from "../../../packages/vdb/src/three/internal.js";
import {
  buildFromVdb,
  levelSetHit,
  levelSetHitReference,
  levelSetNdcDepth,
  levelSetNormal,
  levelSetPixelUv,
  levelSetSurface,
  levelSetViewRay,
  parseVdb,
  vdbPointRenderData,
  vdbQuantize,
  readWvdb,
  WvdbStreamReader,
  writeWvdb,
  type WvdbPointsGrid,
  type WvdbPointsLevel,
  vdbSrgbOetf,
  type VdbGrid,
  type VdbPointDataGrid,
} from "../../../packages/vdb/src/tools/internal.js";
import { vdbPointPixelScale } from "../../../packages/vdb/src/core/internal.js";
import { renderLevelSetCore, renderPointsCore, spriteProbe, type SpriteMutation } from "./k6-surface-core.js";
import { aces } from "../demos/showcase-ui.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { UltraHDRLoader } from "three/addons/loaders/UltraHDRLoader.js";
import { traa } from "three/addons/tsl/display/TRAANode.js";
import { JitterAccumulator } from "../demos/jitter-accumulator.js";

type V3 = [number, number, number];

interface Stats {
  pixels: number;
  gpuHits: number;
  cpuHits: number;
  both: number;
  iou: number;
  /** Hit distance GPU vs CPU, in index voxels. */
  hitMeanVoxels: number;
  hitMaxVoxels: number;
  /** Normal angle GPU vs CPU twin, degrees, over pixels both hit. */
  normalMeanDeg: number;
  normalP99Deg: number;
  normalMaxDeg: number;
  /** Same, with the 1-pixel silhouette rim removed (both masks eroded). */
  normalInteriorMaxDeg: number;
  /** sphere: GPU normal vs the analytic sphere normal. */
  analytic?: { meanDeg: number; maxDeg: number; radiusSpreadVoxels: number };
  twinMs: number;
  avgSamples: number;
  /** K6.6 core: GPU frag_depth vs the twin's NDC depth of the GPU hit, max |difference| (pixels both hit). */
  depthMaxAbs?: number;
  /** K6.6 core: shade output vs color · (ambient + light · max(n · −L, 0)) of the GPU normal, max |difference|. */
  shadeMaxAbs?: number;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  scene?: string;
  kind?: "levelset" | "points";
  parityExpected?: boolean;
  source?: "manifest" | "levelset.js";
  width?: number;
  height?: number;
  rgba?: string;
  inPageIdentical?: boolean;
  nonBackground?: number;
  grid?: { name: string; indexBBox: { min: number[]; max: number[] }; voxelSize: number; leaves?: number; imageBytes: number };
  twin?: Stats;
  points?: { count: number; totalCount: number; spacing: number; covered: number; centresCovered: number; centresTotal: number; stray: number };
  colors?: { checked: number; bad: number; firstBad?: unknown };
  timing?: { frames: number; medianMs: number; minMs: number; note: string };
  glassTiming?: { backdrop: string; pieces: number; frames: number; medianMs: number; minMs: number; q1Ms: number; q3Ms: number; checksum: number; note: string };
  backend?: "three" | "core";
  mutate?: string;
  /** K6.6 `&vsThree=1`: the core pass vs three's material on the same device. */
  vsThree?: { coreHits: number; threeHits: number; iou: number; hitMaxVoxels: number; normalMaxDeg: number };
  sprite?: { compared: number; maxUlp: number; over: number; bound: number; first?: unknown };
  pixelScale?: { core: number; three: number };
  /** K3.7b `?quantize=`: the image's leaf encoding and size (the twin then traces the same quantized image). */
  quantized?: { mode: string; tolerance?: number; imageBytes: number; floatImageBytes: number };
  /** G13a `&refraction=1`: GPU refracted backdrop uv vs the CPU twin's hit + normal through refract(), in pixels. */
  refraction?: { pixels: number; meanPx: number; p99Px: number; maxPx: number };
  /** G13a `&vsStandard=1`: physical (transmission on) vs standard material, same emissive, a plane cutting the surface. */
  vsStandard?: { pixels: number; differing: number; maxDiff: number; planePixels: number };
  /** G13c-a1b `&velocity=1`: VDBLevelSetVelocityNode in an MRT vs its CPU twin, per frame of a camera / object path. */
  velocity?: { frames: VelocityFrameStats[] };
  /** K3.7b `&shadow=1`: a directional light's shadow of the level set on a ground plane vs the CPU twin's shadow rays. */
  shadow?: { planePixels: number; gpuShadow: number; cpuShadow: number; iou: number; mismatched: number; offEdge: number };
  /**
   * G13c `&shadow=1&glass=1`: a glass caster with `renderer.shadowMap.transmitted`: the plane's colour in the twin's
   * shadow (2 px inside its edge) over the lit plane's, per channel, vs `vdbLevelSetShadowTint`; and outside the shadow.
   */
  shadowTint?: { expected: number[]; pixels: number; meanRatio: number[]; maxAbsError: number; litPixels: number; litMaxAbsError: number };
  /**
   * G13c `&glassBehind=1`: two clear-ish glass copies of the grid, the back one tinted. Where the front glass covers the
   * back one: |R − R_front·R_back| / (R_front·R_back) per channel (R_front: the front glass over the background alone,
   * R_back: the back glass alone; ior 1, roughness 0, white background, so glass multiplies what it covers).
   */
  glassBehind?: { backdrop: string; pixels: number; meanRelError: number; p99RelError: number; maxRelError: number; frontPixels: number; backPixels: number };
  /**
   * G13c `&sparkle=N`: the porcelain (clearcoat roughness 0.04) on the teapot's lid under a sun, specular antialiasing on
   * and off: the mean per-pixel luminance std over 8 sub-pixel camera offsets (flicker; display luminance), the pixels above 0.1, the largest linear std, and the
   * RMS error at offset 0 against an NxN supersampled render without it (box-averaged).
   */
  sparkle?: { factor: number; offsets: number; pixels: number; flickerOn: number; flickerOff: number; fireflyOn: number; fireflyOff: number; maxFlickerOn: number; maxFlickerOff: number; rmsOn: number; rmsOff: number; dotsOn: number; dotsOff: number; dotsRef: number };
  /** G13c-a `&sparkleArms=`: the lid-sparkle A/B of candidate arms (see `sparkleArmsCheck`). */
  sparkleArms?: { factor: number; pixels: number; ref: { dotsReinhard: number; dotsAces: number; darkDotsAces: number }; arms: SparkleArmStats[]; diag?: unknown };
  /** G13c-a `&sparkleImages=1`: each arm's offset-0 frame (and the references) in ACES display, RGBA8 base64. */
  sparkleImages?: Record<string, string>;
  /** K3.7b `?scene=points-wvdb`: per stream event, the streamed VDBPoints vs one built from the whole list at the same count. */
  wvdb?: { points: number; lods: number; events: number; drawn: number[]; identical: number; differing: number[] };
  warnings: string[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K3_LEVELSET__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const SCENE = params.get("scene") ?? "teapot";
const root = document.getElementById("demo-root")!;
const result: Result = { done: false, warnings: [], uncaptured: [] };
window.__VDB_K3_LEVELSET__ = result;
const MANIFEST = params.get("manifest") ?? "/fixtures/k3-reference/75e7345/manifest.json";

interface SceneDef {
  name: string;
  kind: "levelset" | "points" | "points-color" | "points-wvdb" | "sprite";
  file: string;
  output: "probe" | "normals" | "shaded" | "points";
  width: number;
  height: number;
  parityExpected: boolean;
}

const MODELS: Record<string, string> = {
  teapot: "/fixtures/vdb-samples/utahteapot.vdb",
  sphere: "/fixtures/vdb-samples/sphere.vdb",
  bunny: "/fixtures/vdb-samples/bunny.vdb",
  venus: "/fixtures/k3/venusstatue.vdb",
};
const E2E: Record<string, SceneDef> = {
  ...Object.fromEntries(Object.entries(MODELS).map(([k, file]) => [k, { name: k, kind: "levelset", file, output: "probe", width: 384, height: 216, parityExpected: false } as SceneDef])),
  points: { name: "points", kind: "points", file: "/fixtures/vdb-samples/sphere_points.vdb", output: "points", width: 384, height: 216, parityExpected: false },
  "points-wvdb": { name: "points-wvdb", kind: "points-wvdb", file: "/fixtures/vdb-samples/sphere_points.vdb", output: "points", width: 384, height: 216, parityExpected: false },
  "points-color": { name: "points-color", kind: "points-color", file: "", output: "points", width: 128, height: 128, parityExpected: false },
  "sprite-probe": { name: "sprite-probe", kind: "sprite", file: "", output: "probe", width: 1, height: 1, parityExpected: false },
};
const PARITY: Record<string, SceneDef> = {
  "step7-utah-teapot-surface-normals": { name: "", kind: "levelset", file: MODELS.teapot!, output: "normals", width: 1280, height: 720, parityExpected: true },
  "step7-venus-statue-surface-normals": { name: "", kind: "levelset", file: MODELS.venus!, output: "normals", width: 1280, height: 720, parityExpected: true },
  "step7-utah-teapot-surface-asis": { name: "", kind: "levelset", file: MODELS.teapot!, output: "shaded", width: 1280, height: 720, parityExpected: false },
  "step7-venus-statue-surface-asis": { name: "", kind: "levelset", file: MODELS.venus!, output: "shaded", width: 1280, height: 720, parityExpected: false },
  "step7-utah-teapot-mesh-asis": { name: "", kind: "levelset", file: MODELS.teapot!, output: "shaded", width: 1280, height: 720, parityExpected: false },
  "step7-sphere-points-isolated": { name: "", kind: "points", file: "/fixtures/vdb-samples/sphere_points.vdb", output: "points", width: 1280, height: 720, parityExpected: true },
  "step7-sphere-points-asis": { name: "", kind: "points", file: "/fixtures/vdb-samples/sphere_points.vdb", output: "shaded", width: 1280, height: 720, parityExpected: false },
};
for (const [k, v] of Object.entries(PARITY)) v.name = k;
const def = E2E[SCENE] ?? PARITY[SCENE];
const W = Number(params.get("w") ?? def?.width ?? 192);
const H = Number(params.get("h") ?? def?.height ?? 108);
const TWIN = params.get("twin") === "1";
const TIMING = Number(params.get("timing") ?? 0);
const BACKEND: "three" | "core" = params.get("backend") === "core" ? "core" : "three";
const MUTATE = params.get("mutate") ?? "none";
const VS_THREE = params.get("vsThree") === "1";
/** G13a: `?material=physical` draws every level-set material as VDBLevelSetPhysicalMaterial (transmission and clearcoat on). */
const PHYSICAL = params.get("material") === "physical";
/** G13a `&refraction=1`: glass thickness (world units) and ior of the refraction check. */
const THICKNESS = Number(params.get("thickness") ?? 20);
const IOR = Number(params.get("ior") ?? 1.5);
/** K3.7b `?quantize=fp8|fpn|fp4|fp16|half` (`&tol=` for fpn, in voxels; default 0.02). */
const QUANTIZE = params.get("quantize") as null | "fp4" | "fp8" | "fp16" | "fpn" | "half";
const ORTHO = params.get("ortho") === "1";

/** K6.10b `?mutate=wgsl-*`: the pass's WGSL patched before it compiles (wgsl-patch.ts). */
const WGSL_PATCHES: VDBWgslPatches = {
  "wgsl-ls-ortho": ["vdbLsFrame.cameraWorld, vdbLsFrame.flags.x != 0u)", "vdbLsFrame.cameraWorld, false)"],
  // K3.7b: VDBLevelSetMaterial ignores the orthographic flag (shadow maps would trace perspective rays).
  "wgsl-three-ortho": ["vdbLevelSetViewRay(uv, projection_inverse, camera_world, orthographic != 0u)", "vdbLevelSetViewRay(uv, projection_inverse, camera_world, false)"],
  // G13c-a: the normalStep-0 gradient spans two cells (floor - 1 .. floor + 1) instead of the hit's cell.
  "wgsl-ls-cell": ["lo[axis] + select(0.0, 1.0, sgn > 0.0)", "lo[axis] + select(-1.0, 1.0, sgn > 0.0)"],
};

/**
 * K6.10b: an orthographic camera with the perspective camera's pose, framing at `target` what the perspective camera
 * frames there (half height = distance / projection[5]).
 */
function orthographicLike(camera: THREE.PerspectiveCamera, target: THREE.Vector3): THREE.PerspectiveCamera {
  const position = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const halfH = position.distanceTo(target) / camera.projectionMatrix.elements[5]!;
  const halfW = (halfH * W) / H;
  const ortho = new THREE.OrthographicCamera(-halfW, halfW, halfH, -halfH, 0.01, 2 * position.distanceTo(target) + 1000);
  ortho.matrixAutoUpdate = false;
  ortho.matrix.copy(camera.matrixWorld);
  ortho.matrixWorld.copy(camera.matrixWorld);
  ortho.matrixWorldInverse.copy(camera.matrixWorld).invert();
  ortho.updateProjectionMatrix();
  // the K6.6 core path takes the camera's matrices only (the twins: projectionMatrixInverse, matrixWorld)
  return ortho as unknown as THREE.PerspectiveCamera;
}
result.backend = BACKEND;
result.mutate = MUTATE;
/** His examples page background (main.jsx). */
const HIS_BACKGROUND = new THREE.Color(0x598eff);
/** Added to the probe pass's hit positions (three's output clamps negative colours). */
const HIT_OFFSET = 1000;
/** His `levelset.js` / `points.js` displaySize. */
const DISPLAY_SIZE = 100;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

function toBase64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** three r187 readbacks are top row first, rows padded to 256 bytes. */
function tightRows<T extends Uint16Array | Float32Array>(pixels: T, w: number, h: number, channels: number): T {
  const tight = w * channels;
  const stride = h > 1 ? (pixels.length - tight) / (h - 1) : tight;
  if (!Number.isInteger(stride) || stride < tight) throw new Error(`readback layout: ${pixels.length} elements for ${w}x${h}`);
  const out = new (pixels.constructor as new (n: number) => T)(w * h * channels);
  for (let y = 0; y < h; y++) out.set(pixels.subarray(y * stride, y * stride + tight) as never, y * tight);
  return out;
}

async function readFloat(renderer: WebGPURenderer, rt: THREE.RenderTarget): Promise<Float32Array> {
  return tightRows((await renderer.readRenderTargetPixelsAsync(rt, 0, 0, rt.width, rt.height)) as unknown as Float32Array, rt.width, rt.height, 4);
}

async function readHalf(renderer: WebGPURenderer, rt: THREE.RenderTarget): Promise<Float32Array> {
  const rows = tightRows((await renderer.readRenderTargetPixelsAsync(rt, 0, 0, rt.width, rt.height)) as unknown as Uint16Array, rt.width, rt.height, 4);
  const out = new Float32Array(rows.length);
  for (let i = 0; i < rows.length; i++) out[i] = THREE.DataUtils.fromHalfFloat(rows[i]!);
  return out;
}

const toByte = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 255);

/** Linear → display RGBA8, as his canvas output: NoToneMapping, sRGB OETF, 8-bit. */
function toDisplay(linear: Float32Array): Uint8Array {
  const out = new Uint8Array(linear.length);
  for (let i = 0; i < linear.length; i += 4) {
    for (let c = 0; c < 3; c++) out[i + c] = toByte(vdbSrgbOetf(Math.max(0, linear[i + c]!)));
    out[i + 3] = 255;
  }
  return out;
}

interface ManifestScenario {
  name: string;
  metadata?: {
    camera?: { matrixWorld: number[]; projectionMatrix: number[]; near: number; far: number };
    levelSets?: { matrixWorld: number[] }[];
    points?: { matrixWorld: number[]; pointCount?: number }[];
  };
}

async function loadManifest(name: string): Promise<ManifestScenario | null> {
  try {
    const r = await fetch(MANIFEST);
    if (!r.ok) return null;
    const m = (await r.json()) as { scenarios?: ManifestScenario[] };
    return m.scenarios?.find((s) => s.name === name) ?? null;
  } catch {
    return null;
  }
}

/** His main.jsx camera: (-100, -11, 80) looking at the orbit target (origin), fov 60, near 0.01, far 10000. */
function hisCamera(manifest: ManifestScenario | null): THREE.PerspectiveCamera {
  const camera = new THREE.PerspectiveCamera(60, W / H, 0.01, 10000);
  const c = manifest?.metadata?.camera;
  if (c) {
    result.source = "manifest";
    camera.matrixAutoUpdate = false;
    camera.matrixWorld.fromArray(c.matrixWorld);
    camera.matrix.copy(camera.matrixWorld);
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    camera.near = c.near;
    camera.far = c.far;
    camera.projectionMatrix.fromArray(c.projectionMatrix);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  } else {
    result.source = "levelset.js";
    camera.position.set(-100, -11, 80);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);
  }
  return camera;
}

/** His addObject: scale the box to DISPLAY_SIZE on its longest side, centred at the origin (object = grid world). */
function hisPlacement(boxMin: V3, boxMax: V3): THREE.Matrix4 {
  const size = boxMax.map((v, k) => v - boxMin[k]!) as V3;
  const scale = DISPLAY_SIZE / Math.max(...size);
  const center = boxMin.map((v, k) => (v + boxMax[k]!) / 2) as V3;
  return new THREE.Matrix4().makeScale(scale, scale, scale).setPosition(-center[0] * scale, -center[1] * scale, -center[2] * scale);
}

/** Index box corners through a 4x4 row-major index-to-world matrix (his getPreciseWorldBbox: voxel centres). */
function worldBox(min: readonly number[], max: readonly number[], m: readonly number[]): { min: V3; max: V3 } {
  const lo: V3 = [Infinity, Infinity, Infinity];
  const hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < 8; k++) {
    const p = [k & 1 ? max[0]! : min[0]!, k & 2 ? max[1]! : min[1]!, k & 4 ? max[2]! : min[2]!];
    for (let r = 0; r < 3; r++) {
      const v = m[r * 4]! * p[0]! + m[r * 4 + 1]! * p[1]! + m[r * 4 + 2]! * p[2]! + m[r * 4 + 3]!;
      lo[r] = Math.min(lo[r]!, v);
      hi[r] = Math.max(hi[r]!, v);
    }
  }
  return { min: lo, max: hi };
}

async function fetchVdb(file: string) {
  const response = await fetch(file);
  if (!response.ok) throw new Error(`fetch ${file}: ${response.status} (fixtures are git-ignored; venusstatue.vdb comes from his clone into fixtures/k3/)`);
  return parseVdb(await response.arrayBuffer());
}

function pixelRay(camera: THREE.Camera, x: number, y: number): { o: V3; d: V3 } {
  const ndc = new THREE.Vector3(((x + 0.5) / W) * 2 - 1, 1 - ((y + 0.5) / H) * 2, 0.5).unproject(camera);
  const o = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const d = ndc.sub(o).normalize();
  return { o: [o.x, o.y, o.z], d: [d.x, d.y, d.z] };
}

const affine = (m: ArrayLike<number>, p: readonly number[], w: number): V3 => [
  m[0]! * p[0]! + m[1]! * p[1]! + m[2]! * p[2]! + m[3]! * w,
  m[4]! * p[0]! + m[5]! * p[1]! + m[6]! * p[2]! + m[7]! * w,
  m[8]! * p[0]! + m[9]! * p[1]! + m[10]! * p[2]! + m[11]! * w,
];
const angleDeg = (a: readonly number[], b: readonly number[]) => {
  const la = Math.hypot(a[0]!, a[1]!, a[2]!);
  const lb = Math.hypot(b[0]!, b[1]!, b[2]!);
  const c = (a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!) / (la * lb);
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
};
const erode = (mask: Uint8Array): Uint8Array => {
  const out = new Uint8Array(mask.length);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      out[i] = mask[i]! & mask[i - 1]! & mask[i + 1]! & mask[i - W]! & mask[i + W]!;
    }
  }
  return out;
};

async function renderTo(renderer: WebGPURenderer, scene: THREE.Scene, camera: THREE.Camera, rt: THREE.RenderTarget): Promise<void> {
  renderer.setRenderTarget(rt);
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
}

async function levelSetScene(renderer: WebGPURenderer, device: GPUDevice): Promise<Uint8Array> {
  const file = await fetchVdb(params.get("file") ?? def!.file);
  const grid = file.grids.find((g: VdbGrid) => g.valueType === "float");
  if (!grid) throw new Error(`${def!.file} has no float grid`);
  const floatImage = buildFromVdb(grid);
  let image = floatImage;
  if (QUANTIZE) {
    const tolVoxels = Number(params.get("tol") ?? 0.02);
    const tolerance = QUANTIZE === "fpn" ? tolVoxels * grid.transform.voxelSize[0]! : undefined;
    image = vdbQuantize(floatImage, QUANTIZE, tolerance);
    result.quantized = { mode: QUANTIZE, ...(tolerance !== undefined ? { tolerance } : {}), imageBytes: image.byteLength, floatImageBytes: floatImage.byteLength };
  }
  const pool = await VDBGridPool.create(device, { label: "k3-levelset" });
  const id = pool.add(image);
  let info = pool.info(id);
  const manifest = def!.output === "probe" ? null : await loadManifest(def!.name);
  let camera = hisCamera(manifest);
  const placed = manifest?.metadata?.levelSets?.[0]?.matrixWorld;
  const box = worldBox(info.indexBBox.min, info.indexBBox.max, grid.transform.matrix);
  const objectToWorld = placed ? new THREE.Matrix4().fromArray(placed) : hisPlacement(box.min, box.max);
  if (ORTHO) {
    if (BACKEND !== "core" || VS_THREE) throw new Error("?ortho=1 renders through the core pass only (backend=core, no vsThree)");
    camera = orthographicLike(camera, new THREE.Vector3(...box.min).add(new THREE.Vector3(...box.max)).multiplyScalar(0.5).applyMatrix4(objectToWorld));
  }
  if (params.get("aniso") === "1") {
    // A rotated, non-uniformly scaled instance: the world normal must be W^T times the index gradient.
    objectToWorld.multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(1, 1, 0).normalize(), 0.6)).multiply(new THREE.Matrix4().makeScale(1, 1.6, 0.7));
  }
  pool.setTransform(id, objectToWorld.elements);
  pool.flush();
  info = pool.info(id);
  result.grid = { name: grid.name, indexBBox: { min: [...info.indexBBox.min], max: [...info.indexBBox.max] }, voxelSize: info.voxelSize[0], imageBytes: info.imageBytes };
  if (BACKEND === "core") return coreLevelSetScene(renderer, device, pool, id, image, info, camera, objectToWorld);

  const grids = new VDBGridNode(renderer, pool, { profile: "march", helpers: ["levelSet"] });
  grids.update();
  const extra = {
    ...(params.get("maxSamples") ? { maxSamples: Number(params.get("maxSamples")) } : {}),
    ...(params.get("normalStep") ? { normalStep: Number(params.get("normalStep")) } : {}),
  };
  const geometry = vdbProxyGeometry(info, { pad: 1 });
  // G13a: `?material=physical` draws through VDBLevelSetPhysicalMaterial with transmission and clearcoat on.
  const physicalExtra = { transmission: 1, clearcoat: 1, clearcoatRoughness: 0.2, ior: IOR, thickness: THICKNESS };
  const makeMaterial = (p: Record<string, unknown>): VDBLevelSetMaterial | VDBLevelSetPhysicalMaterial =>
    PHYSICAL ? new VDBLevelSetPhysicalMaterial(renderer, grids, id, { ...physicalExtra, ...p }) : new VDBLevelSetMaterial(renderer, grids, id, p);

  // Unlit output: no light in their scene, so a lit three material's outgoing light is 0 + the emissive term.
  const unlit = (color: (m: VDBLevelSetMaterial | VDBLevelSetPhysicalMaterial) => VDBTslNode) => {
    const m = makeMaterial({ ...extra, color: 0x000000, toneMapped: false });
    m.emissiveNode = color(m);
    return m;
  };
  const shaded = makeMaterial({ color: 0xffffff, roughness: 0.5, ...extra });

  const lit = new THREE.Scene();
  lit.background = HIS_BACKGROUND.clone();
  lit.add(new Mesh(geometry, shaded));
  // His levelset.js 'sunHemi' setup.
  const sun = new THREE.DirectionalLight(0xffffff, 1.0);
  sun.position.set(100, 200, 100);
  lit.add(sun, new THREE.HemisphereLight(0x88aaff, 0x443322, 0.5));

  const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  let display: Uint8Array;
  if (def!.output === "normals") {
    const scene = new THREE.Scene();
    scene.add(new Mesh(geometry, unlit((m) => m.normalViewNode.mul(0.5).add(0.5))));
    renderer.setClearColor(0x000000, 1);
    await renderTo(renderer, scene, camera, half);
    display = toDisplay(await readHalf(renderer, half));
    await renderTo(renderer, scene, camera, half);
    const again = toDisplay(await readHalf(renderer, half));
    result.inPageIdentical = display.every((v, i) => v === again[i]);
  } else {
    await renderTo(renderer, lit, camera, half);
    display = toDisplay(await readHalf(renderer, half));
    await renderTo(renderer, lit, camera, half);
    const again = toDisplay(await readHalf(renderer, half));
    result.inPageIdentical = display.every((v, i) => v === again[i]);
  }

  if (def!.output === "probe" && TWIN) {
    const float = new THREE.RenderTarget(W, H, { type: THREE.FloatType, depthBuffer: true, samples: 0 });
    renderer.setClearColor(0x000000, 0);
    const normalScene = new THREE.Scene();
    // three's output keeps colours >= 0: normals as n * 0.5 + 0.5, hits offset by +HIT_OFFSET (his placement is within +-100).
    normalScene.add(new Mesh(geometry, unlit((m) => m.normalWorldNode.mul(0.5).add(0.5))));
    await renderTo(renderer, normalScene, camera, float);
    const gpuNormal = await readFloat(renderer, float);
    for (let i = 0; i < gpuNormal.length; i += 4) for (let c = 0; c < 3; c++) gpuNormal[i + c] = gpuNormal[i + c]! * 2 - 1;
    const hitScene = new THREE.Scene();
    hitScene.add(new Mesh(geometry, unlit((m) => m.hitWorldNode.add(HIT_OFFSET))));
    await renderTo(renderer, hitScene, camera, float);
    const gpuHit = await readFloat(renderer, float);
    for (let i = 0; i < gpuHit.length; i += 4) for (let c = 0; c < 3; c++) gpuHit[i + c] = gpuHit[i + c]! - HIT_OFFSET;
    result.twin = compareTwin(image, info, camera, gpuNormal, gpuHit, shaded.sdfToIndex.value, objectToWorld);
    if (params.get("refraction") === "1") result.refraction = await refractionCheck(renderer, grids, id, geometry, camera);
  }
  if (params.get("vsStandard") === "1") result.vsStandard = await vsStandardCheck(renderer, grids, id, geometry, camera, info);
  if (params.get("velocity") === "1") result.velocity = await velocityCheck(renderer, pool, grids, id, image, camera, objectToWorld, shaded.sdfToIndex.value);
  if (params.get("shadow") === "1") {
    const { stats, picture, tint } = await shadowCheck(renderer, grids, id, geometry, camera, image, info, params.get("glass") === "1");
    result.shadow = stats;
    if (tint) result.shadowTint = tint;
    display = picture;
  }
  if (params.get("glassBehind") === "1") {
    const { stats, picture } = await glassBehindCheck(renderer, pool, grids, image, objectToWorld, camera);
    result.glassBehind = stats;
    display = picture;
  }
  if (params.get("glassTiming")) {
    result.glassTiming = await glassTimingCheck(renderer, pool, grids, image, objectToWorld, camera, Number(params.get("glassTiming")), Number(params.get("pieces") ?? 1));
  }
  if (params.get("sparkle") && params.get("sparkleArms")) {
    const arms = await sparkleArmsCheck(renderer, grids, id, geometry, Number(params.get("sparkle")), params.get("sparkleArms")!.split(","), image, info.worldToIndex, shaded.sdfToIndex.value);
    result.sparkleArms = arms.stats;
    if (arms.images) result.sparkleImages = arms.images;
    display = arms.picture;
  } else if (params.get("sparkle")) {
    const { stats, picture } = await sparkleCheck(renderer, grids, id, geometry, camera, Number(params.get("sparkle")));
    result.sparkle = stats;
    display = picture;
  }

  if (TIMING > 0) {
    const times: number[] = [];
    for (let i = 0; i < TIMING; i++) {
      const t0 = performance.now();
      renderer.setRenderTarget(half);
      renderer.render(lit, camera);
      renderer.setRenderTarget(null);
      await device.queue.onSubmittedWorkDone();
      times.push(performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    result.timing = { frames: TIMING, medianMs: times[times.length >> 1]!, minMs: times[0]!, note: `${W}x${H} shaded frame, submit to onSubmittedWorkDone; provisional (D25)` };
  }
  return display;
}

interface VelocityFrameStats {
  name: string;
  /** Interior pixels compared, per object: the still level set, the moving one, the plain mesh. */
  pixels: { still: number; moving: number; mesh: number };
  /** Pixels where the GPU's coverage disagrees with the twin's (interior pixels only). */
  maskMismatch: number;
  /** Mean length of the twin's velocity, in pixels, per object. */
  motionPx: { still: number; moving: number; mesh: number };
  /** |GPU − twin|, in pixels, over the level sets' pixels. */
  maxErrPx: number;
  meanErrPx: number;
  /** The same over the plain mesh (three's own `velocity`). */
  meshMaxErrPx: number;
}

/**
 * G13c-a1b `&velocity=1`: `VDBLevelSetVelocityNode` in the renderer's MRT against its CPU twin, per pixel. The scene
 * holds two level sets of one image (the second is smaller, beside the first, and is the one that moves) and a plain
 * quad (three's own `velocity`). Frames: the first (no previous: zero), a camera move, an object move (the camera
 * still), both, both under a sub-pixel jitter (the node gets the clean projection), and a cut after `reset()` (zero).
 * The twin traces each pixel on the CPU (the nearest of the two grids and the quad), then reprojects the hit with
 * matrices this function keeps itself (three's `Matrix4`, not the node's bookkeeping).
 *
 * Mutations: `velocity-proxy` (three's `velocity` for every material), `velocity-no-motion` (the grid's placement is
 * not tracked: the node's `gridMotion` stays identity), `velocity-jitter` (the node is not given the clean projection).
 */
async function velocityCheck(
  renderer: WebGPURenderer,
  pool: VDBGridPool,
  grids: VDBGridNode,
  id: number,
  image: Uint32Array,
  camera: THREE.PerspectiveCamera,
  objectToWorld: THREE.Matrix4,
  sdfToIndex: number,
): Promise<{ frames: VelocityFrameStats[] }> {
  const { mrt, output, velocity } = TSL as unknown as Record<string, VDBTslNode>;
  const maxSamples = Number(params.get("maxSamples") ?? 512);
  const forward = camera.getWorldDirection(new THREE.Vector3());
  const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
  // The moving grid: half size, to the right of the first, turned and shifted per placement.
  const placement = (k: number): THREE.Matrix4 =>
    new THREE.Matrix4()
      .makeTranslation(right.x * 85 + k * 2.5, right.y * 85 + k * 1.5, right.z * 85 - k * 2)
      .multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0.3, 1, 0.2).normalize(), 0.03 * k))
      .multiply(new THREE.Matrix4().makeScale(0.5, 0.5, 0.5))
      .multiply(objectToWorld);
  const moving = pool.add(image);
  pool.setTransform(moving, placement(0).elements);
  pool.flush();
  grids.update();

  const scene = new THREE.Scene();
  const still = new Mesh(vdbProxyGeometry(pool.info(id), { pad: 1 }), new VDBLevelSetMaterial(renderer, grids, id, { color: 0xffffff, roughness: 0.5 }));
  const mover = new Mesh(vdbProxyGeometry(pool.info(moving), { pad: 1 }), new VDBLevelSetPhysicalMaterial(renderer, grids, moving, { color: 0xffcc88, roughness: 0.4, clearcoat: 1 }));
  // A plain quad facing the camera, to the left: three's own velocity.
  const QUAD = 40;
  const quadCentre = right.clone().multiplyScalar(-85);
  const quad = new Mesh(new THREE.PlaneGeometry(QUAD, QUAD), new THREE.MeshStandardMaterial({ color: 0x88ccff, side: THREE.DoubleSide }));
  quad.position.copy(quadCentre);
  quad.quaternion.copy(camera.quaternion);
  quad.updateMatrixWorld(true);
  const quadNormal = forward.clone();
  const quadU = new THREE.Vector3(1, 0, 0).applyQuaternion(quad.quaternion);
  const quadV = new THREE.Vector3(0, 1, 0).applyQuaternion(quad.quaternion);
  scene.add(still, mover, quad, new THREE.HemisphereLight(0xffffff, 0x444444, 2));

  const node = new VDBLevelSetVelocityNode();
  if (MUTATE === "velocity-no-motion") node.gridMotion.value = new Proxy(node.gridMotion.value, { get: (t, k) => (k === "copy" || k === "fromArray" ? () => t.identity() : Reflect.get(t, k)) });
  const mrtNode = mrt({ output, velocity: MUTATE === "velocity-proxy" ? velocity : node });
  const rt = new THREE.RenderTarget(W, H, { count: 2, type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  rt.textures[0]!.name = "output";
  rt.textures[1]!.name = "velocity";
  const readAttachment = async (index: number): Promise<Float32Array> => {
    const raw = (await (renderer.readRenderTargetPixelsAsync as (...a: unknown[]) => Promise<unknown>)(rt, 0, 0, W, H, index)) as Uint16Array;
    const rows = tightRows(raw, W, H, 4);
    const out = new Float32Array(rows.length);
    for (let i = 0; i < rows.length; i++) out[i] = THREE.DataUtils.fromHalfFloat(rows[i]!);
    return out;
  };

  const home = camera.position.clone();
  const cleanProjection = camera.projectionMatrix.clone();
  const steps: { name: string; azimuth: number; lift: number; place: number; jitter?: [number, number]; reset?: boolean }[] = [
    { name: "first", azimuth: 0, lift: 0, place: 0 },
    { name: "camera", azimuth: 3, lift: 4, place: 0 },
    { name: "object", azimuth: 3, lift: 4, place: 1 },
    { name: "both", azimuth: 5.5, lift: -2, place: 2 },
    { name: "jitter", azimuth: 8, lift: 3, place: 3, jitter: [0.37, -0.21] },
    { name: "cut", azimuth: -12, lift: 12, place: 5, reset: true },
  ];
  const frames: VelocityFrameStats[] = [];
  let previousViewProjection: THREE.Matrix4 | null = null;
  let previousPlacement: THREE.Matrix4 | null = null;
  const nodeFrame = (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;
  renderer.setClearColor(0x000000, 0);
  for (const step of steps) {
    camera.position.copy(home).applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(step.azimuth));
    camera.position.y += step.lift;
    camera.lookAt(0, 0, 0);
    camera.clearViewOffset();
    if (step.jitter) {
      camera.setViewOffset(W, H, step.jitter[0], step.jitter[1], W, H);
      if (MUTATE !== "velocity-jitter") node.setProjectionMatrix(cleanProjection);
    } else {
      node.setProjectionMatrix(null);
    }
    camera.updateMatrixWorld(true);
    const placed = placement(step.place);
    pool.setTransform(moving, placed.elements);
    pool.flush();
    grids.update();
    mover.geometry.dispose();
    mover.geometry = vdbProxyGeometry(pool.info(moving), { pad: 1 });
    if (step.reset) node.reset();

    // three's own velocity advances with the renderer's frame id (its animation loop); these renders run back to back.
    nodeFrame.update();
    renderer.setMRT(mrtNode as never);
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.setMRT(null);
    const gpuColor = await readAttachment(0);
    const gpuVelocity = await readAttachment(1);

    // The twin: jitter-free matrices kept here; no previous frame at the first frame and after a reset.
    const viewProjection = new THREE.Matrix4().multiplyMatrices(cleanProjection, camera.matrixWorldInverse);
    const fresh = previousViewProjection === null || step.reset === true;
    const before = fresh ? viewProjection : previousViewProjection!;
    const motion = fresh ? new THREE.Matrix4() : previousPlacement!.clone().multiply(placed.clone().invert());
    const infos = [pool.info(id), pool.info(moving)];
    const object = new Uint8Array(W * H);
    const expected = new Float32Array(W * H * 2);
    const meshBefore = previousViewProjection ?? viewProjection;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const { o, d } = pixelRay(camera, x, y);
        let best = Infinity;
        let which = 0;
        for (let g = 0; g < 2; g++) {
          const w2i = infos[g]!.worldToIndex;
          const h = levelSetHit(image, affine(w2i, o, 1), affine(w2i, d, 0), [0, 1e30], { sdfToIndex, maxSamples });
          if (h.hit && h.t < best) {
            best = h.t;
            which = g + 1;
          }
        }
        const denominator = d[0] * quadNormal.x + d[1] * quadNormal.y + d[2] * quadNormal.z;
        const t = ((quadCentre.x - o[0]) * quadNormal.x + (quadCentre.y - o[1]) * quadNormal.y + (quadCentre.z - o[2]) * quadNormal.z) / denominator;
        if (t > 0 && t < best) {
          const q = new THREE.Vector3(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t).sub(quadCentre);
          if (Math.abs(q.dot(quadU)) < QUAD / 2 && Math.abs(q.dot(quadV)) < QUAD / 2) {
            best = t;
            which = 3;
          }
        }
        const i = y * W + x;
        object[i] = which;
        if (which === 0) continue;
        const hit = [o[0] + d[0] * best, o[1] + d[1] * best, o[2] + d[2] * best];
        const v =
          which === 3
            ? vdbLevelSetVelocityCpu(hit, viewProjection.elements, meshBefore.elements)
            : vdbLevelSetVelocityCpu(hit, viewProjection.elements, before.elements, which === 2 ? motion.elements : undefined);
        expected.set(v, i * 2);
      }
    }
    const stats: VelocityFrameStats = {
      name: step.name,
      pixels: { still: 0, moving: 0, mesh: 0 },
      maskMismatch: 0,
      motionPx: { still: 0, moving: 0, mesh: 0 },
      maxErrPx: 0,
      meanErrPx: 0,
      meshMaxErrPx: 0,
    };
    const keys = ["still", "moving", "mesh"] as const;
    let sum = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        const which = object[i]!;
        // Interior pixels: the 3x3 block sees one object (or none).
        let interior = true;
        for (let dy = -1; dy <= 1 && interior; dy++) for (let dx = -1; dx <= 1; dx++) interior &&= object[i + dy * W + dx] === which;
        if (!interior) continue;
        const covered = gpuColor[i * 4 + 3]! > 0.5;
        if (covered !== which > 0) stats.maskMismatch++;
        if (which === 0 || !covered) continue;
        const key = keys[which - 1]!;
        // NDC to pixels; y up in NDC.
        const ex = (expected[i * 2]! * W) / 2;
        const ey = (expected[i * 2 + 1]! * H) / 2;
        const err = Math.hypot((gpuVelocity[i * 4]! * W) / 2 - ex, (gpuVelocity[i * 4 + 1]! * H) / 2 - ey);
        stats.pixels[key]++;
        stats.motionPx[key] += Math.hypot(ex, ey);
        if (which === 3) {
          stats.meshMaxErrPx = Math.max(stats.meshMaxErrPx, err);
        } else {
          stats.maxErrPx = Math.max(stats.maxErrPx, err);
          sum += err;
        }
      }
    }
    for (const key of keys) stats.motionPx[key] /= Math.max(1, stats.pixels[key]);
    stats.meanErrPx = sum / Math.max(1, stats.pixels.still + stats.pixels.moving);
    frames.push(stats);
    previousViewProjection = viewProjection;
    previousPlacement = placed;
  }
  camera.clearViewOffset();
  node.setProjectionMatrix(null);
  rt.dispose();
  return { frames };
}

/** three's probe (world normal, world hit) of the same grid, for `&vsThree=1` (the current path on the same device). */
async function threeProbe(renderer: WebGPURenderer, pool: VDBGridPool, id: number, camera: THREE.Camera): Promise<{ normal: Float32Array; hit: Float32Array }> {
  const grids = new VDBGridNode(renderer, pool, { profile: "march", helpers: ["levelSet"] });
  grids.update();
  const geometry = vdbProxyGeometry(pool.info(id), { pad: 1 });
  const unlit = (color: (m: VDBLevelSetMaterial) => VDBTslNode) => {
    const m = new VDBLevelSetMaterial(renderer, grids, id, { color: 0x000000, toneMapped: false });
    m.emissiveNode = color(m);
    return m;
  };
  const float = new THREE.RenderTarget(W, H, { type: THREE.FloatType, depthBuffer: true, samples: 0 });
  renderer.setClearColor(0x000000, 0);
  const normalScene = new THREE.Scene();
  normalScene.add(new Mesh(geometry, unlit((m) => m.normalWorldNode.mul(0.5).add(0.5))));
  await renderTo(renderer, normalScene, camera, float);
  const normal = await readFloat(renderer, float);
  for (let i = 0; i < normal.length; i += 4) for (let c = 0; c < 3; c++) normal[i + c] = normal[i + c]! * 2 - 1;
  const hitScene = new THREE.Scene();
  hitScene.add(new Mesh(geometry, unlit((m) => m.hitWorldNode.add(HIT_OFFSET))));
  await renderTo(renderer, hitScene, camera, float);
  const hit = await readFloat(renderer, float);
  for (let i = 0; i < hit.length; i += 4) for (let c = 0; c < 3; c++) hit[i + c] = hit[i + c]! - HIT_OFFSET;
  return { normal, hit };
}

/** His 'sunHemi' lights as the raw pass's one light + ambient (INFO scenes only). */
const SUN_DIRECTION: [number, number, number] = [-100, -200, -100];
const HEMI_AMBIENT = (() => {
  const sky = new THREE.Color(0x88aaff);
  const ground = new THREE.Color(0x443322);
  return [0, 1, 2].map((k) => 0.5 * 0.5 * ([sky.r, sky.g, sky.b][k]! + [ground.r, ground.g, ground.b][k]!)) as [number, number, number];
})();
/** The probe's shade check: a coloured albedo under a coloured light and ambient. */
const PROBE_COLOR: [number, number, number] = [0.9, 0.7, 0.5];
const PROBE_LIGHT = { direction: [-0.4, -0.8, -0.45] as [number, number, number], color: [1, 0.95, 0.9] as [number, number, number] };
const PROBE_AMBIENT: [number, number, number] = [0.15, 0.2, 0.25];

/**
 * K6.6 `?backend=core`: the level set through the core's raw pass (G-buffer and shade pipelines, no three
 * objects), compared with the K6.6 surface twins; `&vsThree=1` also against three's material.
 */
async function coreLevelSetScene(
  renderer: WebGPURenderer,
  device: GPUDevice,
  pool: VDBGridPool,
  id: number,
  image: Uint32Array,
  info: ReturnType<VDBGridPool["info"]>,
  camera: THREE.PerspectiveCamera,
  objectToWorld: THREE.Matrix4,
): Promise<Uint8Array> {
  // three's renderer switches a camera to WebGPU's depth range before it renders; the raw pass needs the same.
  if (camera.coordinateSystem !== THREE.WebGPUCoordinateSystem) {
    camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
    camera.updateProjectionMatrix();
  }
  const sdfToIndex = 1 / info.voxelSize[0]!;
  const frame = { view: camera.matrixWorldInverse.elements, projection: camera.projectionMatrix.elements, viewport: [0, 0, W, H] as const };
  const draw = {
    grid: id,
    sdfToIndex,
    ...(params.get("maxSamples") ? { maxSamples: Number(params.get("maxSamples")) } : {}),
    ...(params.get("normalStep") ? { normalStep: Number(params.get("normalStep")) } : {}),
  };
  const g = await renderLevelSetCore(device, pool, "gbuffer", frame, [draw], W, H);
  const again = await renderLevelSetCore(device, pool, "gbuffer", frame, [draw], W, H);
  result.inPageIdentical = g.color.every((v, i) => Object.is(v, again.color[i])) && g.depth.every((v, i) => v === again.depth[i]);

  // The G-buffer as the three probe's arrays: (normal, mask) and (world hit, 1), the hit from the pixel's ray + t.
  const projectionInverse = camera.projectionMatrixInverse.elements;
  const cameraWorld = camera.matrixWorld.elements;
  const viewProjection = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
  const gpuNormal = new Float32Array(W * H * 4);
  const gpuHit = new Float32Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const n = g.color.subarray(i * 4, i * 4 + 3);
      if (!(Math.hypot(n[0]!, n[1]!, n[2]!) > 0.5)) continue;
      const ray = levelSetViewRay(levelSetPixelUv([x + 0.5, y + 0.5], [0, 0, W, H]), projectionInverse, cameraWorld, ORTHO);
      const t = g.color[i * 4 + 3]!;
      gpuNormal.set([n[0]!, n[1]!, n[2]!, 1], i * 4);
      gpuHit.set([ray.origin[0] + ray.dir[0] * t, ray.origin[1] + ray.dir[1] * t, ray.origin[2] + ray.dir[2] * t, 1], i * 4);
    }
  }

  let display: Uint8Array;
  if (def!.output === "normals") {
    // His isolate: 'normals' encoding: view-space normal * 0.5 + 0.5, black where nothing was hit.
    const linear = new Float32Array(W * H * 4);
    const v = new THREE.Vector3();
    for (let i = 0; i < W * H; i++) {
      linear[i * 4 + 3] = 1;
      if (!gpuNormal[i * 4 + 3]) continue;
      v.fromArray(gpuNormal, i * 4).transformDirection(camera.matrixWorldInverse);
      linear.set([v.x * 0.5 + 0.5, v.y * 0.5 + 0.5, v.z * 0.5 + 0.5], i * 4);
    }
    display = toDisplay(linear);
  } else {
    const asis = def!.output === "shaded";
    const lit = { ...frame, light: asis ? { direction: SUN_DIRECTION, color: [1, 1, 1] as [number, number, number] } : PROBE_LIGHT, ambient: asis ? HEMI_AMBIENT : PROBE_AMBIENT };
    const shade = await renderLevelSetCore(device, pool, "shade", lit, [{ ...draw, color: asis ? [1, 1, 1] : PROBE_COLOR }], W, H);
    let shadeMax = 0;
    if (!asis) {
      // The shade output against the Lambert + ambient of the G-buffer's normal (the same trace, another pipeline).
      const L = new THREE.Vector3(...PROBE_LIGHT.direction).normalize();
      for (let i = 0; i < W * H; i++) {
        if (!gpuNormal[i * 4 + 3] || shade.color[i * 4 + 3]! !== 1) continue;
        const ndl = Math.max(0, -(gpuNormal[i * 4]! * L.x + gpuNormal[i * 4 + 1]! * L.y + gpuNormal[i * 4 + 2]! * L.z) * (MUTATE === "shade-sign" ? -1 : 1));
        for (let c = 0; c < 3; c++) {
          const expected = PROBE_COLOR[c]! * (PROBE_AMBIENT[c]! + PROBE_LIGHT.color[c]! * ndl);
          shadeMax = Math.max(shadeMax, Math.abs(shade.color[i * 4 + c]! - expected));
        }
      }
    }
    const linear = shade.color;
    for (let i = 0; i < W * H; i++) {
      if (linear[i * 4 + 3] === 1) continue;
      linear.set(asis ? [HIS_BACKGROUND.r, HIS_BACKGROUND.g, HIS_BACKGROUND.b, 1] : [0, 0, 0, 1], i * 4);
    }
    display = toDisplay(linear);
    if (def!.output === "probe" && TWIN) {
      const stats = compareTwin(image, info, camera, gpuNormal, gpuHit, sdfToIndex, objectToWorld, true);
      // frag_depth vs the twin's NDC depth of the GPU's own hit (isolates the depth formula from the hit noise).
      const vp = new THREE.Matrix4().fromArray(viewProjection);
      let depthMax = 0;
      for (let i = 0; i < W * H; i++) {
        if (!gpuNormal[i * 4 + 3]) continue;
        const p = gpuHit.subarray(i * 4, i * 4 + 3);
        const twin = MUTATE === "depth-linear" ? new THREE.Vector4(p[0]!, p[1]!, p[2]!, 1).applyMatrix4(vp).z : levelSetNdcDepth([...p], viewProjection);
        depthMax = Math.max(depthMax, Math.abs(g.depth[i]! - twin));
      }
      result.twin = { ...stats, depthMaxAbs: depthMax, shadeMaxAbs: shadeMax };
    }
  }

  if (VS_THREE) {
    const three = await threeProbe(renderer, pool, id, camera);
    const worldPerVoxel = info.voxelSize[0]! * objectToWorld.getMaxScaleOnAxis();
    let coreHits = 0;
    let threeHits = 0;
    let both = 0;
    let union = 0;
    let hitMax = 0;
    let normalMax = 0;
    for (let i = 0; i < W * H; i++) {
      const a = gpuNormal[i * 4 + 3]! > 0.5;
      const b = three.normal[i * 4 + 3]! > 0.5;
      coreHits += a ? 1 : 0;
      threeHits += b ? 1 : 0;
      if (a || b) union++;
      if (!(a && b)) continue;
      both++;
      hitMax = Math.max(hitMax, Math.hypot(gpuHit[i * 4]! - three.hit[i * 4]!, gpuHit[i * 4 + 1]! - three.hit[i * 4 + 1]!, gpuHit[i * 4 + 2]! - three.hit[i * 4 + 2]!) / worldPerVoxel);
      normalMax = Math.max(normalMax, angleDeg([...gpuNormal.subarray(i * 4, i * 4 + 3)], [...three.normal.subarray(i * 4, i * 4 + 3)]));
    }
    result.vsThree = { coreHits, threeHits, iou: union ? both / union : 1, hitMaxVoxels: hitMax, normalMaxDeg: normalMax };
  }
  return display;
}

function compareTwin(
  image: Uint32Array,
  info: { worldToIndex: Float64Array; voxelSize: readonly number[] },
  camera: THREE.Camera,
  gpuNormal: Float32Array,
  gpuHit: Float32Array,
  sdfToIndex: number,
  objectToWorld: THREE.Matrix4,
  core = false,
): Stats {
  const t0 = performance.now();
  // K6.6 core: the surface twins (pixel uv, view ray, surface), with ?mutate= breaking one term.
  const projectionInverse = camera.projectionMatrixInverse.elements;
  const cameraWorld = camera.matrixWorld.elements;
  const viewProjection = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
  const gpuMask = new Uint8Array(W * H);
  const cpuMask = new Uint8Array(W * H);
  const cpuNormal = new Float32Array(W * H * 3);
  const cpuHit = new Float32Array(W * H * 3);
  lastTwin = { gpuMask, cpuMask, cpuNormal, cpuHit };
  let samples = 0;
  // World units per index voxel (his placement scales the grid uniformly).
  const worldPerVoxel = info.voxelSize[0]! * objectToWorld.getMaxScaleOnAxis();
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      gpuMask[i] = gpuNormal[i * 4 + 3]! > 0.5 ? 1 : 0;
      if (core) {
        const uv = levelSetPixelUv(MUTATE === "pixel-corner" ? [x, y] : [x + 0.5, y + 0.5], [0, 0, W, H]);
        const ray = levelSetViewRay(uv, projectionInverse, cameraWorld, ORTHO !== (MUTATE === "ray-ortho"));
        const s = levelSetSurface(image, ray, info.worldToIndex, viewProjection, {
          sdfToIndex,
          maxSamples: Number(params.get("maxSamples") ?? 512),
          normalStep: Number(params.get("normalStep") ?? 1),
        });
        samples += s.samples;
        if (!s.hit) continue;
        cpuMask[i] = 1;
        cpuHit.set(s.world, i * 3);
        const n = MUTATE === "normal-view" ? new THREE.Vector3(...s.normal).transformDirection(camera.matrixWorldInverse).toArray() : s.normal;
        cpuNormal.set(n, i * 3);
        continue;
      }
      const { o, d } = pixelRay(camera, x, y);
      const oi = affine(info.worldToIndex, o, 1);
      const di = affine(info.worldToIndex, d, 0);
      const h = levelSetHit(image, oi, di, [0, 1e30], { sdfToIndex, maxSamples: Number(params.get("maxSamples") ?? 512) });
      samples += h.samples;
      if (!h.hit) continue;
      cpuMask[i] = 1;
      const p = [o[0] + d[0] * h.t, o[1] + d[1] * h.t, o[2] + d[2] * h.t];
      cpuHit.set(p, i * 3);
      const n = levelSetNormal(image, affine(info.worldToIndex, p, 1), info.worldToIndex, Number(params.get("normalStep") ?? 1));
      cpuNormal.set(n, i * 3);
    }
  }
  const twinMs = performance.now() - t0;
  if (params.get("debug")) {
    const c = (Math.floor(H / 2) * W + Math.floor(W / 2));
    (result as unknown as Record<string, unknown>).debug = {
      gpuNormal: [...gpuNormal.subarray(c * 4, c * 4 + 4)],
      gpuHit: [...gpuHit.subarray(c * 4, c * 4 + 4)],
      cpuNormal: [...cpuNormal.subarray(c * 3, c * 3 + 3)],
      cpuHit: [...cpuHit.subarray(c * 3, c * 3 + 3)],
      pixel: [Math.floor(W / 2) + 0.5, Math.floor(H / 2) + 0.5],
      gpuProjected: (() => {
        const q = project(camera, new THREE.Vector3(gpuHit[c * 4]!, gpuHit[c * 4 + 1]!, gpuHit[c * 4 + 2]!));
        return [q.x, q.y];
      })(),
      cpuProjected: (() => {
        const q = project(camera, new THREE.Vector3(cpuHit[c * 3]!, cpuHit[c * 3 + 1]!, cpuHit[c * 3 + 2]!));
        return [q.x, q.y];
      })(),
    };
  }
  let gpuHits = 0;
  let cpuHits = 0;
  let both = 0;
  let union = 0;
  let hitSum = 0;
  let hitMax = 0;
  const angles: number[] = [];
  const ge = erode(gpuMask);
  const ce = erode(cpuMask);
  let interiorMax = 0;
  for (let i = 0; i < W * H; i++) {
    gpuHits += gpuMask[i]!;
    cpuHits += cpuMask[i]!;
    if (gpuMask[i] || cpuMask[i]) union++;
    if (!(gpuMask[i] && cpuMask[i])) continue;
    both++;
    const g = [gpuHit[i * 4]!, gpuHit[i * 4 + 1]!, gpuHit[i * 4 + 2]!];
    const c = [cpuHit[i * 3]!, cpuHit[i * 3 + 1]!, cpuHit[i * 3 + 2]!];
    const dv = Math.hypot(g[0]! - c[0]!, g[1]! - c[1]!, g[2]! - c[2]!) / worldPerVoxel;
    hitSum += dv;
    hitMax = Math.max(hitMax, dv);
    const a = angleDeg([gpuNormal[i * 4]!, gpuNormal[i * 4 + 1]!, gpuNormal[i * 4 + 2]!], [cpuNormal[i * 3]!, cpuNormal[i * 3 + 1]!, cpuNormal[i * 3 + 2]!]);
    angles.push(a);
    if (ge[i] && ce[i]) interiorMax = Math.max(interiorMax, a);
  }
  angles.sort((a, b) => a - b);
  const stats: Stats = {
    pixels: W * H,
    gpuHits,
    cpuHits,
    both,
    iou: union ? both / union : 1,
    hitMeanVoxels: both ? hitSum / both : 0,
    hitMaxVoxels: hitMax,
    normalMeanDeg: angles.length ? angles.reduce((s, a) => s + a, 0) / angles.length : 0,
    normalP99Deg: angles.length ? angles[Math.min(angles.length - 1, Math.floor(angles.length * 0.99))]! : 0,
    normalMaxDeg: angles.length ? angles[angles.length - 1]! : 0,
    normalInteriorMaxDeg: interiorMax,
    twinMs,
    avgSamples: samples / (W * H),
  };
  if (def!.name === "sphere") {
    // ls_sphere is centred at index (0, 0, 0) (its box is symmetric): the analytic index normal is q / |q| at the
    // index hit q, and the world normal is W^T q (W = world-to-index linear part), under any instance transform.
    const m = info.worldToIndex;
    let sum = 0;
    let max = 0;
    let rMin = Infinity;
    let rMax = -Infinity;
    for (let i = 0; i < W * H; i++) {
      if (!gpuMask[i]) continue;
      const q = affine(m, [gpuHit[i * 4]!, gpuHit[i * 4 + 1]!, gpuHit[i * 4 + 2]!], 1);
      const expected = [0, 1, 2].map((k) => m[k]! * q[0] + m[4 + k]! * q[1] + m[8 + k]! * q[2]);
      const a = angleDeg([gpuNormal[i * 4]!, gpuNormal[i * 4 + 1]!, gpuNormal[i * 4 + 2]!], expected);
      sum += a;
      max = Math.max(max, a);
      const r = Math.hypot(q[0], q[1], q[2]);
      rMin = Math.min(rMin, r);
      rMax = Math.max(rMax, r);
    }
    stats.analytic = { meanDeg: gpuHits ? sum / gpuHits : 0, maxDeg: max, radiusSpreadVoxels: rMax - rMin };
  }
  return stats;
}

/** The last `compareTwin`'s per-pixel arrays (the G13a refraction check reads the CPU hits and normals). */
let lastTwin: { gpuMask: Uint8Array; cpuMask: Uint8Array; cpuNormal: Float32Array; cpuHit: Float32Array } | null = null;

/** GLSL `refract(i, n, eta)` (unit `i`, `n`); zero on total internal reflection. */
function refract(i: THREE.Vector3, n: THREE.Vector3, eta: number): THREE.Vector3 {
  const d = n.dot(i);
  const k = 1 - eta * eta * (1 - d * d);
  if (k < 0) return new THREE.Vector3();
  return i.clone().multiplyScalar(eta).sub(n.clone().multiplyScalar(eta * d + Math.sqrt(k)));
}

/**
 * G13a: glass over a backdrop whose colour is its own screen uv, `(u, v, 1)`. A smooth white dielectric with
 * transmission 1 and no lights outputs `(1 - F) · backdrop(uv')`, so `(R / B, G / B)` is the uv the refraction
 * sampled. The oracle: the CPU twin's hit and normal, `refract(-v, n, 1 / ior)` times `thickness` from the hit,
 * projected (three's model, from the hit). `?mutate=refract-three` uses three's stock lighting model, which
 * starts the refracted ray at the proxy's back face.
 */
async function refractionCheck(renderer: WebGPURenderer, grids: VDBGridNode, id: number, geometry: THREE.BufferGeometry, camera: THREE.Camera): Promise<NonNullable<Result["refraction"]>> {
  if (!lastTwin) throw new Error("refraction=1 needs twin=1");
  const { screenUV, vec3 } = TSL as unknown as Record<string, VDBTslNode>;
  const glass = new VDBLevelSetPhysicalMaterial(renderer, grids, id, { color: 0xffffff, metalness: 0, roughness: 0, transmission: 1, ior: IOR, thickness: THICKNESS, toneMapped: false });
  if (MUTATE === "refract-three") {
    const g = glass as unknown as Record<string, boolean> & { setupLightingModel: () => unknown };
    g.setupLightingModel = () => new PhysicalLightingModel(g.useClearcoat, g.useSheen, g.useIridescence, g.useAnisotropy, g.useTransmission, g.useDispersion, g.useRetroreflection, g.useDiffuseRoughness);
  }
  const scene = new THREE.Scene();
  (scene as unknown as { backgroundNode: VDBTslNode }).backgroundNode = vec3(screenUV.x, screenUV.y, 1.0);
  scene.add(new Mesh(geometry, glass));
  // three r187 skips a lit material's lighting (and so the transmission backdrop) in a scene without lights: a dark
  // ambient light turns it on and adds nothing.
  scene.add(new THREE.AmbientLight(0xffffff, 0));
  const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  await renderTo(renderer, scene, camera, half);
  const rgba = await readHalf(renderer, half);
  const { gpuMask, cpuMask, cpuNormal, cpuHit } = lastTwin;
  const inside = erode(erode(gpuMask.map((v, i) => v & cpuMask[i]!)));
  const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const errors: number[] = [];
  const rejected = { outside: 0, dark: 0, offScreen: 0 };
  const c = (H >> 1) * W + (W >> 1);
  (result as unknown as Record<string, unknown>).refractionDebug = { centre: [...rgba.subarray(c * 4, c * 4 + 4)], corner: [...rgba.subarray(0, 4)], rejected };
  for (let i = 0; i < W * H; i++) {
    if (!inside[i]) {
      rejected.outside++;
      continue;
    }
    const b = rgba[i * 4 + 2]!;
    if (!(b > 0.3)) {
      rejected.dark++;
      continue;
    }
    const hit = new THREE.Vector3(cpuHit[i * 3]!, cpuHit[i * 3 + 1]!, cpuHit[i * 3 + 2]!);
    const n = new THREE.Vector3(cpuNormal[i * 3]!, cpuNormal[i * 3 + 1]!, cpuNormal[i * 3 + 2]!).normalize();
    const v = eye.clone().sub(hit).normalize();
    const r = refract(v.clone().negate(), n, 1 / IOR).normalize().multiplyScalar(THICKNESS);
    const q = project(camera, hit.add(r));
    if (q.x < 0.02 * W || q.x > 0.98 * W || q.y < 0.02 * H || q.y > 0.98 * H) {
      rejected.offScreen++;
      continue;
    }
    const gx = (rgba[i * 4]! / b) * W;
    const gy = (rgba[i * 4 + 1]! / b) * H;
    errors.push(Math.hypot(gx - q.x, gy - q.y));
  }
  errors.sort((a, b) => a - b);
  return {
    pixels: errors.length,
    meanPx: errors.length ? errors.reduce((s, e) => s + e, 0) / errors.length : 0,
    p99Px: errors.length ? errors[Math.min(errors.length - 1, Math.floor(errors.length * 0.99))]! : 0,
    maxPx: errors.length ? errors[errors.length - 1]! : 0,
  };
}

/**
 * G13a: the physical material (transmission and clearcoat on, black, so neither adds light) and the standard one
 * draw the same emissive normal image over a plane through the surface's centre: the mask and the depth (the
 * plane hides the far half) must match. `?mutate=physical-depth` drops the physical material's depth node.
 */
async function vsStandardCheck(
  renderer: WebGPURenderer,
  grids: VDBGridNode,
  id: number,
  geometry: THREE.BufferGeometry,
  camera: THREE.Camera,
  info: { worldBBox: { min: readonly number[]; max: readonly number[] } },
): Promise<NonNullable<Result["vsStandard"]>> {
  const centre = new THREE.Vector3(...(info.worldBBox.min as V3)).add(new THREE.Vector3(...(info.worldBBox.max as V3))).multiplyScalar(0.5);
  const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const render = async (m: VDBLevelSetMaterial | VDBLevelSetPhysicalMaterial): Promise<Float32Array> => {
    m.emissiveNode = m.normalWorldNode.mul(0.5).add(0.5);
    const scene = new THREE.Scene();
    scene.add(new Mesh(geometry, m));
    // A light that adds nothing: three r187 skips a lit material's lighting (transmission included) without one.
    scene.add(new THREE.AmbientLight(0xffffff, 0));
    // A plane through the centre, facing the camera, a little turned: it hides part of the surface.
    const plane = new Mesh(new THREE.PlaneGeometry(1000, 1000, 16, 16), new THREE.MeshBasicMaterial({ color: 0xff0000, side: THREE.DoubleSide }));
    plane.position.copy(centre);
    plane.lookAt(eye);
    plane.rotateY(0.5);
    scene.add(plane);
    const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
    renderer.setClearColor(0x000000, 0);
    await renderTo(renderer, scene, camera, half);
    return readHalf(renderer, half);
  };
  const standard = await render(new VDBLevelSetMaterial(renderer, grids, id, { color: 0x000000, toneMapped: false }));
  const physical = new VDBLevelSetPhysicalMaterial(renderer, grids, id, { color: 0x000000, toneMapped: false, transmission: 1, clearcoat: 1, ior: IOR, thickness: THICKNESS });
  if (MUTATE === "physical-depth") (physical as unknown as { depthNode: unknown }).depthNode = null;
  const other = await render(physical);
  let differing = 0;
  let maxDiff = 0;
  let planePixels = 0;
  const diffs: unknown[] = [];
  (result as unknown as Record<string, unknown>).vsStandardDiffs = diffs;
  for (let i = 0; i < W * H; i++) {
    let d = 0;
    for (let c = 0; c < 4; c++) d = Math.max(d, Math.abs(standard[i * 4 + c]! - other[i * 4 + c]!));
    if (d > 1e-3) {
      differing++;
      if (differing <= 8) diffs.push({ x: i % W, y: Math.floor(i / W), standard: [...standard.subarray(i * 4, i * 4 + 4)], physical: [...other.subarray(i * 4, i * 4 + 4)] });
    }
    maxDiff = Math.max(maxDiff, d);
    if (standard[i * 4]! > 0.99 && standard[i * 4 + 1]! < 0.01 && standard[i * 4 + 2]! < 0.01) planePixels++;
  }
  return { pixels: W * H, differing, maxDiff, planePixels };
}

/**
 * G13c `&glassBehind=1`: glass behind glass. Two more copies of the grid: the front one at the scene's placement, the
 * back one behind it (along the view, a little to the side). Both are glass with ior 1 and roughness 0 (the refracted
 * ray goes straight on, so a glass pixel shows what lies behind that pixel); the front one is clear, the back one
 * reddish (attenuation). Over a white background each glass multiplies what it covers, so where the front covers the
 * back R = R_front · R_back (R_front: the front glass alone, R_back: the back one alone). `backdrop: 'object'` must
 * give that; three's once-per-render copy ('render', `?mutate=backdrop-render`) shows the background there instead.
 */
async function glassBehindCheck(
  renderer: WebGPURenderer,
  pool: VDBGridPool,
  grids: VDBGridNode,
  image: Uint32Array,
  objectToWorld: THREE.Matrix4,
  camera: THREE.Camera,
): Promise<{ stats: NonNullable<Result["glassBehind"]>; picture: Uint8Array }> {
  const { vec3 } = TSL as unknown as Record<string, VDBTslNode>;
  const front = pool.add(image);
  const back = pool.add(image);
  pool.setTransform(front, objectToWorld.elements);
  pool.flush();
  const fi = pool.info(front);
  const lo = new THREE.Vector3(...(fi.worldBBox.min as V3));
  const hi = new THREE.Vector3(...(fi.worldBBox.max as V3));
  const centre = lo.clone().add(hi).multiplyScalar(0.5);
  const radius = hi.clone().sub(lo).length() / 2;
  const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const dir = centre.clone().sub(eye).normalize();
  const right = dir.clone().cross(new THREE.Vector3(0, 1, 0)).normalize();
  const shift = dir.clone().multiplyScalar(1.2 * radius).addScaledVector(right, 0.45 * radius);
  pool.setTransform(back, new THREE.Matrix4().makeTranslation(shift.x, shift.y, shift.z).multiply(objectToWorld).elements);
  pool.flush();
  grids.update();
  const geometry = { front: vdbProxyGeometry(pool.info(front), { pad: 1 }), back: vdbProxyGeometry(pool.info(back), { pad: 1 }) };
  const backdrop = MUTATE === "backdrop-render" ? "render" : "object";
  const thickness = 0.2 * radius;
  const clear = { color: 0xffffff, metalness: 0, roughness: 0, transmission: 1, ior: 1, thickness, toneMapped: false, backdrop } as const;
  const tinted = { ...clear, attenuationColor: new THREE.Color(1, 0.25, 0.25), attenuationDistance: thickness };
  const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  const render = async (which: ("front" | "back")[], mask = false): Promise<Float32Array> => {
    const scene = new THREE.Scene();
    (scene as unknown as { backgroundNode: VDBTslNode }).backgroundNode = vec3(mask ? 0 : 1);
    scene.add(new THREE.AmbientLight(0xffffff, 0));
    for (const w of which) {
      const id = w === "front" ? front : back;
      let m: VDBLevelSetMaterial | VDBLevelSetPhysicalMaterial;
      if (mask) {
        m = new VDBLevelSetMaterial(renderer, grids, id, { color: 0x000000, toneMapped: false });
        m.emissiveNode = vec3(1);
      } else m = new VDBLevelSetPhysicalMaterial(renderer, grids, id, w === "front" ? clear : tinted);
      scene.add(new Mesh(geometry[w], m));
    }
    await renderTo(renderer, scene, camera, half);
    return readHalf(renderer, half);
  };
  const maskOf = (rgba: Float32Array) => {
    const m = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) m[i] = rgba[i * 4]! > 0.5 ? 1 : 0;
    return m;
  };
  const frontMask = maskOf(await render(["front"], true));
  const backMask = maskOf(await render(["back"], true));
  const rFront = await render(["front"]);
  const rBack = await render(["back"]);
  const both = await render(["front", "back"]);
  const fIn = erode(erode(erode(frontMask)));
  const bIn = erode(erode(erode(backMask)));
  const errors: number[] = [];
  for (let i = 0; i < W * H; i++) {
    if (!fIn[i] || !bIn[i]) continue;
    for (let c = 0; c < 3; c++) {
      const want = rFront[i * 4 + c]! * rBack[i * 4 + c]!;
      errors.push(Math.abs(both[i * 4 + c]! - want) / Math.max(want, 1e-3));
    }
  }
  errors.sort((a, b) => a - b);
  const picture = toDisplay(both);
  const count = (m: Uint8Array) => m.reduce((a, v) => a + v, 0);
  return {
    stats: {
      backdrop,
      pixels: errors.length / 3,
      meanRelError: errors.length ? errors.reduce((a, e) => a + e, 0) / errors.length : 0,
      p99RelError: errors.length ? errors[Math.min(errors.length - 1, Math.floor(errors.length * 0.99))]! : 0,
      maxRelError: errors.length ? errors[errors.length - 1]! : 0,
      frontPixels: count(frontMask),
      backPixels: count(backMask),
    },
    picture,
  };
}

/**
 * G13c-b `&glassTiming=N&pieces=K&backdrop=render|object`: N timed frames of K copies of the grid as glass (demo 13's
 * glass preset: ior 1.5, thickness 0.35 scaled to the piece, blue-green attenuation) in a row overlapping along the
 * view, under a hemisphere light (three skips transmission without a light). Frame = render into a half-float target,
 * then `onSubmittedWorkDone` (D25: provisional). `backdrop` is the material's option (default 'render').
 */
async function glassTimingCheck(
  renderer: WebGPURenderer,
  pool: VDBGridPool,
  grids: VDBGridNode,
  image: Uint32Array,
  objectToWorld: THREE.Matrix4,
  camera: THREE.Camera,
  frames: number,
  pieces: number,
): Promise<NonNullable<Result["glassTiming"]>> {
  const backdrop = (params.get("backdrop") ?? "render") as "render" | "object";
  const ids: number[] = [];
  for (let k = 0; k < pieces; k++) ids.push(pool.add(image));
  const base = pool.info(ids[0]!);
  const lo = new THREE.Vector3(...(base.worldBBox.min as V3));
  const hi = new THREE.Vector3(...(base.worldBBox.max as V3));
  const radius = hi.clone().sub(lo).length() / 2;
  const centre = lo.clone().add(hi).multiplyScalar(0.5);
  const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const dir = centre.clone().sub(eye).normalize();
  const right = dir.clone().cross(new THREE.Vector3(0, 1, 0)).normalize();
  ids.forEach((pid, k) => {
    const o = k - (pieces - 1) / 2;
    const shift = right.clone().multiplyScalar(0.5 * radius * o).addScaledVector(dir, 0.6 * radius * k);
    pool.setTransform(pid, new THREE.Matrix4().makeTranslation(shift.x, shift.y, shift.z).multiply(objectToWorld).elements);
  });
  pool.flush();
  grids.update();
  const scene = new THREE.Scene();
  scene.background = HIS_BACKGROUND.clone();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x443322, 1));
  ids.forEach((pid) => {
    const m = new VDBLevelSetPhysicalMaterial(renderer, grids, pid, { color: 0xffffff, roughness: 0.02, metalness: 0, transmission: 1, ior: 1.5, thickness: 0.35 * radius, attenuationColor: new THREE.Color(0xcfe8f0), attenuationDistance: 0.9 * radius, toneMapped: false, backdrop });
    scene.add(new Mesh(vdbProxyGeometry(pool.info(pid), { pad: 1 }), m));
  });
  const target = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  const dev = (renderer as unknown as { backend: { device: GPUDevice } }).backend.device;
  const times: number[] = [];
  const warm = 8;
  for (let i = 0; i < warm + frames; i++) {
    const t0 = performance.now();
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    await dev.queue.onSubmittedWorkDone();
    if (i >= warm) times.push(performance.now() - t0);
  }
  const rgba = await readHalf(renderer, target);
  let sum = 0;
  for (let i = 0; i < W * H * 4; i++) sum += rgba[i]!;
  times.sort((x, y) => x - y);
  return { backdrop, pieces, frames, medianMs: times[times.length >> 1]!, minMs: times[0]!, q1Ms: times[times.length >> 2]!, q3Ms: times[(times.length * 3) >> 2]!, checksum: sum, note: `${W}x${H}, render + onSubmittedWorkDone, 8 warm-up frames; provisional (D25)` };
}

/**
 * G13c `&sparkle=N`: geometric specular antialiasing. The glazed porcelain of demo 13 (clearcoat roughness 0.04) under a
 * bright sun, a close view of the teapot's lid (the crease that sparkled in demo 13), with `specularAntialiasing` on and
 * off. Sparkle is flicker: each arm renders at 1x with 8 sub-pixel camera offsets (`setViewOffset`) and the per-pixel
 * standard deviation of the display luminance (Reinhard) over them is the measure (mean over interior pixels; the pixels
 * above 0.1; the largest linear std).
 * Also, at offset 0, the RMS error of each arm against an NxN supersampled render without the term, box-averaged (the
 * pixel integral). Interior pixels: every subsample and every offset's pixel hit, eroded by two. `?mutate=specaa-off`
 * builds the "on" arm without it.
 */
async function sparkleCheck(
  renderer: WebGPURenderer,
  grids: VDBGridNode,
  id: number,
  geometry: THREE.BufferGeometry,
  _camera: THREE.Camera,
  factor: number,
): Promise<{ stats: NonNullable<Result["sparkle"]>; picture: Uint8Array }> {
  geometry.computeBoundingBox();
  const box = geometry.boundingBox!;
  const size = box.getSize(new THREE.Vector3());
  const lid = new THREE.Vector3((box.min.x + box.max.x) / 2, box.max.y - 0.12 * size.y, (box.min.z + box.max.z) / 2);
  const camera = new THREE.PerspectiveCamera(30, W / H, 0.01 * size.length(), 10 * size.length());
  camera.position.copy(lid).add(new THREE.Vector3(-0.55, 0.45, 0.7).normalize().multiplyScalar(0.85 * size.length()));
  camera.lookAt(lid);
  camera.updateMatrixWorld(true);
  const porcelain = (aa: boolean) =>
    new VDBLevelSetPhysicalMaterial(renderer, grids, id, { color: 0xf2efe8, roughness: 0.35, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.04, toneMapped: false, specularAntialiasing: aa });
  const sceneOf = (material: VDBLevelSetPhysicalMaterial) => {
    const scene = new THREE.Scene();
    scene.add(new Mesh(geometry, material));
    const sun = new THREE.DirectionalLight(0xffffff, 4);
    sun.position.set(100, 200, 100);
    scene.add(sun, new THREE.HemisphereLight(0x88aaff, 0x443322, 0.4));
    return scene;
  };
  const render = async (scene: THREE.Scene, scale: number, ox = 0, oy = 0): Promise<Float32Array> => {
    const rt = new THREE.RenderTarget(W * scale, H * scale, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
    if (ox !== 0 || oy !== 0) camera.setViewOffset(W, H, ox, oy, W, H);
    else camera.clearViewOffset();
    renderer.setClearColor(0x000000, 0);
    await renderTo(renderer, scene, camera, rt);
    camera.clearViewOffset();
    const out = await readHalf(renderer, rt);
    rt.dispose();
    return out;
  };
  const lum = (a: Float32Array, i: number) => 0.2126 * a[i * 4]! + 0.7152 * a[i * 4 + 1]! + 0.0722 * a[i * 4 + 2]!;
  // 8 sub-pixel offsets (a 2x4 stratified pattern within the pixel, centred).
  const OFFSETS: [number, number][] = [[-0.375, -0.125], [-0.125, 0.375], [0.125, -0.375], [0.375, 0.125], [-0.25, 0.25], [0.25, -0.25], [0, 0.4375], [0.4375, 0]];
  const hit = new Uint8Array(W * H).fill(1);
  // Flicker as seen: the std of the display luminance (Reinhard l / (1 + l): a firefly of 100 and one of 2 both show as
  // white), and the linear std (its max: how extreme the outliers are).
  const flicker = async (aa: boolean): Promise<{ std: Float32Array; linear: Float32Array; first: Float32Array }> => {
    const scene = sceneOf(porcelain(aa));
    const sum = new Float64Array(W * H);
    const sum2 = new Float64Array(W * H);
    const lsum = new Float64Array(W * H);
    const lsum2 = new Float64Array(W * H);
    let first: Float32Array | null = null;
    for (const [ox, oy] of OFFSETS) {
      const img = await render(scene, 1, ox, oy);
      first ??= img;
      for (let i = 0; i < W * H; i++) {
        if (!(img[i * 4 + 3]! > 0.999)) hit[i] = 0;
        const l = lum(img, i);
        const d = l / (1 + l);
        sum[i]! += d;
        sum2[i]! += d * d;
        lsum[i]! += l;
        lsum2[i]! += l * l;
      }
    }
    const n = OFFSETS.length;
    const std = new Float32Array(W * H);
    const linear = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      std[i] = Math.sqrt(Math.max(0, sum2[i]! / n - (sum[i]! / n) ** 2));
      linear[i] = Math.sqrt(Math.max(0, lsum2[i]! / n - (lsum[i]! / n) ** 2));
    }
    return { std, linear, first: first! };
  };
  const fOn = await flicker(MUTATE !== "specaa-off");
  const fOff = await flicker(false);
  const on = await render(sceneOf(porcelain(MUTATE !== "specaa-off")), 1);
  const off = await render(sceneOf(porcelain(false)), 1);
  const big = await render(sceneOf(porcelain(false)), factor);
  // Box-average the reference; a pixel is interior when all its subsamples and every 1x render hit (alpha 1).
  const ref = new Float32Array(W * H * 4);
  const bw = W * factor;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!(on[i * 4 + 3]! > 0.999 && off[i * 4 + 3]! > 0.999)) hit[i] = 0;
      for (let sy = 0; sy < factor; sy++) {
        for (let sx = 0; sx < factor; sx++) {
          const j = (y * factor + sy) * bw + x * factor + sx;
          if (!(big[j * 4 + 3]! > 0.999)) hit[i] = 0;
          for (let c = 0; c < 3; c++) ref[i * 4 + c]! += big[j * 4 + c]! / (factor * factor);
        }
      }
      ref[i * 4 + 3] = 1;
    }
  }
  const inside = erode(erode(hit));
  let pixels = 0;
  let sOn = 0;
  let sOff = 0;
  let flickerOn = 0;
  let flickerOff = 0;
  let fireflyOn = 0;
  let fireflyOff = 0;
  let maxFlickerOn = 0;
  let maxFlickerOff = 0;
  for (let i = 0; i < W * H; i++) {
    if (!inside[i]) continue;
    pixels++;
    for (let c = 0; c < 3; c++) {
      sOn += (on[i * 4 + c]! - ref[i * 4 + c]!) ** 2;
      sOff += (off[i * 4 + c]! - ref[i * 4 + c]!) ** 2;
    }
    flickerOn += fOn.std[i]!;
    flickerOff += fOff.std[i]!;
    if (fOn.std[i]! > 0.1) fireflyOn++;
    if (fOff.std[i]! > 0.1) fireflyOff++;
    maxFlickerOn = Math.max(maxFlickerOn, fOn.linear[i]!);
    maxFlickerOff = Math.max(maxFlickerOff, fOff.linear[i]!);
  }
  const p = Math.max(pixels, 1);
  // Sparkles in a still frame: interior pixels whose display luminance exceeds the median of their 8 neighbours by 0.15.
  const dots = (img: Float32Array): number => {
    const d = (i: number) => {
      const l = lum(img, i);
      return l / (1 + l);
    };
    let count = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!inside[i]) continue;
        const n: number[] = [];
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (dx || dy) n.push(d(i + dy * W + dx));
        n.sort((a, b) => a - b);
        if (d(i) - (n[3]! + n[4]!) / 2 > 0.15) count++;
      }
    }
    return count;
  };
  // The picture (`&sparkleView=`): `on` (default) the 1x render with the fix, `off`, `ref`, or `flicker` (red: the
  // std without the term, green: with it, ×8; blue: interior).
  const view = params.get("sparkleView") ?? "on";
  let picture: Uint8Array;
  if (view === "flicker") {
    picture = new Uint8Array(W * H * 4);
    for (let i = 0; i < W * H; i++) picture.set([toByte(4 * fOff.std[i]!), toByte(4 * fOn.std[i]!), inside[i] ? 40 : 0, 255], i * 4);
  } else picture = toDisplay(view === "off" ? off : view === "ref" ? ref : on);
  return {
    stats: {
      factor,
      offsets: OFFSETS.length,
      pixels,
      flickerOn: flickerOn / p,
      flickerOff: flickerOff / p,
      fireflyOn,
      fireflyOff,
      maxFlickerOn,
      maxFlickerOff,
      rmsOn: Math.sqrt(sOn / (3 * p)),
      rmsOff: Math.sqrt(sOff / (3 * p)),
      dotsOn: dots(on),
      dotsOff: dots(off),
      dotsRef: dots(ref),
    },
    picture,
  };
}

/** G13c-a `&sparkleArms=`: one candidate arm of the lid-sparkle A/B (see {@link sparkleArmsCheck}). */
interface SparkleArmSpec {
  name: string;
  /** `aa`: `specularAntialiasing`. */
  aa: boolean;
  /** `h<x>`: `normalStep` x (index voxels; 0 is the exact gradient of the trilinear cell). */
  normalStep: number;
  /** `s<n>`: `maxSamples` n (default 512). */
  maxSamples: number;
  /** `x<k>`: k×k rays per pixel, box-averaged (a device pixel ratio of k, resolved before tone mapping). Default 1. */
  scale: number;
  /**
   * G13c-a1 `j<n>`: demo 13's jittered rest accumulation (`JitterAccumulator`, n = 4: the 2×2 grid, 16: the 4×4 grid):
   * the plain frame, then n jittered frames averaged in linear colour. 0: off.
   */
  accumulate: number;
  /** G13c-a1 `t<n>`: three r187's TRAA (`TRAANode`, its Halton jitter, static camera) after n frames. 0: off. */
  traa: number;
  /**
   * G13c-a1a `u<n>`: `@pmndrs/upscaler` at ratio 1 (its temporal path as antialiasing) after n frames, with the HIT's
   * velocity (`HitVelocityUpscaler`, examples/src/demos/hit-velocity-upscaler.ts). 0: off.
   */
  upscale: number;
  /** `p` (with `u<n>`): three's velocity (the proxy box's) instead of the hit's. */
  proxyVelocity: boolean;
  /** `v` (with `t<n>`, G13c-a1b): three's TRAA fed with the library's `VDBLevelSetVelocityNode` instead of three's velocity. */
  hitVelocity: boolean;
  /** `r<pct>` (with `u<n>`): RCAS sharpness in percent (default 0). */
  sharpness: number;
  /**
   * `m<c>` (with `t<n>` or `u<n>`): the camera orbits the lid by c hundredths of a degree per frame and reaches the
   * still pose at the last frame (demo 13's sway peaks at 0.04 degrees per 60 Hz frame). 0: a static camera.
   */
  motion: number;
}

/**
 * Arm names are tokens joined by `_` (not `+`: URLSearchParams decodes it as a space): `base`, `aa`, `h<x>`, `s<n>`, `x<k>`,
 * `j<n>`, `t<n>`, `u<n>`, `p`, `v`, `r<pct>`, `m<c>`.
 */
function parseSparkleArm(name: string): SparkleArmSpec {
  const spec: SparkleArmSpec = { name, aa: false, normalStep: 1, maxSamples: 512, scale: 1, accumulate: 0, traa: 0, upscale: 0, proxyVelocity: false, hitVelocity: false, sharpness: 0, motion: 0 };
  for (const token of name.split("_")) {
    if (token === "base") continue;
    else if (token === "aa") spec.aa = true;
    else if (/^h[0-9.]+$/.test(token)) spec.normalStep = Number(token.slice(1));
    else if (/^s[0-9]+$/.test(token)) spec.maxSamples = Number(token.slice(1));
    else if (/^x[0-9]+$/.test(token)) spec.scale = Number(token.slice(1));
    else if (/^j[0-9]+$/.test(token)) spec.accumulate = Number(token.slice(1));
    else if (/^t[0-9]+$/.test(token)) spec.traa = Number(token.slice(1));
    else if (/^u[0-9]+$/.test(token)) spec.upscale = Number(token.slice(1));
    else if (token === "p") spec.proxyVelocity = true;
    else if (token === "v") spec.hitVelocity = true;
    else if (/^r[0-9]+$/.test(token)) spec.sharpness = Number(token.slice(1)) / 100;
    else if (/^m[0-9]+$/.test(token)) spec.motion = Number(token.slice(1)) / 100;
    else throw new Error(`?sparkleArms: unknown token '${token}' in '${name}' (base, aa, h<x>, s<n>, x<k>, j<n>, t<n>, u<n>, p, v, r<pct>, m<c>)`);
  }
  if ([spec.scale > 1, spec.accumulate > 0, spec.traa > 0, spec.upscale > 0].filter(Boolean).length > 1) throw new Error(`?sparkleArms: '${name}' combines x, j, t and u`);
  if (spec.motion > 0 && spec.traa === 0 && spec.upscale === 0) throw new Error(`?sparkleArms: '${name}': m<c> needs t<n> or u<n>`);
  return spec;
}

/** Per-arm numbers of {@link sparkleArmsCheck}. */
interface SparkleArmStats {
  name: string;
  /** Mean over interior pixels of the per-pixel display std over the 8 offsets: Reinhard, ACES (sRGB-encoded). */
  flickerReinhard: number;
  flickerAces: number;
  /** Interior pixels whose display std exceeds 0.1. */
  fireflyReinhard: number;
  fireflyAces: number;
  /** Largest per-pixel linear luminance std. */
  maxFlickerLinear: number;
  /** RMS against the supersampled base frame (`h1`, no AA): linear colour, ACES display (sRGB-encoded). */
  rmsLinear: number;
  rmsAces: number;
  /** Mean linear luminance over the interior, over the supersampled base frame's (energy). */
  energy: number;
  /** Isolated bright pixels at offset 0: display luminance above the median of the 8 neighbours by 0.15. */
  dotsReinhard: number;
  dotsAces: number;
  /** Isolated dark pixels at offset 0 (ACES display below the neighbours' median by 0.15): a thin groove aliased. */
  darkDotsAces: number;
  /** Holes at offset 0: pixels the trace missed with at least 6 of their 8 neighbours hit (the background shows through). */
  holes: number;
  /** Holes summed over the 8 offsets. */
  holesFlicker: number;
  /** Arms with another normal: the same against the supersampled frame of that normal (no AA). */
  own?: { rmsLinear: number; rmsAces: number; energy: number; dotsReinhard: number; dotsAces: number; darkDotsAces: number };
}

/**
 * G13c-a `&sparkleArms=a,b,…` (with `&sparkle=N`): the lid-sparkle scene of {@link sparkleCheck} (same camera, porcelain,
 * sun) for several candidate arms. Per arm: flicker over the 8 sub-pixel offsets in Reinhard and ACES display (three's
 * ACESFilmic curve, exposure 1, then the sRGB OETF: what demo 13 shows), the largest linear std; at offset 0 the RMS
 * error against the NxN supersampled base frame (`h1`, no AA; box-averaged linear colour, displayed after the average as
 * three resolves before tone mapping) in linear and ACES display, the energy ratio and the isolated bright pixels. An arm
 * with another normal (`h<x>` ≠ 1) is also compared with the supersampled frame of its own normal. Interior pixels: hit in
 * every render of every arm and every subsample, eroded by two. `&sparkleShow=<arm>|ref` picks the ACES picture.
 */
async function sparkleArmsCheck(
  renderer: WebGPURenderer,
  grids: VDBGridNode,
  id: number,
  geometry: THREE.BufferGeometry,
  factor: number,
  names: string[],
  image: Uint32Array,
  worldToIndex: ArrayLike<number>,
  sdfToIndex: number,
): Promise<{ stats: { factor: number; pixels: number; ref: { dotsReinhard: number; dotsAces: number; darkDotsAces: number }; arms: SparkleArmStats[]; diag?: unknown }; picture: Uint8Array; images?: Record<string, string> }> {
  geometry.computeBoundingBox();
  const box = geometry.boundingBox!;
  const size = box.getSize(new THREE.Vector3());
  const lid = new THREE.Vector3((box.min.x + box.max.x) / 2, box.max.y - 0.12 * size.y, (box.min.z + box.max.z) / 2);
  const camera = new THREE.PerspectiveCamera(30, W / H, 0.01 * size.length(), 10 * size.length());
  camera.position.copy(lid).add(new THREE.Vector3(-0.55, 0.45, 0.7).normalize().multiplyScalar(0.85 * size.length()));
  camera.lookAt(lid);
  camera.updateMatrixWorld(true);
  const specs = names.map(parseSparkleArm);
  // `&sparkleEnv=studio|shore`: demo 13's lighting (G13c-a): its sun, environment (RoomEnvironment through PMREM, or the
  // shore HDR sky), environment intensity, fill and ACES exposure. Default `none`: the G13c scene (sun 4, hemisphere 0.4,
  // no environment; grazing clearcoat pixels then reflect black).
  const envName = params.get("sparkleEnv") ?? "none";
  let environment: THREE.Texture | null = null;
  let exposure = 1;
  let sunIntensity = 4;
  let sunPosition = new THREE.Vector3(100, 200, 100);
  let envIntensity = 1;
  let fill: [number, number, number] | null = [0x88aaff, 0x443322, 0.4];
  const equirectDirection = (u: number, vDown: number) => {
    const az = (u - 0.5) * 2 * Math.PI;
    const el = (0.5 - vDown) * Math.PI;
    return new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
  };
  if (envName === "studio") {
    environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    exposure = 1;
    sunIntensity = 2.6;
    sunPosition = equirectDirection(0.62, 0.22).multiplyScalar(12);
    envIntensity = 0.55;
    fill = [0xdfe6ff, 0x3b342c, 0.35];
  } else if (envName === "shore") {
    environment = await new UltraHDRLoader().loadAsync("/fixtures/gallery/shore-HDR.jpg");
    environment.mapping = THREE.EquirectangularReflectionMapping;
    exposure = 0.85;
    sunIntensity = 3.2;
    sunPosition = equirectDirection(0.6, 0.34).multiplyScalar(12);
    envIntensity = 1;
    fill = null;
  } else if (envName !== "none") throw new Error(`?sparkleEnv=${envName}: none, studio or shore`);
  const sceneOf = (spec: Pick<SparkleArmSpec, "aa" | "normalStep" | "maxSamples">) => {
    const material = new VDBLevelSetPhysicalMaterial(renderer, grids, id, {
      color: 0xf2efe8,
      roughness: 0.35,
      metalness: 0,
      clearcoat: 1,
      clearcoatRoughness: 0.04,
      toneMapped: false,
      specularAntialiasing: spec.aa,
      normalStep: spec.normalStep,
      maxSamples: spec.maxSamples,
      maxSamplesCap: Math.max(spec.maxSamples, 1024),
    });
    const scene = new THREE.Scene();
    scene.add(new Mesh(geometry, material));
    const sun = new THREE.DirectionalLight(0xffffff, sunIntensity);
    sun.position.copy(sunPosition);
    scene.add(sun);
    if (fill) scene.add(new THREE.HemisphereLight(fill[0], fill[1], fill[2]));
    if (environment) {
      scene.environment = environment;
      scene.environmentIntensity = envIntensity;
    }
    return scene;
  };
  const render = async (scene: THREE.Scene, scale: number, ox = 0, oy = 0): Promise<Float32Array> => {
    const rt = new THREE.RenderTarget(W * scale, H * scale, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
    if (ox !== 0 || oy !== 0) camera.setViewOffset(W, H, ox, oy, W, H);
    else camera.clearViewOffset();
    renderer.setClearColor(0x000000, 0);
    await renderTo(renderer, scene, camera, rt);
    camera.clearViewOffset();
    const out = await readHalf(renderer, rt);
    rt.dispose();
    return out;
  };
  const lum = (a: ArrayLike<number>, i: number) => 0.2126 * a[i * 4]! + 0.7152 * a[i * 4 + 1]! + 0.0722 * a[i * 4 + 2]!;
  const tone = [0, 0, 0];
  const srgb = (v: number) => (v <= 0 ? 0 : v >= 1 ? 1 : v < 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055);
  /** ACES (the environment's exposure) then the sRGB OETF, per channel, as RGBA in [0, 1]. */
  const acesDisplay = (img: Float32Array): Float32Array => {
    const out = new Float32Array(img.length);
    for (let i = 0; i < W * H; i++) {
      aces(img[i * 4]!, img[i * 4 + 1]!, img[i * 4 + 2]!, exposure, tone);
      out.set([srgb(tone[0]!), srgb(tone[1]!), srgb(tone[2]!), 1], i * 4);
    }
    return out;
  };
  const reinhardLum = (img: Float32Array, i: number) => {
    const l = lum(img, i);
    return l / (1 + l);
  };
  // G13c-a1 `&sparkleOffsets=n`: flicker over the first n offsets only (TRAA arms render many frames per offset).
  const OFFSETS: [number, number][] = (
    [[-0.375, -0.125], [-0.125, 0.375], [0.125, -0.375], [0.375, 0.125], [-0.25, 0.25], [0.25, -0.25], [0, 0.4375], [0.4375, 0]] as [number, number][]
  ).slice(0, Number(params.get("sparkleOffsets") ?? 8));
  const hit = new Uint8Array(W * H).fill(1);
  /** Misses with at least 6 of 8 neighbours hit (so a hole, not the silhouette): they are not interior, so count them here. */
  const holesOf = (img: Float32Array): number[] => {
    const out: number[] = [];
    const on = (i: number) => img[i * 4 + 3]! > 0.999;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (on(i)) continue;
        let n = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if ((dx || dy) && on(i + dy * W + dx)) n++;
        if (n >= 6) out.push(i);
      }
    }
    return out;
  };
  const markHits = (img: Float32Array) => {
    const holes = new Set(holesOf(img));
    for (let i = 0; i < W * H; i++) if (!(img[i * 4 + 3]! > 0.999) && !holes.has(i)) hit[i] = 0;
  };
  // Supersampled references per normal (no AA, no footprint), box-averaged.
  const refs = new Map<number, Float32Array>();
  const refOf = async (normalStep: number): Promise<Float32Array> => {
    let ref = refs.get(normalStep);
    if (ref) return ref;
    // The reference traces with 8192 samples: no ray runs out (a run-out ray misses and shows the background).
    const big = await render(sceneOf({ aa: false, normalStep, maxSamples: 8192 }), factor);
    ref = new Float32Array(W * H * 4);
    const bw = W * factor;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        for (let sy = 0; sy < factor; sy++) {
          for (let sx = 0; sx < factor; sx++) {
            const j = (y * factor + sy) * bw + x * factor + sx;
            if (!(big[j * 4 + 3]! > 0.999)) hit[i] = 0;
            for (let c = 0; c < 3; c++) ref[i * 4 + c]! += big[j * 4 + c]! / (factor * factor);
          }
        }
        ref[i * 4 + 3] = 1;
      }
    }
    refs.set(normalStep, ref);
    return ref;
  };
  /** A k×k render box-averaged to W×H (alpha: 1 only where every subsample hit). */
  const boxDown = (big: Float32Array, k: number): Float32Array => {
    if (k === 1) return big;
    const out = new Float32Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let alpha = 1;
        for (let sy = 0; sy < k; sy++) {
          for (let sx = 0; sx < k; sx++) {
            const j = (y * k + sy) * W * k + x * k + sx;
            if (!(big[j * 4 + 3]! > 0.999)) alpha = 0;
            for (let c = 0; c < 3; c++) out[i * 4 + c]! += big[j * 4 + c]! / (k * k);
          }
        }
        out[i * 4 + 3] = alpha;
      }
    }
    return out;
  };
  /**
   * G13c-a1: one arm's frame at a sub-pixel offset: `x<k>` box-averages a k×k render; `j<n>` runs demo 13's
   * `JitterAccumulator` (the plain frame, then n jittered samples) with the offset as its fixed shift; `t<n>` renders n
   * frames through a `RenderPipeline` with three's TRAA (its own Halton jitter, plus the offset), linear output.
   */
  const renderArm = async (scene: THREE.Scene, spec: SparkleArmSpec, ox = 0, oy = 0): Promise<Float32Array> => {
    if (spec.accumulate === 0 && spec.traa === 0 && spec.upscale === 0) return boxDown(await render(scene, spec.scale, ox, oy), spec.scale);
    const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false, samples: 0 });
    renderer.setClearColor(0x000000, 0);
    camera.clearViewOffset();
    // G13c-a1a `m<c>`: frame f of n sits (n - 1 - f) steps of azimuth before the still pose (an orbit about the lid).
    const stillPosition = camera.position.clone();
    const pose = (f: number, n: number): void => {
      if (spec.motion === 0) return;
      const angle = THREE.MathUtils.degToRad(spec.motion * (n - 1 - f));
      camera.position.copy(stillPosition).sub(lid).applyAxisAngle(new THREE.Vector3(0, 1, 0), -angle).add(lid);
      camera.lookAt(lid);
      camera.updateMatrixWorld(true);
    };
    const nodeFrameOf = () => (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;
    if (spec.upscale > 0) {
      const up = new HitVelocityUpscaler(renderer, { sharpness: spec.sharpness, velocity: spec.proxyVelocity || MUTATE === "velocity-proxy" ? "proxy" : "hit" });
      await up.configure(W, H);
      if (ox !== 0 || oy !== 0) camera.setViewOffset(W, H, ox, oy, W, H);
      for (let f = 0; f < spec.upscale; f++) {
        pose(f, spec.upscale);
        nodeFrameOf().update();
        if (!up.render(scene, camera, rt)) throw new Error("upscaler arm: not ready");
      }
      camera.clearViewOffset();
      // Let the queue drain before the upscaler's textures go (three destroys at once).
      await (renderer.backend as unknown as { device: GPUDevice }).device.queue.onSubmittedWorkDone();
      const out = await readHalf(renderer, rt);
      up.dispose();
      rt.dispose();
      return out;
    }
    if (spec.accumulate > 0) {
      const acc = new JitterAccumulator(renderer, { samples: spec.accumulate, offset: [ox, oy] });
      // Fail-before mutations of the G13c-a1 gate: the pattern off the supersampled frame's sub-pixel centres by a quarter
      // pixel (`jitter-shift`), or every sample at the pixel centre (`jitter-off`: the plain frame).
      for (const o of acc.pattern) {
        if (MUTATE === "jitter-shift") o.splice(0, 2, o[0] + 0.25, o[1] + 0.25);
        if (MUTATE === "jitter-off") o.splice(0, 2, 0, 0);
      }
      for (let f = 0; f <= spec.accumulate; f++) acc.render(scene, camera, rt);
      if (!acc.converged) throw new Error(`jitter accumulation: ${acc.count} of ${spec.accumulate} samples`);
      acc.dispose();
    } else {
      const { pass, mrt, output, velocity } = TSL as unknown as Record<string, VDBTslNode>;
      const scenePass = pass(scene, camera, { samples: 0 });
      // `v` (G13c-a1b): the hit's velocity. TRAA hands its unjittered projection to three's `velocity`; the node reads it.
      scenePass.setMRT(mrt({ output, velocity: spec.hitVelocity && MUTATE !== "velocity-proxy" ? new VDBLevelSetVelocityNode() : velocity }));
      const node = traa(scenePass.getTextureNode("output"), scenePass.getTextureNode("depth"), scenePass.getTextureNode("velocity"), camera) as unknown as {
        setViewOffset(w: number, h: number): void;
        dispose(): void;
      };
      // The arm's fixed offset on top of TRAA's own jitter.
      const setViewOffset = node.setViewOffset.bind(node);
      node.setViewOffset = (w, h) => {
        setViewOffset(w, h);
        const v = camera.view!;
        camera.setViewOffset(v.fullWidth, v.fullHeight, v.offsetX + ox, v.offsetY + oy, v.width, v.height);
      };
      const pipeline = new RenderPipeline(renderer, node as never);
      pipeline.outputColorTransform = false;
      const nodeFrame = nodeFrameOf();
      for (let f = 0; f < spec.traa; f++) {
        pose(f, spec.traa);
        // three advances its node frame once per animation frame; these renders run back to back, so advance it here
        // (TRAA's resolve is a once-per-frame update).
        nodeFrame.update();
        renderer.setRenderTarget(rt);
        pipeline.render();
        renderer.setRenderTarget(null);
      }
      pipeline.dispose();
      node.dispose();
      (scenePass as unknown as { dispose(): void }).dispose();
    }
    const out = await readHalf(renderer, rt);
    rt.dispose();
    return out;
  };
  interface ArmData {
    spec: SparkleArmSpec;
    still: Float32Array;
    reinhardStd: Float32Array;
    acesStd: Float32Array;
    linearStd: Float32Array;
    holesFlicker: number;
  }
  const data: ArmData[] = [];
  for (const spec of specs) {
    const scene = sceneOf(spec);
    const n = OFFSETS.length;
    const sums = [new Float64Array(W * H), new Float64Array(W * H), new Float64Array(W * H), new Float64Array(W * H), new Float64Array(W * H), new Float64Array(W * H)];
    let holesFlicker = 0;
    for (const [ox, oy] of OFFSETS) {
      const img = await renderArm(scene, spec, ox, oy);
      markHits(img);
      holesFlicker += holesOf(img).length;
      const shown = acesDisplay(img);
      for (let i = 0; i < W * H; i++) {
        const values = [reinhardLum(img, i), lum(shown, i), lum(img, i)];
        for (let k = 0; k < 3; k++) {
          sums[2 * k]![i]! += values[k]!;
          sums[2 * k + 1]![i]! += values[k]! * values[k]!;
        }
      }
    }
    const std = (k: number) => {
      const out = new Float32Array(W * H);
      for (let i = 0; i < W * H; i++) out[i] = Math.sqrt(Math.max(0, sums[2 * k + 1]![i]! / n - (sums[2 * k]![i]! / n) ** 2));
      return out;
    };
    const still = await renderArm(scene, spec);
    markHits(still);
    data.push({ spec, still, reinhardStd: std(0), acesStd: std(1), linearStd: std(2), holesFlicker });
  }
  const base = await refOf(1);
  for (const spec of specs) if (spec.normalStep !== 1) await refOf(spec.normalStep);
  const inside = erode(erode(hit));
  let pixels = 0;
  for (let i = 0; i < W * H; i++) pixels += inside[i]!;
  const p = Math.max(pixels, 1);
  const dots = (display: (i: number) => number, sign = 1): number => {
    let count = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!inside[i]) continue;
        const nb: number[] = [];
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (dx || dy) nb.push(display(i + dy * W + dx));
        nb.sort((a, b) => a - b);
        if (sign * (display(i) - (nb[3]! + nb[4]!) / 2) > 0.15) count++;
      }
    }
    return count;
  };
  const dotsOf = (img: Float32Array) => {
    const shown = acesDisplay(img);
    return { dotsReinhard: dots((i) => reinhardLum(img, i)), dotsAces: dots((i) => lum(shown, i)), darkDotsAces: dots((i) => lum(shown, i), -1) };
  };
  const meanLum = (img: Float32Array) => {
    let s = 0;
    for (let i = 0; i < W * H; i++) if (inside[i]) s += lum(img, i);
    return s / p;
  };
  const compare = (img: Float32Array, ref: Float32Array) => {
    const a = acesDisplay(img);
    const b = acesDisplay(ref);
    let sl = 0;
    let sa = 0;
    for (let i = 0; i < W * H; i++) {
      if (!inside[i]) continue;
      for (let c = 0; c < 3; c++) {
        sl += (img[i * 4 + c]! - ref[i * 4 + c]!) ** 2;
        sa += (a[i * 4 + c]! - b[i * 4 + c]!) ** 2;
      }
    }
    return { rmsLinear: Math.sqrt(sl / (3 * p)), rmsAces: Math.sqrt(sa / (3 * p)), energy: meanLum(img) / meanLum(ref) };
  };
  const arms: SparkleArmStats[] = data.map(({ spec, still, reinhardStd, acesStd, linearStd, holesFlicker }) => {
    let flickerReinhard = 0;
    let flickerAces = 0;
    let fireflyReinhard = 0;
    let fireflyAces = 0;
    let maxFlickerLinear = 0;
    for (let i = 0; i < W * H; i++) {
      if (!inside[i]) continue;
      flickerReinhard += reinhardStd[i]!;
      flickerAces += acesStd[i]!;
      if (reinhardStd[i]! > 0.1) fireflyReinhard++;
      if (acesStd[i]! > 0.1) fireflyAces++;
      maxFlickerLinear = Math.max(maxFlickerLinear, linearStd[i]!);
    }
    const stats: SparkleArmStats = {
      name: spec.name,
      flickerReinhard: flickerReinhard / p,
      flickerAces: flickerAces / p,
      fireflyReinhard,
      fireflyAces,
      maxFlickerLinear,
      ...compare(still, base),
      ...dotsOf(still),
      holes: holesOf(still).length,
      holesFlicker,
    };
    if (spec.normalStep !== 1) {
      const own = refs.get(spec.normalStep)!;
      stats.own = { ...compare(still, own), ...dotsOf(own) };
    }
    return stats;
  });
  // `&sparkleDiag=1`: the first arm's dark and bright dots (ACES display off the neighbours' median by 0.15) against the
  // CPU twin's trace and the brute-force reference march (`levelSetHitReference`, 0.05-voxel steps) of the same pixel ray.
  let diag: unknown;
  if (params.get("sparkleDiag") === "1") {
    const still = data[0]!.still;
    const shown = acesDisplay(still);
    const rows: unknown[] = [];
    let wrongHits = 0;
    let checked = 0;
    const dIndexLen = (d: V3) => Math.hypot(...affine(worldToIndex, d, 0));
    // World units per unit t across one pixel at the frame centre (perspective).
    const pixelAngle = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / H;
    const probe = (x: number, y: number, kind: string) => {
      const { o, d } = pixelRay(camera, x, y);
      const oi = affine(worldToIndex, o, 1);
      const di = affine(worldToIndex, d, 0);
      const twin = levelSetHit(image, oi, di, [0, 1e30], { sdfToIndex, maxSamples: 512 });
      const ref = levelSetHitReference(image, oi, di, [0, 1e30], { step: 0.05 });
      const len = dIndexLen(d);
      const n = twin.hit ? levelSetNormal(image, affine(worldToIndex, [o[0] + d[0] * twin.t, o[1] + d[1] * twin.t, o[2] + d[2] * twin.t], 1), worldToIndex, 1) : [0, 0, 0];
      const nRef = ref.hit ? levelSetNormal(image, affine(worldToIndex, [o[0] + d[0] * ref.t, o[1] + d[1] * ref.t, o[2] + d[2] * ref.t], 1), worldToIndex, 1) : [0, 0, 0];
      const facing = -(n[0]! * d[0] + n[1]! * d[1] + n[2]! * d[2]);
      const dtVoxels = twin.hit && ref.hit ? (twin.t - ref.t) * len : NaN;
      const footprintVoxels = twin.hit ? twin.t * len * pixelAngle : NaN;
      return { kind, x, y, footprintVoxels, lum: lum(shown, y * W + x), twinHit: twin.hit, refHit: ref.hit, dtVoxels, samples: twin.samples, facing, nTwin: n, nRef, angleDeg: angleDeg(n, nRef) };
    };
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (!inside[i]) continue;
        const nb: number[] = [];
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (dx || dy) nb.push(lum(shown, i + dy * W + dx));
        nb.sort((a, b) => a - b);
        const m = (nb[3]! + nb[4]!) / 2;
        const v = lum(shown, i);
        if (v - m > 0.15 || m - v > 0.15) rows.push(probe(x, y, v > m ? "bright" : "dark"));
      }
    }
    // A sample of interior pixels: how often does the twin's first crossing differ from the reference's?
    for (let i = 0; i < W * H; i += 37) {
      if (!inside[i]) continue;
      checked++;
      const r = probe(i % W, Math.floor(i / W), "sample");
      if (!(Math.abs(r.dtVoxels) < 0.25)) wrongHits++;
    }
    diag = { dots: rows, sampled: checked, sampledWrongHits: wrongHits };
  }
  const show = params.get("sparkleShow") ?? specs[0]!.name;
  const shownImage = show === "ref" ? base : data.find((d) => d.spec.name === show)?.still ?? data[0]!.still;
  const toBytes = (img: Float32Array) => {
    const shown = acesDisplay(img);
    const out = new Uint8Array(W * H * 4);
    for (let i = 0; i < W * H * 4; i++) out[i] = (i & 3) === 3 ? 255 : Math.round(shown[i]! * 255);
    return out;
  };
  let images: Record<string, string> | undefined;
  if (params.get("sparkleImages") === "1") {
    images = { ref: toBase64(toBytes(base)) };
    for (const d of data) images[d.spec.name] = toBase64(toBytes(d.still));
    for (const [h, ref] of refs) if (h !== 1) images[`ref_h${h}`] = toBase64(toBytes(ref));
  }
  return { stats: { factor, pixels, ref: dotsOf(base), arms, ...(diag ? { diag } : {}) }, picture: toBytes(shownImage), ...(images ? { images } : {}) };
}

/**
 * K3.7b: a directional light (orthographic shadow camera, basic shadow map) casts the level set's shadow on a lit
 * ground plane below it. Oracle per pixel: the view ray's plane point P is shadowed when the CPU twin's trace from P
 * toward the light hits the level set. Pixels where the view ray meets the surface first (dilated by a pixel) are
 * skipped. `?mutate=wgsl-three-ortho` makes the shadow pass trace perspective rays.
 */
async function shadowCheck(
  renderer: WebGPURenderer,
  grids: VDBGridNode,
  id: number,
  geometry: THREE.BufferGeometry,
  camera: THREE.Camera,
  image: Uint32Array,
  info: { worldToIndex: Float64Array; worldBBox: { min: readonly number[]; max: readonly number[] } },
  glass = false,
): Promise<{ stats: NonNullable<Result["shadow"]>; picture: Uint8Array; tint?: NonNullable<Result["shadowTint"]> }> {
  const lo = new THREE.Vector3(...(info.worldBBox.min as V3));
  const hi = new THREE.Vector3(...(info.worldBBox.max as V3));
  const centre = lo.clone().add(hi).multiplyScalar(0.5);
  const radius = hi.clone().sub(lo).length() / 2;
  const planeY = lo.y - 0.2 * (hi.y - lo.y);
  const toLight = new THREE.Vector3(0.45, 1, 0.3).normalize();
  const scene = new THREE.Scene();
  // G13c `&glass=1`: a tinted glass caster; its shadow carries vdbLevelSetShadowTint when the map is transmitted.
  const glassParams = { color: new THREE.Color(1, 0.7, 0.45), transmission: 1, roughness: 0.1, ior: 1.5, thickness: 0.5 * radius, attenuationColor: new THREE.Color(0.6, 1, 0.9), attenuationDistance: radius };
  const casterMaterial = glass ? new VDBLevelSetPhysicalMaterial(renderer, grids, id, glassParams) : new VDBLevelSetMaterial(renderer, grids, id, { color: 0xffffff, roughness: 1 });
  if (glass && MUTATE === "shadow-tint-raw") casterMaterial.castShadowNode = TSL.vec4(TSL.materialColor, 1.0) as never;
  const caster = new Mesh(geometry, casterMaterial);
  caster.castShadow = true;
  scene.add(caster);
  // A subdivided receiver (SwiftShader varyings over a large triangle are ~1e-4 off).
  const plane = new Mesh(new THREE.PlaneGeometry(radius * 12, radius * 12, 64, 64), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, metalness: 0 }));
  plane.rotation.x = -Math.PI / 2;
  plane.position.set(centre.x, planeY, centre.z);
  plane.receiveShadow = true;
  scene.add(plane);
  const sun = new THREE.DirectionalLight(0xffffff, Math.PI);
  sun.position.copy(centre).addScaledVector(toLight, radius * 6);
  sun.target.position.copy(centre);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0;
  Object.assign(sun.shadow.camera, { left: -radius * 2.5, right: radius * 2.5, top: radius * 2.5, bottom: -radius * 2.5, near: radius, far: radius * 14 });
  sun.shadow.camera.updateProjectionMatrix();
  scene.add(sun, sun.target);
  // A view from above and in front, looking down at the plane under the object.
  const view = new THREE.PerspectiveCamera(50, W / H, radius * 0.05, radius * 40);
  view.position.copy(centre).add(new THREE.Vector3(-0.4, 1.6, 2.6).multiplyScalar(radius));
  view.lookAt(centre.x + toLight.x * -radius, planeY, centre.z + toLight.z * -radius);
  view.updateMatrixWorld(true);
  void camera;
  const shadowMap = renderer.shadowMap as unknown as { enabled: boolean; type: THREE.ShadowMapType; transmitted: boolean };
  shadowMap.enabled = true;
  shadowMap.type = THREE.BasicShadowMap;
  // `?mutate=shadow-opaque`: the map carries no colour, so the glass casts three's opaque shadow.
  shadowMap.transmitted = glass && MUTATE !== "shadow-opaque";
  const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  renderer.setClearColor(0x000000, 1);
  await renderTo(renderer, scene, view, half);
  await renderTo(renderer, scene, view, half);
  const rgba = await readHalf(renderer, half);
  // G13c: the same view without the caster (its shadow and itself): each pixel's unshadowed plane colour.
  let bare: Float32Array | null = null;
  if (glass) {
    caster.visible = false;
    await renderTo(renderer, scene, view, half);
    bare = await readHalf(renderer, half);
    caster.visible = true;
  }
  shadowMap.enabled = false;
  shadowMap.transmitted = false;

  // CPU: the plane point of each pixel's ray, unless the surface is in front; shadowed if the twin trace toward the light hits.
  const lit = toLight.y; // Lambert: π · (1/π) · cos
  const w2i = info.worldToIndex;
  const toIndexScale = caster.material.sdfToIndex.value;
  const surfaceFront = new Uint8Array(W * H);
  const planeMask = new Uint8Array(W * H);
  const cpu = new Uint8Array(W * H);
  const di = affine(w2i, [toLight.x, toLight.y, toLight.z], 0);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const { o, d } = pixelRay(view, x, y);
      if (!(d[1] < 0)) continue;
      const tp = (planeY - o[1]) / d[1];
      // The plane is finite (12 radii a side): beyond it the view shows the clear colour.
      const px = o[0] + d[0] * tp - centre.x;
      const pz = o[2] + d[2] * tp - centre.z;
      if (Math.abs(px) > radius * 5.9 || Math.abs(pz) > radius * 5.9) continue;
      const front = levelSetHit(image, affine(w2i, o, 1), affine(w2i, d, 0), [0, 1e30], { sdfToIndex: toIndexScale, maxSamples: 4096 });
      if (front.hit && front.t < tp) {
        surfaceFront[i] = 1;
        continue;
      }
      planeMask[i] = 1;
      const p = [o[0] + d[0] * tp, o[1] + d[1] * tp, o[2] + d[2] * tp];
      const s = levelSetHit(image, affine(w2i, p, 1), di, [0, 1e30], { sdfToIndex: toIndexScale, maxSamples: 4096 });
      cpu[i] = s.hit ? 1 : 0;
    }
  }
  // Skip a pixel around the surface's silhouette; judge the shadow where the plane shows.
  const skip = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let any = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < W && yy < H) any |= surfaceFront[yy * W + xx]!;
      }
      skip[y * W + x] = any;
    }
  }
  let planePixels = 0;
  let gpuShadow = 0;
  let cpuShadow = 0;
  let both = 0;
  let union = 0;
  let mismatched = 0;
  let offEdge = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!planeMask[i] || skip[i]) continue;
      planePixels++;
      // A glass shadow is judged on the blue channel (the darkest of the tint; still < half lit).
      const g = rgba[i * 4 + (glass ? 2 : 0)]! < 0.5 * lit ? 1 : 0;
      const c = cpu[i]!;
      gpuShadow += g;
      cpuShadow += c;
      if (g || c) union++;
      if (g && c) both++;
      if (g === c) continue;
      mismatched++;
      // A mismatch must sit on the CPU shadow's edge: a 4-neighbour of the other state.
      let edge = false;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < W && yy < H && planeMask[yy * W + xx] && cpu[yy * W + xx] !== c) edge = true;
      }
      if (!edge) offEdge++;
    }
  }
  // The picture: red = GPU shadow, green = CPU shadow (yellow where both agree), blue = the plane's light, white = surface.
  const picture = new Uint8Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    const g = planeMask[i] && rgba[i * 4]! < 0.5 * lit ? 255 : 0;
    picture.set([g, cpu[i] ? 255 : 0, planeMask[i] ? toByte(rgba[i * 4]!) : surfaceFront[i] ? 255 : 0, 255], i * 4);
    if (surfaceFront[i]) picture.set([255, 255, 255, 255], i * 4);
  }
  const stats = { planePixels, gpuShadow, cpuShadow, iou: union ? both / union : 1, mismatched, offEdge };
  if (!glass) return { stats, picture };
  // G13c: the tint. Pixels 2 px inside the twin's shadow (and 2 px outside it, for the lit check): the plane's colour
  // over the same pixel without the caster.
  const expected = vdbLevelSetShadowTint(casterMaterial as unknown as VDBLevelSetShadowTintInputs);
  const away = (i: number, state: number) => {
    const x = i % W;
    const y = Math.floor(i / W);
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const j = (y + dy) * W + (x + dx);
      if (x + dx < 0 || y + dy < 0 || x + dx >= W || y + dy >= H || !planeMask[j] || skip[j] || cpu[j] !== state) return false;
    }
    return true;
  };
  const shadowed: number[] = [];
  let litPixels = 0;
  let litMaxAbsError = 0;
  for (let i = 0; i < W * H; i++) {
    if (!planeMask[i] || skip[i]) continue;
    if (cpu[i] && away(i, 1)) shadowed.push(i);
    else if (!cpu[i] && away(i, 0)) {
      litPixels++;
      for (let c = 0; c < 3; c++) litMaxAbsError = Math.max(litMaxAbsError, Math.abs(rgba[i * 4 + c]! / bare![i * 4 + c]! - 1));
    }
  }
  const sum = [0, 0, 0];
  let maxAbsError = 0;
  for (const i of shadowed) {
    for (let c = 0; c < 3; c++) {
      const ratio = rgba[i * 4 + c]! / bare![i * 4 + c]!;
      sum[c]! += ratio;
      maxAbsError = Math.max(maxAbsError, Math.abs(ratio - expected[c]!));
    }
  }
  const tint = {
    expected,
    pixels: shadowed.length,
    meanRatio: sum.map((v) => (shadowed.length ? v / shadowed.length : 0)),
    maxAbsError,
    litPixels,
    litMaxAbsError,
  };
  return { stats, picture, tint };
}

/**
 * K3.7b: `sphere_points.vdb` written as a 3-LOD `.wvdb` in the page, streamed in 4 KiB pushes through
 * `WvdbStreamReader` into `VDBPoints.fromWvdbGrid` / `addWvdbLevel`, rendered after every event (so each event's
 * range is uploaded on its own). Each frame must equal a `VDBPoints` built at once from the whole coarse-first list,
 * drawing the same count at the same spacing. `?mutate=wvdb-range-0` uploads each write's range at offset 0 (a wrong
 * partial upload).
 */
async function pointsWvdbScene(renderer: WebGPURenderer): Promise<Uint8Array> {
  const file = await fetchVdb(params.get("file") ?? def!.file);
  const grid = file.grids.find((g: VdbGrid) => g.valueType === "ptdataidx32") as VdbPointDataGrid | undefined;
  if (!grid) throw new Error(`${def!.file} has no point data grid`);
  const data = vdbPointRenderData(grid);
  const { bytes } = writeWvdb([{ type: "points", name: "points", positions: data.positions, colors: data.colors, spacing: data.spacing }], { lods: 3 });
  const full = readWvdb(bytes).grids[0] as WvdbPointsGrid;
  const all = { positions: new Float32Array(full.count * 3), colors: full.colors ? new Float32Array(full.count * 3) : null };
  for (const l of full.levels) {
    all.positions.set(l.positions, l.firstPoint * 3);
    if (l.colors) all.colors!.set(l.colors, l.firstPoint * 3);
  }
  const box = worldBox(grid.indexBBox!.min, grid.indexBBox!.max, grid.transform.matrix);
  const placement = hisPlacement(box.min, box.max);
  const camera = hisCamera(null);
  const place = (p: VDBPoints): VDBPoints => {
    p.matrixAutoUpdate = false;
    p.matrix.copy(placement);
    (p.material as unknown as { toneMapped: boolean }).toneMapped = false;
    return p;
  };
  const reference = place(new VDBPoints({ positions: all.positions, colors: all.colors, spacing: full.spacing ?? 1 }));
  const refScene = new THREE.Scene();
  refScene.add(reference);
  const streamScene = new THREE.Scene();
  const half = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
  renderer.setClearColor(0x000000, 1);
  const frame = async (scene: THREE.Scene): Promise<Uint8Array> => {
    scene.updateMatrixWorld(true);
    await renderTo(renderer, scene, camera, half);
    return toDisplay(await readHalf(renderer, half));
  };
  const reader = new WvdbStreamReader({ partialLods: true });
  let points: VDBPoints | null = null;
  const stats = { points: full.count, lods: full.levels.length, events: 0, drawn: [] as number[], identical: 0, differing: [] as number[] };
  let last: Uint8Array = new Uint8Array(0);
  for (let at = 0; at < bytes.length; at += 4096) {
    for (const e of reader.push(bytes.subarray(at, Math.min(bytes.length, at + 4096)))) {
      if (!points) {
        points = place(VDBPoints.fromWvdbGrid(reader.header!.grids[0] as never));
        if (MUTATE === "wvdb-range-0") {
          for (const attr of [points.positionAttribute, points.colorAttribute]) {
            if (!attr) continue;
            const add = attr.addUpdateRange.bind(attr);
            attr.addUpdateRange = (_start: number, count: number) => add(0, count);
          }
        }
        streamScene.add(points);
      }
      points.addWvdbLevel(e.levels[0] as WvdbPointsLevel);
      stats.events++;
      stats.drawn.push(points.pointCount);
      const streamed = await frame(streamScene);
      reference.pointCount = points.pointCount;
      reference.spacing = points.spacing;
      const expected = await frame(refScene);
      let differ = 0;
      for (let i = 0; i < streamed.length; i += 4) if (streamed[i] !== expected[i] || streamed[i + 1] !== expected[i + 1] || streamed[i + 2] !== expected[i + 2]) differ++;
      if (differ === 0) stats.identical++;
      stats.differing.push(differ);
      last = streamed;
    }
  }
  reader.end();
  result.wvdb = stats;
  return last;
}

/** Projects a world point to (x, y) pixel coordinates (top row 0) and view depth. */
function project(camera: THREE.Camera, p: THREE.Vector3): { x: number; y: number; depth: number } {
  const view = p.clone().applyMatrix4(camera.matrixWorldInverse);
  const ndc = p.clone().project(camera);
  return { x: ((ndc.x + 1) / 2) * W, y: ((1 - ndc.y) / 2) * H, depth: -view.z };
}

async function pointsScene(renderer: WebGPURenderer, device: GPUDevice): Promise<Uint8Array> {
  const manifest = def!.kind === "points" && def!.output !== "points" ? await loadManifest(def!.name) : def!.parityExpected ? await loadManifest(def!.name) : null;
  let points: VDBPoints;
  let camera: THREE.PerspectiveCamera;
  if (def!.kind === "points-color") {
    // 8x8 points on a plane, 1 unit apart, distinct colours; a camera 12 units in front.
    const n = 8;
    const positions = new Float32Array(n * n * 3);
    const colors = new Float32Array(n * n * 3);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const k = j * n + i;
        positions.set([i - (n - 1) / 2, j - (n - 1) / 2, 0], k * 3);
        colors.set([(i + 1) / n, (j + 1) / n, ((i + j) % 3) / 2], k * 3);
      }
    }
    points = new VDBPoints({ positions, colors, spacing: 1 }, { size: 0.5 });
    camera = new THREE.PerspectiveCamera(60, W / H, 0.1, 100);
    camera.position.set(0, 0, 12);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);
    result.source = "levelset.js";
  } else {
    const file = await fetchVdb(params.get("file") ?? def!.file);
    const grid = file.grids.find((g: VdbGrid) => g.valueType === "ptdataidx32") as VdbPointDataGrid | undefined;
    if (!grid) throw new Error(`${def!.file} has no point data grid`);
    const data = vdbPointRenderData(grid);
    points = new VDBPoints(data);
    const placed = manifest?.metadata?.points?.[0]?.matrixWorld;
    const box = worldBox(grid.indexBBox!.min, grid.indexBBox!.max, grid.transform.matrix);
    const m = placed ? new THREE.Matrix4().fromArray(placed) : hisPlacement(box.min, box.max);
    points.matrixAutoUpdate = false;
    points.matrix.copy(m);
    camera = hisCamera(manifest);
    result.points = { count: data.count, totalCount: data.totalCount, spacing: data.spacing, covered: 0, centresCovered: 0, centresTotal: 0, stray: 0 };
  }
  const scene = new THREE.Scene();
  const asis = def!.output === "shaded";
  if (asis) scene.background = HIS_BACKGROUND.clone();
  scene.add(points);
  scene.updateMatrixWorld(true);
  (points.material as unknown as { toneMapped: boolean }).toneMapped = false;
  renderer.setClearColor(0x000000, 1);
  let linear: Float32Array;
  let drawn = (points as unknown as { count: number }).count;
  if (BACKEND === "core") {
    // K6.6: the raw sprite pass (core WGSL), the same points, camera and placement; the pixel scale from the
    // projection (vdbPointPixelScale), checked against VDBPoints' own.
    if (camera.coordinateSystem !== THREE.WebGPUCoordinateSystem) {
      camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
      camera.updateProjectionMatrix();
    }
    const pixelScale = vdbPointPixelScale(points.diameter, camera.projectionMatrix.elements, H, points.matrixWorld.elements);
    points.updatePixelScale(renderer as never, camera);
    result.pixelScale = { core: pixelScale, three: points.pixelScale.value };
    points.pixelScale.value = pixelScale;
    const data = { positions: points.positionAttribute.array as Float32Array, colors: (points.colorAttribute?.array as Float32Array | undefined) ?? null, count: points.pointCount };
    const frame = { view: camera.matrixWorldInverse.elements, projection: camera.projectionMatrix.elements, model: points.matrixWorld.elements, viewport: [0, 0, W, H] as const, pixelScale };
    const first = await renderPointsCore(device, data, frame, W, H);
    const second = await renderPointsCore(device, data, frame, W, H);
    linear = first.rgba;
    drawn = first.count;
    result.inPageIdentical = linear.every((v, i) => Object.is(v, second.rgba[i]));
    if (asis) {
      for (let i = 0; i < W * H; i++) if (!(linear[i * 4]! + linear[i * 4 + 1]! + linear[i * 4 + 2]! > 0)) linear.set([HIS_BACKGROUND.r, HIS_BACKGROUND.g, HIS_BACKGROUND.b, 1], i * 4);
    }
  } else {
    const rt = new THREE.RenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: true, samples: 0 });
    await renderTo(renderer, scene, camera, rt);
    linear = await readHalf(renderer, rt);
    await renderTo(renderer, scene, camera, rt);
    const again = await readHalf(renderer, rt);
    result.inPageIdentical = linear.every((v, i) => v === again[i]);
  }
  if (asis) return toDisplay(linear);

  const covered = (x: number, y: number) => {
    const i = (y * W + x) * 4;
    return linear[i]! + linear[i + 1]! + linear[i + 2]! > 0.05;
  };
  const pos = points.positionAttribute.array as Float32Array;
  const p = new THREE.Vector3();
  if (def!.kind === "points-color") {
    const colors = points.colorAttribute!.array as Float32Array;
    const out = { checked: 0, bad: 0 } as NonNullable<Result["colors"]>;
    for (let k = 0; k < points.pointCount; k++) {
      p.fromArray(pos, k * 3).applyMatrix4(points.matrixWorld);
      const q = project(camera, p);
      const x = Math.floor(q.x);
      const y = Math.floor(q.y);
      const i = (y * W + x) * 4;
      out.checked++;
      const err = Math.max(...[0, 1, 2].map((c) => Math.abs(linear[i + c]! - colors[k * 3 + c]!)));
      if (err > 2e-3) {
        out.bad++;
        out.firstBad ??= { k, x, y, gpu: [linear[i], linear[i + 1], linear[i + 2]], expected: [...colors.subarray(k * 3, k * 3 + 3)] };
      }
    }
    result.colors = out;
  } else {
    // Each sprite is a quad of max(pixelScale / depth, 1) px around its projected centre with the alpha-tested disc
    // map: every pixel whose centre lies inside the disc (shrunk by a margin) must be covered, and every covered
    // pixel's centre must lie inside some sprite's quad (grown by the margin): no strays.
    const near = new Uint8Array(W * H);
    let centresCovered = 0;
    let centresTotal = 0;
    for (let k = 0; k < points.pointCount; k++) {
      p.fromArray(pos, k * 3).applyMatrix4(points.matrixWorld);
      const q = project(camera, p);
      if (q.depth <= 0 || q.x < -8 || q.y < -8 || q.x >= W + 8 || q.y >= H + 8) continue;
      const r = Math.max(points.pixelScale.value / q.depth, 1) / 2;
      for (let y = Math.max(0, Math.floor(q.y - r - 1)); y <= Math.min(H - 1, Math.ceil(q.y + r + 1)); y++) {
        for (let x = Math.max(0, Math.floor(q.x - r - 1)); x <= Math.min(W - 1, Math.ceil(q.x + r + 1)); x++) {
          const dist = Math.hypot(x + 0.5 - q.x, y + 0.5 - q.y);
          // The disc map is mipmapped (his texture defaults), so a sprite of a few pixels reads a blurred disc
          // whose alpha-0.5 edge moves toward the quad: strays are judged against the sprite's square quad.
          // K6.6 core: the raw pass cuts an analytic disc, so strays are judged against the disc itself; the margin
          // covers the rasterizer's vertex snapping (SwiftShader: measured edges up to ~0.03 px off the f64 disc).
          const margin = BACKEND === "core" ? 0.05 : Math.max(0.05, (2 * r) / 64);
          const inside = BACKEND === "core" ? dist <= r + margin : Math.max(Math.abs(x + 0.5 - q.x), Math.abs(y + 0.5 - q.y)) <= r + margin;
          if (inside) near[y * W + x] = 1;
          if (dist <= r - margin) {
            centresTotal++;
            if (covered(x, y)) centresCovered++;
          }
        }
      }
    }
    let coveredCount = 0;
    let stray = 0;
    let firstStray: { x: number; y: number; nearest: number; r: number } | undefined;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (!covered(x, y)) continue;
        coveredCount++;
        if (near[y * W + x]) continue;
        stray++;
        if (!firstStray) {
          let best = { nearest: Infinity, r: 0 };
          for (let k = 0; k < points.pointCount; k++) {
            const q = project(camera, p.fromArray(pos, k * 3).applyMatrix4(points.matrixWorld));
            const dist = Math.hypot(x + 0.5 - q.x, y + 0.5 - q.y);
            if (dist < best.nearest) best = { nearest: dist, r: Math.max(points.pixelScale.value / q.depth, 1) / 2 };
          }
          firstStray = { x, y, ...best };
        }
      }
    }
    Object.assign(result.points!, { covered: coveredCount, centresCovered, centresTotal, stray, firstStray, drawn });
  }
  return toDisplay(linear);
}

async function main(): Promise<void> {
  root.textContent = "";
  if (!def) throw new Error(`unknown ?scene=${SCENE}; known: ${[...Object.keys(E2E), ...Object.keys(PARITY)].join(", ")}`);
  result.scene = def.name;
  result.kind = def.kind === "levelset" ? "levelset" : "points";
  result.parityExpected = def.parityExpected;
  if (!navigator.gpu) throw new Error("WebGPU unavailable");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const info = adapter.info;
  result.adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const renderer = new WebGPURenderer({ device });
  await renderer.init();
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  if (def.kind === "sprite") {
    result.sprite = await spriteProbe(device, MUTATE as SpriteMutation);
    result.width = 1;
    result.height = 1;
    log(`sprite probe${MUTATE !== "none" ? ` (mutate ${MUTATE})` : ""}: ${JSON.stringify(result.sprite)}`, result.sprite.over === 0 ? "ok" : "fail");
    return;
  }
  const checkWgslPatch = installWgslPatch(device, WGSL_PATCHES, MUTATE);
  const display =
    def.kind === "levelset" ? await levelSetScene(renderer, device) : def.kind === "points-wvdb" ? await pointsWvdbScene(renderer) : await pointsScene(renderer, device);
  checkWgslPatch();
  result.width = W;
  result.height = H;
  result.rgba = toBase64(display);
  let nonBackground = 0;
  const bg = def.output === "shaded" ? [HIS_BACKGROUND.r, HIS_BACKGROUND.g, HIS_BACKGROUND.b].map((v) => toByte(vdbSrgbOetf(v))) : [0, 0, 0];
  for (let i = 0; i < display.length; i += 4) if (display[i] !== bg[0] || display[i + 1] !== bg[1] || display[i + 2] !== bg[2]) nonBackground++;
  result.nonBackground = nonBackground;

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  canvas.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(display), W, H), 0, 0);
  root.append(canvas);
  log(`${def.name}: ${nonBackground} px; ${JSON.stringify(result.twin ?? result.points ?? result.colors ?? {})}`, "ok");
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
