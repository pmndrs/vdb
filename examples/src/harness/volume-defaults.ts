/**
 * EX1a harness: what a `VDBVolumeMaterial` draws with the options the query names and nothing else. Without look
 * options the material is default-constructed (`{ jitter: false }` only), which is what e2e/volume-defaults.spec.ts
 * gates: the default look must read as a lit volume (a sun side and a shadow side), not a flat silhouette.
 *
 *   ?fixture=synthetic|sphere|wdas|smoke|embergen|cloud
 *                                               the grid. synthetic (default) is built in the page: a fog blob of
 *                                               92 x 52 x 36 active voxels with values up to 0.4. sphere is fixtures/primitives; the others
 *                                               are git-ignored
 *   ?checks=1                                   also draw the twin and value-scale frames (see `Result.checks`)
 *   ?mutate=wgsl-longest|wgsl-reference|pin     fail-before mutations for the checks
 *   ?az=&el=&dist=                              camera (radians, radians, box diagonals)
 *   ?w=&h=                                      frame size (default 640 x 480)
 *   ?sunDir=x,y,z                               direction toward the sun
 *   ?<param>=<number>                           any numeric `VDBVolumeMaterialParameters` field, passed to the constructor
 *
 * The frame is read back and drawn on a 2D canvas; `window.__VOLUME_DEFAULTS__` holds the uniform values and
 * frame statistics over the pixels the volume covers.
 *
 * `?checks=1` draws two more frames with the same material and compares them with the first:
 * - twin: `densityScale` set to `vdbVolumeMarchScales(...)`'s extinction (the CPU twin of the shader's mapping),
 *   so the explicit per-voxel path must draw what the default path drew;
 * - scale: the grid replaced in place by a copy with every value x 0.25. The default look refers to the grid's
 *   mean density (read from the pool at each render), so the frame must not change.
 */
import * as THREE from "three";
import { VDBGridPool } from "@pmndrs/vdb";
import { VDBGridNode, VDBVolumeMaterial, vdbProxyGeometry } from "@pmndrs/vdb/three";
import { NvdbFile, buildFromVdbDetailed, parseVdb, vdbBuildFromDense } from "@pmndrs/vdb/tools";
import { vdbVolumeMarchScales } from "../../../packages/vdb/src/three/internal.js";
import { createDeviceRenderer } from "../demos/device-renderer";
import { fixtureUrl } from "../demos/assets";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch";

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  fixture?: string;
  dims?: number[];
  longest?: number;
  /** The constructor options the query gave (empty: the defaults). */
  options?: Record<string, number>;
  /** The material's scalar uniforms after construction. */
  uniforms?: Record<string, number>;
  /** `pool.info(id).rootAverage`, and the material's `densityReference` after the frame. */
  rootAverage?: number;
  densityReference?: number;
  /** `?checks=1`: the twin's extinction, and the largest byte difference of each check frame from the first frame. */
  checks?: { extinction: number; twinMaxDiff: number; scaleMaxDiff: number; scaleReference: number };
  mutate?: string;
  /** Over pixels that differ from the background: count, luminance (0..1, display values) mean, 5th and 95th percentile, share at 1. */
  stats?: { covered: number; mean: number; p05: number; p95: number; clipped: number };
  uncaptured: string[];
}

declare global {
  interface Window {
    __VOLUME_DEFAULTS__?: Result;
  }
}

const FIXTURES: Record<string, string> = {
  sphere: "primitives/sphere_fog_fp8.nvdb",
  wdas: "wdas/wdas_cloud_quarter_fp8.nvdb",
  smoke: "vdb-samples/smoke.vdb",
  embergen: "embergen/Fire_01/baked-fp8/0039-embergen_fire_a_40.nvdb",
  cloud: "embergen/Clouds/cloud_01_variant_0000.vdb",
};
/** Fail-before mutations of the shader's mapping (`?mutate=`); `pin` is done in the page (no refresh of the reference). */
const WGSL_PATCHES: VDBWgslPatches = {
  "wgsl-longest": ["let longest = max(max(dims.x, max(dims.y, dims.z)), 1.0);", "let longest = max(min(dims.x, min(dims.y, dims.z)), 1.0);"],
  "wgsl-reference": ["optical_depth / (longest * max(density_reference, 1.0e-20))", "optical_depth / longest"],
};

/** A fog blob in a 96 x 56 x 40 field (92 x 52 x 36 active voxels: three unequal sides), with some structure and values up to `peak`. */
function syntheticImage(peak: number): Uint32Array {
  const dims: [number, number, number] = [96, 56, 40];
  const values = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let x = 0; x < dims[0]; x++)
    for (let y = 0; y < dims[1]; y++)
      for (let z = 0; z < dims[2]; z++) {
        const d = Math.hypot((x - 47.5) / 46, (y - 27.5) / 26, (z - 19.5) / 18);
        const bumps = 0.75 + 0.25 * Math.sin(x * 0.45) * Math.cos(y * 0.6 + z * 0.35);
        values[(x * dims[1] + y) * dims[2] + z] = d < 1 ? peak * Math.min(1, (1 - d) * 3) * bumps : 0;
      }
  return vdbBuildFromDense(values, dims, { origin: [-48, -28, -20], voxelSize: 0.02, background: 0 });
}

const NUMERIC = [
  "densityScale",
  "opticalDepth",
  "densityReference",
  "stepSize",
  "maxSteps",
  "sunIntensity",
  "anisotropy",
  "shadowSteps",
  "shadowDensity",
  "shadowReach",
  "ambient",
] as const;
const BACKGROUND = 0x223049;

const query = new URLSearchParams(location.search);
const num = (name: string, fallback: number): number => {
  const v = Number(query.get(name) ?? NaN);
  return Number.isFinite(v) ? v : fallback;
};
const result: Result = { done: false, uncaptured: [] };
const root = document.getElementById("demo-root")!;

async function loadImage(name: string): Promise<Uint32Array> {
  if (name === "synthetic") return syntheticImage(0.4);
  const path = FIXTURES[name];
  if (!path) throw new Error(`unknown ?fixture=${name} (synthetic or one of ${Object.keys(FIXTURES).join(", ")})`);
  const response = await fetch(fixtureUrl(path));
  if (!response.ok) throw new Error(`fixture missing: ${path} (${response.status})`);
  const buffer = await response.arrayBuffer();
  if (path.endsWith(".nvdb")) return NvdbFile.fromArrayBuffer(buffer).gridImage(0);
  // The first grid named "density", else the first grid.
  const names = parseVdb(buffer, { select: () => false }).descriptors.map((d) => d.name);
  const wanted = Math.max(0, names.indexOf("density"));
  let seen = 0;
  const grid = parseVdb(buffer, { select: () => seen++ === wanted }).grids[0];
  if (!grid) throw new Error(`no decodable grid in ${path}`);
  return buildFromVdbDetailed(grid).image;
}

async function run(): Promise<void> {
  const W = Math.round(num("w", 640));
  const H = Math.round(num("h", 480));
  const fixture = query.get("fixture") ?? "synthetic";
  const mutate = query.get("mutate") ?? "none";
  const { renderer, device, adapterName } = await createDeviceRenderer();
  result.adapter = adapterName;
  result.fixture = fixture;
  result.mutate = mutate;
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkPatch = installWgslPatch(device, WGSL_PATCHES, mutate);

  const pool = await VDBGridPool.create(device);
  const id = pool.add(await loadImage(fixture));
  pool.flush();
  await pool.settled();
  const grids = new VDBGridNode(renderer, pool, { helpers: ["rayClipSupport"] });
  const info = pool.info(id);
  result.rootAverage = info.rootAverage;
  result.dims = [0, 1, 2].map((a) => info.indexBBox.max[a]! - info.indexBBox.min[a]! + 1);
  result.longest = Math.max(...result.dims);

  const options: Record<string, number> = {};
  for (const name of NUMERIC) if (query.has(name)) options[name] = Number(query.get(name));
  result.options = options;
  const sunDir = query.get("sunDir")?.split(",").map(Number);
  const material = new VDBVolumeMaterial(renderer, grids, id, {
    jitter: false,
    ...options,
    ...(sunDir?.length === 3 ? { sunDirection: new THREE.Vector3(sunDir[0], sunDir[1], sunDir[2]) } : {}),
  } as ConstructorParameters<typeof VDBVolumeMaterial>[3]);
  result.uniforms = {};
  for (const name of NUMERIC) {
    const uniform = (material as unknown as Record<string, { value: number } | undefined>)[name];
    if (uniform) result.uniforms[name] = uniform.value;
  }

  const scene = new THREE.Scene();
  const bg = new THREE.Color(BACKGROUND);
  scene.background = bg;
  scene.add(new THREE.Mesh(vdbProxyGeometry(info, { pad: 1 }), material));

  const box = new THREE.Box3(new THREE.Vector3(...info.worldBBox.min), new THREE.Vector3(...info.worldBBox.max));
  const center = box.getCenter(new THREE.Vector3());
  const diag = box.getSize(new THREE.Vector3()).length();
  const camera = new THREE.PerspectiveCamera(45, W / H, diag * 0.01, diag * 100);
  const az = num("az", Math.PI * 0.25);
  const el = num("el", Math.PI * 0.16);
  const r = diag * num("dist", 1.25);
  camera.position.set(center.x + r * Math.cos(el) * Math.cos(az), center.y + r * Math.sin(el), center.z + r * Math.cos(el) * Math.sin(az));
  camera.lookAt(center);
  camera.updateMatrixWorld();

  const rt = new THREE.RenderTarget(W, H);
  rt.texture.colorSpace = THREE.SRGBColorSpace;
  grids.update();
  const frame = async (): Promise<Uint8Array> => {
    grids.update();
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
    const read = (await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H)) as Uint8Array;
    renderer.setRenderTarget(null);
    return read;
  };
  // The first render compiles the shader; the second is the settled frame.
  await frame();
  const pixels = await frame();
  checkPatch();
  result.densityReference = material.densityReference.value;

  if (query.get("checks") === "1") {
    const maxDiff = (other: Uint8Array): number => {
      let max = 0;
      for (let i = 0; i < pixels.length; i++) max = Math.max(max, Math.abs(pixels[i]! - other[i]!));
      return max;
    };
    // Twin: the explicit per-voxel extinction the CPU twin derives must draw the default frame.
    const extinction = vdbVolumeMarchScales(result.longest, {
      densityScale: material.densityScale.value,
      opticalDepth: material.opticalDepth.value,
      densityReference: material.densityReference.value,
      stepSize: material.stepSize.value,
      shadowSteps: material.shadowSteps.value,
      shadowReach: material.shadowReach.value,
    }).extinction;
    material.densityScale.value = extinction;
    const twinMaxDiff = maxDiff(await frame());
    material.densityScale.value = 0;
    // Value scale: the same grid with every value x 0.25, replaced in place. The reference follows it.
    if (mutate === "pin") material.densityReferenceAuto = false;
    pool.replace(id, fixture === "synthetic" ? syntheticImage(0.1) : await loadImage(fixture));
    pool.flush();
    await pool.settled();
    const scaleMaxDiff = maxDiff(await frame());
    result.checks = { extinction, twinMaxDiff, scaleMaxDiff, scaleReference: material.densityReference.value };
  }

  // Rows come top first, padded to 256 bytes (three r187).
  const packed = W * 4;
  const stride = H > 1 ? (pixels.byteLength - packed) / (H - 1) : packed;
  const out = new Uint8ClampedArray(W * H * 4);
  const c = bg.clone().convertLinearToSRGB();
  const bgBytes = [Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255)];
  const lum: number[] = [];
  let clipped = 0;
  for (let y = 0; y < H; y++) {
    out.set(pixels.subarray(y * stride, y * stride + packed), y * packed);
    for (let x = 0; x < W; x++) {
      const i = y * stride + x * 4;
      const [pr, pg, pb] = [pixels[i]!, pixels[i + 1]!, pixels[i + 2]!];
      if (Math.abs(pr - bgBytes[0]!) + Math.abs(pg - bgBytes[1]!) + Math.abs(pb - bgBytes[2]!) <= 6) continue;
      lum.push((0.2126 * pr + 0.7152 * pg + 0.0722 * pb) / 255);
      if (pr === 255 && pg === 255 && pb === 255) clipped++;
    }
  }
  lum.sort((a, b) => a - b);
  const at = (q: number): number => lum[Math.min(lum.length - 1, Math.floor(q * lum.length))] ?? 0;
  result.stats = {
    covered: lum.length,
    mean: lum.reduce((a, b) => a + b, 0) / Math.max(1, lum.length),
    p05: at(0.05),
    p95: at(0.95),
    clipped: clipped / Math.max(1, lum.length),
  };

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  canvas.dataset.testid = "frame";
  canvas.getContext("2d")!.putImageData(new ImageData(out, W, H), 0, 0);
  root.textContent = "";
  root.append(canvas);
  const p = document.createElement("p");
  p.textContent = `${fixture} ${result.dims.join(" x ")} · ${JSON.stringify(options)} · ${JSON.stringify(result.stats)}`;
  root.append(p);
}

run()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    root.textContent = result.error;
  })
  .finally(() => {
    result.done = true;
    window.__VOLUME_DEFAULTS__ = result;
  });
