/**
 * Demo 06 — explorer: open your own `.vdb` or `.nvdb` file, look at it, and save it in another form.
 *
 * Drop a file anywhere on the page (or pick one, or a sample). Everything runs in the browser, on the public API:
 *
 *   - `.vdb`: `parseVdb(buffer, { select: () => false })` lists the file's grids without decoding them; the chosen
 *     grid is decoded with `select` and turned into a NanoVDB image by `buildFromVdbDetailed`.
 *   - `.nvdb`: `NvdbFile` lists the grids (any codec: none, ZIP, Blosc) and `gridImage(i)` returns one.
 *   - The image goes into one `VDBGridPool` slot (`pool.replace` on each load) and is drawn through one
 *     `VDBGridNode`: a fog volume with `VDBVolumeMaterial`, a level set with `VDBLevelSetMaterial` (the grid class
 *     decides, from `vdbInspect`). Each load makes the node for that grid's type and that material's helper.
 *   - Panels: metadata, `vdbInspect()`'s node counts and memory by section, a 256-bin histogram (`vdbGridStats`, a
 *     compute pass over the pool's copy; a CPU scan if it fails), leaf-node boxes (`./leaf-walk.ts`, capped at
 *     5000) and a CPU Z slice (`vdbReadValueCpu`).
 *   - Save: `vdbQuantize` (Fp4 / Fp8 / Fp16 / FpN / Half / Float) and `writeNvdb` (none / ZIP / Blosc) write a
 *     `.nvdb`; `vdbLevelSetMesh` writes a level set's surface as a binary `.ply`.
 *
 * The page creates the `GPUDevice` and passes it to `WebGPURenderer`. `?presentation=readback` renders into an
 * offscreen target and blits to a 2D canvas (the e2e uses it: headless SwiftShader cannot present a WebGPU canvas).
 *
 * `?test=1&sample=vdb|nvdb` loads `sphere.vdb` (a level set) or `sphere_fog_fp8.nvdb`, renders one settled frame
 * and publishes `window.__DEMO06__`, with an in-page check of the save paths (`saveCheck`). `?sample=<name>` picks
 * the sample the interactive page opens with.
 */
import "../webgpu-gate.js";
import { fixtureUrl } from "../assets.js";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { WebGPURenderer } from "three/webgpu";
import { VDBGridPool } from "@pmndrs/vdb";
import type { VDBGridInfo } from "@pmndrs/vdb";
import { NvdbFile, buildFromVdbDetailed, parseVdb, vdbInspect, vdbLevelSetMesh, vdbQuantize, vdbReadValueCpu, writeNvdb } from "@pmndrs/vdb/tools";
import type { NvdbGridMetadata, VDBInspectReport, VDBLevelSetMesh, VDBQuantizeMode } from "@pmndrs/vdb/tools";
import { VDBGridNode, VDBLevelSetMaterial, VDBVolumeMaterial, getDevice, vdbGridStats, vdbProxyGeometry } from "@pmndrs/vdb/three";

import { walkLeafOrigins } from "./leaf-walk";

/** One loaded grid: its NanoVDB image and the file/builder metadata the panels show. */
interface ExplorerGrid {
  image: Uint32Array;
  metadata: NvdbGridMetadata;
}

/** One grid of the open file, as the grid list shows it. */
interface GridEntry {
  name: string;
  /** e.g. `Float`, `Fp8`, `vec3s`. */
  type: string;
  /** e.g. `FogVolume`, `level set`. */
  gridClass: string;
  /** Why this page cannot draw the grid (vector and point grids, unsupported types), or null. */
  skip: string | null;
  /** False for a `.vdb` grid the parser itself cannot decode (`parseVdb`'s `select` is not called for those). */
  decodable: boolean;
}

/** The open file: its bytes are kept so another grid can be decoded later. */
interface OpenFile {
  buffer: ArrayBuffer;
  filename: string;
  format: "vdb" | "nvdb";
  entries: GridEntry[];
}

interface Demo06State {
  ready: boolean;
  presentation?: "direct" | "readback";
  source?: "vdb" | "nvdb";
  /** The grids in the file and the one shown. */
  grids?: GridEntry[];
  gridIndex?: number;
  gridClass?: string;
  /** How the grid is drawn. */
  drawnAs?: "fog" | "level set";
  /** Interactive: frames presented since this grid was shown (the first one compiles the shader). */
  frames?: number;
  /** Test mode: the save paths, checked in the page (see `saveCheck`). */
  saveCheck?: { nvdbOk: boolean; nvdbBytes: number; meshVertices: number; meshTriangles: number; plyBytes: number };
  voxelCount?: number;
  leafCount?: number;
  histogramNonEmpty?: boolean;
  /** Where the histogram came from: the GPU `gridStats` pass or the CPU sampler fallback. */
  histogramFrom?: "gpu" | "cpu";
  sliceNonEmpty?: boolean;
  error?: string;
}

declare global {
  interface Window {
    __DEMO06__?: Demo06State;
  }
}

// ---------------------------------------------------------------------------
// Compatibility shims (identical to demo 02/04 — see their module headers).
// ---------------------------------------------------------------------------

function installSwizzleCompatShim(): void {
  if (typeof GPUTexture === "undefined") return;
  const proto = GPUTexture.prototype as unknown as {
    createView: (d?: GPUTextureViewDescriptor) => GPUTextureView;
    __swizzleShim?: boolean;
  };
  if (proto.__swizzleShim) return;
  const orig = proto.createView;
  proto.createView = function (this: GPUTexture, descriptor?: GPUTextureViewDescriptor): GPUTextureView {
    if (descriptor && typeof (descriptor as { swizzle?: unknown }).swizzle === "string") {
      const { swizzle: _drop, ...rest } = descriptor as GPUTextureViewDescriptor & { swizzle?: unknown };
      return orig.call(this, rest);
    }
    return orig.call(this, descriptor);
  };
  proto.__swizzleShim = true;
}

const _pinnedAdapters: unknown[] = [];
function installAdapterKeepAliveShim(): void {
  if (typeof navigator === "undefined" || !navigator.gpu) return;
  const gpu = navigator.gpu as GPU & { __keepAliveShim?: boolean };
  if (gpu.__keepAliveShim) return;
  const orig = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = async (options?: GPURequestAdapterOptions): Promise<GPUAdapter | null> => {
    const adapter = await orig(options);
    if (adapter) _pinnedAdapters.push(adapter);
    return adapter;
  };
  gpu.__keepAliveShim = true;
}

// ---------------------------------------------------------------------------
// Constants / DOM
// ---------------------------------------------------------------------------

/** The samples (all in the hosted asset set). `vdb` and `nvdb` are the two the e2e loads. */
const SAMPLE_URLS: Record<string, string> = {
  smoke: fixtureUrl("vdb-samples/smoke.vdb"),
  vdb: fixtureUrl("vdb-samples/sphere.vdb"),
  teapot: fixtureUrl("vdb-samples/utahteapot.vdb"),
  nvdb: fixtureUrl("primitives/sphere_fog_fp8.nvdb"),
  wdas: fixtureUrl("wdas/wdas_cloud_quarter.coarse.nvdb"),
};

const HISTOGRAM_BINS = 256;
const CPU_HISTOGRAM_SAMPLES = 100_000;
const SLICE_MAX_DIM = 256;
const LEAF_CAP = 5000;

const params = new URLSearchParams(location.search);
const TEST_MODE = params.get("test") === "1";
/** `?presentation=readback` renders offscreen and blits through a 2D canvas (the e2e spec uses it: SwiftShader has no WebGPU canvas). */
const PRESENTATION: "direct" | "readback" = params.get("presentation") === "readback" ? "readback" : "direct";
const TEST_SAMPLE: "vdb" | "nvdb" = params.get("sample") === "vdb" ? "vdb" : "nvdb";
/** The sample the interactive page opens with (`?sample=none`: start empty). */
const FIRST_SAMPLE = params.get("sample") ?? "smoke";

const appEl = document.querySelector<HTMLDivElement>("#app")!;
const panelEl = document.querySelector<HTMLDivElement>("#panel")!;
const statsEl = document.querySelector<HTMLDivElement>("#stats")!;
const errEl = document.querySelector<HTMLDivElement>("#err")!;
const dropzoneEl = document.querySelector<HTMLDivElement>("#dropzone")!;
const fileInputEl = document.querySelector<HTMLInputElement>("#file-input")!;
const gridSelectEl = document.querySelector<HTMLSelectElement>("#grid-select")!;
const leafToggleEl = document.querySelector<HTMLInputElement>("#leaf-toggle")!;
const densityEl = document.querySelector<HTMLInputElement>("#density")!;
const densityRowEl = document.querySelector<HTMLDivElement>("#density-row")!;
const encodingEl = document.querySelector<HTMLSelectElement>("#save-encoding")!;
const codecEl = document.querySelector<HTMLSelectElement>("#save-codec")!;
const saveNvdbBtn = document.querySelector<HTMLButtonElement>("#save-nvdb")!;
const saveMeshBtn = document.querySelector<HTMLButtonElement>("#save-mesh")!;
const saveNoteEl = document.querySelector<HTMLDivElement>("#save-note")!;
const metaEl = document.querySelector<HTMLDivElement>("#meta")!;
const inspectEl = document.querySelector<HTMLDivElement>("#inspect-bars")!;
const histCanvas = document.querySelector<HTMLCanvasElement>("#hist-canvas")!;
const sliceCanvas = document.querySelector<HTMLCanvasElement>("#slice-canvas")!;
const sliceZInput = document.querySelector<HTMLInputElement>("#slice-z")!;
const leafNoteEl = document.querySelector<HTMLDivElement>("#leaf-note")!;

/** A fatal error (no device, a failed render): the page stops drawing. */
function fail(message: string): void {
  errEl.textContent = message;
  statsEl.textContent = "failed";
  window.__DEMO06__ = { ready: false, error: message };
}

const errorMessage = (err: unknown): string => (err instanceof Error ? err.message : String(err));

// ---------------------------------------------------------------------------
// Load + route by extension/magic
// ---------------------------------------------------------------------------

function detectFormat(buffer: ArrayBuffer, filename: string): "vdb" | "nvdb" {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".vdb")) return "vdb";
  if (lower.endsWith(".nvdb")) return "nvdb";
  const head = new Uint8Array(buffer, 0, Math.min(8, buffer.byteLength));
  const ascii = String.fromCharCode(...head);
  return ascii.startsWith("NanoVDB") ? "nvdb" : "vdb";
}

/** NanoVDB grid types this page draws (the scalar types the WGSL module reads). */
const DRAWABLE_NVDB = new Set(["Float", "Half", "Fp4", "Fp8", "Fp16", "FpN"]);

/** Lists a file's grids without decoding any tree (`select: () => false` is a cheap listing pass). */
function openFile(buffer: ArrayBuffer, filename: string): OpenFile {
  const format = detectFormat(buffer, filename);
  if (format === "vdb") {
    const entries = parseVdb(buffer, { select: () => false }).descriptors.map((d): GridEntry => {
      const scalar = d.valueType === "float" || d.valueType === "half";
      const skip = d.unsupported ?? (d.valueType === "ptdataidx32" ? "a point grid: see demo 14" : scalar ? null : `a ${d.valueType} grid: only scalar grids are drawn here`);
      return { name: d.name || "(unnamed)", type: d.valueType || d.gridType, gridClass: d.gridClass || "unknown", skip, decodable: d.unsupported === null };
    });
    return { buffer, filename, format, entries };
  }
  const entries = NvdbFile.fromArrayBuffer(buffer).grids.map((g): GridEntry => {
    const skip = DRAWABLE_NVDB.has(g.gridType) ? null : `a ${g.gridType} grid: only scalar grids are drawn here`;
    return { name: g.name || "(unnamed)", type: g.gridType, gridClass: g.gridClass, skip, decodable: true };
  });
  return { buffer, filename, format, entries };
}

/** Decodes grid `index` of the open file into a NanoVDB image: `.vdb` through `buildFromVdbDetailed`, `.nvdb` as stored. */
function decodeGrid(file: OpenFile, index: number): ExplorerGrid {
  if (file.format === "vdb") {
    // `select` is called once per decodable grid, in file order: decode only the wanted one.
    const wanted = file.entries.slice(0, index).filter((e) => e.decodable).length;
    let seen = 0;
    const vdbGrid = parseVdb(file.buffer, { select: () => seen++ === wanted }).grids[0];
    if (!vdbGrid) throw new Error(`could not decode grid ${index} of ${file.filename}`);
    const built = buildFromVdbDetailed(vdbGrid);
    const report = vdbInspect(built.image);
    const metadata: NvdbGridMetadata = {
      name: built.gridName,
      gridType: report.gridType,
      gridClass: report.gridClass,
      worldBBox: built.worldBBox,
      indexBBox: built.indexBBox,
      voxelSize: built.voxelSizeXYZ,
      voxelCount: built.voxelCount,
      gridByteSize: built.image.byteLength,
    };
    return { image: built.image, metadata };
  }
  const nvdb = NvdbFile.fromArrayBuffer(file.buffer);
  return { image: nvdb.gridImage(index), metadata: nvdb.grids[index]! };
}

// ---------------------------------------------------------------------------
// Panel: metadata table
// ---------------------------------------------------------------------------

function fmtVec3(v: readonly [number, number, number], digits = 3): string {
  return `[${v.map((x) => x.toFixed(digits)).join(", ")}]`;
}

function renderMeta(grid: ExplorerGrid, fileByteLength: number): void {
  const m = grid.metadata;
  const rows: Array<[string, string]> = [
    ["name", m.name || "(unnamed)"],
    ["grid type", m.gridType],
    ["grid class", m.gridClass],
    ["voxel count", m.voxelCount.toLocaleString()],
    ["index bbox", `${fmtVec3(m.indexBBox.min, 0)} .. ${fmtVec3(m.indexBBox.max, 0)}`],
    ["world bbox", `${fmtVec3(m.worldBBox.min)} .. ${fmtVec3(m.worldBBox.max)}`],
    ["voxel size", fmtVec3(m.voxelSize, 5)],
    ["file size", `${(fileByteLength / 1024).toFixed(1)} KB`],
    ["grid size", `${(m.gridByteSize / 1024).toFixed(1)} KB`],
  ];
  metaEl.innerHTML = "";
  const table = document.createElement("table");
  for (const [k, v] of rows) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.textContent = k;
    const td = document.createElement("td");
    td.textContent = v;
    tr.append(th, td);
    table.appendChild(tr);
  }
  metaEl.appendChild(table);
}

// ---------------------------------------------------------------------------
// Panel: inspect() breakdown as a plain-DOM bar list
// ---------------------------------------------------------------------------

function barRow(label: string, value: number, total: number): HTMLDivElement {
  const row = document.createElement("div");
  row.className = "bar-row";
  const bar = document.createElement("div");
  bar.className = "bar";
  bar.style.width = `${total > 0 ? Math.max(1, (value / total) * 100) : 1}%`;
  const span = document.createElement("span");
  span.textContent = `${label}: ${value.toLocaleString()}`;
  row.append(bar, span);
  return row;
}

function renderInspect(report: VDBInspectReport): void {
  inspectEl.innerHTML = "";

  const nodeTitle = document.createElement("div");
  nodeTitle.className = "bar-title";
  nodeTitle.textContent = "node counts";
  inspectEl.appendChild(nodeTitle);
  const nodeTotal = report.nodeCounts.upper + report.nodeCounts.lower + report.nodeCounts.leaf;
  inspectEl.appendChild(barRow("upper", report.nodeCounts.upper, nodeTotal));
  inspectEl.appendChild(barRow("lower", report.nodeCounts.lower, nodeTotal));
  inspectEl.appendChild(barRow("leaf", report.nodeCounts.leaf, nodeTotal));

  const memTitle = document.createElement("div");
  memTitle.className = "bar-title";
  memTitle.textContent = "memory (bytes)";
  inspectEl.appendChild(memTitle);
  const memTotal = report.memoryBreakdown["total"] ?? 1;
  for (const [key, value] of Object.entries(report.memoryBreakdown)) {
    if (key === "total") continue;
    inspectEl.appendChild(barRow(key, value, memTotal));
  }
}

// ---------------------------------------------------------------------------
// Panel: histogram (GPU gridStats, CPU sample fallback)
// ---------------------------------------------------------------------------

function renderHistogram(histogram: Uint32Array): void {
  const ctx = histCanvas.getContext("2d")!;
  const w = histCanvas.width;
  const h = histCanvas.height;
  ctx.clearRect(0, 0, w, h);
  let max = 1;
  for (const v of histogram) if (v > max) max = v;
  const barW = w / histogram.length;
  ctx.fillStyle = "#9db4ff";
  for (let i = 0; i < histogram.length; i++) {
    const barH = (histogram[i]! / max) * h;
    ctx.fillRect(i * barW, h - barH, Math.max(1, barW - 0.5), barH);
  }
}

/** ~100k-sample CPU scan, used when WebGPU (or `gridStats` itself) is unavailable. */
function cpuHistogramFallback(grid: ExplorerGrid): Uint32Array {
  const [minX, minY, minZ] = grid.metadata.indexBBox.min;
  const [maxX, maxY, maxZ] = grid.metadata.indexBBox.max;
  const sizeX = maxX - minX + 1;
  const sizeY = maxY - minY + 1;
  const sizeZ = maxZ - minZ + 1;

  let vmin = Number.POSITIVE_INFINITY;
  let vmax = Number.NEGATIVE_INFINITY;
  const values: number[] = [];
  for (let i = 0; i < CPU_HISTOGRAM_SAMPLES; i++) {
    const x = minX + Math.floor(Math.random() * sizeX);
    const y = minY + Math.floor(Math.random() * sizeY);
    const z = minZ + Math.floor(Math.random() * sizeZ);
    const r = vdbReadValueCpu(grid.image, [x, y, z]);
    if (!r.active) continue;
    values.push(r.value);
    if (r.value < vmin) vmin = r.value;
    if (r.value > vmax) vmax = r.value;
  }

  const histogram = new Uint32Array(HISTOGRAM_BINS);
  if (values.length === 0) return histogram;
  const range = vmax > vmin ? vmax - vmin : 1;
  for (const v of values) {
    const bin = Math.min(HISTOGRAM_BINS - 1, Math.floor(((v - vmin) / range) * HISTOGRAM_BINS));
    histogram[bin]!++;
  }
  return histogram;
}

/** GPU `gridStats` on the pool's copy of the grid; the CPU sampler if that fails. */
async function computeHistogram(grid: ExplorerGrid): Promise<{ histogram: Uint32Array; from: "gpu" | "cpu"; mean: number }> {
  if (renderer && pool && gridId !== undefined) {
    try {
      const result = await vdbGridStats(renderer, pool, gridId, { histogramBins: HISTOGRAM_BINS });
      return { histogram: result.histogram, from: "gpu", mean: result.mean };
    } catch (err) {
      // Fall through to the CPU sampler below (defensive; gridStats is
      // expected to succeed whenever the pool holds the grid).
      console.warn("gridStats failed; using the CPU histogram sampler", err);
    }
  }
  return { histogram: cpuHistogramFallback(grid), from: "cpu", mean: 1 };
}

// ---------------------------------------------------------------------------
// Panel: axial Z-slice (pure CPU, no GPU involved)
// ---------------------------------------------------------------------------

function renderSlice(grid: ExplorerGrid, z: number): boolean {
  const [minX, minY] = grid.metadata.indexBBox.min;
  const [maxX, maxY] = grid.metadata.indexBBox.max;
  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const strideX = Math.max(1, Math.ceil(w / SLICE_MAX_DIM));
  const strideY = Math.max(1, Math.ceil(h / SLICE_MAX_DIM));
  const outW = Math.max(1, Math.ceil(w / strideX));
  const outH = Math.max(1, Math.ceil(h / strideY));

  sliceCanvas.width = outW;
  sliceCanvas.height = outH;
  const ctx = sliceCanvas.getContext("2d")!;
  const img = ctx.createImageData(outW, outH);

  const values = new Float32Array(outW * outH);
  const actives = new Uint8Array(outW * outH);
  let vmin = Number.POSITIVE_INFINITY;
  let vmax = Number.NEGATIVE_INFINITY;
  let nonEmpty = false;

  for (let oy = 0; oy < outH; oy++) {
    const y = minY + oy * strideY;
    for (let ox = 0; ox < outW; ox++) {
      const x = minX + ox * strideX;
      const r = vdbReadValueCpu(grid.image, [x, y, z]);
      const idx = oy * outW + ox;
      values[idx] = r.value;
      if (r.active) {
        actives[idx] = 1;
        nonEmpty = true;
        if (r.value < vmin) vmin = r.value;
        if (r.value > vmax) vmax = r.value;
      }
    }
  }

  const range = vmax > vmin ? vmax - vmin : 1;
  for (let i = 0; i < outW * outH; i++) {
    // Flip vertically (canvas rows go top-down; +Y should read "up").
    const row = outH - 1 - Math.floor(i / outW);
    const col = i % outW;
    const srcIdx = row * outW + col;
    const gray = actives[srcIdx] ? Math.round(((values[srcIdx]! - vmin) / range) * 255) : 0;
    img.data[i * 4 + 0] = gray;
    img.data[i * 4 + 1] = gray;
    img.data[i * 4 + 2] = gray;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return nonEmpty;
}

// ---------------------------------------------------------------------------
// Panel: LEAF-node bbox wireframes over the rendered volume
// ---------------------------------------------------------------------------

const WIREFRAME_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 3],
  [3, 2],
  [2, 0],
  [4, 5],
  [5, 7],
  [7, 6],
  [6, 4],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

function buildLeafWireframe(
  grid: ExplorerGrid,
  info: VDBGridInfo,
  cap: number,
): { lines: THREE.LineSegments; material: THREE.LineBasicMaterial; shown: number; total: number } {
  const { origins, total } = walkLeafOrigins(grid.image, cap);
  const LEAF_DIM = 8;
  const positions = new Float32Array(origins.length * WIREFRAME_EDGES.length * 2 * 3);
  const a = info.indexToWorld; // 3x4 row-major index -> world
  const m = new THREE.Matrix4().set(
    a[0]!, a[1]!, a[2]!, a[3]!,
    a[4]!, a[5]!, a[6]!, a[7]!,
    a[8]!, a[9]!, a[10]!, a[11]!,
    0, 0, 0, 1,
  );
  let ptr = 0;

  const corners: THREE.Vector3[] = Array.from({ length: 8 }, () => new THREE.Vector3());
  for (const [ox, oy, oz] of origins) {
    const x1 = ox + LEAF_DIM;
    const y1 = oy + LEAF_DIM;
    const z1 = oz + LEAF_DIM;
    corners[0]!.set(ox, oy, oz).applyMatrix4(m);
    corners[1]!.set(x1, oy, oz).applyMatrix4(m);
    corners[2]!.set(ox, y1, oz).applyMatrix4(m);
    corners[3]!.set(x1, y1, oz).applyMatrix4(m);
    corners[4]!.set(ox, oy, z1).applyMatrix4(m);
    corners[5]!.set(x1, oy, z1).applyMatrix4(m);
    corners[6]!.set(ox, y1, z1).applyMatrix4(m);
    corners[7]!.set(x1, y1, z1).applyMatrix4(m);
    for (const [a, b] of WIREFRAME_EDGES) {
      const ca = corners[a]!;
      const cb = corners[b]!;
      positions[ptr++] = ca.x;
      positions[ptr++] = ca.y;
      positions[ptr++] = ca.z;
      positions[ptr++] = cb.x;
      positions[ptr++] = cb.y;
      positions[ptr++] = cb.z;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const material = new THREE.LineBasicMaterial({ color: 0x5ee6c9, transparent: true, opacity: 0.4 });
  return { lines: new THREE.LineSegments(geometry, material), material, shown: origins.length, total };
}

// ---------------------------------------------------------------------------
// Renderer bootstrap (device-first, created once and reused across loads)
// ---------------------------------------------------------------------------

let renderer: WebGPURenderer | undefined;
let pool: VDBGridPool | undefined;
let gridId: number | undefined;
let scene: THREE.Scene;
let camera: THREE.PerspectiveCamera;
let controls: OrbitControls;
let display: HTMLCanvasElement;
let ctx2d: CanvasRenderingContext2D;
let rt: THREE.RenderTarget;
let flip = new Uint8ClampedArray(0);
let vw = 0;
let vh = 0;

let currentMesh: THREE.Mesh | undefined;
let currentMeshMaterial: VDBVolumeMaterial | VDBLevelSetMaterial | undefined;
let currentFile: OpenFile | undefined;
let lights: THREE.Group | undefined;
let grids: VDBGridNode | undefined;
let currentWireframe: THREE.LineSegments | undefined;
let currentWireframeMaterial: THREE.LineBasicMaterial | undefined;
let currentGrid: ExplorerGrid | undefined;


/** Optional device features requested when the adapter has them. */
const WANTED_FEATURES: readonly GPUFeatureName[] = ["shader-f16", "float32-filterable"];

async function initRenderer(): Promise<void> {
  // Device first (D8): the page owns the device; three and the pool share it.
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter.");
  const device = await adapter.requestDevice({
    requiredLimits: VDBGridPool.requiredLimits(adapter),
    requiredFeatures: WANTED_FEATURES.filter((f) => adapter.features.has(f)),
  });
  display = document.createElement("canvas");
  renderer = new WebGPURenderer({ device, antialias: false, ...(PRESENTATION === "direct" ? { canvas: display } : {}) });
  await renderer.init();
  pool = await VDBGridPool.create(getDevice(renderer), { label: "demo 06" });
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1020);
  camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);

  display.id = "view";
  display.style.width = "100%";
  display.style.height = "100%";
  display.style.display = "block";
  appEl.appendChild(display);
  if (PRESENTATION === "readback") ctx2d = display.getContext("2d")!;

  controls = new OrbitControls(camera, display);
  controls.enableDamping = !TEST_MODE;

  rt = new THREE.RenderTarget(2, 2);
  rt.texture.colorSpace = THREE.SRGBColorSpace;
}

function setViewport(w: number, h: number): void {
  vw = Math.max(1, w);
  vh = Math.max(1, h);
  if (PRESENTATION === "direct") renderer!.setSize(vw, vh, false);
  else {
    display.width = vw;
    display.height = vh;
    rt.setSize(vw, vh);
    flip = new Uint8ClampedArray(vw * vh * 4);
  }
  camera.aspect = vw / vh;
  camera.updateProjectionMatrix();
}

function placeCamera(
  center: THREE.Vector3,
  diag: number,
  azimuth: number,
  elevation: number,
  radiusFactor: number,
): void {
  camera.near = Math.max(0.001, diag * 0.001);
  camera.far = diag * 100;
  const r = diag * radiusFactor;
  camera.position.set(
    center.x + r * Math.cos(elevation) * Math.cos(azimuth),
    center.y + r * Math.sin(elevation),
    center.z + r * Math.cos(elevation) * Math.sin(azimuth),
  );
  camera.updateProjectionMatrix();
  camera.lookAt(center);
  controls.target.copy(center);
  controls.update();
}

async function presentFrame(): Promise<void> {
  // The pool's update is already submitted (flush); rebind after any growth.
  grids?.update();
  if (PRESENTATION === "direct") {
    renderer!.setRenderTarget(null);
    renderer!.render(scene, camera);
    return;
  }
  renderer!.setRenderTarget(rt);
  renderer!.render(scene, camera);
  const pixels = (await renderer!.readRenderTargetPixelsAsync(rt, 0, 0, vw, vh)) as Uint8Array;
  renderer!.setRenderTarget(null);
  const stride = vw * 4;
  for (let y = 0; y < vh; y++) {
    const src = y * stride; // rows come top first (three r187)
    flip.set(pixels.subarray(src, src + stride), y * stride);
  }
  ctx2d.putImageData(new ImageData(flip, vw, vh), 0, 0);
}

// ---------------------------------------------------------------------------
// Orchestration: load a file (or sample), fill every panel, render
// ---------------------------------------------------------------------------

/** Opens a file: lists its grids, fills the grid list and shows the first one this page can draw. */
async function loadAndDisplay(buffer: ArrayBuffer, filename: string): Promise<void> {
  errEl.textContent = "";
  statsEl.textContent = `reading ${filename}…`;
  const file = openFile(buffer, filename);
  const first = file.entries.findIndex((e) => e.skip === null);
  if (first < 0) {
    const why = file.entries.map((e) => `"${e.name}" is ${e.skip}`).join("; ");
    throw new Error(file.entries.length ? `${filename} has no grid this page can draw: ${why}` : `${filename} contains no grids`);
  }
  gridSelectEl.replaceChildren(
    ...file.entries.map((e, i) => {
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent = `${e.name} · ${e.type} · ${e.gridClass}${e.skip ? " (not drawn)" : ""}`;
      option.disabled = e.skip !== null;
      if (e.skip) option.title = e.skip;
      return option;
    }),
  );
  gridSelectEl.value = String(first);
  gridSelectEl.disabled = file.entries.length < 2;
  await showGrid(file, first);
}

/** Decodes one grid of the file, puts it in the pool, fills every panel and swaps the drawn mesh. */
async function showGrid(file: OpenFile, index: number): Promise<void> {
  statsEl.textContent = `decoding "${file.entries[index]!.name}"…`;
  await new Promise((r) => setTimeout(r, 0)); // let the status line paint before the synchronous decode
  const grid = decodeGrid(file, index);
  const report = vdbInspect(grid.image);

  renderMeta(grid, file.buffer.byteLength);
  renderInspect(report);

  // One pool slot for the loaded grid: replaced in place when it fits.
  if (gridId === undefined) gridId = pool!.add(grid.image, { label: file.filename });
  else pool!.replace(gridId, grid.image);
  pool!.flush();
  await pool!.settled();
  const info = pool!.info(gridId);

  const { histogram, from: histogramFrom, mean } = await computeHistogram(grid);
  renderHistogram(histogram);
  const histogramNonEmpty = histogram.some((v) => v > 0);

  const { lines, material: wireframeMaterial, shown, total } = buildLeafWireframe(grid, info, LEAF_CAP);
  // The leaf boxes are a toggle (off at first: thousands of boxes hide the volume); the test frame always has them.
  lines.visible = TEST_MODE || leafToggleEl.checked;
  leafNoteEl.textContent =
    total > shown
      ? `leaf bboxes: showing ${shown.toLocaleString()} of ${total.toLocaleString()} (capped at ${LEAF_CAP.toLocaleString()})`
      : `leaf bboxes: ${shown.toLocaleString()}`;

  if (currentMesh) {
    scene.remove(currentMesh);
    currentMesh.geometry.dispose();
    currentMeshMaterial?.dispose();
  }
  if (currentWireframe) {
    scene.remove(currentWireframe);
    currentWireframe.geometry.dispose();
    currentWireframeMaterial?.dispose();
  }

  // The grid class picks the material: a level set is traced to its zero surface, anything else is marched as fog.
  // Each load makes a new material (a new shader) anyway, so it also makes the smallest WGSL module that draws this
  // grid: the pool's one grid type (the node's default `types`) and the one helper its material calls. A page that
  // swaps grids under ONE material would instead fix `types` up front (`VDB_ALL_SCALAR_TYPES`) and never rebuild.
  const levelSet = report.gridClass === "LevelSet";
  grids?.dispose();
  grids = new VDBGridNode(renderer!, pool!, levelSet ? { profile: "march", helpers: ["levelSet"] } : { profile: "sample", helpers: ["rayClipSupport"] });
  const dims = [0, 1, 2].map((a) => info.indexBBox.max[a]! - info.indexBBox.min[a]! + 1);
  let material: VDBVolumeMaterial | VDBLevelSetMaterial;
  if (levelSet) {
    if (!lights) {
      // three skips a lit material's lighting in a scene with no light.
      lights = new THREE.Group();
      const sun = new THREE.DirectionalLight(0xffffff, 2.6);
      sun.position.set(0.6, 1, 0.4);
      lights.add(sun, new THREE.HemisphereLight(0xbfd4ff, 0x2a2622, 1.1));
      scene.add(lights);
    }
    material = new VDBLevelSetMaterial(renderer!, grids!, gridId, { color: 0xd8d2c4, roughness: 0.55, metalness: 0 });
  } else if (TEST_MODE) {
    material = new VDBVolumeMaterial(renderer!, grids!, gridId, { jitter: false, densityScale: 40, sunIntensity: 3, shadowReach: 0 });
  } else {
    // `densityScale` is extinction per index voxel at value 1, so a good value depends on the file: aim at an
    // optical depth of ~6 across the grid at its mean active value (the slider changes it), and let the short
    // shadow march (12 steps) stand for a quarter of the way across.
    const longest = Math.max(...dims);
    const density = 6 / (longest * Math.max(mean, 1e-6));
    material = new VDBVolumeMaterial(renderer!, grids!, gridId, { densityScale: density, shadowDensity: Math.max(1, longest / 36), sunIntensity: 14, shadowReach: 0, ambient: 0.15, sunDirection: new THREE.Vector3(-0.5, 0.7, 0.5) });
    densityEl.value = String(Math.log10(density));
  }
  densityRowEl.hidden = levelSet;
  const mesh = new THREE.Mesh(vdbProxyGeometry(info, { pad: levelSet ? 1 : 0 }), material);
  scene.add(mesh);
  scene.add(lines);
  currentMesh = mesh;
  currentMeshMaterial = material;
  currentWireframe = lines;
  currentWireframeMaterial = wireframeMaterial;
  currentGrid = grid;
  currentFile = file;

  const worldBox = new THREE.Box3(
    new THREE.Vector3(...grid.metadata.worldBBox.min),
    new THREE.Vector3(...grid.metadata.worldBBox.max),
  );
  const center = worldBox.getCenter(new THREE.Vector3());
  const size = worldBox.getSize(new THREE.Vector3());
  const diag = Math.max(size.length(), 1e-3);
  placeCamera(center, diag, Math.PI * 0.25, Math.PI * 0.2, 1.8);

  const [, , minZ] = grid.metadata.indexBBox.min;
  const [, , maxZ] = grid.metadata.indexBBox.max;
  sliceZInput.min = String(minZ);
  sliceZInput.max = String(maxZ);
  const midZ = Math.round((minZ + maxZ) / 2);
  sliceZInput.value = String(midZ);
  sliceZInput.disabled = false;
  const sliceNonEmpty = renderSlice(grid, midZ);

  // Save controls: re-encoding needs a Float or Half source; a mesh needs a level set.
  const canQuantize = report.gridType === "Float" || report.gridType === "Half";
  for (const option of encodingEl.options) option.disabled = option.value !== "same" && !canQuantize;
  if (!canQuantize) encodingEl.value = "same";
  saveNvdbBtn.disabled = false;
  saveMeshBtn.disabled = !levelSet;
  saveNoteEl.textContent = canQuantize ? "" : `A ${report.gridType} grid is saved as it is (re-encoding starts from Float or Half).`;

  statsEl.textContent =
    `${file.filename} (${file.format})\n` +
    `type: ${grid.metadata.gridType}  ·  voxels: ${grid.metadata.voxelCount.toLocaleString()}  ·  ` +
    `leaves: ${report.nodeCounts.leaf.toLocaleString()}`;

  const state: Demo06State = {
    ready: true,
    presentation: PRESENTATION,
    source: file.format,
    grids: file.entries,
    gridIndex: index,
    gridClass: report.gridClass,
    drawnAs: levelSet ? "level set" : "fog",
    voxelCount: grid.metadata.voxelCount,
    leafCount: report.nodeCounts.leaf,
    histogramNonEmpty,
    histogramFrom,
    sliceNonEmpty,
  };

  if (TEST_MODE) {
    setViewport(640, 480);
    await presentFrame();
    await presentFrame();
    state.saveCheck = saveCheck(grid, levelSet);
  }

  window.__DEMO06__ = state;
}

// ---------------------------------------------------------------------------
// Save: a re-encoded, compressed .nvdb, or a level set's surface as a mesh
// ---------------------------------------------------------------------------

/** The grid as `.nvdb` bytes: optionally re-encoded (`vdbQuantize`), then written with a codec (`writeNvdb`). */
function encodeNvdb(grid: ExplorerGrid, encoding: VDBQuantizeMode | "same", codec: "none" | "zip" | "blosc"): ArrayBuffer {
  const image = encoding === "same" ? grid.image : vdbQuantize(grid.image, encoding);
  return writeNvdb([image], { codec });
}

/** A binary little-endian PLY of a mesh (positions and triangles), which Blender and MeshLab open. */
function encodePly(mesh: VDBLevelSetMesh): ArrayBuffer {
  const header = new TextEncoder().encode(
    `ply\nformat binary_little_endian 1.0\ncomment @pmndrs/vdb vdbLevelSetMesh\nelement vertex ${mesh.vertexCount}\n` +
      `property float x\nproperty float y\nproperty float z\nelement face ${mesh.triangleCount}\nproperty list uchar int vertex_indices\nend_header\n`,
  );
  const out = new ArrayBuffer(header.length + mesh.vertexCount * 12 + mesh.triangleCount * 13);
  new Uint8Array(out).set(header);
  const view = new DataView(out);
  let at = header.length;
  for (let i = 0; i < mesh.vertexCount * 3; i++, at += 4) view.setFloat32(at, mesh.positions[i]!, true);
  for (let t = 0; t < mesh.triangleCount; t++) {
    view.setUint8(at++, 3);
    for (let k = 0; k < 3; k++, at += 4) view.setInt32(at, mesh.indices[t * 3 + k]!, true);
  }
  return out;
}

function download(bytes: ArrayBuffer, filename: string): void {
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

const baseName = (): string => (currentFile?.filename ?? "grid").replace(/\.(vdb|nvdb)$/i, "");
const kib = (bytes: number): string => (bytes < 1048576 ? `${(bytes / 1024).toFixed(1)} KiB` : `${(bytes / 1048576).toFixed(1)} MiB`);

function saveNvdb(): void {
  if (!currentGrid) return;
  const encoding = encodingEl.value as VDBQuantizeMode | "same";
  const codec = codecEl.value as "none" | "zip" | "blosc";
  const bytes = encodeNvdb(currentGrid, encoding, codec);
  const name = `${baseName()}${encoding === "same" ? "" : `.${encoding}`}.nvdb`;
  download(bytes, name);
  saveNoteEl.textContent = `${name}: ${kib(bytes.byteLength)} (the grid in memory is ${kib(currentGrid.image.byteLength)})`;
}

function saveMesh(): void {
  if (!currentGrid) return;
  const mesh = vdbLevelSetMesh(currentGrid.image);
  const bytes = encodePly(mesh);
  download(bytes, `${baseName()}.ply`);
  saveNoteEl.textContent = `${baseName()}.ply: ${mesh.vertexCount.toLocaleString()} vertices, ${mesh.triangleCount.toLocaleString()} triangles, ${kib(bytes.byteLength)}`;
}

/** Test mode: both save paths without a download. The `.nvdb` (Fp8 + Blosc when the source allows) is read back. */
function saveCheck(grid: ExplorerGrid, levelSet: boolean): NonNullable<Demo06State["saveCheck"]> {
  const canQuantize = grid.metadata.gridType === "Float" || grid.metadata.gridType === "Half";
  const bytes = encodeNvdb(grid, canQuantize ? "fp8" : "same", "blosc");
  const back = NvdbFile.fromArrayBuffer(bytes).grids[0]!;
  const nvdbOk = back.gridType === (canQuantize ? "Fp8" : grid.metadata.gridType) && back.voxelCount === grid.metadata.voxelCount && back.gridClass === grid.metadata.gridClass;
  const mesh = levelSet ? vdbLevelSetMesh(grid.image) : undefined;
  return { nvdbOk, nvdbBytes: bytes.byteLength, meshVertices: mesh?.vertexCount ?? 0, meshTriangles: mesh?.triangleCount ?? 0, plyBytes: mesh ? encodePly(mesh).byteLength : 0 };
}

// ---------------------------------------------------------------------------
// Interactive wiring (drag-drop, file input, sample buttons, slice slider)
// ---------------------------------------------------------------------------

let loading = false;

/** Runs one load at a time. A file this page cannot read leaves the grid on screen as it was. */
async function guarded(what: string, work: () => Promise<void>): Promise<void> {
  if (loading) return;
  loading = true;
  const before = statsEl.textContent;
  try {
    await work();
  } catch (err) {
    errEl.textContent = `${what}: ${errorMessage(err)}`;
    statsEl.textContent = currentGrid ? before : "no grid loaded";
  } finally {
    loading = false;
  }
}

const handleFile = (file: File): Promise<void> => guarded(file.name, async () => loadAndDisplay(await file.arrayBuffer(), file.name));

const handleSample = (url: string): Promise<void> =>
  guarded(url.split("/").pop() ?? url, async () => {
    statsEl.textContent = `downloading ${url.split("/").pop()}…`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`failed to fetch ${url} (${res.status})`);
    await loadAndDisplay(await res.arrayBuffer(), url.split("/").pop() ?? url);
  });

function wireInteractiveControls(): void {
  // Drop anywhere on the page; the dashed box is only the hint.
  window.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzoneEl.classList.add("drag-over");
  });
  window.addEventListener("dragleave", () => dropzoneEl.classList.remove("drag-over"));
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzoneEl.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) void handleFile(file);
  });
  fileInputEl.addEventListener("change", () => {
    const file = fileInputEl.files?.[0];
    if (file) void handleFile(file);
  });
  for (const button of document.querySelectorAll<HTMLButtonElement>("button[data-sample]")) {
    button.addEventListener("click", () => void handleSample(SAMPLE_URLS[button.dataset["sample"]!]!));
  }
  gridSelectEl.addEventListener("change", () => {
    if (currentFile) void guarded(currentFile.filename, () => showGrid(currentFile!, Number(gridSelectEl.value)));
  });
  leafToggleEl.addEventListener("change", () => {
    if (currentWireframe) currentWireframe.visible = leafToggleEl.checked;
  });
  densityEl.addEventListener("input", () => {
    if (currentMeshMaterial instanceof VDBVolumeMaterial) currentMeshMaterial.densityScale.value = 10 ** Number(densityEl.value);
  });
  const save = (what: string, work: () => void): void => {
    saveNoteEl.textContent = `${what}…`;
    // Encoding and meshing are synchronous: let the note paint first.
    setTimeout(() => {
      try {
        work();
      } catch (err) {
        saveNoteEl.textContent = `${what} failed: ${errorMessage(err)}`;
      }
    }, 30);
  };
  saveNvdbBtn.addEventListener("click", () => save("writing the .nvdb", saveNvdb));
  saveMeshBtn.addEventListener("click", () => save("meshing the level set", saveMesh));
  sliceZInput.addEventListener("input", () => {
    if (!currentGrid) return;
    renderSlice(currentGrid, Number(sliceZInput.value));
  });
}

let frameBusy = false;
function startRenderLoop(): void {
  const loop = (): void => {
    requestAnimationFrame(loop);
    if (frameBusy || !currentMesh || window.__DEMO06__?.error) return;
    frameBusy = true;
    controls.update();
    const shown = window.__DEMO06__;
    presentFrame()
      .then(() => {
        frameBusy = false;
        if (shown && shown === window.__DEMO06__) shown.frames = (shown.frames ?? 0) + 1;
      })
      .catch((err: unknown) => {
        frameBusy = false;
        fail(err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err));
      });
  };
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

async function run(): Promise<void> {
  if (!navigator.gpu) {
    fail("WebGPU unavailable (navigator.gpu undefined) — needs a secure context + adapter.");
    return;
  }
  installSwizzleCompatShim();
  installAdapterKeepAliveShim();
  await initRenderer();

  if (TEST_MODE) {
    panelEl.classList.add("test-hidden");
    const url = SAMPLE_URLS[TEST_SAMPLE]!;
    const res = await fetch(url);
    if (!res.ok) {
      fail(`fixture missing: ${url} (${res.status})`);
      return;
    }
    const buffer = await res.arrayBuffer();
    await loadAndDisplay(buffer, url.split("/").pop() ?? url);
    return;
  }

  // Interactive: the view takes the space beside the panel.
  document.body.classList.add("interactive");
  wireInteractiveControls();
  const fit = (): void => setViewport(appEl.clientWidth, appEl.clientHeight);
  fit();
  window.addEventListener("resize", fit);
  startRenderLoop();
  const first = SAMPLE_URLS[FIRST_SAMPLE];
  if (first) void handleSample(first);
}

run().catch((err: unknown) => {
  fail(err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err));
});
