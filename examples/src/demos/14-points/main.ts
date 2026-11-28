/**
 * Demo 14 · Points — OpenVDB point data grids decoded by our own parser in a worker and drawn as one instanced
 * sprite (`VDBPoints`): the 9.5 M-point waterfall (`waterfall_points.vdb`, 157 MB, Cd / v / id) and the light
 * `sphere_points.vdb`. Colour by `Cd`, by speed `|v|`, by height or one colour; point size; density 10 / 50 / 100 %
 * (a prefix of `vdbPointRenderData`'s prefix order, so a change is only `VDBPoints.pointCount`). Public API only.
 *
 * G14b: `?source=wvdb` streams the same points from a `.wvdb` bake instead (`vdbToWvdb` with point grids,
 * `pnpm fixtures:points-wvdb` writes `fixtures/generated/<model>.wvdb`): `WvdbStreamReader` decodes each page as it
 * arrives and `VDBPoints.fromWvdbGrid` / `addWvdbLevel` draw every point that has arrived, so the coarse LOD
 * (every 64th point) shows first and fills in to the full cloud. `?stream=<KiB>` feeds the reader that many KiB per
 * frame (a slow network on a local server).
 *
 * G14b-a: without a `.wvdb` file (the hosted site ships `sphere_points.vdb` but never a bake) the page bakes the sphere
 * itself: `bake-worker.ts` runs `vdbToWvdb` on the `.vdb` (the bake script's defaults, so the same bytes) and the page
 * streams the result through the same reader. `?bake=1` bakes in the page even when the file exists (a test of that
 * path). The waterfall is never baked in the page.
 *
 * Query (with the shell's `presentation`, `still`, `panel`, `gallery`): `?model=sphere|waterfall`, `?source=vdb|wvdb`,
 * `?color=cd|velocity|height|uniform`, `?density=10|50|100`, `?size=<multiplier>`, `?glow=1`, `?view=x,y,z` (camera
 * direction), `?stream=<KiB per frame>`, `?bake=1`. The waterfall is never fetched until it is picked (or asked for with
 * `?model=waterfall`).
 */
import "../webgpu-gate.js";
import { fixtureUrl, HOSTED } from "../assets.js";
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { VDBPoints, type VDBTslNode } from "@pmndrs/vdb/three";
import { WvdbStreamReader, type WvdbPointsGridHeader, type WvdbPointsLevel } from "@pmndrs/vdb/tools";
import { MiB, createViewer, errorText, mountShowcase, params, probe } from "../showcase-shell.js";
import type { BakeMessage } from "./bake-worker.js";
import type { DecodeMessage, DecodedPoints } from "./decode-worker.js";

const ui = mountShowcase({
  number: "14",
  title: "Points",
  blurb:
    "OpenVDB point grids decoded by our own parser, off the main thread and drawn as one instanced sprite.",
  stateKey: "__DEMO14__",
});
const state = ui.state;

interface ModelDef {
  id: "sphere" | "waterfall";
  label: string;
  url: string;
  /** The `.wvdb` bake of the same file (G14b; local only, `pnpm fixtures:points-wvdb`). */
  wvdb: string;
  /** Without that file, bake the `.vdb` to `.wvdb` in a worker (G14b-a; the light sphere only). */
  bakeInPage: boolean;
  mb: number;
  /** Longest side in scene units. */
  size: number;
}
const MODELS: ModelDef[] = [
  {
    id: "sphere",
    label: "sphere_points (9.8 K)",
    url: fixtureUrl("vdb-samples/sphere_points.vdb"),
    wvdb: fixtureUrl("generated/sphere_points.wvdb"),
    bakeInPage: true,
    mb: 0.14,
    size: 4,
  },
  {
    id: "waterfall",
    label: "waterfall (9.5 M, 157 MB)",
    url: fixtureUrl("vdb-samples/waterfall_points.vdb"),
    wvdb: fixtureUrl("generated/waterfall_points.wvdb"),
    bakeInPage: false,
    mb: 157,
    size: 10,
  },
];
type Source = "vdb" | "wvdb";

type ColorMode = "cd" | "velocity" | "height" | "uniform";
const COLOR_LABEL: Record<ColorMode, string> = { cd: "Cd attribute", velocity: "speed |v|", height: "height", uniform: "one colour" };
type Density = "10" | "50" | "100";

/** Colour ramps in linear RGB (stops evenly spaced). */
const SPEED_RAMP = [
  [0.004, 0.012, 0.06],
  [0.01, 0.12, 0.45],
  [0.05, 0.55, 0.95],
  [0.55, 0.9, 1.0],
  [1.0, 1.0, 1.0],
] as const;
const HEIGHT_RAMP = [
  [0.02, 0.03, 0.12],
  [0.12, 0.08, 0.5],
  [0.75, 0.18, 0.35],
  [1.0, 0.62, 0.18],
  [1.0, 0.95, 0.75],
] as const;
const UNIFORM = [0.75, 0.85, 1.0] as const;

function ramp(stops: readonly (readonly number[])[], t: number, out: Float32Array, o: number): void {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i]!;
  const b = stops[i + 1]!;
  out[o] = a[0]! + (b[0]! - a[0]!) * f;
  out[o + 1] = a[1]! + (b[1]! - a[1]!) * f;
  out[o + 2] = a[2]! + (b[2]! - a[2]!) * f;
}

function decode(url: string, progress: (text: string, f: number | null) => void): Promise<DecodedPoints> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./decode-worker.ts", import.meta.url), { type: "module" });
    const t0 = performance.now();
    const secs = (): string => `${((performance.now() - t0) / 1000).toFixed(1)} s`;
    worker.onmessage = (e: MessageEvent<DecodeMessage>) => {
      const m = e.data;
      if (m.type === "progress") {
        if (m.stage === "download") progress(`downloading ${(m.received / 1048576).toFixed(0)}${m.total ? ` / ${(m.total / 1048576).toFixed(0)}` : ""} MB…`, m.total ? m.received / m.total : null);
        else if (m.stage === "parse") progress(`parsing the .vdb (our parser, in a worker) · ${secs()}`, null);
        else if (m.stage === "decode") progress(`decoding ${m.total.toLocaleString()} points + attributes · ${secs()}`, m.total ? m.done / m.total : null);
        else progress(`ordering for subsampling · ${secs()}`, m.total ? m.done / m.total : null);
      } else if (m.type === "done") {
        worker.terminate();
        resolve(m.result);
      } else {
        worker.terminate();
        reject(new Error(m.message));
      }
    };
    worker.onerror = (e) => {
      worker.terminate();
      reject(new Error(`decode worker: ${e.message}`));
    };
    worker.postMessage({ url });
  });
}

/** Bakes the `.vdb` at `url` to `.wvdb` bytes in a worker (G14b-a). */
function bake(url: string, fileName: string, progress: (text: string, f: number | null) => void): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./bake-worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<BakeMessage>) => {
      const m = e.data;
      if (m.type === "progress") progress(m.stage === "download" ? "downloading the .vdb…" : "baking .wvdb in a worker (vdbToWvdb)…", null);
      else {
        worker.terminate();
        if (m.type === "done") resolve(m.bytes);
        else reject(new Error(m.message));
      }
    };
    worker.onerror = (e) => {
      worker.terminate();
      reject(new Error(`bake worker: ${e.message}`));
    };
    worker.postMessage({ url, fileName });
  });
}

/** Feeds `body` in pieces of at most `kib` KiB, one per rendered frame (0: as the network delivers). */
async function* paced(body: ReadableStream<Uint8Array>, kib: number, nextFrame: () => Promise<void>): AsyncGenerator<Uint8Array> {
  const reader = body.getReader();
  const step = Math.max(1, Math.round(kib * 1024));
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    if (!(kib > 0)) {
      yield value;
      continue;
    }
    for (let at = 0; at < value.byteLength; at += step) {
      yield value.subarray(at, Math.min(value.byteLength, at + step));
      await nextFrame();
    }
  }
}

async function run(): Promise<void> {
  // The hosted site never ships a `.wvdb` bake (examples/assets.manifest.json excludes generated/): don't probe for one.
  const forceBake = params.get("bake") === "1";
  const probed = await Promise.all(
    MODELS.map(async (m) => {
      const vdb = await probe(m.url);
      const wvdbFile = !HOSTED && !forceBake && (await probe(m.wvdb));
      return { m, vdb, wvdbFile, wvdb: wvdbFile || (vdb && m.bakeInPage) };
    }),
  );
  const available = probed.filter((p) => p.vdb || p.wvdb).map((p) => p.m);
  const hasSource = (m: ModelDef, s: Source): boolean => probed.some((p) => p.m === m && p[s]);
  const hasWvdbFile = (m: ModelDef): boolean => probed.some((p) => p.m === m && p.wvdbFile);
  if (available.length === 0) throw new Error("No point fixtures found: fixtures/vdb-samples/sphere_points.vdb (from a mjurczyk/openvdb clone) or waterfall_points.vdb (pnpm fixtures:vdb-samples).");
  const missing = MODELS.filter((m) => !available.includes(m));
  if (missing.length) ui.note(`Not shown (fixture missing): ${missing.map((m) => m.url.split("/").pop()).join(", ")}.`);

  const viewer = await createViewer(ui, { fov: 40, near: 0.05, far: 400, exposure: 1, motion: "orbit", speed: 0.06 });
  const { scene, camera, orbit, content } = viewer;
  // Night backdrop: a soft vertical gradient by view elevation (no assets).
  scene.backgroundNode = TSL.mix(TSL.color(0x1a2233), TSL.color(0x05070c), TSL.smoothstep(-0.2, 0.7, (TSL.normalWorld as VDBTslNode).y));
  orbit.minDistance = 1;
  orbit.maxDistance = 60;

  const controls = {
    model: (params.get("model") as ModelDef["id"] | null) ?? "sphere",
    source: (params.get("source") === "wvdb" ? "wvdb" : "vdb") as Source,
    stream: Number(params.get("stream") ?? 0),
    color: (params.get("color") as ColorMode | null) ?? null,
    density: (params.get("density") as Density | null) ?? "100",
    size: Number(params.get("size") ?? 1),
    glow: params.get("glow") === "1",
  };
  if (!available.some((m) => m.id === controls.model)) controls.model = available[0]!.id;
  const sourceOf = (m: ModelDef): Source => (hasSource(m, controls.source) ? controls.source : hasSource(m, "vdb") ? "vdb" : "wvdb");
  if (!["10", "50", "100"].includes(controls.density)) controls.density = "100";
  if (!(controls.size > 0)) controls.size = 1;

  interface Loaded {
    def: ModelDef;
    data: DecodedPoints;
    points: VDBPoints;
    colors: Float32Array;
    group: THREE.Group;
  }
  /** A `.wvdb` stream (G14b): the points fill in as pages arrive; colour is the file's (`Cd`) or the material's. */
  interface Streamed {
    def: ModelDef;
    grid: WvdbPointsGridHeader;
    points: VDBPoints;
    group: THREE.Group;
  }
  let loaded: Loaded | null = null;
  let streamed: Streamed | null = null;
  /** Bumped by every load, so an old stream stops writing when another model or source is picked. */
  let generation = 0;
  const cache = new Map<string, DecodedPoints>();

  const hasMode = (data: DecodedPoints, mode: ColorMode): boolean => (mode === "cd" ? !!data.data.colors : mode === "velocity" ? !!data.speed : true);

  function writeColors(l: Loaded, mode: ColorMode): void {
    const { data: decoded, colors } = l;
    const data = decoded.data;
    const n = data.count;
    if (mode === "cd" && data.colors) colors.set(data.colors);
    else if (mode === "velocity" && decoded.speed) {
      const [lo, hi] = decoded.speedRange;
      const k = 1 / (hi - lo);
      for (let i = 0; i < n; i++) ramp(SPEED_RAMP, (decoded.speed[i]! - lo) * k, colors, i * 3);
    } else if (mode === "height") {
      const y0 = data.bounds?.min[1] ?? 0;
      const k = 1 / Math.max(1e-9, (data.bounds?.max[1] ?? 1) - y0);
      for (let i = 0; i < n; i++) ramp(HEIGHT_RAMP, (data.positions[i * 3 + 1]! - y0) * k, colors, i * 3);
    } else {
      for (let i = 0; i < n; i++) colors.set(UNIFORM, i * 3);
    }
    l.points.colorAttribute!.needsUpdate = true;
    state.info.color = mode;
  }

  /** Instance count and point diameter for the density; size multiplies the default (half the spacing). */
  function applyDensity(l: Loaded): void {
    const { prefix, spacing, count: all } = l.data.data;
    // prefix[k]: the first k tenths of the prefix order (prefix[1] every 10th point, prefix[5] every 2nd).
    const count = controls.density === "10" ? prefix![1]! : controls.density === "50" ? prefix![5]! : all;
    l.points.pointCount = count;
    const fraction = count / Math.max(1, all);
    l.points.size = spacing * Math.cbrt(1 / fraction) * 0.5 * controls.size;
    state.info.drawn = count;
    state.info.density = controls.density;
  }

  function applyGlow(l: { points: VDBPoints }): void {
    const m = l.points.material;
    m.blending = controls.glow ? THREE.AdditiveBlending : THREE.NormalBlending;
    m.transparent = controls.glow;
    m.depthWrite = !controls.glow;
    // Additive: dim each sprite (the colour multiplies Cd), denser clouds glow brighter. Not opacity: the disc is alpha-tested.
    const dim = controls.glow ? Math.min(1, 0.35 * Math.sqrt(2e5 / Math.max(1, l.points.pointCount))) : 1;
    m.color.setScalar(dim);
    m.needsUpdate = true;
    state.info.glow = controls.glow;
  }

  /** The caption describes the model on screen, not a fixed one. */
  function setBlurb(def: ModelDef, data: DecodedPoints): void {
    const text =
      def.id === "waterfall"
        ? `all ${(data.data.count / 1e6).toFixed(1)} million waterfall particles with their colour and velocity attributes`
        : `the ${data.data.count.toLocaleString("en-US")} points of the OpenVDB sphere_points sample${data.attributes.length ? ` with their ${data.attributes.join(", ")} attributes` : ""}`;
    const p = ui.card.querySelector("p");
    if (p) p.textContent = `OpenVDB point grids decoded by our own parser, off the main thread and drawn as one instanced sprite: ${text}.`;
  }

  /** Stand a cloud's box on the floor of the view: longest side `def.size`, centred. Returns the scale. */
  function place(points: VDBPoints, def: ModelDef, lo: readonly number[], hi: readonly number[]): number {
    const min = new THREE.Vector3(...(lo as [number, number, number]));
    const max = new THREE.Vector3(...(hi as [number, number, number]));
    const size = max.clone().sub(min);
    const s = def.size / Math.max(size.x, size.y, size.z);
    points.scale.setScalar(s);
    points.position.copy(min.clone().add(max).multiplyScalar(-0.5 * s));
    return s;
  }

  /** A three-quarter view from slightly above, aimed halfway between the box centre and the points' centroid. */
  function frame(points: VDBPoints, def: ModelDef, boxSize: number, positions: Float32Array, n: number): void {
    const radius = (boxSize * points.scale.x) / 2;
    const dist = (radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2))) * (def.id === "sphere" ? 0.82 : 0.6);
    const centroid = new THREE.Vector3();
    for (let i = 0; i < n; i++) centroid.add(new THREE.Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]));
    centroid.divideScalar(Math.max(1, n)).applyMatrix4(points.matrixWorld.compose(points.position, points.quaternion, points.scale));
    centroid.multiplyScalar(0.5); // halfway between the box centre (the origin) and the centroid
    orbit.target.copy(centroid);
    const dir = new THREE.Vector3(...((params.get("view") ?? "-0.6,0.25,1").split(",").map(Number) as [number, number, number]));
    camera.position.copy(dir.normalize().multiplyScalar(dist).add(centroid));
    camera.lookAt(orbit.target);
    viewer.motion.rebase();
  }

  function unload(): void {
    for (const l of [loaded, streamed]) {
      if (!l) continue;
      content.remove(l.group);
      l.points.dispose();
    }
    loaded = null;
    streamed = null;
  }

  function markReady(): void {
    state.loading = false;
    const from = state.frames;
    const wait = (): void => {
      if (state.frames >= from + 3 && !state.loading) state.ready = true;
      else requestAnimationFrame(wait);
    };
    wait();
  }

  /** The `.wvdb` path (G14b): stream, decode page by page, draw what has arrived. */
  async function streamModel(def: ModelDef, gen: number): Promise<void> {
    const name = def.label.split(" ")[0];
    let body: ReadableStream<Uint8Array>;
    let total: number | null;
    let fnv1a: number | null = null;
    // G14b-a: the bake's file when there is one, else bake the `.vdb` in a worker and stream those bytes.
    const from: "file" | "page-bake" = hasWvdbFile(def) ? "file" : "page-bake";
    if (from === "file") {
      ui.status(`${name}: connecting…`, null);
      const res = await fetch(def.wvdb);
      if (!res.ok || !res.body) throw new Error(`fetch ${def.wvdb}: ${res.status}`);
      body = res.body;
      total = Number(res.headers.get("content-length")) || null;
    } else {
      const bytes = await bake(def.url, `${def.url.split("/").pop()}`, (t, f) => ui.status(`${name}: ${t}`, f));
      if (gen !== generation) return;
      body = new Blob([bytes as Uint8Array<ArrayBuffer>]).stream();
      total = bytes.byteLength;
      // FNV-1a of the baked bytes: the e2e test compares them with the bake script's file.
      fnv1a = 0x811c9dc5;
      for (const b of bytes) fnv1a = Math.imul(fnv1a ^ b, 0x01000193) >>> 0;
    }
    const reader = new WvdbStreamReader({ partialLods: true });
    const stream = { from, fnv1a, total, received: 0, events: 0, firstDraw: null as { bytes: number; points: number } | null, framesBeforeEnd: 0, lods: [] as number[], done: false };
    state.info.stream = stream;
    let s: Streamed | null = null;
    let gridIndex = -1;
    let framed = false;
    const t0 = performance.now();
    /** Resolves once the viewer has presented a frame after this call (the pacing of `?stream`). */
    const nextFrame = (): Promise<void> =>
      new Promise((resolve) => {
        const from = state.frames;
        const poll = (): void => {
          if (state.frames > from || state.error) resolve();
          else requestAnimationFrame(poll);
        };
        requestAnimationFrame(poll);
      });
    let drawnFrom = -1;
    for await (const piece of paced(body, controls.stream, nextFrame)) {
      if (gen !== generation) return; // another model or source was picked
      // Frames presented with some points while bytes were still to come: the coarse LOD showed before the download ended.
      if (drawnFrom >= 0) stream.framesBeforeEnd = state.frames - drawnFrom;
      stream.received += piece.byteLength;
      for (const e of reader.push(piece)) {
        if (!s) {
          const header = reader.header!;
          gridIndex = header.grids.findIndex((g) => g.type === "points");
          if (gridIndex < 0) throw new Error(`${def.wvdb} has no points grid`);
          const grid = header.grids[gridIndex] as WvdbPointsGridHeader;
          const points = VDBPoints.fromWvdbGrid(grid);
          const group = new THREE.Group();
          group.add(points);
          content.add(group);
          s = { def, grid, points, group };
          streamed = s;
          place(points, def, grid.bbox?.[0] ?? [0, 0, 0], grid.bbox?.[1] ?? [1, 1, 1]);
          // Cd multiplies the material colour; a file without colours draws in the demo's one colour.
          const tint = grid.colors ? [1, 1, 1] : UNIFORM;
          points.material.color.setRGB(tint[0]!, tint[1]!, tint[2]!);
          applyGlow(s);
          state.info.count = grid.count;
          state.info.attributes = grid.colors ? ["Cd"] : [];
          colorRow.show(false);
          densityRow.show(false);
        }
        const level = e.levels[gridIndex] as WvdbPointsLevel;
        s.points.addWvdbLevel(level);
        s.points.size = s.points.spacing * 0.5 * controls.size;
        stream.events++;
        stream.lods[level.lod] = level.pointsDecoded;
        if (!stream.firstDraw && s.points.pointCount > 0) {
          stream.firstDraw = { bytes: stream.received, points: s.points.pointCount };
          drawnFrom = state.frames;
        }
        if (!framed && level.lod === 0) {
          framed = true;
          const b = s.grid.bbox;
          const box = b ? Math.hypot(b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]) : 1;
          frame(s.points, def, box, level.positions, level.pointsDecoded);
        }
        state.info.drawn = s.points.pointCount;
        ui.status(
          `${def.label.split(" ")[0]}: streaming .wvdb · LOD ${level.lod} · ${s.points.pointCount.toLocaleString()} / ${s.grid.count.toLocaleString()} points`,
          total ? stream.received / total : null,
        );
      }
    }
    reader.end();
    stream.done = true;
    state.info.streamMs = Math.round(performance.now() - t0);
    ui.status("");
    const p = ui.card.querySelector("p");
    if (p) p.textContent = `OpenVDB point grids streamed from a .wvdb bake${from === "page-bake" ? " (baked in this page by a worker)" : ""}: ${s?.grid.count.toLocaleString("en-US") ?? 0} points arrive coarse first (every 64th, then every 8th, then all) and draw as they decode.`;
    markReady();
  }

  async function loadModel(id: ModelDef["id"]): Promise<void> {
    const def = available.find((m) => m.id === id)!;
    const gen = ++generation;
    state.ready = false;
    state.loading = true;
    controls.model = id;
    state.info.model = id;
    const source = sourceOf(def);
    state.info.source = source;
    sourceRow.options(sourceOptions(def));
    sourceRow.set(source);
    if (source === "wvdb") {
      unload();
      await streamModel(def, gen);
      return;
    }
    colorRow.show(true);
    densityRow.show(true);
    let data = cache.get(id);
    if (!data) {
      data = await decode(def.url, (t, f) => ui.status(`${def.label.split(" ")[0]}: ${t}`, f));
      cache.set(id, data);
    }
    if (gen !== generation) return;
    ui.status("uploading to the GPU…", null);
    unload();
    const render = data.data;
    const colors = new Float32Array(render.count * 3);
    const points = new VDBPoints({ positions: render.positions, colors, count: render.count, spacing: render.spacing });
    const lo = render.bounds?.min ?? [0, 0, 0];
    const hi = render.bounds?.max ?? [1, 1, 1];
    place(points, def, lo, hi);
    const group = new THREE.Group();
    group.add(points);
    content.add(group);
    loaded = { def, data, points, colors, group };
    const mode = controls.color && hasMode(data, controls.color) ? controls.color : render.colors ? "cd" : "height";
    controls.color = mode;
    colorRow.options(colorOptions(data));
    colorRow.set(mode);
    writeColors(loaded, mode);
    applyDensity(loaded);
    applyGlow(loaded);
    // Frame the bounding sphere. Aim at the cloud's centroid (the 10% prefix is an even sample), not its box centre:
    // a waterfall's box is mostly air.
    frame(points, def, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), render.positions, render.prefix![1]!);
    ui.status("");
    setBlurb(def, data);
    state.info.count = render.count;
    state.info.attributes = data.attributes;
    markReady();
  }

  // --- the control strip -------------------------------------------------------------------------------------
  const panel = ui.controls;
  const colorOptions = (data: DecodedPoints | null) =>
    (Object.keys(COLOR_LABEL) as ColorMode[]).filter((m) => !data || hasMode(data, m)).map((m) => ({ value: m, label: COLOR_LABEL[m] }));
  panel.select<ModelDef["id"]>("model", "model", available.map((m) => ({ value: m.id, label: m.label })), controls.model, (v) => {
    loadModel(v).catch((err: unknown) => ui.fail(errorText(err)));
  });
  const SOURCE_LABEL: Record<Source, string> = { vdb: ".vdb (decode in a worker)", wvdb: ".wvdb (stream LODs)" };
  const sourceOptions = (m: ModelDef) =>
    (["vdb", "wvdb"] as Source[])
      .filter((s) => hasSource(m, s))
      .map((s) => ({ value: s, label: s === "wvdb" && !hasWvdbFile(m) ? ".wvdb (bake in a worker, stream LODs)" : SOURCE_LABEL[s] }));
  const sourceRow = panel.select<Source>("source", "source", sourceOptions(available.find((m) => m.id === controls.model)!), controls.source, (v) => {
    controls.source = v;
    loadModel(controls.model).catch((err: unknown) => ui.fail(errorText(err)));
  });
  const colorRow = panel.select<ColorMode>("color", "colour by", colorOptions(null), controls.color ?? "cd", (v) => {
    controls.color = v;
    if (loaded) writeColors(loaded, v);
  });
  panel.range("size", "point size", 0.25, 3, 0.05, controls.size, (v) => {
    controls.size = v;
    if (loaded) applyDensity(loaded);
    if (streamed) streamed.points.size = streamed.points.spacing * 0.5 * v;
  }, (v) => `${v.toFixed(2)}×`);
  const densityRow = panel.select<Density>("density", "density", [
    { value: "10", label: "10 % (every 10th)" },
    { value: "50", label: "50 % (every 2nd)" },
    { value: "100", label: "100 % (all points)" },
  ], controls.density, (v) => {
    controls.density = v;
    if (loaded) {
      applyDensity(loaded);
      applyGlow(loaded);
    }
  });
  panel.checkbox("glow", "glow (additive)", controls.glow, (v) => {
    controls.glow = v;
    if (loaded) applyGlow(loaded);
    if (streamed) applyGlow(streamed);
  });

  viewer.start(undefined, () => {
    if (streamed) {
      const st = state.info.stream as { received: number; total: number | null };
      return (
        `${streamed.grid.count.toLocaleString()} points (.wvdb, ${streamed.grid.colors ? "Cd" : "positions only"}) · drawing ${streamed.points.pointCount.toLocaleString()}\n` +
        `${MiB(st.received)}${st.total ? ` of ${MiB(st.total)}` : ""} received · ${streamed.grid.lods.length} LODs, coarse first`
      );
    }
    if (!loaded) return "decoding…";
    const d = loaded.data;
    const drawn = loaded.points.pointCount;
    const gpu = d.data.count * 24;
    return (
      `${d.data.count.toLocaleString()} points (${d.attributes.join(", ") || "positions only"}) · drawing ${drawn.toLocaleString()}\n` +
      `${MiB(d.fileBytes)} .vdb → parsed ${(d.ms.parse / 1000).toFixed(1)} s, decoded ${(d.ms.decode / 1000).toFixed(1)} s · ${MiB(gpu)} on the GPU`
    );
  });
  (window as unknown as { __DEMO14_API__: unknown }).__DEMO14_API__ = viewer.api;
  await loadModel(controls.model);
}

run().catch((err: unknown) => ui.fail(errorText(err)));
