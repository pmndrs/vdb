/**
 * K4.22a-c7 harness: a partial grid's LODs on raw WebGPU against their CPU twins (tools internal).
 *
 * 1. **Pyramid**: `vdbCreateBoxPyramid` with the internal `partial` option (the kernels a partial sparse source builds),
 *    its fallback set by `vdbBoxPyramidSetFallback`, against `nvdbPartialBoxPyramidCpu` (+ three's f16 rounding,
 *    `vdbPyramidHalfBits`), texel for texel on the base and the mip atlas (≤ 1 f16 ulp, as K3.2a's plain pyramid).
 * 3. **Node averages**: `vdbSrcDensity` of a partial `'node-average'` source at lods 1.5, 3, 4.5, 7 against
 *    `nvdbPartialNodeLodCpu` (leaf taps on missing leaves read the preview at the leaf's centre).
 * 2. **HDDA skip**: `vdbSrcSkipSpan` of a partial source (`lod: 'none'`: level 0, the 2x2x2 block; `'node-average'` at
 *    lod 1: the dilated 3x3x3 block) against `nvdbPartialSkipEmptyCpu`, rays in the volume's uvw box, cutoffs 0, 0.5, 1.5.
 *
 * Grids (`k4-partial-grids.ts`): a FLOAT full grid at voxel 0.5 and its FpN quantization, a FLOAT preview at voxel 1
 * holding 2 + the field (a value says which grid it came from). Steps: no fallback, `arrived` 0, a quarter of the
 * leaves, mid-leaf at half, past the last leaf. Stream-free: the full images are whole in the pool, only `arrived`
 * moves (the rule never reads the leaves past it).
 *
 * Query: `?mutate=` one of {@link PATCHES} (each must fail the probe). Results: `window.__VDB_K4_PARTIAL_LOD__`
 * (e2e/k4-partial-lod.spec.ts).
 */
import { VDBGridPool, vdbCreateBoxPyramid } from "@pmndrs/vdb";
import { vdbBoxPyramidSetFallback, vdbSparseSetFallback, vdbSparseSource, type VDBBoxPyramidInternalOptions, type VDBSparseSource } from "../../../packages/vdb/src/core/internal.js";
import { indexBBox, nvdbPartialBoxPyramidCpu, nvdbPartialNodeLodCpu, nvdbPartialSkipEmptyCpu, vdbPyramidHalfBits } from "../../../packages/vdb/src/tools/internal.js";
import { installWgslPatch, type VDBWgslPatches } from "./wgsl-patch.js";
import { leafStarts, partialGrids } from "./k4-partial-grids.js";

type Vec3 = [number, number, number];

interface Compare {
  texels: number;
  over: number;
  maxUlp: number;
  /** Texels whose twin value is >= 1.5 (only the preview, 2 + the field, gives those). */
  preview: number;
  firstBad?: unknown;
}

interface PyramidStep {
  volume: string;
  pyramidMax: number;
  step: string;
  rebuilt: boolean;
  base: Compare;
  atlas: Compare | null;
}

interface SkipStep {
  volume: string;
  lod: string;
  step: string;
  rays: number;
  over: number;
  /** Rays whose span start differs from the plain skip's (the missing-leaf rule moved it). */
  moved: number;
  firstBad?: unknown;
}

interface Result {
  done: boolean;
  error?: string;
  adapter?: string;
  mutate: string | null;
  pyramid: PyramidStep[];
  skip: SkipStep[];
  uncaptured: string[];
}

declare global {
  interface Window {
    __VDB_K4_PARTIAL_LOD__?: Result;
  }
}

const params = new URLSearchParams(location.search);
const MUTATE = params.get("mutate");
const RAYS = Math.max(64, Number(params.get("rays") ?? 512));
const SLOT = { group: 1, firstBinding: 0 };
const STAGE_COMPUTE = 0x4;
const TYPES = ["float", "fpn"] as const;
const f = Math.fround;

/** GPU-side breaks the probe must catch. */
const PATCHES: VDBWgslPatches = {
  // The pyramid never reads the preview (the K4.22a-c base kernel: stand-ins, here the full leaves).
  "wgsl-pyr-never": ["if pyr.fbGrid != 4294967295u {", "if false {"],
  // A leaf starting exactly at `arrived` counts as in.
  "wgsl-pyr-compare": ["if l != 0u && l >= pyr.fbArrived {", "if l != 0u && l > pyr.fbArrived {"],
  // Tiles count as missing (the address-0 test dropped).
  "wgsl-pyr-tile": ["if l != 0u && l >= pyr.fbArrived {", "if l >= pyr.fbArrived {"],
  // The preview read at the full grid's index position (no world round trip).
  "wgsl-pyr-affine": ["vdbSample(&f, vdbWorldToIndex(pyr.fbGrid, vdbIndexToWorld(pyr.grid, vec3f(ijk))))", "vdbSample(&f, vec3f(ijk))"],
  // The skip ignores missing leaves (the K3.2 bound: the stand-ins' statistics).
  "wgsl-skip-never": ["        if missing {\n            b = 1e30;", "        if false {\n            b = 1e30;"],
  // The skip checks only the cell's own leaf, not the +x/+y/+z neighbours its trilinear taps reach.
  "wgsl-skip-near": ["let n = select(8u, 27u, dilate != 0u);", "let n = select(1u, 27u, dilate != 0u);"],
  // The dilated skip checks only the 2x2x2 block.
  "wgsl-skip-dilate": ["let n = select(8u, 27u, dilate != 0u);", "let n = select(8u, 8u, dilate != 0u);"],
  // node-average's leaf taps read the stand-ins (no fallback at the leaf level).
  "wgsl-na-never": ["if dim == 8u && fb.x != 0xffffffffu {", "if false {"],
  // The preview read at the leaf's corner instead of its centre.
  "wgsl-na-centre": ["vdbIndexToWorld(g, vec3f(cell) + vec3f(3.5))", "vdbIndexToWorld(g, vec3f(cell))"],
};

const root = document.getElementById("demo-root")!;
const result: Result = { done: false, mutate: MUTATE, pyramid: [], skip: [], uncaptured: [] };
window.__VDB_K4_PARTIAL_LOD__ = result;

function log(text: string, cls = ""): void {
  const p = document.createElement("p");
  p.textContent = text;
  if (cls) p.className = cls;
  root.append(p);
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Reads an r16float 3D texture back (tight rows). */
async function readHalfTexture(device: GPUDevice, texture: GPUTexture): Promise<Uint16Array> {
  const [w, h, d] = [texture.width, texture.height, texture.depthOrArrayLayers];
  const bytesPerRow = Math.ceil((w * 2) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * h * d, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const raw = new Uint16Array(buffer.getMappedRange().slice(0));
  buffer.destroy();
  const out = new Uint16Array(w * h * d);
  const stride = bytesPerRow / 2;
  for (let r = 0; r < h * d; r++) out.set(raw.subarray(r * stride, r * stride + w), r * w);
  return out;
}

const ordered = (h: number) => (h & 0x8000 ? -(h & 0x7fff) : h);

function compare(gpu: Uint16Array, cpu: Float32Array): Compare {
  const c: Compare = { texels: cpu.length, over: 0, maxUlp: 0, preview: 0 };
  for (let i = 0; i < cpu.length; i++) {
    const want = vdbPyramidHalfBits(cpu[i]!);
    const d = Math.abs(ordered(gpu[i]!) - ordered(want));
    if (cpu[i]! >= 1.5) c.preview++;
    if (d > 1) {
      c.over++;
      c.firstBad ??= { index: i, gpu: gpu[i], cpu: cpu[i], want };
    }
    c.maxUlp = Math.max(c.maxUlp, d);
  }
  return c;
}

/** The steps: [name, arrived or null (no fallback)]. */
function stepsOf(image: Uint32Array): [string, number | null][] {
  const starts = leafStarts(image);
  return [
    ["no fallback", null],
    ["arrived 0", 0],
    ["a quarter", starts[starts.length >> 2]!],
    ["mid-leaf", starts[starts.length >> 1]! + 100],
    ["past the end", image.byteLength],
  ];
}

async function pyramids(device: GPUDevice, pool: VDBGridPool, vols: { name: string; id: number; image: Uint32Array }[], previewId: number, preview: Uint32Array): Promise<void> {
  for (const vol of vols) {
    for (const pyramidMax of [16, 7]) {
      const options: VDBBoxPyramidInternalOptions = { pyramidMax, partial: { types: TYPES }, label: `k4-partial-lod ${vol.name}` };
      const pyramid = vdbCreateBoxPyramid(device, pool, vol.id, options);
      for (const [step, arrived] of stepsOf(vol.image)) {
        vdbBoxPyramidSetFallback(pyramid, arrived === null ? null : { grid: previewId, arrived });
        const encoder = device.createCommandEncoder();
        pool.update(encoder);
        const rebuilt = pyramid.update(encoder);
        device.queue.submit([encoder.finish()]);
        const cpu = nvdbPartialBoxPyramidCpu(vol.image, arrived ?? 0, arrived === null ? null : preview, { pyramidMax });
        const base = compare(await readHalfTexture(device, pyramid.base), cpu.data);
        const atlas = pyramid.atlas && cpu.atlas ? compare(await readHalfTexture(device, pyramid.atlas), cpu.atlas.data) : null;
        if (!!pyramid.atlas !== !!cpu.atlas) throw new Error("atlas presence differs between GPU and CPU");
        const s: PyramidStep = { volume: vol.name, pyramidMax, step, rebuilt, base, atlas };
        result.pyramid.push(s);
        const ok = rebuilt && base.over === 0 && (atlas?.over ?? 0) === 0;
        log(`pyramid ${vol.name} @${pyramidMax} ${step}: base ${base.over}/${base.texels} over (max ${base.maxUlp} ulp, ${base.preview} preview texels), atlas ${atlas?.over ?? "—"} over, rebuilt ${rebuilt}`, ok ? "ok" : "fail");
      }
      pyramid.destroy();
    }
  }
}

const SKIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> skipIn: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> skipOut: array<vec4f>;

@compute @workgroup_size(64)
fn csSkip(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&skipIn) / 2u {
        return;
    }
    let a = skipIn[2u * i];
    let b = skipIn[2u * i + 1u];
    let v = bitcast<u32>(a.w);
    let span = vdbSrcSkipSpan(v, a.xyz, b.xyz, 0.0, 1.0, LOD, b.w);
    skipOut[i] = vec4f(span, 0.0, 0.0);
}
`;

async function skipPipeline(device: GPUDevice, source: VDBSparseSource, lod: number) {
  const code = `${source.moduleWgsl(SLOT)}\n${source.wgsl({ slot: SLOT, profile: "march" })}\n${SKIP_WGSL.replace("LOD", lod.toFixed(1))}`;
  device.pushErrorScope("validation");
  const group0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1Layout = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = device.createShaderModule({ code, label: "k4-partial-lod skip" });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] }), compute: { module, entryPoint: "csSkip" } });
  const err = await device.popErrorScope();
  if (err) throw new Error(`skip pipeline: ${err.message}`);
  return { pipeline, group0Layout, group1Layout };
}

interface Ray {
  v: number;
  o: Vec3;
  d: Vec3;
  cutoff: number;
}

async function runSkip(device: GPUDevice, source: VDBSparseSource, probe: Awaited<ReturnType<typeof skipPipeline>>, rays: Ray[]): Promise<Float32Array> {
  const input = new Float32Array(rays.length * 8);
  const u = new Uint32Array(input.buffer);
  rays.forEach((r, i) => {
    input.set([...r.o, 0, ...r.d, r.cutoff], i * 8);
    u[i * 8 + 3] = r.v;
  });
  const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, input);
  const outBytes = rays.length * 16;
  const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  source.pool.update(encoder);
  source.update(encoder);
  const pass = encoder.beginComputePass();
  pass.setPipeline(probe.pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: probe.group0Layout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
  pass.setBindGroup(1, device.createBindGroup({ layout: probe.group1Layout, entries: source.bindEntries(SLOT) }));
  pass.dispatchWorkgroups(Math.ceil(rays.length / 64));
  pass.end();
  encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
  device.queue.submit([encoder.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  return out;
}

/** The ray in the grid's index space as the GPU forms it (`bmin - 0.5 + o * bsize`, `d * bsize`, f32). */
function indexRay(image: Uint32Array, o: Vec3, d: Vec3): { o: Vec3; d: Vec3 } {
  const { min, max } = indexBBox(image);
  const io = [0, 1, 2].map((a) => f(f(f(min[a]!) - 0.5) + f(o[a]! * f(max[a]! - min[a]! + 1)))) as Vec3;
  const id = [0, 1, 2].map((a) => f(d[a]! * f(max[a]! - min[a]! + 1))) as Vec3;
  return { o: io, d: id };
}

async function skips(device: GPUDevice, pool: VDBGridPool, vols: { name: string; id: number; image: Uint32Array }[], previewId: number): Promise<void> {
  for (const [lodName, lod, dilate] of [["none", 0, false], ["node-average", 1, true]] as const) {
    const source = vdbSparseSource(pool, { lod: lodName, types: [...TYPES], partial: true } as Parameters<typeof vdbSparseSource>[1]);
    const slots = vols.map((vol) => source.volume({ density: vol.id }, { image: vol.image }));
    const probe = await skipPipeline(device, source, lod);
    for (let s = 0; s < 5; s++) {
      const r = rng(1000 * s + lod + 7);
      const rays: Ray[] = [];
      for (const slot of slots) {
        for (let i = 0; i < RAYS; i++) {
          const a = [0, 1, 2].map(() => f(-0.05 + 1.1 * r())) as Vec3;
          const b = [0, 1, 2].map(() => f(-0.05 + 1.1 * r())) as Vec3;
          rays.push({ v: slot.v, o: a, d: [f(b[0] - a[0]), f(b[1] - a[1]), f(b[2] - a[2])], cutoff: [0, 0.5, 1.5][i % 3]! });
        }
      }
      const arrivedOf = vols.map((vol) => stepsOf(vol.image)[s]!);
      vols.forEach((vol, k) => vdbSparseSetFallback(source, slots[k]!.v, arrivedOf[k]![1] === null ? null : { grid: previewId, arrived: arrivedOf[k]![1]! }));
      const out = await runSkip(device, source, probe, rays);
      vols.forEach((vol, k) => {
        const [step, arrived] = arrivedOf[k]!;
        const st: SkipStep = { volume: vol.name, lod: lodName, step, rays: 0, over: 0, moved: 0 };
        rays.forEach((ray, i) => {
          if (ray.v !== slots[k]!.v) return;
          st.rays++;
          const { o, d } = indexRay(vol.image, ray.o, ray.d);
          const want = nvdbPartialSkipEmptyCpu(vol.image, arrived ?? vol.image.byteLength, o, d, 0, 1, ray.cutoff, dilate);
          const plain = nvdbPartialSkipEmptyCpu(vol.image, vol.image.byteLength, o, d, 0, 1, ray.cutoff, dilate);
          if (Math.abs(want[0] - plain[0]) > 1e-4) st.moved++;
          const got = [out[4 * i]!, out[4 * i + 1]!];
          const bad = Math.abs(got[0]! - want[0]) > 1e-4 || Math.abs(Math.min(got[1]!, 2) - Math.min(want[1], 2)) > 1e-4;
          if (bad) {
            st.over++;
            st.firstBad ??= { i, got, want, plain, ray, o, d };
          }
        });
        result.skip.push(st);
        log(`skip ${vol.name} ${lodName} ${step}: ${st.over}/${st.rays} over, ${st.moved} moved by missing leaves`, st.over === 0 ? "ok" : "fail");
      });
    }
    source.dispose();
  }
}

const DENSITY_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> denIn: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> denOut: array<vec4f>;

@compute @workgroup_size(64)
fn csDensity(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&denIn) {
        return;
    }
    let a = denIn[i];
    denOut[i] = vec4f(vdbSrcDensity(bitcast<u32>(a.w) & 0xffu, a.xyz, f32(bitcast<u32>(a.w) >> 8u) / 2.0), 0.0, 0.0, 0.0);
}
`;

/** The GPU's level-0 sample position from uvw (`vdbSrcSamplePos`, f32). */
function samplePos(image: Uint32Array, uvw: Vec3): Vec3 {
  const { min, max } = indexBBox(image);
  return [0, 1, 2].map((a) => {
    const lo = f(min[a]!);
    const size = f(max[a]! - min[a]! + 1);
    const x = f(f(lo + f(uvw[a]! * size)) - 0.5);
    return Math.min(Math.max(x, lo), f(lo + size - 1));
  }) as Vec3;
}

/** 3. `'node-average'` density at lods 1.5 (level 0 blended to the leaf averages), 3, 4.5 and 7 against `nvdbPartialNodeLodCpu`. */
async function nodeAverages(device: GPUDevice, pool: VDBGridPool, vols: { name: string; id: number; image: Uint32Array }[], previewId: number, preview: Uint32Array): Promise<void> {
  const source = vdbSparseSource(pool, { lod: "node-average", types: [...TYPES], partial: true } as Parameters<typeof vdbSparseSource>[1]);
  const slots = vols.map((vol) => source.volume({ density: vol.id }, { image: vol.image }));
  const code = `${source.moduleWgsl(SLOT)}\n${source.wgsl({ slot: SLOT, profile: "sample" })}\n${DENSITY_WGSL}`;
  device.pushErrorScope("validation");
  const group0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const group1Layout = device.createBindGroupLayout({ entries: source.layoutEntries(SLOT, STAGE_COMPUTE) });
  const module = device.createShaderModule({ code, label: "k4-partial-lod density" });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
  if (errors.length) throw new Error(`WGSL: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`);
  const pipeline = await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] }), compute: { module, entryPoint: "csDensity" } });
  const err = await device.popErrorScope();
  if (err) throw new Error(`density pipeline: ${err.message}`);
  const LODS = [1.5, 3, 4.5, 7];
  for (let s = 0; s < 5; s++) {
    const r = rng(77 + s);
    const samples: { k: number; uvw: Vec3; lod: number }[] = [];
    vols.forEach((_, k) => {
      for (let i = 0; i < RAYS; i++) samples.push({ k, uvw: [0, 1, 2].map(() => f(r())) as Vec3, lod: LODS[i % LODS.length]! });
    });
    const steps = vols.map((vol) => stepsOf(vol.image)[s]!);
    vols.forEach((_, k) => vdbSparseSetFallback(source, slots[k]!.v, steps[k]![1] === null ? null : { grid: previewId, arrived: steps[k]![1]! }));
    const input = new Float32Array(samples.length * 4);
    const u = new Uint32Array(input.buffer);
    samples.forEach((x, i) => {
      input.set(x.uvw, i * 4);
      u[i * 4 + 3] = slots[x.k]!.v | ((x.lod * 2) << 8);
    });
    const inBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(inBuf, 0, input);
    const outBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    pool.update(encoder);
    source.update(encoder);
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: group0Layout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] }));
    pass.setBindGroup(1, device.createBindGroup({ layout: group1Layout, entries: source.bindEntries(SLOT) }));
    pass.dispatchWorkgroups(Math.ceil(samples.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, input.byteLength);
    device.queue.submit([encoder.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.destroy();
    inBuf.destroy();
    outBuf.destroy();
    vols.forEach((vol, k) => {
      const [step, arrived] = steps[k]!;
      const st: SkipStep = { volume: vol.name, lod: "node-average density", step, rays: 0, over: 0, moved: 0 };
      samples.forEach((x, i) => {
        if (x.k !== k) return;
        st.rays++;
        const p = samplePos(vol.image, x.uvw);
        const want = nvdbPartialNodeLodCpu(vol.image, arrived ?? 0, arrived === null ? null : preview, p, x.lod);
        const plain = nvdbPartialNodeLodCpu(vol.image, 0, null, p, x.lod);
        if (Math.abs(want - plain) > 1e-3) st.moved++;
        const got = out[4 * i]!;
        if (!(Math.abs(got - want) <= 1e-4 * (1 + Math.abs(want)))) {
          st.over++;
          st.firstBad ??= { i, got, want, plain, uvw: x.uvw, lod: x.lod, p };
        }
      });
      result.skip.push(st);
      log(`node-average ${vol.name} ${step}: ${st.over}/${st.rays} over, ${st.moved} moved by missing leaves`, st.over === 0 ? "ok" : "fail");
    });
  }
  source.dispose();
}

async function main(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const info = (adapter as { info?: GPUAdapterInfo }).info;
  result.adapter = info ? `${info.vendor} ${info.architecture} ${info.description}`.trim() : "unknown";
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (e) => result.uncaptured.push((e as GPUUncapturedErrorEvent).error.message));
  const checkPatch = installWgslPatch(device, PATCHES, MUTATE ?? "");
  const grids = partialGrids();
  const pool = await VDBGridPool.create(device, { initialBytes: 4 << 20 });
  const vols = [
    { name: "float", id: pool.add(grids.full), image: grids.full },
    { name: "fpn", id: pool.add(grids.fullFpN), image: grids.fullFpN },
  ];
  const previewId = pool.add(grids.preview);
  pool.flush();
  await pool.settled();
  if (!MUTATE || MUTATE.startsWith("wgsl-pyr")) await pyramids(device, pool, vols, previewId, grids.preview);
  if (!MUTATE || MUTATE.startsWith("wgsl-skip")) await skips(device, pool, vols, previewId);
  if (!MUTATE || MUTATE.startsWith("wgsl-na")) await nodeAverages(device, pool, vols, previewId, grids.preview);
  checkPatch();
  pool.dispose();
}

main()
  .catch((e: unknown) => {
    result.error = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    log(result.error, "fail");
  })
  .finally(() => {
    result.done = true;
  });
