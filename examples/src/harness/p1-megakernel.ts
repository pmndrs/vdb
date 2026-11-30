/**
 * P1.18 (issue #74): a small megakernel shaped like a path tracer's volume kernel, run with each cache of the lean
 * reader. Results go to `window.__P1_MEGAKERNEL__` for `e2e/p1-megakernel.spec.ts`.
 *
 * The shape is pmndrs/pathtracer's brick megakernel with `volumes.outputs`: one 8 x 8 workgroup per image tile, a
 * path loop that enters the volume code only where the ray crosses the medium (delta tracking over the brick walk,
 * then a shadow ray by ratio tracking at every scattering vertex), ONE accessor per ray segment, declared zero-valued
 * and filled at the first lookup through a pointer, and per-sample outputs kept in private variables and added to an
 * accumulator tail after the path. One dispatch adds one sample.
 *
 * Checks: a pixel whose rays miss the medium holds exactly spp additions of 0.4 (and spp in w); every cache, and every
 * repeat, gives the same accumulator bit for bit (the caches do not change a value, and nothing here is random
 * between runs). That kernel went wrong on Apple Metal in the pathtracer (56 KB of WGSL); this one (18 KB) is right
 * there. It is the regression check of the host pattern, not a reproduction of #74 (docs/archive/handoffs/P1-18.md).
 *
 * Query: `?spp=8&size=128&out=1&acc=segment|lookup&caches=leaf,lower,lowerLeaf&repeat=2`. Fail-before:
 * `?mutate=leaf-key` keys the 'lowerLeaf' module's leaf cache too coarsely, so its `equal-lowerLeaf-*` rows must fail.
 */
import { VDBGridPool, vdbCheckModule, vdbModuleEntries, vdbModuleWgsl } from "@pmndrs/vdb";
import { NvdbFile, vdbBrickMajorant } from "@pmndrs/vdb/tools";

const SLOT = { group: 1, firstBinding: 0 } as const;
const q = new URLSearchParams(location.search);
const SPP = Number(q.get("spp") ?? 8);
const SIZE = Number(q.get("size") ?? 128);
const OUT = q.get("out") !== "0";
const SEG = (q.get("acc") ?? "segment") === "segment";
const CACHES = (q.get("caches") ?? "leaf,lower,lowerLeaf").split(",");
const REPEAT = Number(q.get("repeat") ?? 2);
const EXTENT = Number(q.get("extent") ?? 160);
const MUTATE = q.get("mutate") ?? "";

function kernel(cache: string): string {
  let mod = vdbModuleWgsl({ slot: SLOT, types: ["float"], profile: "majorant", majorant: "brick", outside: "zero", reader: "lean", ...(cache === "leaf" ? {} : { cache: cache as "lower" }) });
  if (MUTATE === "leaf-key" && cache === "lowerLeaf") {
    const find = "any((ijk & vec3i(-8)) != (*acc).lk)";
    if (!mod.includes(find)) throw new Error("mutation leaf-key matched no text");
    mod = mod.replace(find, "any((ijk & vec3i(-16)) != (*acc).lk)");
  } else if (MUTATE !== "" && MUTATE !== "leaf-key") throw new Error(`unknown mutation ${MUTATE}`);
  const acc = SEG ? "    var vacc: VdbAccessor;\n    var vaccOn = false;\n" : "";
  const dens = (p: string) => (SEG ? `densAt(&vacc, &vaccOn, g, ${p})` : `densFresh(g, ${p})`);
  return `${mod}
struct Params { dims: vec4u, g: vec4u, sigma: vec4f }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> accum: array<vec4f>;

var<private> seed: u32;
var<private> oB: vec3f;
var<private> oA: bool;
var<private> oE: f32;
var<private> oT: f32;
var<private> oW: f32;

fn hash(x: u32) -> u32 {
    var h = x;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}
fn rnd() -> f32 {
    seed = seed * 747796405u + 2891336453u;
    let w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return f32((w >> 22u) ^ w) * 2.3283064e-10;
}
fn mx(v: vec3f) -> f32 {
    return max(v.x, max(v.y, v.z));
}
fn densAt(vacc: ptr<function, VdbAccessor>, vaccOn: ptr<function, bool>, g: u32, p: vec3f) -> f32 {
    if !(*vaccOn) {
        *vacc = vdbAccessorInit(g);
        *vaccOn = true;
    }
    return vdbSample(vacc, p);
}
fn densFresh(g: u32, p: vec3f) -> f32 {
    var a = vdbAccessorInit(g);
    return vdbSample(&a, p);
}
struct Ev { t: f32, kind: u32 }
// Delta tracking over the brick walk (one accessor per segment).
fn flight(g: u32, o: vec3f, d: vec3f, tmax: f32, beta: ptr<function, vec3f>) -> Ev {
    var dda = vdbMajorantInit(g, o, d, 0.0, tmax);
${acc}    for (var c = 0u; c < 4096u; c++) {
        let sg = vdbMajorantNext(&dda);
        if !(sg.y > sg.x) {
            break;
        }
        let mu = sg.z * params.sigma.x;
        if !(mu > 0.0) {
            continue;
        }
        var t = sg.x;
        for (var i = 0u; i < 4096u; i++) {
            t += -log(1.0 - rnd()) / mu;
            if t >= sg.y {
                break;
            }
            let st = params.sigma.xyz * ${dens("o + d * t")};
            let ss = st * 0.9;
            let ssMax = mx(ss);
            let ps = ssMax / mu;
            if rnd() < ps {
                *beta = *beta * (ss / ssMax);
                return Ev(t, 1u);
            }
            *beta = *beta * ((vec3f(1.0) - st / mu) / (1.0 - ps));
            if !(mx(*beta) > 0.0) {
                return Ev(t, 2u);
            }
        }
    }
    return Ev(tmax, 0u);
}
// Ratio tracking over the brick walk.
fn trans(g: u32, o: vec3f, d: vec3f, len: f32) -> vec3f {
    var tr = vec3f(1.0);
    var dda = vdbMajorantInit(g, o, d, 0.0, len);
${acc}    for (var c = 0u; c < 4096u; c++) {
        let sg = vdbMajorantNext(&dda);
        if !(sg.y > sg.x) {
            break;
        }
        let mu = sg.z * params.sigma.x;
        if !(mu > 0.0) {
            continue;
        }
        var t = sg.x;
        for (var i = 0u; i < 4096u; i++) {
            t += -log(1.0 - rnd()) / mu;
            if t >= sg.y {
                break;
            }
            tr = tr * (vec3f(1.0) - params.sigma.xyz * ${dens("o + d * t")} / mu);
            if !(mx(tr) > 0.0) {
                return vec3f(0.0);
            }
        }
    }
    return tr;
}
fn shadow(g: u32, o: vec3f, d: vec3f, len: f32) -> vec3f {
    let keep = seed;
    seed = hash(seed ^ 0x9e3779b9u);
    let tr = trans(g, o, d, len);
    seed = keep;
    return tr;
}
// The per-sample outputs of the camera ray (its own random stream).
fn outputs(g: u32, inside: bool, o: vec3f, d: vec3f, len: f32, px: u32, s: u32) {
    oB = vec3f(0.0);
    oA = false;
    oT = 0.0;
    oW = 0.0;
    let keep = seed;
    seed = hash(px ^ 0x5bd1e995u ^ (s * 0x27d4eb2fu));
    var tr = vec3f(1.0);
    if inside {
        tr = tr * trans(g, o, d, len);
    }
    oE = dot(max(tr, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
    seed = keep;
}
fn firstOrders(depth: u32, radiance: vec3f) {
    if depth == 1u && !oA {
        oB = radiance;
        oA = true;
    }
}
fn path(px: vec2u, s: u32) -> vec4f {
    let dims = params.dims;
    let g = params.g.x;
    let pixel = px.y * dims.x + px.x;
    seed = hash(pixel * 9781u + s * 6271u + 1u);
    let jx = rnd();
    let jy = rnd();
    let ext = params.sigma.w;
    var o = vec3f(((f32(px.x) + jx) / f32(dims.x) * 2.0 - 1.0) * ext, ((f32(px.y) + jy) / f32(dims.y) * 2.0 - 1.0) * ext, -80.0);
    var d = vec3f(0.0, 0.0, 1.0);
    // The medium is the box |x|, |y|, |z| <= 56 (the grid's bbox is [-50, 50]).
    var inside = abs(o.x) < 56.0 && abs(o.y) < 56.0;
    var radiance = vec3f(0.0);
    var beta = vec3f(1.0);
    var depth = 0u;
${OUT ? "    outputs(g, inside, o, d, 160.0, pixel, s);\n" : ""}    loop {
        if inside {
            let ev = flight(g, o, d, 160.0, &beta);
            if ev.kind == 2u {
                break;
            }
            if ev.kind == 1u {
                if depth >= params.dims.w {
                    break;
                }
${OUT ? "                firstOrders(depth, radiance);\n" : ""}                depth += 1u;
                let pm = o + d * ev.t;
${OUT ? "                if depth == 1u && oW == 0.0 {\n                    oT = ev.t;\n                    oW = 1.0;\n                }\n" : ""}                let sun = normalize(vec3f(0.3, 0.8, -0.5));
                radiance += beta * vec3f(2.0) * 0.0795775 * shadow(g, pm, sun, 200.0);
                let u = rnd() * 2.0 - 1.0;
                let ph = rnd() * 6.2831853;
                let r = sqrt(max(0.0, 1.0 - u * u));
                d = vec3f(r * cos(ph), r * sin(ph), u);
                o = pm;
                continue;
            }
        }
        radiance += beta * vec3f(0.4);
        break;
    }
${OUT ? "    if !oA {\n        oB = radiance;\n    }\n" : ""}    return vec4f(radiance, 0.0);
}
fn tail(index: u32, n: u32, l: vec3f) {
    accum[n + index] = accum[n + index] + vec4f(oB, oE);
    accum[2u * n + index] = accum[2u * n + index] + vec4f(l * l, oT);
    accum[3u * n + index] = accum[3u * n + index] + vec4f(oW, 0.0, 0.0, 0.0);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let dims = params.dims;
    if id.x >= dims.x || id.y >= dims.y {
        return;
    }
    let l = path(id.xy, dims.z);
    let index = id.y * dims.x + id.x;
    accum[index] = accum[index] + vec4f(l.xyz, 1.0);
${OUT ? "    tail(index, dims.x * dims.y, l.xyz);\n" : ""}}
`;
}

interface Run { cache: string; missBad: number; missTotal: number; blocksBad: number; firstBad: string[]; hash: string; mean: number[]; bytes: number; compileErrors: string[] }
const result: { done: boolean; error?: string; adapter?: string; runs: Run[]; equal: Record<string, boolean | number>; rows: Record<string, { total: number; failed: number; maxDelta: number }>; info: Record<string, unknown> } = { done: false, runs: [], equal: {}, rows: {}, info: { spp: SPP, size: SIZE, out: OUT, seg: SEG } };
(window as unknown as { __P1_MEGAKERNEL__: unknown }).__P1_MEGAKERNEL__ = result;

async function main(): Promise<void> {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no adapter");
  const ai = (adapter as unknown as { info?: Record<string, string> }).info ?? {};
  result.adapter = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(" / ");
  const device = await adapter.requestDevice({ requiredLimits: VDBGridPool.requiredLimits(adapter) });
  const errors: string[] = [];
  device.addEventListener("uncapturederror", (e) => errors.push((e as GPUUncapturedErrorEvent).error.message));
  const file = await fetch("/fixtures/primitives/sphere_fog_float.nvdb");
  const image = NvdbFile.fromArrayBuffer(await file.arrayBuffer()).gridImage(0);
  const pool = await VDBGridPool.create(device, { label: "p1 megakernel" });
  const g = pool.add(image, { label: "sphere", majorant: vdbBrickMajorant(image, { outside: "zero" }) });
  pool.flush();
  await pool.settled();
  const layout0 = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const layout1 = device.createBindGroupLayout({ entries: vdbModuleEntries({ slot: SLOT, visibility: GPUShaderStage.COMPUTE }) });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout0, layout1] });
  const poolGroup = device.createBindGroup({ layout: layout1, entries: [pool.bindGroupEntry(SLOT)] });
  const n = SIZE * SIZE;
  const images: Record<string, Float32Array[]> = {};
  for (const cache of CACHES) {
    const code = kernel(cache);
    const sm = device.createShaderModule({ code });
    const ci = await sm.getCompilationInfo();
    const compileErrors = ci.messages.filter((m) => m.type === "error").map((m) => `${m.lineNum}: ${m.message}`);
    try {
      vdbCheckModule(pool, { slot: SLOT, types: ["float"], profile: "majorant", majorant: "brick", outside: "zero", reader: "lean" });
    } catch (e) {
      compileErrors.push(String(e));
    }
    const pipeline = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module: sm, entryPoint: "main" } });
    images[cache] = [];
    for (let rep = 0; rep < REPEAT; rep++) {
      const params = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const accum = device.createBuffer({ size: n * 16 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const read = device.createBuffer({ size: n * 16 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const group = device.createBindGroup({ layout: layout0, entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: accum } }] });
      for (let s = 0; s < SPP; s++) {
        const p = new ArrayBuffer(48);
        new Uint32Array(p, 0, 8).set([SIZE, SIZE, s, 8, g, 0, 0, 0]);
        new Float32Array(p, 32, 4).set([0.08, 0.08, 0.08, EXTENT]);
        device.queue.writeBuffer(params, 0, p);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.setBindGroup(1, poolGroup);
        pass.dispatchWorkgroups(SIZE / 8, SIZE / 8);
        pass.end();
        device.queue.submit([enc.finish()]);
      }
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(accum, 0, read, 0, n * 16 * 4);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(read.getMappedRange().slice(0));
      read.unmap();
      params.destroy();
      accum.destroy();
      read.destroy();
      images[cache]!.push(data);
      // Rays that miss the medium: spp additions of 0.4 in f32, the sample count in w.
      let expect = 0;
      for (let s = 0; s < SPP; s++) expect = Math.fround(expect + Math.fround(0.4));
      let missBad = 0, missTotal = 0, insideTotal = 0, insideChanged = 0;
      const badBlocks = new Set<number>();
      const firstBad: string[] = [];
      const mean = [0, 0, 0];
      for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
        const i = (y * SIZE + x) * 4;
        for (let c = 0; c < 3; c++) mean[c]! += data[i + c]! / (n * SPP);
        // one pixel of margin around the medium box for the jitter
        const lo = Math.floor(((-56 / EXTENT + 1) / 2) * SIZE) - 1, hi = Math.ceil(((56 / EXTENT + 1) / 2) * SIZE) + 1;
        if (x >= lo && x <= hi && y >= lo && y <= hi) {
          insideTotal++;
          if (data[i] !== expect) insideChanged++;
          continue;
        }
        missTotal++;
        const tailOk = !OUT || (data[n * 4 + i] === expect && data[n * 4 + i + 3] === SPP && data[3 * n * 4 + i] === 0);
        if (data[i] !== expect || data[i + 1] !== expect || data[i + 2] !== expect || data[i + 3] !== SPP || !tailOk) {
          missBad++;
          badBlocks.add((y >> 3) * (SIZE >> 3) + (x >> 3));
          if (firstBad.length < 6) firstBad.push(`(${x},${y}) ${[...data.slice(i, i + 4)].map((v) => v.toFixed(4)).join(" ")} | tail ${OUT ? [...data.slice(n * 4 + i, n * 4 + i + 4)].map((v) => v.toFixed(4)).join(" ") : "-"} (want ${expect.toFixed(4)})`);
        }
      }
      let h = 2166136261;
      const u = new Uint32Array(data.buffer);
      for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i]!, 16777619) >>> 0;
      result.runs.push({ cache, missBad, missTotal, blocksBad: badBlocks.size, firstBad, hash: h.toString(16), mean, bytes: code.length, compileErrors });
      result.rows[`miss-${cache}-${rep}`] = { total: missTotal, failed: missBad, maxDelta: missBad };
      // The medium must have been seen: a third of the pixels over it differ from the background.
      result.rows[`medium-${cache}-${rep}`] = { total: insideTotal, failed: insideChanged * 3 >= insideTotal ? 0 : insideTotal - insideChanged, maxDelta: insideChanged };
    }
  }
  // Every cache (and every repeat) must give the same accumulator, bit for bit.
  const ref = images[CACHES[0]!]![0]!;
  const ru = new Uint32Array(ref.buffer);
  for (const cache of CACHES) images[cache]!.forEach((im, rep) => {
    const u = new Uint32Array(im.buffer);
    let diff = 0;
    for (let i = 0; i < u.length; i++) if (u[i] !== ru[i]) diff++;
    result.equal[`${cache}-${rep}`] = diff;
    result.rows[`equal-${cache}-${rep}`] = { total: u.length, failed: diff, maxDelta: diff };
  });
  result.info.errors = errors;
  pool.dispose();
}
main()
  .catch((e) => {
    result.error = String(e instanceof Error ? e.stack : e);
  })
  .finally(() => {
    result.done = true;
    document.getElementById("demo-root")!.textContent = JSON.stringify({ adapter: result.adapter, error: result.error, runs: result.runs, equal: result.equal }, null, 1);
  });
