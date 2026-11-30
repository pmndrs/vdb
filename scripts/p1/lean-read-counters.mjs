// P1.16 counters (no timings): pool words one density lookup of the lean reader loads, per accessor cache
// ('leaf', 'lower', 'lowerLeaf'), per init (vdbAccessorInit, vdbAccessorInitUnchecked) and per accessor lifetime
// (a new accessor per lookup, as pmndrs/pathtracer's kernel was built; one per ray). The lookups are the tentative
// collisions of ratio tracking over the brick walk (every collision of the ray, as a transmittance estimate makes
// them), on the pathtracer's three volume scenes rebuilt from our fixtures (its convertVdbFile = smokeDense):
// WDAS quarter / 4, bunny_cloud / 2, its cloud256, plus vdb-smoke and, per grid type, the sphere primitive.
//
//   pnpm build && node --experimental-strip-types scripts/p1/lean-read-counters.mjs [--rays=576] [--out=<file.json>] [--md]
//
// "words" are vdb_load calls; "distinct" counts a word once per lookup (taps in one leaf re-read the same child
// mask word and table entry). The dense grid reads 8 texels per lookup, the pathtracer's atlas 9.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { LeanReadCounter, NvdbFile, indexBBox, majorantWalk, parseVdb, vdbBrickMajorant, vdbBuildFromDense, vdbQuantize, vdbSampleTrilinearCpu } from "../../packages/vdb/dist/tools/internal.js";
import { pathtracerCloud256, rng, smokeDense, toXMajor } from "../../examples/src/harness/p1-smoke.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const arg = (name, dflt) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split("=")[1] ?? dflt;
const RAYS = Number(arg("rays", 576));
const OUT = arg("out", null);
const MD = process.argv.includes("--md");
const fr = Math.fround;

function file(rel) {
  const buf = readFileSync(path.join(ROOT, rel));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function rays(image, count, seed) {
  const { min, max } = indexBBox(image);
  const r = rng(seed);
  const ext = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) + 4;
  return Array.from({ length: count }, () => {
    const target = [0, 1, 2].map((a) => min[a] + r() * (max[a] - min[a]));
    let d = [r() - 0.5, r() - 0.5, r() - 0.5];
    const len = Math.hypot(...d);
    d = d.map((v) => fr(v / len));
    return { o: target.map((v, a) => fr(v - d[a] * ext)), d };
  });
}

/** Per ray, the index-space points ratio tracking samples over the brick walk at extinction `sigma` per unit value. */
function lookups(image, brick, R, sigma, seed) {
  const r = rng(seed);
  return R.map((ray) => {
    const points = [];
    for (const s of majorantWalk(image, brick, ray.o, ray.d, { outside: "zero" })) {
      const m = s.max * sigma;
      if (!(m > 0)) continue;
      let t = s.t0;
      for (;;) {
        t -= Math.log(1 - r()) / m;
        if (t >= s.t1) break;
        points.push([0, 1, 2].map((a) => fr(ray.o[a] + ray.d[a] * t)));
      }
    }
    return points;
  });
}

const CACHES = ["leaf", "lower", "lowerLeaf"];

function count(image, perRay, cache, lifetime, init) {
  const c = new LeanReadCounter(image, { cache, outside: "zero" });
  let n = 0;
  let words = 0;
  let distinct = 0;
  let max = 0;
  let once = 0;
  let wrong = 0;
  for (const points of perRay) {
    let acc = null;
    if (lifetime === "ray" && points.length > 0) {
      c.reset();
      acc = c.accessor(init);
      once = c.counts.table + c.counts.image;
    }
    for (const p of points) {
      c.reset();
      const a = lifetime === "lookup" ? c.accessor(init) : acc;
      const v = c.sample(a, p);
      const k = c.counts;
      n++;
      words += k.table + k.image;
      distinct += k.distinct;
      max = Math.max(max, k.table + k.image);
      if (Math.abs(v - vdbSampleTrilinearCpu(image, p, { outside: "zero" })) > 2e-6 * Math.max(1, Math.abs(v))) wrong++;
    }
  }
  if (wrong > 0) throw new Error(`lean-read-counters: ${wrong} of ${n} samples differ from vdbSampleTrilinearCpu (${cache}, ${lifetime}, ${init})`);
  return { lookups: n, words: words / n, distinct: distinct / n, max, once: lifetime === "ray" ? once : 0 };
}

function scene(name, image, brick, targetDepth, seed) {
  const R = rays(image, RAYS, seed);
  // Extinction for the target mean optical depth of the rays (stratified midpoints over the support chord).
  let depth = 0;
  for (const ray of R) {
    const c = majorantWalk(image, null, ray.o, ray.d, { outside: "zero", mode: "global" })[0];
    if (!c) continue;
    const dt = (c.t1 - c.t0) / 128;
    for (let s = 0; s < 128; s++) depth += vdbSampleTrilinearCpu(image, [0, 1, 2].map((a) => ray.o[a] + ray.d[a] * (c.t0 + (s + 0.5) * dt)), { outside: "zero" }) * dt;
  }
  const sigma = targetDepth / (depth / R.length);
  const perRay = lookups(image, brick, R, sigma, seed + 1);
  const rows = [];
  for (const cache of CACHES) {
    rows.push({ cache, lifetime: "lookup", init: "checked", ...count(image, perRay, cache, "lookup", "checked") });
    rows.push({ cache, lifetime: "lookup", init: "unchecked", ...count(image, perRay, cache, "lookup", "unchecked") });
    rows.push({ cache, lifetime: "ray", init: "checked", ...count(image, perRay, cache, "ray", "checked") });
  }
  const { min, max } = indexBBox(image);
  return { scene: name, dims: [0, 1, 2].map((a) => max[a] - min[a] + 1), rays: R.length, opticalDepth: targetDepth, lookupsPerRay: perRay.reduce((a, p) => a + p.length, 0) / R.length, rows };
}

const report = [];
const dense = (name, d, depth, seed) => {
  const image = vdbBuildFromDense(toXMajor(d.density, d.resolution), d.resolution);
  report.push(scene(name, image, vdbBrickMajorant(image, { align: "pathtracer", resolution: d.resolution }), depth, seed));
};
if (existsSync(path.join(ROOT, "fixtures/wdas/wdas_cloud_quarter.vdb"))) dense("vol-vdb-wdas-cloud (WDAS quarter / 4)", smokeDense(parseVdb(file("fixtures/wdas/wdas_cloud_quarter.vdb")), 4), 5.3, 21);
if (existsSync(path.join(ROOT, "fixtures/vdb-samples/bunny_cloud.vdb"))) dense("vol-vdb-bunny-cloud (bunny_cloud / 2)", smokeDense(parseVdb(file("fixtures/vdb-samples/bunny_cloud.vdb")), 2), 2.82, 23);
dense("vol-cl-cloud256", { density: pathtracerCloud256(), resolution: [256, 256, 256] }, 12.3, 25);
if (existsSync(path.join(ROOT, "fixtures/vdb-samples/smoke.vdb"))) dense("vdb-smoke (smoke / 2)", smokeDense(parseVdb(file("fixtures/vdb-samples/smoke.vdb"))), 3, 27);
if (existsSync(path.join(ROOT, "fixtures/primitives/sphere_fog_float.nvdb"))) {
  const float = NvdbFile.fromArrayBuffer(file("fixtures/primitives/sphere_fog_float.nvdb")).gridImage(0);
  for (const type of ["float", "half", "fp8", "fpn"]) {
    const image = type === "float" ? float : type === "half" ? vdbQuantize(float, "half") : NvdbFile.fromArrayBuffer(file(`fixtures/primitives/sphere_fog_${type}.nvdb`)).gridImage(0);
    report.push(scene(`sphere_fog_${type}`, image, vdbBrickMajorant(image, { outside: "zero" }), 4, 29));
  }
}

const n = (v) => v.toFixed(1);
const label = { lookup: { checked: "new accessor per lookup, vdbAccessorInit", unchecked: "new accessor per lookup, vdbAccessorInitUnchecked" }, ray: { checked: "one accessor per ray" } };
for (const s of report) {
  console.log(`\n${MD ? "### " : ""}${s.scene}: ${s.dims.join(" x ")}, ${s.rays} rays, optical depth ${s.opticalDepth}, ${n(s.lookupsPerRay)} lookups per ray\n`);
  console.log("| accessor | cache | words per lookup | distinct words | most | + once per ray |");
  console.log("|---|---|---:|---:|---:|---:|");
  for (const r of s.rows) console.log(`| ${label[r.lifetime][r.init]} | ${r.cache} | ${n(r.words)} | ${n(r.distinct)} | ${r.max} | ${r.once || ""} |`);
}
if (OUT) writeFileSync(OUT, `${JSON.stringify(report, null, 2)}\n`);
