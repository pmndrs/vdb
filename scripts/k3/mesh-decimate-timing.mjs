/**
 * Issue #71 (K3.7c-b3), the timing half: `vdbLevelSetMeshDecimate` against meshoptimizer's `simplify` on the CPU, on the
 * K3.7c-b compare cases (sphere, torus, box, clipped teapot; the mesher's output in index space, error 0.1 voxel).
 *
 *     pnpm build && node scripts/k3/mesh-decimate-timing.mjs [--rounds=8] [--out=<file.json>]
 *
 * Arms per case, as paired rounds (even rounds in order, odd rounds reversed): ours (`error: 0.1`, defaults), ours with
 * `bound: 'hard'`, meshoptimizer `target_error` 0.1 (`ErrorAbsolute`, `LockBorder` on the clip) and meshoptimizer at our
 * triangle count. Each sample repeats the call until it lasts ≥ 250 ms; the time is `process.cpuUsage()` (user + system)
 * per call, which held within a few % under load where wall time did not (CLAUDE.md trap). D25: name the load.
 * meshoptimizer is a devDependency of packages/vdb (resolved from there); never imported by `src`.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { buildFromVdb, parseVdb, VDB_FLOAT_LEAF_CODEC, vdbBuildFromLeavesDetailed, vdbLevelSetMesh, vdbLevelSetMeshDecimate } from "../../packages/vdb/dist/tools/internal.js";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const arg = (name, fallback) => {
  const a = process.argv.find((s) => s.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : fallback;
};
const ROUNDS = Number(arg("rounds", 8));
const OUT = arg("out", "");
const require = createRequire(path.join(ROOT, "packages/vdb/package.json"));
const { MeshoptSimplifier } = await import(pathToFileURL(require.resolve("meshoptimizer")).href);
await MeshoptSimplifier.ready;

// grids as packages/vdb/test/tools/mesh-measure.ts buildLevelSet (voxel 0.05, band 3)
const VOXEL = 0.05;
function buildLevelSet(sdf, lo, hi, band = 3) {
  const bg = band * VOXEL;
  const leaves = [];
  const tiles = [];
  const a = lo.map((v) => Math.floor(v / 8) * 8);
  const b = hi.map((v) => Math.ceil(v / 8) * 8);
  for (let x = a[0]; x < b[0]; x += 8)
    for (let y = a[1]; y < b[1]; y += 8)
      for (let z = a[2]; z < b[2]; z += 8) {
        const values = new Float32Array(512);
        const valueMask = new Uint32Array(16);
        let active = 0;
        let inside = 0;
        for (let n = 0; n < 512; n++) {
          const d = sdf([x + (n >> 6), y + ((n >> 3) & 7), z + (n & 7)]) * VOXEL;
          values[n] = Math.min(bg, Math.max(-bg, d));
          if (Math.abs(d) < bg) {
            valueMask[n >> 5] |= 1 << (n & 31);
            active++;
          } else if (d < 0) inside++;
        }
        if (active > 0) leaves.push({ origin: [x, y, z], values, valueMask });
        else if (inside === 512) tiles.push({ origin: [x, y, z], dim: 8, value: -bg, active: false });
      }
  return vdbBuildFromLeavesDetailed(leaves, VDB_FLOAT_LEAF_CODEC, { voxelSize: VOXEL, background: bg, gridClass: "LevelSet", tiles }).image;
}
const cases = [
  { name: "sphere", image: buildLevelSet((p) => Math.hypot(p[0] - 3.3, p[1] + 2.6, p[2] - 1.7) - 21.5, [-24, -30, -24], [30, 24, 30]) },
  { name: "torus", image: buildLevelSet((p) => Math.hypot(Math.hypot(p[0], p[2]) - 16, p[1]) - 5.5, [-28, -12, -28], [28, 12, 28]) },
  {
    name: "box",
    image: buildLevelSet(
      (p) => {
        const q = [Math.abs(p[0]) - 12.3, Math.abs(p[1]) - 9.6, Math.abs(p[2]) - 14.4];
        return Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0)) + Math.min(Math.max(q[0], q[1], q[2]), 0);
      },
      [-20, -16, -20],
      [20, 16, 20],
    ),
  },
];
const TEAPOT = path.join(ROOT, "fixtures/vdb-samples/utahteapot.vdb");
if (existsSync(TEAPOT)) {
  const b = readFileSync(TEAPOT);
  const grid = parseVdb(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)).grids.find((g) => g.valueType === "float");
  cases.push({ name: "teapot clip", image: buildFromVdb(grid), bbox: { min: [-480, -80, -48], max: [-420, 72, 48] } });
} else console.log("no fixtures/vdb-samples/utahteapot.vdb: teapot clip skipped");

const EPS = 0.1;
const cpuMs = () => {
  const u = process.cpuUsage();
  return (u.user + u.system) / 1000;
};
/** ms per call (CPU and wall): repeat until a sample lasts ≥ 250 ms of CPU time. */
function sample(fn) {
  let n = 0;
  const c0 = cpuMs();
  const w0 = performance.now();
  do {
    fn();
    n++;
  } while (cpuMs() - c0 < 250);
  return { cpu: (cpuMs() - c0) / n, wall: (performance.now() - w0) / n, calls: n };
}
const q = (a, p) => {
  const s = [...a].sort((x, y) => x - y);
  const at = p * (s.length - 1);
  const lo = Math.floor(at);
  return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (at - lo);
};
const r3 = (x) => Number(x.toPrecision(4));

const report = { at: new Date().toISOString(), host: `${os.cpus()[0]?.model} × ${os.cpus().length}`, node: process.version, meshoptimizer: JSON.parse(readFileSync(path.join(ROOT, "packages/vdb/node_modules/meshoptimizer/package.json"), "utf8")).version, rounds: ROUNDS, loadBefore: os.loadavg().map(r3), cases: [] };
console.log(JSON.stringify({ host: report.host, node: report.node, meshoptimizer: report.meshoptimizer, loadBefore: report.loadBefore, rounds: ROUNDS }));
for (const c of cases) {
  const input = vdbLevelSetMesh(c.image, { space: "index", normals: true, ...(c.bbox ? { bbox: c.bbox } : {}) });
  const flags = c.bbox ? ["ErrorAbsolute", "LockBorder"] : ["ErrorAbsolute"];
  const ours = vdbLevelSetMeshDecimate(c.image, input, { error: EPS });
  const arms = [
    ["ours", () => vdbLevelSetMeshDecimate(c.image, input, { error: EPS })],
    ["ours-hard", () => vdbLevelSetMeshDecimate(c.image, input, { error: EPS, bound: "hard" })],
    ["meshopt-0.1", () => MeshoptSimplifier.simplify(input.indices, input.positions, 3, 0, EPS, flags)],
    ["meshopt-ourCount", () => MeshoptSimplifier.simplify(input.indices, input.positions, 3, ours.triangleCount * 3, 1e6, flags)],
  ];
  const runs = Object.fromEntries(arms.map(([a]) => [a, []]));
  for (let k = 0; k < ROUNDS; k++) for (const [a, fn] of k % 2 === 0 ? arms : [...arms].reverse()) runs[a].push(sample(fn));
  const out = { name: c.name, inputTriangles: input.triangleCount, oursTriangles: ours.triangleCount, arms: {} };
  for (const [a] of arms) {
    const cpu = runs[a].map((s) => s.cpu);
    const ratio = runs[a].map((s, k) => s.cpu / runs["meshopt-0.1"][k].cpu);
    out.arms[a] = { cpuMs: { median: r3(q(cpu, 0.5)), q1: r3(q(cpu, 0.25)), q3: r3(q(cpu, 0.75)) }, wallMsMedian: r3(q(runs[a].map((s) => s.wall), 0.5)), vsMeshopt: { median: r3(q(ratio, 0.5)), q1: r3(q(ratio, 0.25)), q3: r3(q(ratio, 0.75)) }, callsPerSample: runs[a][0].calls };
  }
  report.cases.push(out);
  console.log(JSON.stringify(out));
}
report.loadAfter = os.loadavg().map(r3);
console.log(JSON.stringify({ loadAfter: report.loadAfter }));
if (OUT) writeFileSync(OUT, `${JSON.stringify(report, null, 2)}\n`);
