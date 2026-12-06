// Issue #7 (the quiet-machine timing pass): paired ABBA rounds of k3-timing arms on installed Chrome headless (the real
// GPU), against a running examples Vite server (start it from a frozen `git archive` copy: Vite serves sources live).
//
//   node scripts/k3/abba-timing.mjs http://127.0.0.1:<port> --configs="key=query;key=query" --arms="a=query;b=query"
//     [--rounds=4] [--frames=30] [--warmup=10] [--size=hd|mid|small] [--out=<file.json>] [--note="..."]
//
// Every config runs every arm once per round, one page load each; even rounds take the arms in order, odd rounds
// reversed (ABBA for two arms). Reported per config and arm: the median and quartiles of the per-round medians of the
// core update's GPU ms (`froxelsMs`, k3-timing's timestamp bracket) and of the frame wall (render → onSubmittedWorkDone),
// and the per-round ratio arm / first arm (< 1: the arm is faster). D25: name the load; it is printed per load.
import { chromium } from "@playwright/test";
import { writeFileSync } from "node:fs";
import os from "node:os";

const [base, ...rest] = process.argv.slice(2);
if (!base || base.startsWith("--")) throw new Error("usage: abba-timing.mjs <base url> --configs=... --arms=...");
const opt = Object.fromEntries(rest.map((a) => a.replace(/^--/, "").split("=")).map(([k, ...v]) => [k, v.length ? v.join("=") : "1"]));
const list = (s) =>
  String(s ?? "")
    .split(";")
    .filter(Boolean)
    .map((e) => [e.slice(0, e.indexOf("=")), e.slice(e.indexOf("=") + 1)]);
const configs = list(opt.configs);
const arms = list(opt.arms);
if (!configs.length || arms.length < 2) throw new Error("need --configs and at least two --arms");
const rounds = Number(opt.rounds ?? 4);
const frames = Number(opt.frames ?? 30);
const warmup = Number(opt.warmup ?? 10);
const size = opt.size === "small" ? "w=320&h=180&froxels=64x64x16&substeps=16&shadowSteps=16" : opt.size === "mid" ? "w=960&h=540&froxels=256x256x24&substeps=32&shadowSteps=32" : opt.size === "none" ? "" : "w=1920&h=1080&froxels=512x512x24&substeps=32&shadowSteps=32";

const browser = await chromium.launch({ ...(process.env.VDB_TIMING_CHROME ? { executablePath: process.env.VDB_TIMING_CHROME } : { channel: "chrome" }), headless: true, args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features"] });
// a device loss (Metal OOM) can hang browser.close(): give it 10 s
const close = () => Promise.race([browser.close().catch(() => {}), new Promise((r) => setTimeout(r, 10_000))]);
const stop = async () => {
  await close();
  process.exit(143);
};
process.on("SIGTERM", stop);
process.on("SIGINT", stop);
const page = await browser.newPage();
const errors = [];
page.on("console", (m) => {
  if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text());
});
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));

const load1 = () => os.loadavg().map((x) => +x.toFixed(2));
async function load(query) {
  await page.goto(`${base}/src/harness/k3-timing.html?${query}`);
  await page.waitForFunction(() => window.__VDB_K3_TIMING__?.done === true, undefined, { timeout: 900_000 });
  const r = await page.evaluate(() => {
    const x = window.__VDB_K3_TIMING__;
    return JSON.parse(JSON.stringify(x, (k, v) => (k === "rgba" || k === "pixels" || k === "image" || k === "frames" ? undefined : v)));
  });
  if (r.error) throw new Error(`${query}: ${r.error}`);
  return r;
}
const q = (a, p) => {
  const s = [...a].sort((x, y) => x - y);
  if (!s.length) return null;
  const at = p * (s.length - 1);
  const lo = Math.floor(at);
  return +(s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (at - lo)).toFixed(3);
};
const stats = (a) => ({ median: q(a, 0.5), q1: q(a, 0.25), q3: q(a, 0.75), n: a.length });

const report = { at: new Date().toISOString(), base, host: `${os.cpus()[0]?.model} × ${os.cpus().length}`, browser: browser.version(), rounds, frames, warmup, size: opt.size ?? "hd", note: opt.note ?? "", loadBefore: load1(), configs: [] };
console.log(JSON.stringify({ host: report.host, browser: report.browser, loadBefore: report.loadBefore, rounds, frames, size: report.size }));
for (const [key, cq] of configs) {
  const runs = Object.fromEntries(arms.map(([a]) => [a, []]));
  let adapter = null;
  for (let k = 0; k < rounds; k++) {
    const order = k % 2 === 0 ? arms : [...arms].reverse();
    for (const [a, aq] of order) {
      let r;
      try {
        r = await load([cq, aq, size, `frames=${frames}`, `warmup=${warmup}`].filter(Boolean).join("&"));
      } catch (e) {
        console.log(`${key} r${k} ${a}: FAILED ${String(e.message).split("\n")[0].slice(-160)}`);
        runs[a].push({ round: k, error: String(e.message).slice(0, 400), load: load1() });
        continue;
      }
      adapter ??= r.adapter;
      runs[a].push({ round: k, core: r.froxelsMs, wall: r.frameWallMs, grid: r.gridRedrawMs ?? null, passes: r.passesMs, brick: r.brick?.sources?.map((c) => (c ? { pages: c.pages, resident: c.resident, misses: c.misses, overflow: c.overflow } : null)) ?? null, load: load1() });
      console.log(`${key} r${k} ${a}: core ${r.froxelsMs?.toFixed(3)} ms, wall ${r.frameWallMs?.toFixed(2)} ms, load ${load1()[0]}`);
    }
  }
  const first = arms[0][0];
  const out = { key, query: cq, adapter, arms: {} };
  for (const [a] of arms) {
    const ok = (r) => typeof r?.core === "number";
    const ratio = runs[a].map((r, k) => (ok(r) && ok(runs[first][k]) ? r.core / runs[first][k].core : null)).filter((x) => x !== null);
    const wallRatio = runs[a].map((r, k) => (ok(r) && ok(runs[first][k]) ? r.wall / runs[first][k].wall : null)).filter((x) => x !== null);
    out.arms[a] = { failed: runs[a].filter((r) => !ok(r)).length, core: stats(runs[a].filter(ok).map((r) => r.core)), wall: stats(runs[a].filter(ok).map((r) => r.wall)), ratioCore: stats(ratio), ratioWall: stats(wallRatio), ratioCoreRounds: ratio.map((x) => +x.toFixed(3)), runs: runs[a] };
  }
  report.configs.push(out);
  console.log(JSON.stringify({ key, ...Object.fromEntries(Object.entries(out.arms).map(([a, v]) => [a, { core: v.core.median, wall: v.wall.median, ratio: v.ratioCore.median, rounds: v.ratioCoreRounds }])) }));
}
report.loadAfter = load1();
report.consoleErrors = errors.slice(0, 20);
if (opt.out) writeFileSync(opt.out, `${JSON.stringify(report, null, 2)}\n`);
await close();
process.exit(0);
