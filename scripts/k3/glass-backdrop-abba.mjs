// G13c-b (issue #7): paired ABBA rounds of `backdrop: 'render'` (three's default) vs 'object' on K glass pieces,
// k3-levelset `?glassTiming=N&pieces=K&backdrop=`. Run against a Vite server started from a frozen copy.
//
//   node scripts/k3/glass-backdrop-abba.mjs http://127.0.0.1:<port> [--pieces=1,2,4] [--rounds=4] [--frames=60]
//     [--size=960x540] [--out=<file.json>] [--allow-swiftshader]
//
// Env VDB_TIMING_CHROME: Chrome for Testing path (else installed Chrome). Always headless. Even rounds take the arms
// render, object; odd rounds object, render. Per piece count and arm: median / quartiles of the per-round medians, and
// the per-round ratio object / render.
import { chromium } from "@playwright/test";
import { writeFileSync } from "node:fs";
import os from "node:os";

const [base, ...rest] = process.argv.slice(2);
if (!base || base.startsWith("--")) throw new Error("usage: glass-backdrop-abba.mjs <base url> [--pieces=1,2,4] [--rounds=4]");
const opt = Object.fromEntries(rest.map((a) => a.replace(/^--/, "").split("=")).map(([k, ...v]) => [k, v.length ? v.join("=") : "1"]));
const pieces = String(opt.pieces ?? "1,2,4").split(",").map(Number);
const rounds = Number(opt.rounds ?? 4);
const frames = Number(opt.frames ?? 60);
const [w, h] = String(opt.size ?? "960x540").split("x");

const browser = await chromium.launch({ ...(process.env.VDB_TIMING_CHROME ? { executablePath: process.env.VDB_TIMING_CHROME } : { channel: "chrome" }), headless: true, args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features"] });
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
const loads = () => os.loadavg().map((x) => +x.toFixed(2));

async function load(query) {
  await page.goto(`${base}/src/harness/k3-levelset.html?${query}`);
  await page.waitForFunction(() => window.__VDB_K3_LEVELSET__?.done === true, undefined, { timeout: 300_000 });
  return page.evaluate(() => {
    const r = window.__VDB_K3_LEVELSET__;
    return { error: r.error, glassTiming: r.glassTiming, warnings: r.warnings, uncaptured: r.uncaptured };
  });
}
const q = (a, p) => {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
};
const adapter = await page.goto(`${base}/src/harness/k3-levelset.html?w=64&h=36`).then(() => page.evaluate(async () => (await navigator.gpu?.requestAdapter())?.info?.description ?? (await navigator.gpu?.requestAdapter())?.info?.architecture ?? "unknown"));
console.log(`adapter: ${adapter}; browser ${browser.version()}; load ${loads()}`);
if (/swiftshader/i.test(adapter) && !opt["allow-swiftshader"]) {
  await close();
  throw new Error("SwiftShader adapter: pass --allow-swiftshader for a smoke run, never quote its timings");
}
const results = {};
for (const k of pieces) {
  const per = { render: [], object: [] };
  for (let r = 0; r < rounds; r++) {
    const order = r % 2 === 0 ? ["render", "object"] : ["object", "render"];
    for (const arm of order) {
      const out = await load(`w=${w}&h=${h}&glassTiming=${frames}&pieces=${k}&backdrop=${arm}`);
      if (out.error || !out.glassTiming) throw new Error(`pieces ${k} ${arm}: ${out.error ?? "no glassTiming"} ${JSON.stringify(out.uncaptured)}`);
      per[arm].push({ ...out.glassTiming, load: loads() });
      console.log(`pieces ${k} round ${r} ${arm}: median ${out.glassTiming.medianMs.toFixed(2)} ms (min ${out.glassTiming.minMs.toFixed(2)}) load ${loads()[0]}`);
    }
  }
  const med = (arm) => per[arm].map((x) => x.medianMs);
  const ratios = per.render.map((x, i) => per.object[i].medianMs / x.medianMs);
  const diffs = per.render.map((x, i) => per.object[i].medianMs - x.medianMs);
  results[k] = {
    render: { median: q(med("render"), 0.5), q1: q(med("render"), 0.25), q3: q(med("render"), 0.75) },
    object: { median: q(med("object"), 0.5), q1: q(med("object"), 0.25), q3: q(med("object"), 0.75) },
    ratioObjectOverRender: { median: q(ratios, 0.5), min: Math.min(...ratios), max: Math.max(...ratios) },
    deltaMs: { median: q(diffs, 0.5), perPiece: q(diffs, 0.5) / k },
    checksums: { render: per.render.map((x) => x.checksum), object: per.object.map((x) => x.checksum) },
    raw: per,
  };
  const r = results[k];
  console.log(`== pieces ${k}: render ${r.render.median.toFixed(2)} ms [${r.render.q1.toFixed(2)}, ${r.render.q3.toFixed(2)}], object ${r.object.median.toFixed(2)} ms [${r.object.q1.toFixed(2)}, ${r.object.q3.toFixed(2)}]; object/render ${r.ratioObjectOverRender.median.toFixed(3)} (${r.ratioObjectOverRender.min.toFixed(3)}..${r.ratioObjectOverRender.max.toFixed(3)}); delta ${r.deltaMs.median.toFixed(2)} ms = ${r.deltaMs.perPiece.toFixed(2)} ms/piece`);
}
if (errors.length) console.log("page errors:", errors.slice(0, 5));
if (opt.out) writeFileSync(opt.out, JSON.stringify({ adapter, browser: browser.version(), size: `${w}x${h}`, frames, rounds, errors, results }, null, 2));
await close();
process.exit(0);
