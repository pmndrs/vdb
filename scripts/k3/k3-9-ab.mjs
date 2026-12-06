// K3.9: the A/B image record of the WDAS quarter cloud at the named presets (examples/src/harness/k3-presets.ts), per lighting
// mode. Image metrics only (display RGBA8, the harness's `?image=1`); no timing unless `--time` (see below).
//
//   node scripts/k3/k3-9-ab.mjs                         # starts its own Vite server, Chromium + SwiftShader (as e2e)
//   options: --lightings=volume,frame  --renders=his,fast,ref,dense,denseRef  --port=5391  --reuse (keep PNGs of an earlier run)
//            --channel=chrome (installed Chrome, the real GPU)  --out=docs/dev/research/k3-9-ab.json  --note="..."
//            --time (also one timed page load per preset x lighting x source; PROVISIONAL unless --quiet: D25; for the quiet
//            machine: `node scripts/k3/k3-9-ab.mjs --channel=chrome --renders=his,fast --time --quiet`)
//
// Renders, per lighting mode (all 1920 x 1080 sparse unless named):
//   his       preset k3.9-his (his froxel and step defaults)
//   fast      preset k3.9-fast
//   ref       reference quality: k3.9-his with 1024 x 576 x 48 froxels, 64 sub-steps, 64 shadow steps, 128^3 shadow grid
//   dense     k3.9-his on the dense source (his source: the 128-texel bake, `?denseRes=`)
//   denseRef  `ref` on the dense source
//   refRes64  `ref` with the 64^3 shadow grid of `his` (K3.9-a: splits his-vs-ref into froxel/step quality and grid resolution)
// Pairs (candidate vs baseline): his/fast/dense vs ref; fast vs his; sparse his vs dense his (the "sparse full-res vs his dense"
// A/B); sparse ref vs dense ref (the source difference at reference quality). Metrics over the "volume rect" (the bounding
// box of the pixels where the baseline differs from the background by > 2/255, padded 4 px) and over the full frame: PSNR
// (RGB, 8-bit), max per-pixel channel difference, share of pixels whose largest channel difference is > 4/255.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";
import { above, psnr } from "./metrics.mjs";
import { decodePng, encodePng } from "./png.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const arg = (name, fallback) => {
  const hit = process.argv.find((a) => a === `--${name}` || a.startsWith(`--${name}=`));
  if (!hit) return fallback;
  return hit.includes("=") ? hit.slice(hit.indexOf("=") + 1) : true;
};
const PORT = Number(arg("port", 5391));
const LIGHTINGS = String(arg("lightings", "volume,frame")).split(",");
const RENDERS = String(arg("renders", "his,fast,ref,dense,denseRef")).split(",");
const REUSE = arg("reuse", false) === true;
const TIME = arg("time", false) === true;
const QUIET = arg("quiet", false) === true;
const CHANNEL = arg("channel", "");
const OUT = path.resolve(ROOT, String(arg("out", "docs/dev/research/k3-9-ab.json")));
const PNG_DIR = path.join(ROOT, "artifacts", "k3", "k3-9");
const NOTE = String(arg("note", ""));
const FIXTURE = path.join(ROOT, "fixtures", "wdas", "wdas_cloud_quarter_fp8.nvdb");
if (!existsSync(FIXTURE)) throw new Error("fixtures/wdas/wdas_cloud_quarter_fp8.nvdb is missing (git-ignored, local only)");

const REF_STEPS = "froxels=1024x576x48&substeps=64&shadowSteps=64";
const REF_Q = `${REF_STEPS}&shadowRes=128`;
const QUERY = {
  his: "preset=k3.9-his",
  fast: "preset=k3.9-fast",
  ref: `preset=k3.9-his&${REF_Q}`,
  dense: "preset=k3.9-his&source=dense",
  denseRef: `preset=k3.9-his&source=dense&${REF_Q}`,
  refRes64: `preset=k3.9-his&${REF_STEPS}&shadowRes=64`,
};
const PAIRS = [
  ["his", "ref", "preset his vs reference quality"],
  ["fast", "ref", "preset fast vs reference quality"],
  ["fast", "his", "preset fast vs preset his"],
  ["dense", "ref", "dense (his source) at preset his vs sparse reference quality"],
  ["dense", "his", "dense vs sparse at preset his (sparse full-res vs his dense)"],
  ["denseRef", "ref", "dense vs sparse at reference quality"],
  ["his", "refRes64", "K3.9-a: preset his vs reference froxels and steps at his 64^3 shadow grid (froxel/step quality only)"],
  ["refRes64", "ref", "K3.9-a: shadow grid 64^3 vs 128^3 at reference froxels and steps (grid resolution only)"],
];

let BASE = `http://127.0.0.1:${PORT}`;
let server = null;
async function startServer() {
  server = spawn("pnpm", ["--filter", "@webvdb/examples", "dev", "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"], { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });
  for (let i = 0; i < 120; i++) {
    try {
      if ((await fetch(BASE)).ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error("Vite did not start");
}

const launchArgs = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--enable-unsafe-swiftshader"];
async function pageResult(browser, query) {
  const page = await browser.newPage();
  try {
    await page.goto(`${BASE}/src/harness/k3-timing.html?${query}`);
    await page.waitForFunction(() => window.__VDB_K3_TIMING__?.done === true, null, { timeout: 3_600_000 });
    return await page.evaluate(() => window.__VDB_K3_TIMING__);
  } finally {
    await page.close();
  }
}

function volumeRect(base, pad = 4) {
  const { width, height, data } = base;
  const bg = [data[0], data[1], data[2]];
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (Math.max(Math.abs(data[i] - bg[0]), Math.abs(data[i + 1] - bg[1]), Math.abs(data[i + 2] - bg[2])) > 2) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  if (x1 < 0) return { x: 0, y: 0, w: width, h: height };
  x0 = Math.max(0, x0 - pad);
  y0 = Math.max(0, y0 - pad);
  x1 = Math.min(width - 1, x1 + pad);
  y1 = Math.min(height - 1, y1 + pad);
  return { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}
function crop(img, r) {
  const data = new Uint8Array(r.w * r.h * 4);
  for (let y = 0; y < r.h; y++) data.set(img.data.subarray(((r.y + y) * img.width + r.x) * 4, ((r.y + y) * img.width + r.x + r.w) * 4), y * r.w * 4);
  return { width: r.w, height: r.h, data };
}
const round = (v, d = 2) => (Number.isFinite(v) ? +v.toFixed(d) : v === Infinity ? 99 : v);
function metrics(a, b, rect) {
  const full = { psnr: round(psnr(a, b)), ...pick(above(a, b, 4)) };
  const ca = crop(a, rect);
  const cb = crop(b, rect);
  const inside = { psnr: round(psnr(ca, cb)), ...pick(above(ca, cb, 4)) };
  return { rect, volumeRect: inside, fullFrame: full };
}
const pick = (r) => ({ maxDiff: r.maxDiff, over4Share: +r.fraction.toFixed(6), over4Pixels: r.count });

async function main() {
  mkdirSync(PNG_DIR, { recursive: true });
  if (!arg("base", "")) await startServer();
  else BASE = String(arg("base", ""));
  const browser = await chromium.launch({ ...(process.env.VDB_TIMING_CHROME ? { executablePath: process.env.VDB_TIMING_CHROME } : CHANNEL ? { channel: CHANNEL } : {}), headless: true, args: launchArgs });
  const record = { task: "K3.9", generated: new Date().toISOString(), note: NOTE, host: { platform: `${os.platform()} ${os.arch()}`, load: os.loadavg().map((x) => +x.toFixed(1)) }, adapter: "", renders: {}, pairs: [], timing: [] };
  try {
    for (const lighting of LIGHTINGS) {
      const imgs = {};
      for (const name of RENDERS) {
        const file = path.join(PNG_DIR, `${lighting}-${name}.png`);
        if (REUSE && existsSync(file)) {
          imgs[name] = decodePng(readFileSync(file));
          continue;
        }
        const t0 = Date.now();
        const r = await pageResult(browser, `${QUERY[name]}&lighting=${lighting}&image=1`);
        if (r.error) throw new Error(`${lighting}/${name}: ${r.error}`);
        if (r.uncaptured.length) throw new Error(`${lighting}/${name}: uncaptured ${r.uncaptured.join("; ")}`);
        record.adapter = r.adapter;
        const img = { width: r.width, height: r.height, data: new Uint8Array(Buffer.from(r.rgba, "base64")) };
        writeFileSync(file, Buffer.from(encodePng(img)));
        imgs[name] = img;
        record.renders[`${lighting}/${name}`] = { query: `${QUERY[name]}&lighting=${lighting}`, width: r.width, height: r.height, config: { ...r.config, settings: undefined }, pageSeconds: Math.round((Date.now() - t0) / 1000) };
        console.log(`[k3-9] ${lighting}/${name}: ${r.width}x${r.height} in ${Math.round((Date.now() - t0) / 1000)} s`);
      }
      for (const [cand, base, what] of PAIRS) {
        if (!imgs[cand] || !imgs[base]) continue;
        const m = metrics(imgs[cand], imgs[base], volumeRect(imgs[base]));
        record.pairs.push({ lighting, candidate: cand, baseline: base, what, ...m });
        console.log(`[k3-9] ${lighting} ${cand} vs ${base}: rect PSNR ${m.volumeRect.psnr} max ${m.volumeRect.maxDiff} >4: ${(m.volumeRect.over4Share * 100).toFixed(3)} % | full PSNR ${m.fullFrame.psnr} >4: ${(m.fullFrame.over4Share * 100).toFixed(3)} %`);
      }
      if (TIME) {
        for (const name of RENDERS.filter((n) => ["his", "fast", "dense"].includes(n))) {
          const r = await pageResult(browser, `${QUERY[name]}&lighting=${lighting}`);
          record.timing.push({ lighting, render: name, provisional: !QUIET, loadavg: os.loadavg().map((x) => +x.toFixed(1)), adapter: r.adapter, error: r.error, froxelsMs: r.froxelsMs, gpuFrameMs: r.gpuFrameMs, frameWallMs: r.frameWallMs, frameThroughputMs: r.frameThroughputMs, passesMs: r.passesMs });
          console.log(`[k3-9] timing ${lighting}/${name}: ${JSON.stringify(record.timing.at(-1))}`);
        }
      }
    }
  } finally {
    // issue #7: browser.close() could hang (Chrome for Testing 151, Metal); never wait more than 10 s
    await Promise.race([browser.close().catch(() => {}), new Promise((r) => setTimeout(r, 10_000))]);
    server?.kill();
  }
  mkdirSync(path.dirname(OUT), { recursive: true });
  writeFileSync(OUT, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`[k3-9] wrote ${path.relative(ROOT, OUT)}`);
  process.exit(0);
}
main().catch((e) => {
  console.error(e);
  server?.kill();
  process.exit(1);
});
