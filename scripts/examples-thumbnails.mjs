// EX1d (#60): the home page's thumbnails, one per demo card, captured on the real GPU.
//
//   node scripts/examples-thumbnails.mjs [--port=5377] [--base=http://127.0.0.1:<port>] [--only=13,17]
//                                        [--out=examples/thumbs] [--png=<dir>] [--width=640] [--max-kb=60]
//                                        [--query=<query>] [--settle=<ms>]   (with --only: try another state)
//
// Opens every demo of DEMOS in installed Chrome headless (`channel: 'chrome'`: the hardware adapter on the owner's
// Mac, "apple metal-3"; the script prints the adapter and refuses SwiftShader unless `--allow-swiftshader`), waits
// for the demo's own ready state and for its picture to settle (accumulation, streaming, the first sequence frames),
// takes the canvas (direct presentation: Chrome headless presents a WebGPU canvas on Metal) and writes a 16:9 WebP of
// `--width` pixels, at most `--max-kb` each, to `--out/<demo dir>.webp`. `examples/index.html` shows them in the cards.
//
// Without `--base` it starts the examples dev server itself on `--port` (and refuses a port that already answers:
// another worktree's server would serve other sources). The fixtures must be there (`pnpm fixtures:bake`,
// `pnpm fixtures:vdb-samples`, the gallery assets): a demo that falls back to a stand-in is reported under `notes`.
// Take the GPU lock first when other agents share the machine (CLAUDE.md Traps). No timings.
//
// The WebP is encoded by the browser (a 2D canvas, `convertToBlob`): no image dependency.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const arg = (name, fallback) => {
  const hit = process.argv.slice(2).find((a) => a === `--${name}` || a.startsWith(`--${name}=`));
  return hit === undefined ? fallback : hit.includes("=") ? hit.slice(hit.indexOf("=") + 1) : "1";
};
const PORT = Number(arg("port", 5377));
const OUT = path.resolve(repoRoot, arg("out", "examples/thumbs"));
const PNG = arg("png", "");
const WIDTH = Number(arg("width", 640));
const HEIGHT = Math.round((WIDTH * 9) / 16);
const MAX_BYTES = Number(arg("max-kb", 60)) * 1024;
const ONLY = arg("only", "")
  .split(",")
  .filter(Boolean);
const QUERY = arg("query", null);
const SETTLE = arg("settle", null);
const VIEW = { width: 1280, height: 720 };
/** Text pages are shot at this size: their tables stay readable at thumbnail width. */
const TEXT_VIEW = { width: 800, height: 450 };
/**
 * Assets the hosted site does not ship (`e2e/examples-site.spec.ts` ALLOWED_404): answered 404 here too, so a
 * thumbnail shows what a visitor of the site sees (demo 12's crates and barrels, not the local car).
 */
const NOT_HOSTED = /\/fixtures\/(gallery\/car\.glb|vdb-samples\/waterfall)/;

/**
 * One row per home-page card. `query`: the flattering but honest state (the default scene, the panel hidden where the
 * page can, a still camera so a retake gives the same frame). `ready`: an expression that is true once the picture is
 * the settled one. `settle`: ms to wait after it (temporal accumulation has no flag). `shot`: 'canvas' (the largest
 * canvas of the page) or 'page' (demos whose result is text: the page itself is the picture). `hide`: selectors hidden
 * before the shot. `text`: the smaller TEXT_VIEW window.
 */
const SHELL = "panel=0&still=1";
const ready = (key) => `window.${key}?.error !== undefined || window.${key}?.ready === true`;
const DEMOS = [
  { dir: "01-hello-nvdb", query: "", ready: "window.__DEMO01__ !== undefined", settle: 500, shot: "page", text: true },
  { dir: "02-cloud", query: "", ready: "window.__DEMO02__?.ready === true || window.__DEMO02__?.error !== undefined", settle: 2500, shot: "canvas", hide: ["#panel"] },
  { dir: "03-gpu-read", query: "", ready: "window.__DEMO03__ !== undefined", settle: 500, shot: "page", text: true },
  { dir: "04-atlas-fallback", query: "", ready: "window.__DEMO04__ !== undefined", settle: 2500, shot: "canvas", hide: ["#panel"] },
  { dir: "05-embergen-sequence", query: "", ready: "window.__DEMO05__ !== undefined", settle: 6000, shot: "canvas", hide: ["#panel"] },
  { dir: "06-explorer", query: "", ready: "(window.__DEMO06__?.frames ?? 0) >= 1 || window.__DEMO06__?.error !== undefined", settle: 2500, shot: "page" },
  { dir: "07-builder", query: "", ready: "window.__DEMO07__?.ready === true || window.__DEMO07__?.error !== undefined", settle: 2500, shot: "canvas", hide: ["#panel"] },
  { dir: "08-webgpu-smoke", query: "", ready: ready("__DEMO08__"), settle: 1500, shot: "canvas", hide: ["#panel"] },
  { dir: "09-coarse-first", query: "", ready: ready("__DEMO09__"), settle: 4000, shot: "canvas", hide: ["#panel"] },
  // Demo 10 with its HDR sky and mesh shadows on (two of its controls): the default hemisphere sky is a flat blue.
  { dir: "10-frame-renderer", query: "panel=0&play=0&sky=hdr&shadows=1", ready: ready("__DEMO10__"), settle: 4000, shot: "canvas" },
  { dir: "11-sky-clouds", query: SHELL, ready: ready("__DEMO11__"), settle: 5000, shot: "canvas" },
  // Frame 18 of the sequence: the fireball before the smoke hides it (frame 30, the page's first, is mostly smoke).
  { dir: "12-explosion", query: `${SHELL}&play=0&frame=18`, ready: ready("__DEMO12__"), settle: 5000, shot: "canvas" },
  // Demo 13 at rest averages 16 jittered frames: wait for the converged mean.
  { dir: "13-level-sets", query: SHELL, ready: "window.__DEMO13__?.error !== undefined || (window.__DEMO13__?.ready === true && window.__DEMO13__.info.aa.count >= 16)", settle: 500, shot: "canvas" },
  { dir: "14-points", query: SHELL, ready: ready("__DEMO14__"), settle: 2000, shot: "canvas" },
  { dir: "15-full-res-vs-dense", query: SHELL, ready: ready("__DEMO15__"), settle: 5000, shot: "canvas" },
  { dir: "16-streaming", query: `${SHELL}&speed=0`, ready: ready("__DEMO16__"), settle: 6000, shot: "canvas" },
  { dir: "17-raw-webgpu", query: SHELL, ready: ready("__DEMO17__"), settle: 5000, shot: "canvas" },
  // A still of demo 18 takes `spp` samples before it is ready (8 by default: grainy).
  { dir: "18-path-traced-cloud", query: `${SHELL}&spp=1024`, ready: ready("__DEMO18__"), settle: 1000, shot: "canvas" },
];

async function answers(url) {
  try {
    await fetch(url, { signal: AbortSignal.timeout(1500) });
    return true;
  } catch {
    return false;
  }
}

let server = null;
let browser = null;
const stop = async () => {
  await browser?.close().catch(() => {});
  if (server && !server.killed) server.kill("SIGTERM");
};
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => {
    void stop().then(() => process.exit(1));
  });
}

let base = arg("base", "");
if (!base) {
  base = `http://127.0.0.1:${PORT}`;
  if (await answers(base)) throw new Error(`port ${PORT} already answers: pass --port=<free port> (or --base=<your server>)`);
  server = spawn("pnpm", ["--filter", "@webvdb/examples", "dev", "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"], { cwd: repoRoot, stdio: "ignore" });
  let up = false;
  for (let i = 0; i < 120 && !up; i++) {
    await new Promise((r) => setTimeout(r, 500));
    up = await answers(base);
  }
  if (!up) {
    await stop();
    throw new Error(`the examples dev server did not start on port ${PORT}`);
  }
}

mkdirSync(OUT, { recursive: true });
if (PNG) mkdirSync(path.resolve(PNG), { recursive: true });
browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu"] });
const context = await browser.newContext({ viewport: VIEW, deviceScaleFactor: 1, colorScheme: "dark" });
const encoder = await context.newPage();
await encoder.goto(`${base}/attribution.html`);
const adapter = await encoder.evaluate(async () => {
  const a = await navigator.gpu?.requestAdapter();
  return a ? `${a.info.vendor} ${a.info.architecture}`.trim() : "none";
});
console.log(`adapter: ${adapter}`);
if (/swiftshader|google|none/i.test(adapter) && arg("allow-swiftshader", "") !== "1") {
  await stop();
  throw new Error(`no hardware adapter (${adapter}): thumbnails are hardware captures (pass --allow-swiftshader to try anyway)`);
}

/** PNG bytes → a WIDTH × HEIGHT WebP (centre crop to 16:9), the best quality that fits MAX_BYTES. */
async function toWebp(png) {
  for (const quality of [0.9, 0.86, 0.82, 0.78, 0.72, 0.66, 0.6, 0.52, 0.44, 0.36]) {
    const b64 = await encoder.evaluate(
      async ({ data, w, h, q }) => {
        const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
        const scale = Math.max(w / bitmap.width, h / bitmap.height);
        const sw = w / scale;
        const sh = h / scale;
        // Halve in steps: one large `drawImage` reduction aliases thin lines.
        let source = bitmap;
        let sx = (bitmap.width - sw) / 2;
        let sy = (bitmap.height - sh) / 2;
        let cw = sw;
        let ch = sh;
        while (cw / 2 >= w) {
          const half = new OffscreenCanvas(Math.round(cw / 2), Math.round(ch / 2));
          const c2 = half.getContext("2d");
          c2.imageSmoothingQuality = "high";
          c2.drawImage(source, sx, sy, cw, ch, 0, 0, half.width, half.height);
          source = half;
          sx = 0;
          sy = 0;
          cw = half.width;
          ch = half.height;
        }
        const canvas = new OffscreenCanvas(w, h);
        const c = canvas.getContext("2d");
        c.imageSmoothingQuality = "high";
        c.drawImage(source, sx, sy, cw, ch, 0, 0, w, h);
        const blob = await canvas.convertToBlob({ type: "image/webp", quality: q });
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let s = "";
        for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        return btoa(s);
      },
      { data: png.toString("base64"), w: WIDTH, h: HEIGHT, q: quality },
    );
    const bytes = Buffer.from(b64, "base64");
    if (bytes.length <= MAX_BYTES || quality === 0.36) return { bytes, quality };
  }
  throw new Error("unreachable");
}

const rows = [];
let failed = 0;
for (const demo of DEMOS) {
  const n = demo.dir.slice(0, 2);
  if (ONLY.length && !ONLY.includes(n)) continue;
  const page = await context.newPage();
  if (demo.text) await page.setViewportSize(TEXT_VIEW);
  await page.route(NOT_HOSTED, (route) => route.fulfill({ status: 404, body: "not hosted" }));
  const query = ONLY.length && QUERY !== null ? QUERY : demo.query;
  const problems = [];
  page.on("pageerror", (e) => problems.push(`pageerror: ${e.message}`));
  const key = `__DEMO${n}__`;
  const row = { demo: demo.dir };
  try {
    await page.goto(`${base}/src/demos/${demo.dir}/index.html${query ? `?${query}` : ""}`);
    await page.waitForFunction(demo.ready, undefined, { timeout: 300_000 });
    await page.waitForTimeout(SETTLE !== null ? Number(SETTLE) : demo.settle);
    const state = await page.evaluate((k) => {
      const s = window[k] ?? {};
      return { error: s.error, uncaptured: s.uncaptured, adapter: s.adapter, note: document.querySelector(".note, #note")?.textContent?.trim() || undefined };
    }, key);
    if (state.error) throw new Error(`the demo reports: ${state.error}`);
    if (state.uncaptured?.length) problems.push(`uncaptured: ${state.uncaptured[0]}`);
    if (state.note) row.notes = state.note.slice(0, 200);
    for (const selector of demo.hide ?? []) await page.addStyleTag({ content: `${selector} { visibility: hidden !important; }` });
    let png;
    if (demo.shot === "canvas") {
      // The largest canvas is the demo's view.
      const index = await page.evaluate(() => {
        const all = [...document.querySelectorAll("canvas")];
        const area = (c) => c.getBoundingClientRect().width * c.getBoundingClientRect().height;
        return all.indexOf(all.slice().sort((a, b) => area(b) - area(a))[0]);
      });
      if (index < 0) throw new Error("no canvas");
      png = await page.locator("canvas").nth(index).screenshot();
    } else png = await page.screenshot();
    if (PNG) writeFileSync(path.join(path.resolve(PNG), `${demo.dir}.png`), png);
    const { bytes, quality } = await toWebp(png);
    writeFileSync(path.join(OUT, `${demo.dir}.webp`), bytes);
    Object.assign(row, { file: path.relative(repoRoot, path.join(OUT, `${demo.dir}.webp`)), kb: +(bytes.length / 1024).toFixed(1), quality });
  } catch (err) {
    failed++;
    row.failed = String(err?.message ?? err).slice(0, 300);
  }
  if (problems.length) row.problems = problems.slice(0, 3);
  rows.push(row);
  console.log(JSON.stringify(row));
  await page.close();
}
await stop();
console.log(`${rows.length - failed} of ${rows.length} thumbnails written to ${path.relative(repoRoot, OUT)} (${WIDTH}x${HEIGHT} WebP, adapter ${adapter})`);
process.exit(failed ? 1 : 0);
