// G13c-a: the lid-sparkle arms (`k3-levelset ?sparkle=4&sparkleArms=…`) on installed Chrome headless (the real GPU; check
// the adapter it prints). Images and numbers only, no timings. Hold the GPU lock while it runs. Usage:
//   node scripts/k3/levelset-sparkle-hardware.mjs http://127.0.0.1:<port> <out dir> "<arms>" [<extra query> ...]
// e.g. ... artifacts/k3/g13c-a/hw "base,aa,h0" "&sparkleEnv=studio" "&sparkleEnv=shore"
// against a running examples Vite server on this tree (no source edits while it runs: Vite serves them live).
// Writes <out>/<n>/arms.json and the arms' ACES frames (PNG) per extra query.
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { chromium } from "@playwright/test";
import { encodePng } from "./png.mjs";

const [base, out, arms, ...extras] = process.argv.slice(2);
if (!base || !out || !arms) throw new Error("usage: levelset-sparkle-hardware.mjs <base url> <out dir> <arms> [<extra query> ...]");
const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu"] });
const page = await browser.newPage();
const logs = [];
page.on("console", (m) => {
  if (m.type() === "error" || m.type() === "warning") logs.push(`${m.type()}: ${m.text()}`);
});
page.on("pageerror", (e) => logs.push(`pageerror: ${e.message}`));
for (const [n, extra] of (extras.length ? extras : [""]).entries()) {
  await page.goto(`${base}/src/harness/k3-levelset.html?scene=teapot&sparkle=4&sparkleArms=${arms}&sparkleImages=1${extra}`);
  await page.waitForFunction(() => window.__VDB_K3_LEVELSET__?.done === true, undefined, { timeout: 3_600_000 });
  const r = await page.evaluate(() => window.__VDB_K3_LEVELSET__);
  const dir = path.join(out, String(n));
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "arms.json"), JSON.stringify({ query: extra, adapter: r.adapter, error: r.error, uncaptured: r.uncaptured, ...r.sparkleArms }, null, 2));
  for (const [name, b64] of Object.entries(r.sparkleImages ?? {})) {
    writeFileSync(path.join(dir, `${name}.png`), Buffer.from(encodePng({ width: r.width, height: r.height, data: new Uint8Array(Buffer.from(b64, "base64")) })));
  }
  console.log(JSON.stringify({ query: extra, adapter: r.adapter, error: r.error, ref: r.sparkleArms?.ref, arms: r.sparkleArms?.arms?.map((a) => ({ name: a.name, flickerAces: a.flickerAces, fireflyAces: a.fireflyAces, maxFlickerLinear: a.maxFlickerLinear, rmsLinear: a.rmsLinear, rmsAces: a.rmsAces, dotsAces: a.dotsAces, darkDotsAces: a.darkDotsAces })) }));
}
if (logs.length) console.log("console:", JSON.stringify(logs.slice(0, 20)));
await browser.close();
