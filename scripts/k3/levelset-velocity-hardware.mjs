// G13c-a1b: the hit-velocity probe (`k3-levelset ?scene=sphere&velocity=1`: `VDBLevelSetVelocityNode` in an MRT against
// its CPU twin per pixel) on installed Chrome headless (the real GPU; check the adapter it prints). Numbers only, no
// timings. Hold the GPU lock while it runs. Usage:
//   node scripts/k3/levelset-velocity-hardware.mjs http://127.0.0.1:<port> [<extra query>]
// against a running examples Vite server on this tree (no source edits while it runs: Vite serves them live).
import { chromium } from "@playwright/test";

const [base, extra = ""] = process.argv.slice(2);
if (!base) throw new Error("usage: levelset-velocity-hardware.mjs <base url> [<extra query>]");
const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--enable-unsafe-webgpu"] });
const page = await browser.newPage();
const logs = [];
page.on("console", (m) => {
  if (m.type() === "error" || m.type() === "warning") logs.push(`${m.type()}: ${m.text()}`);
});
page.on("pageerror", (e) => logs.push(`pageerror: ${e.message}`));
await page.goto(`${base}/src/harness/k3-levelset.html?scene=sphere&velocity=1&w=192&h=108${extra}`);
await page.waitForFunction(() => window.__VDB_K3_LEVELSET__?.done === true, undefined, { timeout: 900_000 });
const r = await page.evaluate(() => window.__VDB_K3_LEVELSET__);
console.log(JSON.stringify({ adapter: r.adapter, error: r.error, uncaptured: r.uncaptured }));
for (const f of r.velocity?.frames ?? []) {
  const per = (p) => `${p.still.toFixed(2)}/${p.moving.toFixed(2)}/${p.mesh.toFixed(2)}`;
  console.log(
    `${f.name}: pixels ${f.pixels.still}/${f.pixels.moving}/${f.pixels.mesh}, twin motion px ${per(f.motionPx)}, |GPU - twin| px max ${f.maxErrPx.toFixed(4)} (mean ${f.meanErrPx.toFixed(5)}), mesh max ${f.meshMaxErrPx.toFixed(4)}, mask ${f.maskMismatch}`,
  );
}
if (logs.length) console.log("console:", JSON.stringify(logs.slice(0, 20)));
await browser.close();
