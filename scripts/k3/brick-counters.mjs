// K3.2f: the brick counters of a few k6-frames sparse pages with ?brick= (are the bricks warm after N frames?).
//   node scripts/k3/brick-counters.mjs http://127.0.0.1:<vite port> [brickWarm=6] [f32|f16] [pages=4]
import { chromium } from "@playwright/test";

const base = process.argv[2];
const pages = [
  ["k3-frame", "__VDB_K3_FRAME__", "?w=320&h=192&froxels=160x96x24&lighting=frame&source=sparse"],
  ["k3-frame", "__VDB_K3_FRAME__", "?scene=step3-default-dir-isolated&source=sparse"],
  ["k6-scene", "__VDB_K6_SCENE__", "?scene=smoke-hemi&lighting=frame&w=640&h=360"],
  ["k3-timing", "__VDB_K3_TIMING__", "?asset=wdas&source=sparse&lod=pyramid&hdda=1&lighting=frame&w=1280&h=720&froxels=512x512x24&image=1"],
];
const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--enable-unsafe-swiftshader"] });
for (const mode of ["f32", "f16"]) { if (process.argv[4] && process.argv[4] !== mode) continue;
  for (const [page, global, query] of pages.slice(0, Number(process.argv[5] ?? 4))) {
    const p = await browser.newPage();
    await p.goto(`${base}/src/harness/${page}.html${query}&brickWarm=${process.argv[3] ?? 6}&brick=${mode}`);
    await p.waitForFunction((g) => window[g]?.done === true, global, { timeout: 1_800_000 });
    const r = await p.evaluate((g) => ({ error: window[g].error, brick: window[g].brick }), global);
    const s = r.brick?.sources?.[0];
    console.log(JSON.stringify({ mode, page, query, error: r.error, warm: r.brick?.warm, counters: s && { pages: s.pages, resident: s.resident, marked: s.marked, misses: s.misses, overflow: s.overflow, fills: s.fills, observations: s.observations, atlasMiB: +(s.bytes.atlas / 2 ** 20).toFixed(2) } }));
    await p.close();
  }
}
await browser.close();
