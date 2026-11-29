// K3.2f-e: the brick cache's working set per frame kernel (counters only, no timings). For each scene, lighting and
// `brickKernels` variant, one harness page with `?brick=f32&brickStats=1` (every kernel marks its own section; the
// residency follows the variant, so the images are the variant's) and `?brickWarm=N`; prints the source's counters
// after the warm frames: per kernel (gather, grid density, emission direction) the pages marked, missed (no brick at
// the observation), marked by no other kernel and filled; the union; resident pages, overflow and the atlas.
//   node scripts/k3/brick-working-set.mjs http://127.0.0.1:<vite port> [--warm=8]
//     [--scenes=smoke,bunny,smoke-hemi,emitter,wdas] [--lightings=frame,volume] [--kernels=all,gather-marks,gather-only]
//     [--mode=f32] [--extra=brickCapacity=58112] [--out=<file.jsonl>]
// SwiftShader (headless Playwright Chromium); a WDAS page takes minutes per frame there.
import { appendFileSync } from "node:fs";
import { chromium } from "@playwright/test";

const args = Object.fromEntries(process.argv.slice(3).map((a) => a.replace(/^--/, "").split(/=(.*)/s).slice(0, 2)));
const base = process.argv[2];
if (!base || !/^https?:\/\//.test(base)) throw new Error("usage: node scripts/k3/brick-working-set.mjs http://127.0.0.1:<port> [--warm=8] …");
const warm = Number(args.warm ?? 8);
const list = (v, d) => (v ?? d).split(",").filter(Boolean);
const SCENES = {
  smoke: ["k3-frame", "__VDB_K3_FRAME__", "?w=320&h=192&froxels=160x96x24&source=sparse"],
  bunny: ["k3-frame", "__VDB_K3_FRAME__", "?scene=step3-default-dir-isolated&source=sparse"],
  "smoke-hemi": ["k6-scene", "__VDB_K6_SCENE__", "?scene=smoke-hemi&w=640&h=360"],
  wdas: ["k3-timing", "__VDB_K3_TIMING__", "?asset=wdas&source=sparse&lod=pyramid&hdda=1&w=1280&h=720&froxels=512x512x24&image=1"],
  // the one sparse emissive volume of the harnesses (the emission direction pass reads the source)
  emitter: ["k3-frame-shadows", "__VDB_K3_SHADOWS__", "?case=emission&source=sparse"],
};
const scenes = list(args.scenes, "smoke,bunny,smoke-hemi,emitter,wdas");
const lightings = list(args.lightings, "frame,volume");
const kernels = list(args.kernels, "all,gather-marks,gather-only");
const mode = args.mode ?? "f32";
const extra = args.extra ? `&${args.extra}` : "";

const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--enable-unsafe-swiftshader"] });
for (const scene of scenes) {
  const [page, global, query] = SCENES[scene] ?? [];
  if (!page) throw new Error(`unknown scene ${scene}`);
  for (const lighting of lightings) {
    for (const k of kernels) {
      const p = await browser.newPage();
      const url = `${base}/src/harness/${page}.html${query}&lighting=${lighting}&brick=${mode}&brickStats=1&brickKernels=${k}&brickWarm=${warm}${extra}`;
      await p.goto(url);
      await p.waitForFunction((g) => window[g]?.done === true, global, { timeout: 7_200_000 });
      const r = await p.evaluate((g) => ({ error: window[g].error, adapter: window[g].adapter, brick: window[g].brick }), global);
      const s = r.brick?.sources?.[0];
      const km = s?.kernelMarks;
      const row = {
        scene,
        lighting,
        kernels: k,
        mode,
        warm,
        extra: args.extra ?? null,
        error: r.error ?? null,
        adapter: r.adapter ?? null,
        counters: s && {
          pages: s.pages,
          capacity: s.capacity,
          capacityMax: s.capacityMax,
          resident: s.resident,
          marked: s.marked,
          misses: s.misses,
          overflow: s.overflow,
          fills: s.fills,
          evictions: s.evictions,
          observations: s.observations,
          atlasMiB: +(s.bytes.atlas / 2 ** 20).toFixed(2),
        },
        kernelMarks: km ?? null,
      };
      console.log(JSON.stringify(row));
      if (args.out) appendFileSync(args.out, JSON.stringify(row) + "\n");
      await p.close();
    }
  }
}
await browser.close();
